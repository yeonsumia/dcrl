"""TD-n Agent — IQL-style n-step Bellman baseline (TRL paper).

Implements the TD-n objective:

    L^0(Q)     = E_τ[ BCE( Q(s_i, a_i, s_i),  γ^0 = 1 ) ]
                                                              # curgoal anchor (symmetric)
    L^1(Q)     = E_τ[ BCE_κ( Q(s_i, a_i, s_j),
                              γ^n · Q̄(s_{i+n_clip}, a_{i+n_clip}, s_j) ) ]
                                                              # n-step TD (expectile τ=κ)
    L^{TD-n}(Q) = L^0(Q) + L^1(Q)

Clipping: when i+n > j we clip n_clip = min(n, j-i). At the boundary
i+n_clip = j, the bootstrap factor Q̄(s_j, a_j, s_j) equals 1 by the L^0
anchor, so the target collapses to γ^{j-i}. We implement this via the
dataset's `distill_is_analytic` mask, which fires exactly when j-i ≤ n
under the (curgoal=0, trajgoal=1) goal mixture used here.

Special cases:
    TD     = TD-1: set dataset.distill_n_step = 1
    TD-n   = TD-n: set dataset.distill_n_step = n  (e.g., 25, 100)

Policy extraction (`pe_type`):
    frs  flow-matching actor + flow rejection sampling (default)
    rpg  reparameterized policy gradient + BC (DDPG+BC), à la dcrl_nstep.py;
         uses `rpg.alpha` (BC weight) and `rpg.const_std`, and requires
         use_oracle_rep_goals=True so the actor maximizes Q in the goal space
         the critic is trained on.

Trajectory distribution matches TRL exactly (curgoal=0, trajgoal=1,
randomgoal=0). Note that the L^0 curgoal anchor is computed as an
*additional* Q forward pass with goal = s_i for every batch element; it
does not depend on the goal mixture in the batch.

Dataset: ConquerTRLDataset is reused for its `distill_*` fields (which
encode the (s_i, a_i, s_{i+n}, a_{i+n}, s_j) tuples with the right goal
mixture and analytic mask). The dataset's pipeline-batch fields are
emitted but ignored — distill samples are i.i.d., matching TRL's batch.
"""

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections as mlc
import optax

from utils.flax_utils import ModuleDict, TrainState, add_grad_clip, nonpytree_field
from utils.networks import ActorVectorField, GCActor, GCValue
from utils.encoders import GCEncoder, encoder_modules


class TDNAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    def critic_loss(self, batch, grad_params):
        action_dim = self.config["action_dim"]
        n_step = int(self.config["dataset"]["distill_n_step"])

        obs = batch["distill_observations"]                                    # s_i
        acts = batch["distill_chunk_actions"][..., :action_dim]                # a_i
        # `distill_goals`/`distill_self_goals` track the dataset's goal source:
        # oracle_reps when present, else full-obs (= the image for visual-* envs,
        # so the impala encoder concat is well-formed). Kept consistent with the
        # actor's `actor_goals`, which the dataset sets from the same source.
        goals = batch["distill_goals"]                                          # s_j
        self_goals = batch["distill_self_goals"]                                # s_i (goal rep)
        mid_obs = batch["distill_midpoint_observations"]                        # s_{i+n}
        mid_acts = batch["distill_midpoint_chunk_actions"][..., :action_dim]    # a_{i+n}

        # ── L^0: Q(s_i, a_i, s_i) ← γ^0 = 1 ──────────────────────────────
        # Curgoal anchor with symmetric BCE — target is exact, no expectile bias.
        q_self_logits = self.network.select("critic")(
            obs, goals=self_goals, actions=acts, params=grad_params,
            stop_encoder_grad=self.config.get("freeze_encoder", False),
        )
        target_self = jnp.ones_like(q_self_logits)
        loss_0 = self.bce_loss(q_self_logits, target_self).mean()

        # ── L^1: Q(s_i, a_i, s_j) ← γ^n · Q̄(s_{i+n}, a_{i+n}, s_j) ───────
        # Expectile τ on bootstrap. Analytic override γ^{j-i} when j-i ≤ n
        # (i.e., i+n ≥ j — clipping case; bootstrap factor would equal 1).
        q_logits = self.network.select("critic")(
            obs, goals=goals, actions=acts, params=grad_params,
            stop_encoder_grad=self.config.get("freeze_encoder", False),
        )
        qs = jax.nn.sigmoid(q_logits)

        boot_logits = self.network.select("target_critic")(
            mid_obs, goals=goals, actions=mid_acts
        )
        boot_q = jax.nn.sigmoid(boot_logits)
        bootstrap_target = (self.config["discount"] ** n_step) * boot_q

        target = jnp.where(
            batch["distill_is_analytic"][None, ...],
            self.config["discount"] ** batch["distill_offsets"][None, ...],
            bootstrap_target,
        )
        target = jax.lax.stop_gradient(target)

        is_analytic_b = batch["distill_is_analytic"] > 0.5
        base_w = jnp.where(
            target >= qs,
            self.config["expectile"],
            1.0 - self.config["expectile"],
        )
        # Analytic samples: symmetric BCE (target is exact, no max-over-anything).
        expectile_weight = jnp.where(is_analytic_b[None, ...], 0.5, base_w)
        loss_1 = (expectile_weight * self.bce_loss(q_logits, target)).mean()

        total_loss = loss_0 + loss_1

        return total_loss, {
            "total_loss": total_loss,
            "loss_0_curgoal": loss_0,
            "loss_1_tdn": loss_1,
            "q_self_mean": jax.nn.sigmoid(q_self_logits).mean(),
            "q_mean": qs.mean(),
            "q_max": qs.max(),
            "q_min": qs.min(),
            "target_mean": target.mean(),
            "boot_q_mean": boot_q.mean(),
            "analytic_frac": is_analytic_b.mean().astype(qs.dtype),
        }

    def actor_loss(self, batch, grad_params, rng):
        action_dim = self.config["action_dim"]

        if self.config.get("pe_type", "frs") == "rpg":
            # Reparameterized policy gradient + BC (DDPG+BC), ported from
            # dcrl_nstep.py. The critic Q is the success-probability head
            # (sigmoid logits), evaluated at the oracle-rep actor_goals — the
            # same goal space the critic is trained on, so use_oracle_rep_goals
            # MUST be True. BC target is the dataset action chunk.
            pe_info = self.config["rpg"]
            dist = self.network.select("actor")(
                batch["observations"], batch["actor_goals"], params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False),
            )
            if pe_info["const_std"]:
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)
            q1, q2 = self.network.select("critic")(
                batch["observations"], batch["actor_goals"], q_actions
            )
            q = jnp.minimum(q1, q2)
            # Scale-invariant Q maximization (normalize by |Q| mean).
            q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
            bc_target = batch["chunk_actions"][..., :action_dim]
            log_prob = dist.log_prob(bc_target)
            bc_loss = -(pe_info["alpha"] * log_prob).mean()
            actor_loss = q_loss + bc_loss
            return actor_loss, {
                "actor_loss": actor_loss,
                "q_loss": q_loss,
                "bc_loss": bc_loss,
                "q_mean": q.mean(),
                "q_abs_mean": jnp.abs(q).mean(),
                "bc_log_prob": log_prob.mean(),
                "mse": jnp.mean((dist.mode() - bc_target) ** 2),
                "std": jnp.mean(dist.scale_diag),
            }

        # ── Default: flow-matching (FRS) actor ───────────────────────────────
        B = batch["observations"].shape[0]
        x_rng, t_rng = jax.random.split(rng)

        x_1 = batch["chunk_actions"][..., :action_dim]
        x_0 = jax.random.normal(x_rng, x_1.shape)
        t = jax.random.uniform(t_rng, (B, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select("actor")(
            batch["observations"], batch["actor_goals"], x_t, t, params=grad_params,
            stop_encoder_grad=self.config.get("freeze_encoder", False),
        )
        loss = jnp.mean((pred - vel) ** 2)
        return loss, {"actor_loss": loss}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f"critic/{k}"] = v

        if self.config.get("freeze_actor", False):
            return critic_loss, info

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f"actor/{k}"] = v

        return critic_loss + actor_loss, info

    def target_update(self, network, source_name, target_name, tau):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * tau + tp * (1 - tau),
            network.params[f"modules_{source_name}"],
            network.params[f"modules_{target_name}"],
        )
        network.params[f"modules_{target_name}"] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, "critic", "target_critic", self.config["tau"])

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        if self.config.get("pe_type", "frs") == "rpg":
            # Sample from the goal-conditioned Gaussian policy. At eval the
            # default temperature=0 makes this the deterministic mode.
            dist = self.network.select("actor")(observations, goals, temperature=temperature)
            actions = dist.sample(seed=seed)
            return jnp.clip(actions, -1, 1)

        frs = self.config["frs"]
        N = frs["num_samples"]
        action_dim = self.config["action_dim"]

        n_obs = jnp.repeat(jnp.expand_dims(observations, 0), N, axis=0)
        if goals is not None:
            n_goals = jnp.repeat(jnp.expand_dims(goals, 0), N, axis=0)
        else:
            n_goals = None

        if len(observations.shape) >= 3:
            batch_shape = (observations.shape[0],) if len(observations.shape) == 4 else ()
            is_batched = len(observations.shape) == 4
        else:
            batch_shape = (observations.shape[0],) if len(observations.shape) == 2 else ()
            is_batched = len(observations.shape) == 2

        n_actions = jax.random.normal(seed, (N, *batch_shape, action_dim))
        for i in range(frs["flow_steps"]):
            t = jnp.full((N, *batch_shape, 1), i / frs["flow_steps"])
            vels = self.network.select("actor")(n_obs, n_goals, n_actions, t)
            n_actions = n_actions + vels / frs["flow_steps"]

        q_logits = self.network.select("critic")(n_obs, goals=n_goals, actions=n_actions)
        q = jax.nn.sigmoid(q_logits)

        op = self.config.get("ensemble_op", "min")
        if op == "min":
            q = q.min(axis=0)
        elif op == "max":
            q = q.max(axis=0)
        else:
            q = q.mean(axis=0)

        if is_batched:
            best = n_actions[jnp.argmax(q, axis=0), jnp.arange(observations.shape[0])]
        else:
            best = n_actions[jnp.argmax(q)]

        return jnp.clip(best, -1, 1)

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng)

        ex_obs = example_batch["observations"]
        ex_chunk = example_batch["chunk_actions"]

        total_action_dim = ex_chunk.shape[-1]
        config = dict(config)
        config["action_dim"] = total_action_dim // config["backup_chunk_size"]

        action_dim = config["action_dim"]
        # Leading batch dim only -- the earlier ``ex_obs.shape[:-1]`` form
        # silently produced ``(B, H, W, action_dim)`` for visual obs.
        ex_actions = jnp.zeros((ex_obs.shape[0], action_dim))
        ex_times = ex_actions[..., :1]

        use_oracle_rep_goals = config.get("use_oracle_rep_goals", False)
        if use_oracle_rep_goals:
            ex_goals = example_batch["value_goals"]
        else:
            ex_goals = ex_obs

        # ── Visual encoder (None = state-based; e.g. "impala_small" = pixels) ──
        # Each network gets its OWN GCEncoder wrapping the chosen backbone in
        # concat-encoder mode (s and g channel-stacked then encoded together,
        # mirroring dcrl_nstep.py / ogbench gciql.py). No-op for state inputs.
        encoder_name = config.get("encoder", None)
        if encoder_name is not None:
            crit_enc  = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            actor_enc = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
        else:
            crit_enc = actor_enc = None

        critic_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            num_ensembles=2,
            gc_encoder=crit_enc,
        )
        pe_type = config.get("pe_type", "frs")
        if pe_type == "rpg":
            actor_def = GCActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                layer_norm=config["layer_norm"],
                state_dependent_std=False,
                const_std=config["rpg"]["const_std"],
                gc_encoder=actor_enc,
            )
            # GCActor.__call__(observations, goals=None, goal_encoded=False, ...).
            # Pass only the two real positional args -- the legacy 3-tuple bound
            # ex_actions to ``goal_encoded`` (harmless without an encoder, but
            # trips the GCEncoder ``if goal_encoded:`` branch once encoder is set).
            actor_args = (ex_obs, ex_goals)
        else:
            actor_def = ActorVectorField(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                layer_norm=config["layer_norm"],
                gc_encoder=actor_enc,
            )
            actor_args = (ex_obs, ex_goals, ex_actions, ex_times)

        network_info = dict(
            critic=(critic_def, (ex_obs, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_obs, ex_goals, ex_actions)),
            actor=(actor_def, actor_args),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_params = network_def.init(init_rng, **network_args)["params"]

        encoder_lr = config.get("encoder_lr", 0.0)
        if encoder_lr > 0:
            warmup_steps = int(config.get("encoder_warmup_steps", 0))
            if warmup_steps > 0:
                encoder_schedule = optax.warmup_constant_schedule(
                    init_value=0.0,
                    peak_value=encoder_lr,
                    warmup_steps=warmup_steps,
                )
            else:
                encoder_schedule = encoder_lr

            def optimizer_labels(tree, path=()):
                if isinstance(tree, dict):
                    return {
                        key: optimizer_labels(value, path + (key,))
                        for key, value in tree.items()
                    }
                # Every module's gc_encoder gets the warmed-up encoder LR, not
                # just the critic's.  The actor owns a SEPARATE encoder instance;
                # leaving it on "default" ran the actor's encoder at full lr
                # from step 0 with no warmup, which diverged (actor NaN).
                is_encoder = len(path) >= 2 and path[1] == "gc_encoder"
                return "critic_encoder" if is_encoder else "default"

            network_tx = optax.multi_transform(
                {
                    "critic_encoder": optax.adam(learning_rate=encoder_schedule),
                    "default": optax.adam(learning_rate=config["lr"]),
                },
                optimizer_labels(network_params),
            )
        else:
            network_tx = optax.adam(learning_rate=config["lr"])

        network_tx = add_grad_clip(config, network_tx, network_params)

        network = TrainState.create(network_def, network_params, tx=network_tx)

        network.params["modules_target_critic"] = network.params["modules_critic"]

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = mlc.ConfigDict(
        dict(
            agent_name="td_n",
            lr=3e-4,
            encoder_lr=0.0,
            encoder_warmup_steps=0,
            grad_clip_norm=0.0,
            critic_only_grad_clip=False,
            actor_grad_clip_norm=0.0,
            zero_nan_grads=False,
            batch_size=1024,
            actor_hidden_dims=(1024,) * 4,
            value_hidden_dims=(1024,) * 4,
            layer_norm=True,
            discount=0.999,
            tau=0.005,
            expectile=0.7,           # κ in BCE_κ for the TD-n branch
            lam=0.0,
            freeze_encoder=False,
            freeze_actor=False,
            ensemble_op="min",
            backup_chunk_size=1,
            open_loop=False,
            use_oracle_rep_goals=False,
            # Policy extraction: frs (flow rejection sampling, default) or
            # rpg (reparameterized policy gradient + BC, à la dcrl_nstep.py).
            # rpg requires use_oracle_rep_goals=True.
            pe_type="frs",
            frs=mlc.ConfigDict(dict(flow_steps=10, num_samples=32)),
            rpg=mlc.ConfigDict(dict(alpha=0.03, const_std=True)),
            # Visual encoder name. None = state-based MLP input. Set to
            # ``"impala_small"`` for visual-* OGBench envs (mirrors the OGBench
            # reference recipe). Available: impala / impala_debug /
            # impala_small / impala_large -- see utils.encoders.encoder_modules.
            encoder=mlc.config_dict.placeholder(str),
            dataset=mlc.ConfigDict(
                dict(
                    # ConquerTRLDataset is reused for its distill_* fields
                    # (s_i, a_i, s_{i+n}, a_{i+n}, s_j, s_i-self-goal,
                    #  offset, analytic_mask). Pipeline-batch fields are emitted
                    # but ignored by this agent.
                    dataset_class="ConquerTRLDataset",
                    actor_p_curgoal=0.0,
                    actor_p_trajgoal=0.5,
                    actor_p_randomgoal=0.5,
                    actor_geom_sample=True,
                    n_slots=128,                       # unused
                    include_base_cases=False,
                    # TRL trajectory distribution: pure in-trajectory goals.
                    distill_p_curgoal=0.0,
                    distill_p_trajgoal=1.0,
                    # n-step TD length. TD (TD-1): 1.  TD-n: e.g. 25 or 100.
                    distill_n_step=1,
                    # Image-augmentation probability for visual envs (random
                    # crop with edge padding=3). 0 = off. OGBench paper: 0.5 for
                    # manipulation, 0.0 for locomotion. No-op for state inputs.
                    p_aug=0.0,
                    # Crop MAGNITUDE in px (p_aug is only the probability).
                    # 3 = the visual-OGBench value, +-4.7% at 64x64 but only
                    # +-2.3% at CALVIN's 128x128. Default 3 keeps existing
                    # runs bit-identical; 6 matches OGBench's relative strength.
                    aug_padding=3,
                ),
            ),
        )
    )
    return config
