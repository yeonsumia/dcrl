from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections as mlc
import optax

from utils.flax_utils import ModuleDict, TrainState, add_grad_clip, nonpytree_field
from utils.networks import ActorVectorField, GCActor, GCValue
from utils.encoders import GCEncoder, encoder_modules


class NStepTRLAgent(flax.struct.PyTreeNode):
    """n-step TRL agent.

    Critic update rule (from taxonomy):
        Q(s_i, a_{i:i+n}, s_j) <- Q_bar(s_i, a_{i:i+n}, s_m) * Q_bar(s_m, a_{m:m+n}, s_j)
    Base cases (offset <= n): gamma^offset used directly instead of Q.

    No separate V — transitivity is enforced through Q itself, with direct
    discount grounding for sub-chunk segments.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    def critic_loss(self, batch, grad_params):
        n = self.config["chunk_size"]
        use_curriculum = self.config["dataset"].get("curriculum_T", 0) > 0
        decompose = self.config.get("curriculum_decompose", True)
        oracle_mode = self.config["oracle_distill"]
        goal_key = "value_goal_observations" if oracle_mode else "value_goals"
        mid_goal_key = "value_midpoint_observations" if oracle_mode else "value_midpoint_goals"
        left_goal_key = "left_midpoint_observations" if oracle_mode else "left_midpoint_goals"
        right_goal_key = "right_midpoint_observations" if oracle_mode else "right_midpoint_goals"

        # ── Online Q(s_i, a_{i:i+n}, s_j) ───────────────────────────────────
        q_logits = self.network.select("critic")(
            batch["observations"],
            goals=batch[goal_key],
            actions=batch["chunk_actions"],
            params=grad_params,
            stop_encoder_grad=self.config.get("freeze_encoder", False),
        )  # (2, B)
        qs = jax.nn.sigmoid(q_logits)

        m_offset = batch["value_midpoint_offsets"]   # (B,)
        j_offset = batch["value_offsets"]             # j - i, (B,)
        second_offset = j_offset - m_offset           # j - k, (B,)

        # ── First factor: Q_bar(s_i, a_{i:i+n}, s_k) ────────────────────────
        first_q_logits = self.network.select("target_critic")(
            batch["observations"],
            goals=batch[mid_goal_key],
            actions=batch["chunk_actions"],
        )
        first_q = jnp.where(
            (m_offset <= n)[None, ...],
            self.config["discount"] ** m_offset[None, ...],
            jax.nn.sigmoid(first_q_logits),
        )

        # ── Second factor: Q_bar(s_k, a_{k:k+n}, s_j) ───────────────────────
        second_q_logits = self.network.select("target_critic")(
            batch["value_midpoint_observations"],
            goals=batch[goal_key],
            actions=batch["midpoint_chunk_actions"],
        )
        second_q = jnp.where(
            (second_offset <= n)[None, ...],
            self.config["discount"] ** second_offset[None, ...],
            jax.nn.sigmoid(second_q_logits),
        )

        if use_curriculum and decompose:
            # prev phase's d_max; base cases always take precedence over splits.
            prev_max = batch["phase_prev_max"]          # (B,)
            p_offset = batch["left_midpoint_offsets"]   # p - i
            q_offset = batch["right_midpoint_offsets"]  # q - k

            # Split first factor at p=(i+k)//2: Q(i→p) × Q(p→k)
            lq1_logits = self.network.select("target_critic")(
                batch["observations"],
                goals=batch[left_goal_key],
                actions=batch["chunk_actions"],
            )
            lq1 = jnp.where(
                (p_offset <= n)[None, ...],
                self.config["discount"] ** p_offset[None, ...],
                jax.nn.sigmoid(lq1_logits),
            )
            rq1_logits = self.network.select("target_critic")(
                batch["left_midpoint_observations"],
                goals=batch[mid_goal_key],
                actions=batch["left_midpoint_chunk_actions"],
            )
            p_to_k = m_offset - p_offset
            rq1 = jnp.where(
                (p_to_k <= n)[None, ...],
                self.config["discount"] ** p_to_k[None, ...],
                jax.nn.sigmoid(rq1_logits),
            )
            first_q_split = lq1 * rq1

            # Split second factor at q=(k+j)//2: Q(k→q) × Q(q→j)
            lq2_logits = self.network.select("target_critic")(
                batch["value_midpoint_observations"],
                goals=batch[right_goal_key],
                actions=batch["midpoint_chunk_actions"],
            )
            lq2 = jnp.where(
                (q_offset <= n)[None, ...],
                self.config["discount"] ** q_offset[None, ...],
                jax.nn.sigmoid(lq2_logits),
            )
            rq2_logits = self.network.select("target_critic")(
                batch["right_midpoint_observations"],
                goals=batch[goal_key],
                actions=batch["right_midpoint_chunk_actions"],
            )
            q_to_j = second_offset - q_offset
            rq2 = jnp.where(
                (q_to_j <= n)[None, ...],
                self.config["discount"] ** q_to_j[None, ...],
                jax.nn.sigmoid(rq2_logits),
            )
            second_q_split = lq2 * rq2

            # Override first/second_q: base case > split (if > prev_max) > direct.
            first_q = jnp.where(
                (m_offset <= n)[None, ...],
                self.config["discount"] ** m_offset[None, ...],
                jnp.where(
                    (m_offset > prev_max)[None, ...],
                    first_q_split,
                    jax.nn.sigmoid(first_q_logits),
                ),
            )
            second_q = jnp.where(
                (second_offset <= n)[None, ...],
                self.config["discount"] ** second_offset[None, ...],
                jnp.where(
                    (second_offset > prev_max)[None, ...],
                    second_q_split,
                    jax.nn.sigmoid(second_q_logits),
                ),
            )

        target = jax.lax.stop_gradient(first_q * second_q)

        # ── Expectile + distance weighting (same as TRL) ─────────────────────
        tau = self.config["expectile"]
        expectile_weight = jnp.where(target >= qs, tau, 1 - tau)
        dist = jax.lax.stop_gradient(
            jnp.log(jnp.maximum(target, 1e-8)) / jnp.log(self.config["discount"])
        )
        dist_weight = (1 / (1 + dist)) ** self.config["lam"]
        q_loss = (expectile_weight * dist_weight * self.bce_loss(q_logits, target)).mean()

        total_loss = q_loss
        info = {
            "q_loss": q_loss,
            "q_mean": qs.mean(),
            "q_max": qs.max(),
            "q_min": qs.min(),
            "target_mean": target.mean(),
            "first_q_mean": first_q.mean(),
            "second_q_mean": second_q.mean(),
        }

        u_qs = None  # populated below if uniform loss is active

        # ── Uniform Loss (Obstacle / OOD Penalty) ─────────────────────────────
        # k=i+n is always a base-case midpoint (first_q = γ^n exactly).
        # second_q uses EMA target directly — no base case, same as the main loss.
        if "uniform_observations" in batch:
            u_obs = batch["uniform_observations"]
            u_goal = batch["uniform_goal_observations"] if oracle_mode else batch.get("uniform_goals", batch["uniform_goal_observations"])
            u_mid_obs = batch["uniform_midpoint_observations"] if oracle_mode else batch.get("uniform_midpoint_goals", batch["uniform_midpoint_observations"])
            u_m_offset = batch["uniform_midpoint_offsets"]   # always n

            u_q_logits = self.network.select("critic")(
                u_obs, goals=u_goal, actions=batch["uniform_chunk_actions"], params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False),
            )
            u_qs = jax.nn.sigmoid(u_q_logits)

            u_first_q_logits = self.network.select("target_critic")(
                u_obs, goals=u_mid_obs, actions=batch["uniform_chunk_actions"]
            )
            u_first_q = jnp.where(
                (u_m_offset <= n)[None, ...],
                self.config["discount"] ** u_m_offset[None, ...],
                jax.lax.stop_gradient(jax.nn.sigmoid(u_first_q_logits)),
            )

            u_second_q_logits = self.network.select("target_critic")(
                u_mid_obs, goals=u_goal, actions=batch["uniform_midpoint_chunk_actions"]
            )
            u_second_q = jax.lax.stop_gradient(jax.nn.sigmoid(u_second_q_logits))

            u_target = jax.lax.stop_gradient(u_first_q * u_second_q)
            u_expectile_weight = jnp.where(u_target >= u_qs, tau, 1 - tau)
            u_dist = jax.lax.stop_gradient(
                jnp.log(jnp.maximum(u_target, 1e-8)) / jnp.log(self.config["discount"])
            )
            u_dist_weight = (1 / (1 + u_dist)) ** self.config["lam"]
            uniform_loss = (u_expectile_weight * u_dist_weight * self.bce_loss(u_q_logits, u_target)).mean()

            total_loss = total_loss + uniform_loss
            info["uniform_loss"] = uniform_loss
            info["uniform_q_mean"] = u_qs.mean()
            info["uniform_target_mean"] = u_target.mean()

        # ── Oracle distillation: compact-goal student ─────────────────────────
        if oracle_mode:
            if u_qs is not None:
                d_obs = jnp.concatenate([batch["observations"], batch["uniform_observations"]], axis=0)
                d_goals = jnp.concatenate([batch["value_goals"], batch["uniform_goals"]], axis=0)
                d_actions = jnp.concatenate([batch["chunk_actions"], batch["uniform_chunk_actions"]], axis=0)
                d_teacher = jnp.concatenate([qs, u_qs], axis=1)
            else:
                d_obs = batch["observations"]
                d_goals = batch["value_goals"]
                d_actions = batch["chunk_actions"]
                d_teacher = qs
            distill_logits = self.network.select("oracle_critic")(
                d_obs, goals=d_goals, actions=d_actions, params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False),
            )
            distill_loss = self.bce_loss(distill_logits, jax.lax.stop_gradient(d_teacher)).mean()
            total_loss = total_loss + distill_loss
            info["distill_loss"] = distill_loss

        return total_loss, info

    def actor_loss(self, batch, grad_params, rng):
        """Actor loss. ``pe_type`` selects between:

        * ``"frs"`` (default): flow-matching BC loss on n-step action chunks
          -- the agent samples actions at test time via flow rejection
          sampling against the critic.
        * ``"rpg"``: reparameterized policy gradient + BC (DDPG+BC, mirrors
          ogbench/impls/agents/gciql.py with ``actor_loss=ddpgbc``) -- the
          policy is a Gaussian over the FULL chunk; loss is
          ``-Q / |Q|_mean + alpha * (-log_prob(chunk))``.
        """
        pe_type = self.config.get("pe_type", "frs")

        if pe_type == "rpg":
            pe_info = self.config["rpg"]
            dist = self.network.select("actor")(
                batch["observations"], batch["actor_goals"], params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False),
            )
            if pe_info["const_std"]:
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)

            # Use the same critic head that ``sample_actions`` queries at eval.
            critic_module = (
                "oracle_critic" if self.config["oracle_distill"] else "critic"
            )
            q_logits = self.network.select(critic_module)(
                batch["observations"],
                goals=batch["actor_goals"],
                actions=q_actions,
            )                                                 # (2, B)
            q = jax.nn.sigmoid(q_logits)
            op = self.config.get("ensemble_op", "mean")
            if op == "min":
                q_pess = q.min(axis=0)
            elif op == "max":
                q_pess = q.max(axis=0)
            else:
                q_pess = q.mean(axis=0)

            # Scale-invariant Q maximization (normalize by |Q| mean).
            q_loss = -q_pess.mean() / jax.lax.stop_gradient(
                jnp.abs(q_pess).mean() + 1e-6
            )
            # BC on the FULL chunk -- the rpg actor outputs n*action_dim.
            bc_target = batch["chunk_actions"]
            log_prob = dist.log_prob(bc_target)
            bc_loss = -(pe_info["alpha"] * log_prob).mean()
            loss = q_loss + bc_loss
            return loss, {
                "actor_loss": loss,
                "q_loss": q_loss,
                "bc_loss": bc_loss,
                "q_mean": q_pess.mean(),
                "q_abs_mean": jnp.abs(q_pess).mean(),
                "bc_log_prob": log_prob.mean(),
            }

        # ── Default: flow-matching (FRS) BC on n-step chunks ─────────
        B = batch["observations"].shape[0]
        x_rng, t_rng = jax.random.split(rng)

        x_1 = batch["chunk_actions"]            # (B, n*action_dim)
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

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f"actor/{k}"] = v

        return critic_loss + actor_loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config["tau"] + tp * (1 - self.config["tau"]),
            network.params[f"modules_{module_name}"],
            network.params[f"modules_target_{module_name}"],
        )
        network.params[f"modules_target_{module_name}"] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, "critic")
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        """Sample an action.

        ``pe_type='rpg'``: sample a single chunk from the Gaussian policy.
        ``pe_type='frs'`` (default): flow-rejection-sample N chunks and score
        with the critic.

        In both modes ``open_loop=False`` returns only the first per-step action
        (closed-loop / receding-horizon), and ``open_loop=True`` returns the
        full chunk (executed open-loop).
        """
        action_dim = self.config["action_dim"]

        if self.config.get("pe_type", "frs") == "rpg":
            dist = self.network.select("actor")(observations, goals, temperature=temperature)
            chunk = jnp.clip(dist.sample(seed=seed), -1, 1)
            if self.config.get("open_loop", False):
                return chunk
            return chunk[..., :action_dim]

        frs = self.config["frs"]
        N = frs["num_samples"]
        chunk_dim = self.config["chunk_size"] * self.config["action_dim"]

        n_obs = jnp.repeat(jnp.expand_dims(observations, 0), N, axis=0)
        if goals is not None:
            n_goals = jnp.repeat(jnp.expand_dims(goals, 0), N, axis=0)
        else:
            n_goals = None

        # Generate N candidate chunks via flow matching
        n_chunks = jax.random.normal(seed, (N, chunk_dim))
        for i in range(frs["flow_steps"]):
            t = jnp.full((N, 1), float(i / frs["flow_steps"]))
            vels = self.network.select("actor")(n_obs, n_goals, n_chunks, t)
            n_chunks = n_chunks + vels / frs["flow_steps"]

        # Score with critic, select best chunk
        critic_module = "oracle_critic" if self.config["oracle_distill"] else "critic"
        q = self.network.select(critic_module)(n_obs, goals=n_goals, actions=n_chunks)
        op = self.config.get("ensemble_op", "mean")
        if op == "min":
            q = q.min(axis=0)
        elif op == "max":
            q = q.max(axis=0)
        else:
            q = q.mean(axis=0)

        if len(observations.shape) == 2:
            best_chunks = n_chunks[
                jnp.argmax(q, axis=0), jnp.arange(observations.shape[0])
            ]
        else:
            best_chunks = n_chunks[jnp.argmax(q)]

        # Return full chunk (open-loop) or first action only (closed-loop / RHC)
        if self.config.get("open_loop", False):
            return jnp.clip(best_chunks, -1, 1)  # (B, chunk_size * action_dim) or (chunk_size * action_dim,)
        return jnp.clip(best_chunks[..., :action_dim], -1, 1)

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng)

        ex_obs = example_batch["observations"]
        ex_goals_actor = example_batch["actor_goals"]
        ex_chunk = example_batch["chunk_actions"]           # (B, n*action_dim)
        ex_goals_critic = (
            ex_obs if config["oracle_distill"] else example_batch["value_goals"]
        )
        ex_times = ex_chunk[..., :1]

        single_action_dim = ex_chunk.shape[-1] // config["chunk_size"]
        config = dict(config)
        config["action_dim"] = single_action_dim

        # ── Visual encoder (None = state-based; e.g. "impala_small" = pixels) ─
        # Each network gets its OWN GCEncoder wrapping the chosen backbone in
        # concat-encoder mode (s and g channel-stacked then encoded together,
        # mirroring ogbench/impls/agents/gciql.py).
        encoder_name = config.get("encoder", None)
        if encoder_name is not None:
            crit_enc   = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            target_enc = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            oracle_enc = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            actor_enc  = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
        else:
            crit_enc = target_enc = oracle_enc = actor_enc = None

        critic_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            num_ensembles=2,
            gc_encoder=crit_enc,
        )
        target_critic_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            num_ensembles=2,
            gc_encoder=target_enc,
        )
        oracle_critic_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            num_ensembles=2,
            gc_encoder=oracle_enc,
        )
        pe_type = config.get("pe_type", "frs")
        if pe_type == "rpg":
            actor_def = GCActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=ex_chunk.shape[-1],          # n*action_dim (full chunk)
                layer_norm=False,
                state_dependent_std=False,
                const_std=config["rpg"]["const_std"],
                gc_encoder=actor_enc,
            )
            # GCActor.__call__ takes (observations, goals=None, goal_encoded=False,
            # temperature=1.0). Only the two real positional args -- a 3-tuple
            # would silently bind ex_chunk to ``goal_encoded`` and trip the
            # encoder ``if goal_encoded:`` branch.
            actor_args = (ex_obs, ex_goals_actor)
        else:
            actor_def = ActorVectorField(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=ex_chunk.shape[-1],          # n*action_dim
                layer_norm=config["layer_norm"],
                gc_encoder=actor_enc,
            )
            actor_args = (ex_obs, ex_goals_actor, ex_chunk, ex_times)

        network_info = dict(
            critic=(critic_def, (ex_obs, ex_goals_critic, ex_chunk)),
            target_critic=(target_critic_def, (ex_obs, ex_goals_critic, ex_chunk)),
            oracle_critic=(
                oracle_critic_def, (ex_obs, example_batch["value_goals"], ex_chunk)
            ),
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
                # leaving it on "default" ran a pretrained ResNet34 at full lr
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
            agent_name="n_trl",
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
            lam=0.0,
            expectile=0.7,
            freeze_encoder=False,
            oracle_distill=False,
            use_uniform_loss=False,
            ensemble_op="mean",
            chunk_size=5,
            open_loop=False,  # If True, execute full chunk before replanning (matches DQC eval protocol)
            # Policy extraction: frs (flow rejection sampling, default) or
            # rpg (reparameterized policy gradient + BC, mirrors ogbench
            # gciql.py actor_loss='ddpgbc'). Use rpg for visual envs.
            pe_type="frs",
            frs=mlc.ConfigDict(dict(flow_steps=10, num_samples=32)),
            rpg=mlc.ConfigDict(dict(alpha=0.03, const_std=True)),
            curriculum_decompose=False,  # True: recursive split; False: direct product with capped goals
            # Visual encoder name. None = state-based MLP input. Set to
            # ``"impala_small"`` for visual-* OGBench envs.
            encoder=mlc.config_dict.placeholder(str),
            dataset=mlc.ConfigDict(
                dict(
                    dataset_class="NStepTRLDataset",
                    value_p_curgoal=0.0,
                    value_p_trajgoal=1.0,
                    value_p_randomgoal=0.0,
                    value_geom_sample=True,
                    actor_p_curgoal=0.0,
                    actor_p_trajgoal=0.5,
                    actor_p_randomgoal=0.5,
                    actor_geom_sample=True,
                    curriculum_T=0,
                    # Image-augmentation probability (random crop with edge
                    # padding=3) for visual envs. 0 = off. OGBench paper:
                    # 0.5 for manipulation, 0.0 for locomotion.
                    p_aug=0.0,
                    # Crop MAGNITUDE in px (p_aug is only the probability).
                    # 3 = the visual-OGBench value, +-4.7% at 64x64 but only
                    # +-2.3% at CALVIN's 128x128. Default 3 keeps existing
                    # runs bit-identical; 6 matches OGBench's relative strength.
                    aug_padding=3,
                )
            ),
        )
    )
    return config
