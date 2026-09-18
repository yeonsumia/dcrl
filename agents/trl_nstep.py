"""TRL-NStep Agent — TRL transitive learning + n-step uniform.

The "no D&C scheduling" ablation against dcrl_nstep. Same n-step uniform
loss as dcrl_nstep, but the transitive loss uses TRL-style RANDOM
midpoint k ~ Unif{i+1, j} sampled i.i.d. per batch instead of dcrl_nstep's
structural k=(i+j)/2 with depth-stratified D&C scheduling.

Two critic losses (both action-conditioned Q):
  1. Transitive (TRL-style, random k):
        Q(s_i, a_i, g) ← expectile_τ[ Q_target(s_i, a_i, s_k) · Q_target(s_k, a_k, g) ]
     k ~ Unif{i, ..., j-1}, j ~ i + Geom(1-γ), capped at trajectory end.
     Short-offset analytic override on each factor (offset ≤ 1 → γ^offset).

  2. n-step uniform (same as dcrl_nstep):
        Q(s_i, a_i, g) ← expectile_τ[ γⁿ · Q_target(s_{i+n}, a_{i+n}, g) ]
     IID-sampled (s, g) with curgoal/trajgoal/random mixture; analytic
     γ^offset override for short / curgoal samples.

Dataset: ConquerTRLDataset with pipeline_random_midpoint=True.
  - Pipeline batch samples (i, j, k) i.i.d. per batch (no D&C slots).
  - Distill batch identical to dcrl_nstep (n-step midpoints).

The comparison dcrl_nstep − trl_nstep at matched config isolates the
marginal value of D&C scheduling (structural k + depth-stratified
ordering) over and above what TRL+n-step already gives you.
"""

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections as mlc
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, GCValue


class TRLNStepAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    def critic_loss(self, batch, grad_params):
        use_oracle_rep_goals = self.config.get("use_oracle_rep_goals", False)
        if use_oracle_rep_goals:
            goal_key = "value_goals"
            mid_goal_key = "value_midpoint_goals"
        else:
            goal_key = "value_goal_observations"
            mid_goal_key = "value_midpoint_observations"

        obs = batch["critic_observations"]
        act = batch["chunk_actions_critic"] if "chunk_actions_critic" in batch else batch["actions"]
        action_dim = self.config["action_dim"]
        n_step = int(self.config["dataset"]["distill_n_step"])

        # ── TRL-style transitive loss (random midpoint k) ────────────────
        q_logits = self.network.select("critic")(
            obs, goals=batch[goal_key], actions=act, params=grad_params
        )
        qs = jax.nn.sigmoid(q_logits)

        first_q_logits = self.network.select("target_critic")(
            obs, goals=batch[mid_goal_key], actions=act
        )
        m_offset = batch["value_midpoint_offsets"]
        first_q = jnp.where(
            (m_offset <= 1)[None, ...],
            self.config["discount"] ** m_offset[None, ...],
            jax.nn.sigmoid(first_q_logits),
        )

        mid_acts = batch["midpoint_chunk_actions"][..., :action_dim]
        second_q_logits = self.network.select("target_critic")(
            batch["value_midpoint_observations"],
            goals=batch[goal_key],
            actions=mid_acts,
        )
        second_offset = batch["value_offsets"] - m_offset
        second_q = jnp.where(
            (second_offset <= 1)[None, ...],
            self.config["discount"] ** second_offset[None, ...],
            jax.nn.sigmoid(second_q_logits),
        )

        target = jax.lax.stop_gradient(first_q * second_q)

        # Expectile τ over the batch (matches TRL).
        expectile_weight = jnp.where(
            target >= qs,
            self.config["expectile"],
            1.0 - self.config["expectile"],
        )
        q_loss = (expectile_weight * self.bce_loss(q_logits, target)).mean()

        # ── n-step uniform loss (matches dcrl_nstep) ─────────────────────
        d_obs = batch["distill_observations"]
        d_acts = batch["distill_chunk_actions"][..., :action_dim]
        d_goals = batch["distill_goals"]
        d_mid_obs = batch["distill_midpoint_observations"]      # s_{i+n}
        d_mid_acts = batch["distill_midpoint_chunk_actions"][..., :action_dim]  # a_{i+n}

        uni_q_logits = self.network.select("critic")(
            d_obs, goals=d_goals, actions=d_acts, params=grad_params
        )
        uni_qs = jax.nn.sigmoid(uni_q_logits)

        uni_boot_logits = self.network.select("target_critic")(
            d_mid_obs, goals=d_goals, actions=d_mid_acts
        )
        uni_boot_q = jax.nn.sigmoid(uni_boot_logits)
        uni_bootstrap_target = (self.config["discount"] ** n_step) * uni_boot_q

        uni_target = jnp.where(
            batch["distill_is_analytic"][None, ...],
            self.config["discount"] ** batch["distill_offsets"][None, ...],
            uni_bootstrap_target,
        )
        uni_target = jax.lax.stop_gradient(uni_target)

        is_analytic_b = batch["distill_is_analytic"] > 0.5
        uni_base_w = jnp.where(
            uni_target >= uni_qs,
            self.config["expectile"],
            1.0 - self.config["expectile"],
        )
        # Analytic samples get symmetric (τ=0.5) since target is exact.
        uni_expectile_weight = jnp.where(is_analytic_b[None, ...], 0.5, uni_base_w)
        uni_loss = (uni_expectile_weight * self.bce_loss(uni_q_logits, uni_target)).mean()

        total_loss = q_loss + uni_loss

        return total_loss, {
            "total_loss": total_loss,
            "q_loss": q_loss,
            "uni_loss": uni_loss,
            "q_mean": qs.mean(),
            "q_max": qs.max(),
            "q_min": qs.min(),
            "uni_q_mean": uni_qs.mean(),
            "uni_q_max": uni_qs.max(),
            "uni_q_min": uni_qs.min(),
            "target_mean": target.mean(),
            "uni_target_mean": uni_target.mean(),
            "uni_boot_q_mean": uni_boot_q.mean(),
            "analytic_frac": is_analytic_b.mean().astype(uni_qs.dtype),
        }

    def actor_loss(self, batch, grad_params, rng):
        B = batch["observations"].shape[0]
        x_rng, t_rng = jax.random.split(rng)

        action_dim = self.config["action_dim"]
        x_1 = batch["chunk_actions"][..., :action_dim]
        x_0 = jax.random.normal(x_rng, x_1.shape)
        t = jax.random.uniform(t_rng, (B, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select("actor")(
            batch["observations"], batch["actor_goals"], x_t, t, params=grad_params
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
        frs = self.config["frs"]
        N = frs["num_samples"]
        action_dim = self.config["action_dim"]

        n_obs = jnp.repeat(jnp.expand_dims(observations, 0), N, axis=0)
        n_goals = jnp.repeat(jnp.expand_dims(goals, 0), N, axis=0)

        n_actions = jax.random.normal(seed, (N, *observations.shape[:-1], action_dim))
        for i in range(frs["flow_steps"]):
            t = jnp.full((N, *observations.shape[:-1], 1), i / frs["flow_steps"])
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

        if len(observations.shape) == 2:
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
        ex_actions = jnp.zeros((*ex_obs.shape[:-1], action_dim))
        ex_times = ex_actions[..., :1]

        use_oracle_rep_goals = config.get("use_oracle_rep_goals", False)
        if use_oracle_rep_goals:
            ex_goals = example_batch["value_goals"]
        else:
            ex_goals = ex_obs

        critic_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            num_ensembles=2,
        )
        actor_def = ActorVectorField(
            hidden_dims=config["actor_hidden_dims"],
            action_dim=action_dim,
            layer_norm=config["layer_norm"],
        )

        network_info = dict(
            critic=(critic_def, (ex_obs, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_obs, ex_goals, ex_actions)),
            actor=(actor_def, (ex_obs, ex_goals, ex_actions, ex_times)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config["lr"])
        network_params = network_def.init(init_rng, **network_args)["params"]
        network = TrainState.create(network_def, network_params, tx=network_tx)

        network.params["modules_target_critic"] = network.params["modules_critic"]

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = mlc.ConfigDict(
        dict(
            agent_name="trl_nstep",
            lr=3e-4,
            batch_size=1024,
            actor_hidden_dims=(1024,) * 4,
            value_hidden_dims=(1024,) * 4,
            layer_norm=True,
            discount=0.999,
            tau=0.005,
            expectile=0.7,           # used in BOTH transitive and uniform losses
            lam=0.0,
            freeze_actor=False,
            ensemble_op="min",
            backup_chunk_size=1,
            open_loop=False,
            use_oracle_rep_goals=False,
            frs=mlc.ConfigDict(dict(flow_steps=10, num_samples=32)),
            dataset=mlc.ConfigDict(
                dict(
                    dataset_class="ConquerTRLDataset",
                    actor_p_curgoal=0.0,
                    actor_p_trajgoal=0.5,
                    actor_p_randomgoal=0.5,
                    actor_geom_sample=True,
                    n_slots=128,                       # unused when random_midpoint=True
                    include_base_cases=False,
                    # KEY DIFFERENCE from dcrl_nstep: random-midpoint pipeline.
                    # Bypasses D&C slot machinery; samples (i, j, k) i.i.d. per
                    # batch with j ~ i + Geom(1-γ), k ~ Unif{i+1, j}. TRL-style.
                    pipeline_random_midpoint=True,
                    # Distill batch (n-step uniform): identical to dcrl_nstep.
                    distill_p_curgoal=0.2,
                    distill_p_trajgoal=0.5,
                    distill_n_step=1,
                ),
            ),
        )
    )
    return config
