"""DCRL-NStep Agent — D&C pipeline + n-step uniform.

Fork of dcrl_td.py with one change:
  - Uniform loss becomes a clean n-step Bellman backup:
        Q(s_i, a_i, g) ← expectile_τ[ γⁿ · Q_target(s_{i+n}, a_{i+n}, g) ]
    Replaces the previous two-factor Q×Q uniform with a single bootstrap.
    Analytic override (`γ^offset`) still applied for `distill_is_analytic`
    samples (curgoal + in-traj at offset ≤ n). The n-step length is
    controlled by `dataset.distill_n_step` (single source of truth shared
    with the dataset).

Pipeline: asymmetric — first factor from online critic (stop_grad) for D&C
O(log T) propagation, second factor from target_critic for EMA stability.
Empirically best of the three configurations tested (vs both-online, which
oscillated, and both-target, which gave up the D&C freshness benefit).

Uses ConquerTRLDataset with legacy fixed midpoint (k = i + n) — the
`distill_random_midpoint` flag is NOT set, so distill_midpoint_*
fields land at s_{i+n} as required by the n-step formula.

Pipeline retains symmetric loss (no expectile) since k = (i+j)/2 is
deterministic — same rationale as dcrl_td.py.
"""

from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections as mlc
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, GCActor, GCValue
from utils.encoders import GCEncoder, encoder_modules


class DCRLNStepAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    def critic_loss(self, batch, grad_params, rng=None):
        oracle_distill = self.config.get("oracle_distill", False)
        use_oracle_rep_goals = self.config.get("use_oracle_rep_goals", False)
        if oracle_distill:
            # Teacher critic learns the transitive value on FULL-observation
            # goals (same state space as observations), where the D&C product
            # target Q(s,m)·Q(m,g) is well-posed. A separate student
            # `oracle_critic` is then distilled onto compact goal reps φ(g)
            # below (and is what the actor / eval query). Mirrors trl.py's
            # oracle_distill path. Forces full-obs goals regardless of
            # use_oracle_rep_goals.
            goal_key = "value_goal_observations"
            mid_goal_key = "value_midpoint_observations"
        elif use_oracle_rep_goals:
            goal_key = "value_goals"
            mid_goal_key = "value_midpoint_goals"
        else:
            goal_key = "value_goal_observations"
            mid_goal_key = "value_midpoint_observations"

        obs = batch["critic_observations"]
        act = batch["chunk_actions_critic"] if "chunk_actions_critic" in batch else batch["actions"]
        action_dim = self.config["action_dim"]
        # n-step TD propagation length for the uniform loss. Single source of
        # truth lives in dataset.distill_n_step (dataset uses it to emit s_{i+n}
        # and the analytic mask threshold; agent uses it for γ^n in the bootstrap).
        # Decoupled from backup_chunk_size, which sizes the critic's action input.
        n_step = int(self.config["dataset"]["distill_n_step"])

        # When True, the critic's visual encoder is trained ONLY by the n-step
        # (uniform) loss; the pipeline product-target and the rpg actor's Q-max
        # see a detached representation. Rationale: the self-referential pipeline
        # product (first_q · second_q) can collapse a *learned* encoder to a
        # near-constant optimistic Q (observed q_mean≈0.93). Anchoring the
        # encoder on the grounded γ^n Bellman backup recreates the oraclerep
        # regime — where DCRL's pipeline beats TRL — while keeping pixels
        # trainable. No-op for state inputs (encoder=None). Default off.
        enc_nstep_only = self.config.get("encoder_nstep_only", False)

        # ── Online Q(s_i, a_i, g_j) — receives gradients ─────────────────
        q_logits = self.network.select("critic")(
            obs, goals=batch[goal_key], actions=act, params=grad_params,
            stop_encoder_grad=self.config.get("freeze_encoder", False) or enc_nstep_only,
        )
        qs = jax.nn.sigmoid(q_logits)

        # ── First factor: Q(s_i, a_i, s_k) — stop_grad ───────────────────
        # ``first_factor_source`` selects which critic produces this factor:
        #   "online" (default): the live `critic`. ConquerTRLDataset's
        #     depth-stratified schedule guarantees sub-problems (i,*,k) were
        #     processed earlier; the online critic carries those updates without
        #     target_critic's ~200-step EMA lag, restoring D&C's O(log T)
        #     per-step propagation. This is the "freshness" path.
        #   "target": the EMA `target_critic` — same factor n_trl uses. Slower
        #     to propagate but a smoothed, self-correcting bootstrap. Preferred
        #     on pixels, where the online-snapshot first factor + the n-step
        #     head + the DDPG actor on a *shared learned encoder* form a fast
        #     positive-feedback loop (spike-then-collapse on visual-cube-double).
        # stop_gradient is applied either way — the first factor is a target
        # snapshot, never a gradient path.
        first_factor_module = (
            "target_critic"
            if self.config.get("first_factor_source", "online") == "target"
            else "critic"
        )
        first_q_logits = self.network.select(first_factor_module)(
            obs, goals=batch[mid_goal_key], actions=act
        )
        m_offset = batch["value_midpoint_offsets"]
        # Analytic gamma^offset grounding. The threshold must cover every base
        # case the recursion drops, i.e. slot_stop_len - 1; with the default
        # slot_stop_len = backup_chunk_size + 1 = 2 this is 1, exactly the legacy
        # behaviour. gamma^d is exact only at d = 1 (you cannot beat one step);
        # for d > 1 it is a lower bound when the data is suboptimal -- the same
        # assumption the uniform loss already makes out to distill_n_step.
        _stop = int(self.config["dataset"].get("slot_stop_len", 0) or 0) or (
            int(self.config["backup_chunk_size"]) + 1)
        analytic_max = float(_stop - 1)
        first_q = jnp.where(
            (m_offset <= analytic_max)[None, ...],
            self.config["discount"] ** m_offset[None, ...],
            jax.lax.stop_gradient(jax.nn.sigmoid(first_q_logits)),
        )

        # ── Second factor: Q_target(s_k, a_k, g_j) — EMA target ──────────
        # Empirically reverted from online-critic: with both factors online,
        # the pipeline's product target develops self-referential drift —
        # observable as oscillation in target_critic-derived metrics
        # (uni_boot_q_mean). Keep one factor on the EMA target for stability;
        # the first factor alone is sufficient for D&C O(log T) propagation.
        mid_acts = batch["midpoint_chunk_actions"][..., :action_dim]
        # ``second_factor_source`` mirrors first_factor_source. Default "target"
        # (EMA) reproduces the historical online-EMA pipeline; "online" uses the
        # live critic so both factors come from the same net (online-online
        # ablation). Either way the product is stop_gradient'd below, so the
        # second factor is a snapshot regardless of source.
        second_factor_module = (
            "critic"
            if self.config.get("second_factor_source", "target") == "online"
            else "target_critic"
        )
        second_q_logits = self.network.select(second_factor_module)(
            batch["value_midpoint_observations"],
            goals=batch[goal_key],
            actions=mid_acts,
        )
        second_offset = batch["value_offsets"] - m_offset
        second_q = jnp.where(
            (second_offset <= analytic_max)[None, ...],
            self.config["discount"] ** second_offset[None, ...],
            jax.nn.sigmoid(second_q_logits),
        )

        target = jax.lax.stop_gradient(first_q * second_q)

        lam = self.config.get("lam", 0.0)
        if lam > 0:
            dist = jax.lax.stop_gradient(
                jnp.log(jnp.maximum(target, 1e-8)) / jnp.log(self.config["discount"])
            )
            dist_weight = (1 / (1 + dist)) ** lam
        else:
            dist_weight = 1.0

        # Symmetric loss for the pipeline — k is deterministic, no axis to
        # expectile over for a single (i, j). Keep parity with dcrl_td.py.
        _dce = self.config.get("dc_expectile", 0.5)
        _pipe_w = 2.0 * jnp.where(
            target >= jax.lax.stop_gradient(qs), _dce, 1.0 - _dce
        )
        q_loss = (dist_weight * _pipe_w * self.bce_loss(q_logits, target)).mean()

        # ── Uniform Loss: n-step Bellman backup ──────────────────────────
        # target = γⁿ · Q_target(s_{i+n}, a_{i+n}, g)   for non-analytic
        # target = γ^offset                              for analytic (curgoal,
        #                                                 in-traj at offset ≤ n)
        # Expectile τ over batch — implicit max over (state, goal) distribution.
        d_obs = batch["distill_observations"]
        d_acts = batch["distill_chunk_actions"][..., :action_dim]
        # The uniform-loss goal must live in the SAME space as the pipeline
        # goal (goal_key) — the single teacher critic can only accept one goal
        # representation. Compact reps only in the pure use_oracle_rep_goals
        # path; full observations otherwise (incl. oracle_distill). Previously
        # this always used the compact `distill_goals`, which silently mismatched
        # the full-obs pipeline whenever use_oracle_rep_goals=False on an env
        # that still carries oracle_reps (latent shape bug — never hit because
        # that combo only arises where the two coincide).
        d_goals = (
            batch["distill_goals"]
            if (use_oracle_rep_goals and not oracle_distill)
            else batch["distill_goal_observations"]
        )
        d_mid_obs = batch["distill_midpoint_observations"]      # s_{i+n}
        d_mid_acts = batch["distill_midpoint_chunk_actions"][..., :action_dim]  # a_{i+n}

        # Weight of the independent n-step Bellman propagation branch.
        # The default 1.0 preserves DCRL-n exactly.  Setting it to 0.0 is the
        # DCRL-without-n-step-propagation ablation: the critic is trained only
        # by the recursively scheduled D&C product loss above.  The weight is a
        # static config value, so the guard below is resolved at trace time --
        # at 0.0 the two n-step critic forward passes are never traced/compiled,
        # and the measured throughput is the true schedule-only cost.
        nstep_loss_weight = self.config.get("nstep_loss_weight", 1.0)
        if nstep_loss_weight != 0.0:
            uni_q_logits = self.network.select("critic")(
                d_obs, goals=d_goals, actions=d_acts, params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False),
            )
            uni_qs = jax.nn.sigmoid(uni_q_logits)

            # n-step bootstrap: Q_target at s_{i+n} with recorded a_{i+n}.
            uni_boot_logits = self.network.select("target_critic")(
                d_mid_obs, goals=d_goals, actions=d_mid_acts
            )
            uni_boot_q = jax.nn.sigmoid(uni_boot_logits)
            uni_bootstrap_target = (self.config["discount"] ** n_step) * uni_boot_q

            # Analytic override for short / curgoal samples.
            # Random goals may precede the sampled observation.  Their analytic
            # branch is masked out, but evaluating discount ** a large negative
            # offset can still overflow before jnp.where selects the bootstrap.
            safe_distill_offsets = jnp.maximum(batch["distill_offsets"], 0.0)
            uni_target = jnp.where(
                batch["distill_is_analytic"][None, ...],
                self.config["discount"] ** safe_distill_offsets[None, ...],
                uni_bootstrap_target,
            )
            uni_target = jax.lax.stop_gradient(uni_target)

            if lam > 0:
                uni_dist = jax.lax.stop_gradient(
                    jnp.log(jnp.maximum(uni_target, 1e-8)) / jnp.log(self.config["discount"])
                )
                uni_dist_weight = (1 / (1 + uni_dist)) ** lam
            else:
                uni_dist_weight = 1.0

            # Asymmetric expectile τ — implicit max-over-data semantics (IQL).
            # Analytic samples have exact targets, no max-over-anything; use 0.5.
            is_analytic_b = batch["distill_is_analytic"] > 0.5
            base_w = jnp.where(
                uni_target >= uni_qs,
                self.config["expectile"],
                1.0 - self.config["expectile"],
            )
            uni_expectile_weight = jnp.where(is_analytic_b[None, ...], 0.5, base_w)
            uni_loss = (uni_expectile_weight * uni_dist_weight
                        * self.bce_loss(uni_q_logits, uni_target)).mean()
            uni_q_mean = uni_qs.mean()
            uni_q_max = uni_qs.max()
            uni_q_min = uni_qs.min()
            uni_target_mean = uni_target.mean()
            uni_boot_q_mean = uni_boot_q.mean()
            analytic_frac = is_analytic_b.mean().astype(uni_qs.dtype)
        else:
            # Ablation path: n-step branch skipped entirely. Emit zero-valued
            # diagnostics (same dtype as the pipeline Q) so logging stays uniform.
            uni_loss = 0.0
            _z = jax.lax.stop_gradient(qs.mean() * 0.0)
            uni_q_mean = uni_q_max = uni_q_min = _z
            uni_target_mean = uni_boot_q_mean = analytic_frac = _z

        total_loss = q_loss + nstep_loss_weight * uni_loss

        info = {
            "total_loss": total_loss,
            "q_loss": q_loss,
            "uni_loss": uni_loss,
            "q_mean": qs.mean(),
            "q_max": qs.max(),
            "q_min": qs.min(),
            "uni_q_mean": uni_q_mean,
            "uni_q_max": uni_q_max,
            "uni_q_min": uni_q_min,
            "target_mean": target.mean(),
            "uni_target_mean": uni_target_mean,
            "uni_boot_q_mean": uni_boot_q_mean,
            "analytic_frac": analytic_frac,
        }
        if "strict_schedule_depth" in batch:
            info["strict_schedule_depth"] = batch["strict_schedule_depth"][0]
            info["strict_schedule_cohort"] = batch["strict_schedule_cohort"][0]

        # ── L1 one-step grounding: Q(s_i, a_i, s_{i+1}) ← gamma ───────────────
        # DCRL's recursion grounds the pipeline through the factor-level override
        # (m_offset<=1 -> gamma^offset), which fires on the length-2 nodes the tree
        # produces in abundance. Remove the recursion (pipeline_random_midpoint) and
        # bisect a geometric-distance root: the midpoint lands ~offset L/2 from each
        # endpoint, the override never fires, and the pipeline product becomes
        # self-referential (Q<-Q*Q, which deflates toward 0 -- observed q_mean 0.055
        # at 10k). This term restores the exact gamma^1 base case the recursion gave
        # implicitly: an explicit BCE anchor on adjacent (s_i, a_i, s_{i+1}) pairs,
        # drawn on the SAME state distribution as the pipeline. gamma^1 is exact (one
        # step is unbeatable), so no expectile. No-op at ground_alpha=0 (default);
        # the dataset emits ground_* only then, so every existing agent is unchanged.
        ground_alpha = self.config.get("ground_alpha", 0.0)
        if ground_alpha > 0 and "ground_observations" in batch:
            ground_logits = self.network.select("critic")(
                batch["ground_observations"],
                goals=batch["ground_goals"],
                actions=batch["ground_chunk_actions"][..., :action_dim],
                params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False),
            )
            ground_target = jnp.full_like(
                jax.nn.sigmoid(ground_logits), self.config["discount"]
            )
            ground_loss = ground_alpha * self.bce_loss(
                ground_logits, ground_target
            ).mean()
            total_loss = total_loss + ground_loss
            info["total_loss"] = total_loss
            info["ground_loss"] = ground_loss
            info["ground_q_mean"] = jax.nn.sigmoid(ground_logits).mean()

        # ── Oracle distillation: student Q(s, a, φ(g)) ← teacher Q(s, a, g) ──
        # Regress the compact-goal student onto the full-obs teacher's
        # success-probability output (stop_grad), on both the pipeline and the
        # uniform query points, so the student covers the goal distribution the
        # actor / eval will query. Plain BCE (no expectile), as in trl.py.
        if oracle_distill:
            student_pipe_logits = self.network.select("oracle_critic")(
                obs, goals=batch["value_goals"], actions=act, params=grad_params,
            )
            distill_pipe = self.bce_loss(
                student_pipe_logits, jax.lax.stop_gradient(qs)
            ).mean()

            student_uni_logits = self.network.select("oracle_critic")(
                d_obs, goals=batch["distill_goals"], actions=d_acts,
                params=grad_params,
            )
            distill_uni = self.bce_loss(
                student_uni_logits, jax.lax.stop_gradient(uni_qs)
            ).mean()

            distill_loss = distill_pipe + distill_uni
            total_loss = total_loss + distill_loss
            info["total_loss"] = total_loss
            info["distill_loss"] = distill_loss
            info["distill_pipe"] = distill_pipe
            info["distill_uni"] = distill_uni
            info["student_q_mean"] = jax.nn.sigmoid(student_pipe_logits).mean()

        # ── Policy-distribution alignment (1c) ───────────────────────────
        # Conservatively cap Q on a FROZEN actor's own flow samples so argmax-Q
        # reranking of that policy cannot exploit off-support over-optimism.
        # One-sided: only samples with predicted success above the grounded
        # data-action Q are penalized. Needs a frozen actor; no-op if alpha=0.
        align_alpha = self.config.get("align_alpha", 0.0)
        if align_alpha > 0 and rng is not None:
            aflow = int(self.config.get("align_flow_steps", 10))
            a_pi = jax.random.normal(rng, act[..., :action_dim].shape)
            for _i in range(aflow):
                _t = jnp.full((*a_pi.shape[:-1], 1), _i / aflow)
                _v = self.network.select("actor")(obs, batch[goal_key], a_pi, _t)
                a_pi = a_pi + _v / aflow
            a_pi = jax.lax.stop_gradient(jnp.clip(a_pi, -1, 1))
            q_pi_logits = self.network.select("critic")(
                obs, goals=batch[goal_key], actions=a_pi, params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False) or enc_nstep_only,
            )
            align_loss = align_alpha * jax.nn.relu(
                q_pi_logits - jax.lax.stop_gradient(q_logits)
            ).mean()
            total_loss = total_loss + align_loss
            info["total_loss"] = total_loss
            info["align_loss"] = align_loss
            info["q_pi_mean"] = jax.nn.sigmoid(q_pi_logits).mean()

        return total_loss, info

    def actor_loss(self, batch, grad_params, rng):
        action_dim = self.config["action_dim"]

        if self.config.get("pe_type", "frs") == "rpg":
            # Reparameterized policy gradient + BC (DDPG+BC), ported from trl.py.
            # The critic Q is the quasimetric success-probability head (sigmoid),
            # evaluated at the oracle-rep actor_goals — the same goal space it is
            # trained on (value_goals / distill_goals), so use_oracle_rep_goals
            # MUST be True. BC target is the dataset action chunk (single action
            # when backup_chunk_size=1).
            pe_info = self.config["rpg"]
            dist = self.network.select("actor")(
                batch["observations"], batch["actor_goals"], params=grad_params,
                stop_encoder_grad=self.config.get("freeze_encoder", False) or self.config.get("encoder_nstep_only", False),
            )
            if pe_info["const_std"]:
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)
            # Detaching the encoder here (when encoder_nstep_only) leaves the
            # DDPG signal to the actor intact — q_actions enters the value MLP
            # after the encoder, so its gradient is unaffected — while keeping
            # the actor's Q-maximization from reshaping the critic's encoder.
            # Under oracle_distill the actor maximizes the compact-goal student
            # (oracle_critic); otherwise the teacher critic. stop_encoder_grad
            # only applies to the teacher's encoder (encoder_nstep_only).
            if self.config.get("oracle_distill", False):
                q1, q2 = self.network.select("oracle_critic")(
                    batch["observations"], batch["actor_goals"], q_actions
                )
            else:
                q1, q2 = self.network.select("critic")(
                    batch["observations"], batch["actor_goals"], q_actions,
                    stop_encoder_grad=self.config.get("freeze_encoder", False) or self.config.get("encoder_nstep_only", False),
                )
            q = jnp.minimum(q1, q2)
            # Scale-invariant Q maximization (normalize by |Q| mean).
            q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
            bc_target = batch["chunk_actions"][..., :action_dim]
            log_prob = dist.log_prob(bc_target)
            bc_loss = -(pe_info["alpha"] * log_prob).mean()
            actor_loss = q_loss + bc_loss

            # ── Action-sensitivity diagnostics (no grad) ─────────────────────
            # Does the critic discriminate actions at the actor's query points?
            # Compare success-prob of the demo action vs a uniform-random action
            # at the SAME (s, g). If demo_minus_rand ≈ 0 the critic gives the
            # DDPG actor no usable gradient (Q-max is dead weight); if clearly
            # positive, Q does prefer the data action over a random one.
            critic_name = (
                "oracle_critic" if self.config.get("oracle_distill", False) else "critic"
            )
            rand_actions = jax.random.uniform(
                rng, bc_target.shape, minval=-1.0, maxval=1.0
            )
            qd1, qd2 = self.network.select(critic_name)(
                batch["observations"], batch["actor_goals"], bc_target
            )
            qr1, qr2 = self.network.select(critic_name)(
                batch["observations"], batch["actor_goals"], rand_actions
            )
            q_demo = jax.nn.sigmoid(jnp.minimum(qd1, qd2))
            q_rand = jax.nn.sigmoid(jnp.minimum(qr1, qr2))
            q_pi = jax.nn.sigmoid(q)

            return actor_loss, {
                "actor_loss": actor_loss,
                "q_loss": q_loss,
                "bc_loss": bc_loss,
                "q_mean": q.mean(),
                "q_abs_mean": jnp.abs(q).mean(),
                "bc_log_prob": log_prob.mean(),
                "mse": jnp.mean((dist.mode() - bc_target) ** 2),
                "std": jnp.mean(dist.scale_diag),
                # Action-sensitivity probes (success-prob scale).
                "q_pi_prob": q_pi.mean(),
                "q_demo_prob": q_demo.mean(),
                "q_rand_prob": q_rand.mean(),
                "action_gap_demo_rand": (q_demo - q_rand).mean(),
                "action_gap_pi_rand": (q_pi - q_rand).mean(),
            }

        if self.config.get("pe_type", "frs") == "awr":
            pe_info = self.config.get("awr", {})
            temperature = pe_info.get("temperature", 10.0)
            
            dist = self.network.select("actor")(
                batch["observations"], batch["actor_goals"], params=grad_params
            )
            
            bc_target = batch["chunk_actions"][..., :action_dim]
            critic_module = (
                "oracle_critic"
                if self.config.get("oracle_distill", False)
                else "critic"
            )
            q1, q2 = jax.lax.stop_gradient(
                self.network.select(critic_module)(
                    batch["observations"], batch["actor_goals"], bc_target
                )
            )
            q = jnp.minimum(q1, q2)
            q_val = jax.nn.sigmoid(q)
            
            # Batch-centered advantage
            adv = q_val - q_val.mean()
            weight = jnp.exp(temperature * adv)
            weight = jnp.minimum(weight, 100.0)
            
            log_prob = dist.log_prob(bc_target)
            actor_loss = -(weight * log_prob).mean()
            
            return actor_loss, {
                "actor_loss": actor_loss,
                "q_val_mean": q_val.mean(),
                "adv_mean": adv.mean(),
                "weight_mean": weight.mean(),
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
            stop_encoder_grad=self.config.get("freeze_encoder", False) or self.config.get("encoder_nstep_only", False),
        )
        loss = jnp.mean((pred - vel) ** 2)
        return loss, {"actor_loss": loss}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng

        if self.config.get("freeze_critic", False):
            critic_loss = 0.0
        else:
            rng, c_rng = jax.random.split(rng)
            critic_loss, critic_info = self.critic_loss(batch, grad_params, rng=c_rng)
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
    def compute_q(self, observations, goals, actions):
        """Ensemble-reduced success probability Q(s, a, g).

        Used by ConquerTRLDataset's ``slot_split_rule='max'`` to score candidate
        subgoals while building the recursion tree. Same module and ensemble
        reduction the FRS policy uses at eval, so the split is chosen under the
        same Q the actor is ranked by.
        """
        module = (
            "oracle_critic" if self.config.get("oracle_distill", False) else "critic"
        )
        q = jax.nn.sigmoid(
            self.network.select(module)(observations, goals=goals, actions=actions)
        )
        op = self.config.get("ensemble_op", "min")
        if op == "min":
            return q.min(axis=0)
        if op == "max":
            return q.max(axis=0)
        return q.mean(axis=0)

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        if self.config.get("pe_type", "frs") in ["rpg", "awr"]:
            # Sample from the goal-conditioned Gaussian policy. At eval the
            # default temperature=0 makes this the deterministic mode.
            dist = self.network.select("actor")(observations, goals, temperature=temperature)
            actions = dist.sample(seed=seed)
            return jnp.clip(actions, -1, 1)

        frs = self.config["frs"]
        N = frs["num_samples"]
        action_dim = self.config["action_dim"]

        n_obs = jax.tree_util.tree_map(lambda x: jnp.repeat(jnp.expand_dims(x, 0), N, axis=0), observations)
        if goals is not None:
            n_goals = jax.tree_util.tree_map(lambda x: jnp.repeat(jnp.expand_dims(x, 0), N, axis=0), goals)
        else:
            n_goals = None

        if isinstance(observations, dict) and "robot_state" in observations:
            batch_shape = observations["robot_state"].shape[:-1]
        elif isinstance(observations, dict) and "state" in observations:
            batch_shape = observations["state"].shape[:-1]
        else:
            flat_obs = jax.tree_util.tree_leaves(observations)[0]
            batch_shape = flat_obs.shape[:-3] if len(flat_obs.shape) >= 3 else flat_obs.shape[:-1]

        n_actions = jax.random.normal(seed, (N, *batch_shape, action_dim))
        for i in range(frs["flow_steps"]):
            t = jnp.full((N, *batch_shape, 1), i / frs["flow_steps"])
            vels = self.network.select("actor")(n_obs, n_goals, n_actions, t)
            n_actions = n_actions + vels / frs["flow_steps"]

        critic_module = (
            "oracle_critic" if self.config.get("oracle_distill", False) else "critic"
        )
        q_logits = self.network.select(critic_module)(n_obs, goals=n_goals, actions=n_actions)
        q = jax.nn.sigmoid(q_logits)

        op = self.config.get("ensemble_op", "min")
        if op == "min":
            q = q.min(axis=0)
        elif op == "max":
            q = q.max(axis=0)
        else:
            q = q.mean(axis=0)

        _stemp = frs.get("select_temp", 0.0)
        if len(batch_shape) == 1:
            if _stemp > 0:
                _idx = jax.random.categorical(seed, q / _stemp, axis=0)
                best = n_actions[_idx, jnp.arange(batch_shape[0])]
            else:
                best = n_actions[jnp.argmax(q, axis=0), jnp.arange(batch_shape[0])]
        else:
            if _stemp > 0:
                best = n_actions[jax.random.categorical(seed, q / _stemp)]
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
        # Action / time example shapes only depend on the leading batch dim,
        # NOT on the trailing feature axes. The earlier ``ex_obs.shape[:-1]``
        # form silently produced ``(B, H, W, action_dim)`` for visual obs.
        ex_actions = jnp.zeros((ex_obs.shape[0], action_dim))
        ex_times = ex_actions[..., :1]

        oracle_distill = config.get("oracle_distill", False)
        use_oracle_rep_goals = config.get("use_oracle_rep_goals", False)
        # Goal example shapes:
        #   ex_teacher_goals — goal input to critic / target_critic.
        #   ex_actor_goals   — goal input to actor (and student under distill).
        if oracle_distill:
            # Teacher on full-obs goals; student + actor on compact φ(g).
            ex_teacher_goals = ex_obs
            ex_student_goals = example_batch["value_goals"]
            ex_actor_goals = ex_student_goals
        elif use_oracle_rep_goals:
            ex_teacher_goals = example_batch["value_goals"]
            ex_actor_goals = ex_teacher_goals
        else:
            ex_teacher_goals = ex_obs
            ex_actor_goals = ex_obs

        # ── Visual encoder (None = state-based; e.g. "impala_small" = pixels) ──
        # When set, every network gets its OWN GCEncoder wrapping the chosen
        # backbone in concat-encoder mode (so s and g are channel-stacked and
        # encoded together, exactly as in ogbench/impls/agents/gciql.py).
        encoder_name = config.get("encoder", None)
        if encoder_name is not None:
            crit_enc   = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            target_enc = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            actor_enc  = GCEncoder(concat_encoder=encoder_modules[encoder_name]())
            oracle_enc = (
                GCEncoder(concat_encoder=encoder_modules[encoder_name]())
                if oracle_distill else None
            )
        else:
            crit_enc = target_enc = actor_enc = oracle_enc = None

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
        if oracle_distill:
            oracle_critic_def = GCValue(
                hidden_dims=config["value_hidden_dims"],
                layer_norm=config["layer_norm"],
                num_ensembles=2,
                gc_encoder=oracle_enc,
            )

        pe_type = config.get("pe_type", "frs")
        if pe_type in ["rpg", "awr"]:
            actor_def = GCActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                layer_norm=config["layer_norm"],
                state_dependent_std=True if pe_type == "awr" else False,
                const_std=config.get(pe_type, {}).get("const_std", False),
                gc_encoder=actor_enc,
            )
            # GCActor.__call__(observations, goals=None, goal_encoded=False,
            # temperature=1.0). Only pass the two real positional args -- the
            # legacy 3-tuple silently bound ex_actions to ``goal_encoded``,
            # which is fine without an encoder but trips the
            # GCEncoder ``if goal_encoded:`` branch as soon as ``encoder`` is set.
            actor_args = (ex_obs, ex_actor_goals)
        else:
            actor_def = ActorVectorField(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                layer_norm=config["layer_norm"],
                gc_encoder=actor_enc,
            )
            actor_args = (ex_obs, ex_actor_goals, ex_actions, ex_times)

        network_info = dict(
            critic=(critic_def, (ex_obs, ex_teacher_goals, ex_actions)),
            target_critic=(target_critic_def, (ex_obs, ex_teacher_goals, ex_actions)),
            actor=(actor_def, actor_args),
        )
        if oracle_distill:
            network_info["oracle_critic"] = (
                oracle_critic_def, (ex_obs, ex_student_goals, ex_actions)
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
                # The actor owns a SEPARATE gc_encoder instance.  By default only
                # the critic's is routed to the warmed-up encoder schedule, so
                # the actor's encoder takes full config["lr"] from
                # step 0 with no warmup.  Seeds 100001/200002 never trained
                # their actor at all (actor_loss pinned at the trivial ~1.0 from
                # step 10k) while 300003/400004 learned normally -- this flag
                # exists to test whether the missing warmup is the cause.
                #
                # Default False: changing the labels moves params between
                # multi_transform groups, which changes opt_state structure and
                # would break restore of any existing checkpoint.
                if config.get("encoder_warmup_all_modules", False):
                    is_critic_encoder = len(path) >= 2 and path[1] == "gc_encoder"
                else:
                    is_critic_encoder = (
                        len(path) >= 2
                        and path[0] == "modules_critic"
                        and path[1] == "gc_encoder"
                    )
                return "critic_encoder" if is_critic_encoder else "default"

            network_tx = optax.multi_transform(
                {
                    "critic_encoder": optax.adam(learning_rate=encoder_schedule),
                    "default": optax.adam(learning_rate=config["lr"]),
                },
                optimizer_labels(network_params),
            )
        else:
            network_tx = optax.adam(learning_rate=config["lr"])

        if config.get("grad_clip_norm", 0.0) > 0:
            clip_tx = optax.clip_by_global_norm(config["grad_clip_norm"])
            if config.get("critic_only_grad_clip", False):
                def critic_mask(tree, path=()):
                    if isinstance(tree, dict):
                        return {
                            key: critic_mask(value, path + (key,))
                            for key, value in tree.items()
                        }
                    return bool(path and path[0] == "modules_critic")

                # Clip the online critic (encoder + head) as one group.  The
                # flow-BC actor is supervised and remains completely outside
                # this transform; target_critic is updated only by EMA.
                clip_tx = optax.masked(clip_tx, critic_mask(network_params))
                actor_clip_norm = config.get("actor_grad_clip_norm", 0.0)
                if actor_clip_norm > 0:
                    def actor_mask(tree, path=()):
                        if isinstance(tree, dict):
                            return {
                                key: actor_mask(value, path + (key,))
                                for key, value in tree.items()
                            }
                        return bool(path and path[0] == "modules_actor")

                    actor_clip_tx = optax.masked(
                        optax.clip_by_global_norm(actor_clip_norm),
                        actor_mask(network_params),
                    )
                    network_tx = optax.chain(clip_tx, actor_clip_tx, network_tx)
                else:
                    network_tx = optax.chain(clip_tx, network_tx)
            else:
                network_tx = optax.chain(clip_tx, network_tx)
        network = TrainState.create(network_def, network_params, tx=network_tx)

        network.params["modules_target_critic"] = network.params["modules_critic"]

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = mlc.ConfigDict(
        dict(
            agent_name="dcrl_nstep",
            lr=3e-4,
            grad_clip_norm=0.0,
            critic_only_grad_clip=False,
            actor_grad_clip_norm=0.0,
            encoder_warmup_all_modules=False,
            # Optional separate LR for modules_critic/gc_encoder only.  A
            # non-positive value preserves the legacy single-Adam optimizer.
            encoder_lr=0.0,
            encoder_warmup_steps=0,
            batch_size=1024,
            actor_hidden_dims=(1024,) * 4,
            value_hidden_dims=(1024,) * 4,
            layer_norm=True,
            discount=0.999,
            tau=0.005,
            expectile=0.7,           # uniform-loss expectile (n-step max over data)
            dc_expectile=0.5,        # D&C pipeline-loss expectile; 0.5=symmetric (baseline), >0.5=upper
            nstep_loss_weight=1.0,   # 0 disables the independent n-step propagation loss
            lam=0.0,
            freeze_actor=False,
            freeze_critic=False,
            ensemble_op="min",
            # Source of the pipeline's first factor Q(s_i, a_i, s_k):
            #   "online" — live critic (D&C freshness, default; matches dcrl_td).
            #   "target" — EMA target_critic (n_trl-style; smoothed, stable).
            # Use "target" for visual envs to damp the encoder feedback loop.
            first_factor_source="online",
            # Source of the pipeline second factor Q(s_k, a_k, g_j):
            #   "target" — EMA target_critic (default; historical online-EMA).
            #   "online" — live critic (both factors online; D&C ablation).
            # Product is stop_gradient'd, so "online" is a snapshot, not a grad path.
            second_factor_source="target",
            backup_chunk_size=1,     # critic action input size (single-action when 1)
            open_loop=False,
            use_oracle_rep_goals=False,
            # Two-critic oracle distillation (à la trl.py). When True, the
            # teacher `critic` is trained on FULL-observation goals (where the
            # D&C transitive product target is well-posed) and a separate
            # student `oracle_critic` Q(s, a, φ(g)) is distilled onto the
            # compact goal reps that the actor / eval query. Overrides
            # use_oracle_rep_goals for the teacher (forces full-obs goals).
            # Requires the dataset to emit compact `value_goals` / `distill_goals`
            # (i.e. oracle_reps present). Default off.
            oracle_distill=False,
            # If True, the visual encoder is completely frozen across all losses.
            # Useful for fine-tuning from a pre-trained checkpoint.
            freeze_encoder=False,
            # If True, the critic's visual encoder is trained ONLY by the n-step
            # (uniform) Bellman loss; the pipeline product-target and the rpg
            # actor Q-max see a stop-gradient'd representation. Prevents the
            # self-referential pipeline target from collapsing a learned encoder.
            # No effect when encoder=None (state-based input).
            encoder_nstep_only=False,
            # Policy extraction: frs (flow rejection sampling, default) or
            # rpg (reparameterized policy gradient + BC, à la trl.py).
            pe_type="frs",
            frs=mlc.ConfigDict(dict(flow_steps=10, num_samples=32, select_temp=0.0)),
            align_alpha=0.0,
            # Weight of the L1 one-step grounding loss Q(s,a,s_{i+1})<-gamma.
            # 0 = off (default; dataset emits no ground_* keys). Used by the
            # no-recursion ablation (pipeline_random_midpoint), where the
            # recursion's implicit factor-level grounding is gone.
            ground_alpha=0.0,
            align_flow_steps=10,
            rpg=mlc.ConfigDict(dict(alpha=0.03, const_std=True)),
            awr=mlc.ConfigDict(dict(temperature=10.0, const_std=False)),
            # Visual encoder name. None = state-based MLP input. Set to
            # ``"impala_small"`` for visual-* OGBench envs (mirrors the OGBench
            # reference recipe). Available: impala / impala_debug /
            # impala_small / impala_large -- see utils.encoders.encoder_modules.
            encoder=mlc.config_dict.placeholder(str),
            dataset=mlc.ConfigDict(
                dict(
                    dataset_class="ConquerTRLDataset",
                    actor_p_curgoal=0.0,
                    actor_p_trajgoal=0.5,
                    actor_p_randomgoal=0.5,
                    actor_geom_sample=True,
                    n_slots=128,
                    # Short-horizon low-level variant: use i.i.d. random-midpoint
                    # pipeline with goal distances ~geometric(1-goal_geom_discount).
                    # goal_geom_discount=discount (default) => unchanged; <discount => nearer goals.
                    pipeline_random_midpoint=False,
                    pipeline_midpoint="random",
                    goal_geom_discount=0.999,
                    goal_fixed_horizon=0,   # >0 => value/actor goals at EXACTLY this many steps ahead
                    include_base_cases=False,
                    # Precompute & cycle the depth-stratified slot schedule once
                    # (lazily, on first sample()) instead of running the per-step
                    # Python slot loop. Default False = exact legacy sampling.
                    # schedule_len < dataset_replace_interval for net CPU savings
                    # (≈ replace_interval / schedule_len). See ConquerTRLDataset.
                    precompute_schedule=False,
                    schedule_len=1000,
                    # Globally synchronized cohort scheduler used by the strict
                    # ordering ablation. False preserves the asynchronous slots.
                    strict_level_schedule=False,
                    slot_split_rule="midpoint",
                    slot_stop_len=0,
                    emit_order="deep_first",
                    # Distill batch goal mixture (matches dcrl_td.py).
                    # p_rand = 1 - p_curgoal - p_trajgoal = 0.3 implicit.
                    distill_p_curgoal=0.2,
                    distill_p_trajgoal=0.5,
                    # NOTE: distill_random_midpoint is NOT set → defaults to False
                    # in ConquerTRLDataset, giving fixed k = i + distill_n_step
                    # midpoints — required by the n-step Bellman backup.
                    # distill_n_step is the n-step TD length used by both the
                    # dataset (midpoint placement, analytic mask) and the agent
                    # (γ^n in the bootstrap target). Override via run script.
                    distill_n_step=1,
                    # Image-augmentation probability for visual envs
                    # (random-crop with edge padding=3). 0 = off.
                    # OGBench paper: 0.5 for manipulation, 0.0 for locomotion.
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
