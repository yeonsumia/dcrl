import dataclasses
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict
from ml_collections import ConfigDict


def get_size(data):
    """Return the size of the dataset."""
    sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    return max(jax.tree_util.tree_leaves(sizes))


# ── Image augmentation (mirrors ogbench/impls/utils/datasets.py) ─────────────


@partial(jax.jit, static_argnames=("padding",))
def random_crop(img, crop_from, padding):
    """Edge-padded random crop of a single image.

    Args:
        img: (H, W, C) image.
        crop_from: (3,) int dynamic-slice start [row, col, 0].
        padding: scalar Python int (static for jit).
    """
    padded = jnp.pad(
        img, ((padding, padding), (padding, padding), (0, 0)), mode="edge"
    )
    return jax.lax.dynamic_slice(padded, crop_from, img.shape)


@partial(jax.jit, static_argnames=("padding",))
def batched_random_crop(imgs, crop_froms, padding):
    """Batched ``random_crop`` (vmap over the leading axis)."""
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


class Dataset(FrozenDict):
    """Dataset class.

    This class supports both regular datasets (i.e., storing both observations and next_observations) and
    compact datasets (i.e., storing only observations). It assumes 'observations' is always present in the keys. If
    'next_observations' is not present, it will be inferred from 'observations' by shifting the indices by 1. In this
    case, set 'valids' appropriately to mask out the last state of each trajectory.
    """

    @classmethod
    def create(cls, freeze=True, **fields):
        """Create a dataset from the fields.

        Args:
            freeze: Whether to freeze the arrays.
            **fields: Keys and values of the dataset.
        """
        data = fields
        assert "observations" in data
        if freeze:
            jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)
        if "valids" in self._dict:
            (self.valid_idxs,) = np.nonzero(self["valids"] > 0)

        (self.terminal_locs,) = np.nonzero(self["terminals"] > 0)
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        if "valids" in self._dict:
            return self.valid_idxs[
                np.random.randint(len(self.valid_idxs), size=num_idxs)
            ]
        else:
            return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size: int, idxs=None):
        """Sample a batch of transitions."""
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        batch = self.get_subset(idxs)
        return batch

    def get_subset(self, idxs):
        """Return a subset of the dataset given the indices."""
        result = jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)
        if "next_observations" not in result:
            result["next_observations"] = self._dict["observations"][
                np.minimum(idxs + 1, self.size - 1)
            ]
        return result


@dataclasses.dataclass
class GCDataset:
    """Dataset class for goal-conditioned RL.

    This class provides a method to sample a batch of transitions with goals (value_goals and actor_goals) from the
    dataset. The goals are sampled from the current state, future states in the same trajectory, and random states.

    It reads the following keys from the config:
    - discount: Discount factor for geometric sampling.
    - value_p_curgoal: Probability of using the current state as the value goal.
    - value_p_trajgoal: Probability of using a future state in the same trajectory as the value goal.
    - value_p_randomgoal: Probability of using a random state as the value goal.
    - value_geom_sample: Whether to use geometric sampling for future value goals.
    - actor_p_curgoal: Probability of using the current state as the actor goal.
    - actor_p_trajgoal: Probability of using a future state in the same trajectory as the actor goal.
    - actor_p_randomgoal: Probability of using a random state as the actor goal.
    - actor_geom_sample: Whether to use geometric sampling for future actor goals.
    - gc_negative: Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as the reward.

    Attributes:
        dataset: Dataset object.
        config: Configuration dictionary.
    """

    dataset: Dataset
    config: Any

    def __post_init__(self):
        self.size = self.dataset.size

        defaults = {
            "value_p_curgoal": 0.0,
            "value_p_trajgoal": 1.0,
            "value_p_randomgoal": 0.0,
            "value_geom_sample": True,
            "actor_p_curgoal": 0.0,
            "actor_p_trajgoal": 0.5,
            "actor_p_randomgoal": 0.5,
            "actor_geom_sample": True,
            "gc_negative": True,
            "p_aug": 0.0,  # Image-augmentation probability for visual envs.
        }

        self.config["dataset"] = ConfigDict(
            {**defaults, **dict(self.config.get("dataset", {}))}
        )

        dataset_config = self.config["dataset"]

        # Pre-compute trajectory boundaries.
        (self.terminal_locs,) = np.nonzero(self.dataset["terminals"] > 0)
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        assert self.terminal_locs[-1] == self.size - 1

        # Assert probabilities sum to 1.
        assert np.isclose(
            dataset_config["value_p_curgoal"]
            + dataset_config["value_p_trajgoal"]
            + dataset_config["value_p_randomgoal"],
            1.0,
        )
        assert np.isclose(
            dataset_config["actor_p_curgoal"]
            + dataset_config["actor_p_trajgoal"]
            + dataset_config["actor_p_randomgoal"],
            1.0,
        )

        # Set valid_idxs to exclude the final state in each trajectory.
        cur_idx = 0
        valid_idxs = []
        for terminal_idx in self.terminal_locs:
            valid_idxs.append(np.arange(cur_idx, terminal_idx))
            cur_idx = terminal_idx + 1
        self.dataset.valid_idxs = np.concatenate(valid_idxs)

    def sample(self, batch_size, idxs=None, evaluation=False):
        """
        Sample a batch of transitions with goals.

        batch_size: Batch size.
        idxs: Indices of the transitions to sample. If None, random indices are sampled.
        evaluation: Whether to sample for evaluation.
        """
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)

        batch = self.dataset.sample(batch_size, idxs)
        dataset_config = self.config["dataset"]

        value_goal_idxs = self.sample_goals(
            idxs,
            dataset_config["value_p_curgoal"],
            dataset_config["value_p_trajgoal"],
            dataset_config["value_p_randomgoal"],
            dataset_config["value_geom_sample"],
        )
        actor_goal_idxs = self.sample_goals(
            idxs,
            dataset_config["actor_p_curgoal"],
            dataset_config["actor_p_trajgoal"],
            dataset_config["actor_p_randomgoal"],
            dataset_config["actor_geom_sample"],
        )

        if "oracle_reps" in self.dataset:
            batch["value_goals"] = self.dataset["oracle_reps"][value_goal_idxs]
            batch["actor_goals"] = self.dataset["oracle_reps"][actor_goal_idxs]
        else:
            batch["value_goals"] = self.get_observations(value_goal_idxs)
            batch["actor_goals"] = self.get_observations(actor_goal_idxs)
        batch["value_goal_observations"] = self.get_observations(value_goal_idxs)
        batch["actor_goal_observations"] = self.get_observations(value_goal_idxs)
        successes = (idxs == value_goal_idxs).astype(float)
        batch["masks"] = 1.0 - successes
        batch["rewards"] = successes - (1.0 if dataset_config["gc_negative"] else 0.0)

        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]

        if self.config.get("agent_name") in ["trl", "n_trl"]:
            assert (idxs != final_state_idxs).all()

            # Detect on-trajectory goals: goal must be strictly ahead of start
            # AND on the same trajectory (goal_idx <= final_state_idx for that traj).
            # Random goals and curgoals violate this.
            is_on_traj = (value_goal_idxs > idxs) & (value_goal_idxs <= final_state_idxs)

            # Asymmetric factorization: sample midpoints constrained between idx and goal
            # Q (first factor) gets on-trajectory-only midpoints
            # V (second factor) gets unrestricted goals for coverage
            has_mid_config = any(k.startswith("value_mid_") for k in dataset_config.keys())
            if has_mid_config:
                is_curgoal_np = (value_goal_idxs == idxs)

                # On-trajectory: midpoint uniform in [idx, goal_idx]
                # Curgoal: midpoint = idx (handled via safe_high = idxs + 1)
                safe_high_on_traj = np.where(is_curgoal_np, idxs + 1, value_goal_idxs)
                on_traj_mid = np.random.randint(idxs, np.maximum(safe_high_on_traj, idxs + 1))

                # Off-trajectory (random): use midpoint probabilities with separate geom_sample for stability
                # Geometric sampling for random goals skews midpoints toward nearby (high Q backbone)
                off_traj_mid = self.sample_goals(
                    idxs,
                    dataset_config.get("value_mid_p_curgoal", 0.0),
                    dataset_config.get("value_mid_p_trajgoal", 1.0),
                    dataset_config.get("value_mid_p_randomgoal", 0.0),
                    dataset_config.get("value_mid_off_traj_geom_sample", False),
                )
                # For off-traj, clamp to trajectory bounds
                off_traj_mid = np.minimum(off_traj_mid, final_state_idxs)

                value_middle_goal_idxs = np.where(is_on_traj, on_traj_mid, off_traj_mid)
                use_bellman = np.zeros(batch_size, dtype=bool)
            else:
                # Original behavior: midpoints derived from main goals
                is_curgoal_np = ~is_on_traj & (value_goal_idxs == idxs)
                safe_high = np.where(is_on_traj, value_goal_idxs,
                                     np.where(is_curgoal_np, idxs + 1, final_state_idxs))

                p_bellman = dataset_config.get("p_bellman", 0.0)
                uniform_mid = np.random.randint(idxs, safe_high)
                uniform_mid = np.where(is_curgoal_np, idxs, uniform_mid)
                if p_bellman > 0:
                    H = self.config.get("chunk_size", 1)
                    use_bellman = np.random.rand(batch_size) < p_bellman
                    bellman_mid_on = np.minimum(idxs + H, np.maximum(value_goal_idxs - 1, idxs))
                    bellman_mid_off = np.where(is_curgoal_np, idxs,
                                               np.minimum(idxs + H, final_state_idxs - 1))
                    bellman_mid = np.where(is_on_traj, bellman_mid_on, bellman_mid_off)
                    value_middle_goal_idxs = np.where(use_bellman, bellman_mid, uniform_mid)
                else:
                    use_bellman = np.zeros(batch_size, dtype=bool)
                    value_middle_goal_idxs = uniform_mid
            batch["use_bellman"] = use_bellman

            # Offsets: clamp to non-negative to prevent discount**negative → Inf/NaN
            batch["value_offsets"] = np.maximum(value_goal_idxs - idxs, 0)
            batch["value_midpoint_offsets"] = np.maximum(value_middle_goal_idxs - idxs, 0)
            batch["is_on_traj"] = is_on_traj.astype(np.float32)
            batch["value_midpoint_observations"] = self.get_observations(
                value_middle_goal_idxs
            )
            batch["value_midpoint_actions"] = self.dataset["actions"][
                value_middle_goal_idxs
            ]
            batch["next_actions"] = self.dataset["actions"][idxs + 1]

            if "oracle_reps" in self.dataset:
                batch["value_midpoint_goals"] = self.dataset["oracle_reps"][
                    value_middle_goal_idxs
                ]
                batch["value_cur_goals"] = self.dataset["oracle_reps"][idxs]
                batch["value_next_goals"] = self.dataset["oracle_reps"][idxs + 1]
            else:
                batch["value_midpoint_goals"] = self.get_observations(
                    value_middle_goal_idxs
                )
                batch["value_cur_goals"] = self.get_observations(idxs)
                batch["value_next_goals"] = self.get_observations(idxs + 1)

        return batch

    def sample_goals(
        self, idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample, discount=None
    ):
        """Sample goals for the given indices."""
        batch_size = len(idxs)
        if discount is None:
            discount = self.config["discount"]

        # Random goals.
        random_goal_idxs = self.dataset.get_random_idxs(batch_size)

        # Goals from the same trajectory (excluding the current state, unless it is the final state).
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        if geom_sample:
            # Geometric sampling.
            offsets = np.random.geometric(
                p=1 - discount, size=batch_size
            )  # in [1, inf)
            traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            # Uniform sampling.
            distances = np.random.rand(batch_size)  # in [0, 1)
            traj_goal_idxs = np.round(
                (
                    np.minimum(idxs + 1, final_state_idxs) * distances
                    + final_state_idxs * (1 - distances)
                )
            ).astype(int)
        if p_curgoal == 1.0:
            goal_idxs = idxs
        else:
            goal_idxs = np.where(
                np.random.rand(batch_size) < p_trajgoal / (1.0 - p_curgoal),
                traj_goal_idxs,
                random_goal_idxs,
            )

            # Goals at the current state.
            goal_idxs = np.where(
                np.random.rand(batch_size) < p_curgoal, idxs, goal_idxs
            )

        return goal_idxs

    def get_observations(self, idxs):
        """Return the observations for the given indices."""
        return jax.tree_util.tree_map(
            lambda arr: arr[idxs], self.dataset["observations"]
        )

    def _maybe_augment_images(self, batch, evaluation=False):
        """If ``config['dataset']['p_aug'] > 0`` and not evaluation, with that
        probability apply a shared random-crop offset to every 4-D batch entry.

        Mirrors ogbench: the *same* crop offset is applied across all image
        keys per row, so spatial relationships between observations and goals
        (e.g. cube positions in the image) are preserved.
        """
        if evaluation:
            return
        p_aug = float(self.config["dataset"].get("p_aug", 0.0))
        if p_aug <= 0.0 or np.random.rand() >= p_aug:
            return
        img_keys = [
            k for k, v in batch.items()
            if hasattr(v, "shape") and len(v.shape) == 4
        ]
        # CALVIN flat layouts:
        #   dual-cam (calvin_pixel)      static128 + gripper84 + proprio15 = 70335
        #   static-only (calvin_pixel_s128) static128 +           proprio15 = 49167
        # Only 70335 was matched here, so p_aug was a silent NO-OP for every
        # calvin_pixel_s128 run -- the function returned at the guard below
        # before touching anything.  That is why raising p_aug 0.5->1.0 changed
        # nothing: both arms ran with zero augmentation.
        _CALVIN_DUAL = 128 * 128 * 3 + 84 * 84 * 3 + 15
        _CALVIN_S128 = 128 * 128 * 3 + 15
        calvin_flat_keys = [
            k for k, v in batch.items()
            if hasattr(v, "shape") and len(v.shape) == 2
            and v.shape[-1] in (_CALVIN_DUAL, _CALVIN_S128)
        ]
        if not img_keys and not calvin_flat_keys:
            return
            
        bs = batch[img_keys[0]].shape[0] if img_keys else batch[calvin_flat_keys[0]].shape[0]
        # padding=3 was tuned for visual OGBench's 64x64 images (+-4.7% of the
        # image, in line with DrQ's 4/84).  It was carried over unchanged to
        # pixel CALVIN, whose static camera is 128x128 -- there the same 3 px is
        # only +-2.3%, half the relative strength.  p_aug gates only WHETHER the
        # crop is applied, not how large it is, so raising p_aug 0.5->1.0 tests
        # frequency and leaves magnitude untouched.  Default stays 3 so existing
        # runs are bit-identical; set dataset.aug_padding=6 to match OGBench's
        # effective strength at 128px.
        padding = int(self.config["dataset"].get("aug_padding", 3))
        crop_rc = np.random.randint(0, 2 * padding + 1, (bs, 2))
        crop_froms = np.concatenate(
            [crop_rc, np.zeros((bs, 1), dtype=np.int64)], axis=1
        )
        for k in img_keys:
            batch[k] = np.asarray(
                batched_random_crop(batch[k], crop_froms, padding)
            )
            
        for k in calvin_flat_keys:
            flat = batch[k]
            dt = flat.dtype          # obs are float16; keep it or memory blows up
            s_end = 128 * 128 * 3

            static = flat[:, :s_end].reshape(bs, 128, 128, 3)
            static_aug = np.asarray(
                batched_random_crop(static, crop_froms, padding)
            ).reshape(bs, -1).astype(dt)

            if flat.shape[-1] == _CALVIN_DUAL:
                g_end = s_end + 84 * 84 * 3
                gripper = flat[:, s_end:g_end].reshape(bs, 84, 84, 3)
                # Same crop offset as the static cam, so obs/goal spatial
                # correspondence is preserved across both views.
                gripper_aug = np.asarray(
                    batched_random_crop(gripper, crop_froms, padding)
                ).reshape(bs, -1).astype(dt)
                batch[k] = np.concatenate(
                    [static_aug, gripper_aug, flat[:, g_end:]], axis=1)
            else:
                batch[k] = np.concatenate([static_aug, flat[:, s_end:]], axis=1)

@dataclasses.dataclass
class ConquerTRLDataset(GCDataset):
    """Pipelined conquer scheduling dataset for TRL.

    Maintains a pool of n_slots in-flight problem trees.  Each tree is a
    binary decomposition of a sampled (i, j) pair using even splits
    (k = (i+j)//2).  Levels are stored deepest-first; at each sample() call
    the dataset returns the "current level" triplets from all in-flight slots,
    then advances each slot by one level.  Slots that exhaust all levels are
    replaced with freshly sampled problems.

    This guarantees: for any problem (i,k,j) in a given sample() call, its
    sub-problems (i,·,k) and (k,·,j) were returned in an earlier call, or
    are base cases (offset ≤ n) grounded analytically by γ^offset.

    Returned batch keys carry both the pipeline triplet (i,k,j) and the n-step
    propagation fields, so DCRL / TRL-n / TD-n all share one critic_loss
    structure.

    Config keys (under config["dataset"]):
      n_slots           : int  — number of in-flight trees (default 128)
      actor_p_curgoal   : float
      actor_p_trajgoal  : float
      actor_p_randomgoal: float
      actor_geom_sample : bool
    """

    def __post_init__(self):
        from collections import defaultdict as _dd
        from ml_collections import ConfigDict

        self.size = self.dataset.size
        dataset_config_raw = dict(self.config.get("dataset", {}))

        defaults = {
            "value_p_curgoal": 0.0,
            "value_p_trajgoal": 1.0,
            "value_p_randomgoal": 0.0,
            "value_geom_sample": True,
            "actor_p_curgoal": 0.0,
            "actor_p_trajgoal": 0.5,
            "actor_p_randomgoal": 0.5,
            "actor_geom_sample": True,
            "gc_negative": True,
            "n_slots": 128,
            "include_base_cases": False,  # Paper default: base cases are grounded
                                           # analytically by the propagation branch
                                           # rather than emitted into Q_trans.
            "pipeline_random_midpoint": False,  # When True, skip D&C slot machinery
                                                # and sample i.i.d. (i, j, k) per batch
                                                # with k ~ Unif{i+1, j} — TRL-style.
                                                # Used by trl_nstep ablation.
            "precompute_schedule": False,        # When True, build the depth-stratified
                                                 # slot schedule once (lazily, on the first
                                                 # sample()) and cycle through it, instead
                                                 # of running the per-step Python slot loop
                                                 # + tree construction on every sample().
                                                 # The children-before-parent ordering (D&C
                                                 # freshness) is preserved within each pass
                                                 # and resets cleanly at the wrap. Default
                                                 # False → the legacy live loop, i.e. the
                                                 # exact current sampling behavior.
            "schedule_len": 1000,                # Pre-built scheduler steps to cycle (only
                                                 # used when precompute_schedule=True). The
                                                 # dataset object is rebuilt every
                                                 # dataset_replace_interval steps, so the
                                                 # schedule is reused at most that many
                                                 # times; net scheduling-CPU savings ≈
                                                 # dataset_replace_interval / schedule_len.
                                                 # Keep schedule_len < replace_interval
                                                 # (e.g. interval/4) — larger = more distinct
                                                 # problems per chunk, smaller = more reuse.
            "strict_level_schedule": False,      # Cohort/barrier scheduler for the strict
                                                 # ordering ablation. A fixed cohort of trees
                                                 # is built, every tuple at one absolute depth
                                                 # is consumed (over as many batches as needed),
                                                 # and only then may the next depth begin. No
                                                 # slot is replaced until the whole cohort is
                                                 # exhausted. Set emit_order="shallow_first"
                                                 # for strict parent -> child learning.
            "slot_random_midpoint": False,       # recursion-tree split point: random
                                                 # in-traj subgoal vs midpoint. Keeps
                                                 # the depth-stratified schedule (unlike
                                                 # pipeline_random_midpoint). Faithful
                                                 # "random subgoal" D&C ablation.
            "pipeline_midpoint": "random",       # i.i.d. pipeline midpoint mode (only
                                                 # when pipeline_random_midpoint=True):
                                                 # "random" (k ~ Unif{i,..,j-1}) or
                                                 # "bisect" (k = (i+j)//2).
            "pipeline_curriculum_T": 0,          # >0: manual length curriculum on the
                                                 # i.i.d. pipeline pair -- cap j-i to
                                                 # delta*(phase+1), phase = count // T
                                                 # (count = sample() calls = steps).
            "pipeline_curriculum_delta": 25,     # curriculum length increment.
            "hardmax_k": 0,                      # >0: also emit K candidate subgoals
                                                 # w ∈ {i+1,..,j-1} per pipeline triplet
                                                 # (keys value_subgoal_*/subgoal_chunk_actions)
                                                 # for the slot_split_rule='max' rule
                                                 #   Q(i,j) ← max_w Q(i,w)·Q(w,j).
                                                 # 0 = off, no extra keys, no extra cost.
            "hardmax_include_midpoint": True,    # put the scheduled midpoint k in slot 0
                                                 # of the candidate set, so the hard-max
                                                 # target dominates DCRL's exact one.
                                                 # (onpath mode only; mixed always does.)
            "slot_split_rule": "midpoint",       # "midpoint" | "max". "max" is DCRL-max:
                                                 # each node splits at the argmax over
                                                 # slot_max_m in-trajectory candidates of
                                                 # Q(lo,w).Q(w,hi), scored with the live
                                                 # critic (requires precompute_schedule and
                                                 # set_agent). "random" lives in the
                                                 # separate slot_random_midpoint flag.
            "slot_stop_len": 0,                  # recursion stops below this length; the
                                                 # base cases are then grounded by the
                                                 # agent's gamma^offset override, whose
                                                 # threshold must be >= slot_stop_len - 1.
                                                 # 0 => backup_chunk_size + 1 (legacy).
            "slot_max_m": 10,                    # M candidates scored per node ("max" rule)
            "slot_tree_chunk": 1024,             # trees built per batched critic pass
            "emit_order": "deep_first",          # "deep_first" = children before parents
                                                 # (grounding climbs to the root in one
                                                 # pass; the online first factor reads
                                                 # children updated one step earlier).
                                                 # "shallow_first" = parents first, the
                                                 # top-down-update ablation.
            "hardmax_candidate_source": "onpath",  # "onpath" | "mixed" | "random" --
                                                 # where the K candidates come from.
                                                 # See the sample() block for why only
                                                 # "mixed" can overestimate.
            "p_aug": 0.0,                        # Image-augmentation probability for
                                                 # visual envs (random crop with edge
                                                 # padding=aug_padding, applied to
                                                 # every 4-D batch entry with the same
                                                 # crop offset per row). 0 = off.
                                                 # NOTE: this is FREQUENCY only.
            "aug_padding": 3,                    # Crop magnitude in pixels. 3 == the
                                                 # visual-OGBench value, which is
                                                 # +-4.7% at 64x64 but only +-2.3% at
                                                 # CALVIN's 128x128. Use 6 to match
                                                 # OGBench's relative strength there.
        }
        self.config["dataset"] = ConfigDict({**defaults, **dataset_config_raw})

        (self.terminal_locs,) = np.nonzero(self.dataset["terminals"] > 0)
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        assert self.terminal_locs[-1] == self.size - 1

        cur_idx = 0
        valid_idxs = []
        for terminal_idx in self.terminal_locs:
            valid_idxs.append(np.arange(cur_idx, terminal_idx))
            cur_idx = terminal_idx + 1
        self.dataset.valid_idxs = np.concatenate(valid_idxs)

        n_slots = int(self.config["dataset"]["n_slots"])
        pipeline_random = bool(self.config["dataset"].get("pipeline_random_midpoint", False))
        self._precompute_schedule = (
            not pipeline_random
            and bool(self.config["dataset"].get("precompute_schedule", False))
        )
        self._strict_level_schedule = (
            not pipeline_random
            and bool(self.config["dataset"].get("strict_level_schedule", False))
        )
        if self._strict_level_schedule and self._precompute_schedule:
            raise ValueError(
                "strict_level_schedule and precompute_schedule are mutually exclusive"
            )
        if (
            self._strict_level_schedule
            and str(self.config["dataset"].get("slot_split_rule", "midpoint")) == "max"
        ):
            raise ValueError(
                "strict_level_schedule currently supports fixed midpoint/random trees, "
                "not critic-dependent max splits"
            )
        self._schedule = None        # list[np.ndarray (K,3)], built lazily in sample()
        self._schedule_pos = 0
        self._agent = None           # set via set_agent() for slot_split_rule='max'
        self._strict_levels = None   # list[(absolute_depth, shuffled triplets)]
        self._strict_level_pos = 0
        self._strict_tuple_pos = 0
        self._strict_cohort_id = -1
        self._strict_last_depth = -1
        self._strict_last_cohort = -1
        self._strict_previous_depth = None
        if pipeline_random or self._precompute_schedule or self._strict_level_schedule:
            # Random-midpoint mode: slots unused. Precompute mode: schedule is
            # built lazily on the first sample() (so reconstructed val datasets
            # that are never sampled don't pay the build cost), not here.
            self._slots = []
        else:
            self._slots = [self._new_slot() for _ in range(n_slots)]
        # Curriculum phase counter (incremented once per sample() in i.i.d. mode).
        self._sample_count = 0

    # ── Pipeline internals ────────────────────────────────────────────────────

    def _sample_root(self):
        """Sample a fresh root problem (i, j) from the data."""
        n = int(self.config["backup_chunk_size"])
        idx = int(self.dataset.get_random_idxs(1)[0])
        final = int(self.terminal_locs[np.searchsorted(self.terminal_locs, idx)])
        max_offset = final - idx
        if max_offset > n:
            offset = np.random.randint(n + 1, max_offset + 1)
        else:
            offset = max_offset
        return idx, idx + offset

    def _new_slot(self):
        """Sample a fresh (i,j) problem and build its even-split binary tree."""
        n = int(self.config["backup_chunk_size"])
        idx, j = self._sample_root()
        levels = self._build_levels(idx, j, n)
        return {"levels": levels, "step": 0}

    # ── DCRL-max: adaptive (argmax) split, built top-down with the live critic ──

    def set_agent(self, agent):
        """Attach the live agent so ``slot_split_rule='max'`` can score subgoals.

        main.py calls this after the agent exists and again after every
        dataset_replace_interval rebuild, so the tree is always constructed from a
        recent critic. Setting it invalidates any precomputed schedule, since the
        schedule now encodes critic-dependent split points.
        """
        self._agent = agent
        self._schedule = None
        self._schedule_pos = 0
        # main.py draws an example batch before constructing the agent. Reset a
        # strict cohort here so that shape inference cannot consume roots that
        # were never used for an optimizer update.
        self._strict_levels = None
        self._strict_level_pos = 0
        self._strict_tuple_pos = 0
        self._strict_previous_depth = None

    # Fixed shape buckets. compute_q is jax.jit'd, so a call with a new batch
    # size triggers a full XLA compile (~1.5s with autotuning). Node counts vary
    # per level and per chunk, so unbucketed calls recompile almost every time --
    # measured 19.6us per Q eval, ~250x slower than the steady-state cost. Padding
    # up to a power of two caps the number of distinct shapes at len(_Q_BUCKETS).
    _Q_BUCKETS = (4096, 16384, 65536, 262144)

    def _q_idx(self, s_idxs, g_idxs):
        """Q(s_i, a_i, s_g) for index arrays, using the dataset's own action at i."""
        total = len(s_idxs)
        out = np.empty(total, dtype=np.float32)
        n = int(self.config["backup_chunk_size"])
        has_reps = "oracle_reps" in self.dataset
        big = self._Q_BUCKETS[-1]
        for b in range(0, total, big):
            si = s_idxs[b:b + big]
            gi = g_idxs[b:b + big]
            m = len(si)
            pad = next((x for x in self._Q_BUCKETS if x >= m), big)
            if pad > m:                       # repeat row 0; the tail is discarded
                si = np.concatenate([si, np.full(pad - m, si[0], dtype=si.dtype)])
                gi = np.concatenate([gi, np.full(pad - m, gi[0], dtype=gi.dtype)])
            fin = self.terminal_locs[np.searchsorted(self.terminal_locs, si)]
            cidx = np.minimum(si[:, None] + np.arange(n), fin[:, None])
            acts = self.dataset["actions"][cidx].reshape(len(si), -1)
            goals = self.dataset["oracle_reps"][gi] if has_reps else self.get_observations(gi)
            q = np.asarray(self._agent.compute_q(self.get_observations(si), goals, acts))
            out[b:b + m] = q[:m]
        return out

    def _build_trees_max(self, roots, stop_len, M):
        """Batched top-down construction of `len(roots)` trees with argmax splits.

        At each depth, EVERY node across ALL trees samples M in-trajectory
        candidates and they are scored in one batched critic call, so the number
        of GPU round-trips is the tree depth (~log(D/stop_len)), not the node
        count. The split index -- not the value -- is what gets stored; the agent
        recomputes Q fresh when the node is finally emitted, so a deepest-first
        emit order still sees freshly-updated children.
        """
        from collections import defaultdict
        trees = [defaultdict(list) for _ in range(len(roots))]
        frontier = [(t, 0, int(a), int(b)) for t, (a, b) in enumerate(roots)
                    if b - a >= stop_len]
        while frontier:
            lo = np.array([f[2] for f in frontier], dtype=np.int64)
            hi = np.array([f[3] for f in frontier], dtype=np.int64)
            span = np.maximum(hi - lo - 1, 1)          # #strictly-intermediate states
            cand = lo[:, None] + 1 + (
                np.random.rand(len(frontier), M) * span[:, None]
            ).astype(np.int64)
            cand = np.minimum(cand, (hi - 1)[:, None])
            if self._agent is not None:
                flat_c = cand.reshape(-1)
                rep_lo = np.repeat(lo, M)
                rep_hi = np.repeat(hi, M)
                # Both factors in ONE call: Q(lo->w) and Q(w->hi) have identical
                # shapes, so concatenating halves the number of jit dispatches.
                nq = len(flat_c)
                q = self._q_idx(np.concatenate([rep_lo, flat_c]),
                                np.concatenate([flat_c, rep_hi]))
                prod = q[:nq] * q[nq:]
                k = cand[np.arange(len(frontier)), prod.reshape(len(frontier), M).argmax(1)]
            else:
                # No critic yet (example_batch sampling, or val dataset): fall back
                # to the midpoint so shapes/behaviour stay well-defined.
                k = (lo + hi) // 2
            nxt = []
            for idx, (t, d, l, h) in enumerate(frontier):
                kk = int(k[idx])
                trees[t][d].append((l, kk, h))
                if kk - l >= stop_len:
                    nxt.append((t, d + 1, l, kk))
                if h - kk >= stop_len:
                    nxt.append((t, d + 1, kk, h))
            frontier = nxt
        return [self._order_levels(dm) for dm in trees]

    def _order_levels(self, depth_map):
        """depth_map -> list of (K,3) arrays in the configured emit order."""
        if not depth_map:
            return []
        md = max(depth_map.keys())
        # "deep_first" (default) = children before parents: the grounding at the
        # base cases climbs to the root within a single pass, and the online first
        # factor reads children updated one step earlier. "shallow_first" inverts
        # it (parents first) -- the top-down-update ablation.
        rng = (range(md, -1, -1)
               if str(self.config["dataset"].get("emit_order", "deep_first")) == "deep_first"
               else range(0, md + 1))
        return [np.array(depth_map[d], dtype=np.int64) for d in rng]

    def _build_levels(self, i, j, n):
        """Even-split recursive decomposition of (i,j) into depth-stratified levels.

        Returns list of np.ndarray shape (K,3) ordered deepest-first.
        When config.dataset.include_base_cases=True, base-case
        triplets (j-i <= n) are emitted at the deepest level so Q_trans gets
        analytic supervision γ^(j-i). When False, the legacy behavior of
        dropping base cases is preserved (for ablation).
        """
        from collections import defaultdict
        include_base = bool(self.config["dataset"].get("include_base_cases", False))
        # When True the recursion splits each node at a RANDOM in-trajectory
        # subgoal k ~ Unif{lo+1,..,hi-1} instead of the midpoint (lo+hi)//2, while
        # keeping the depth-stratified children-before-parent schedule intact.
        # This is the faithful "random subgoal" ablation: it isolates the split
        # POINT (balanced vs random) with the D&C scheduling held fixed, unlike
        # pipeline_random_midpoint which also drops the recursion/scheduling.
        rand_mid = bool(self.config["dataset"].get("slot_random_midpoint", False))
        # Recursion stops when a segment is SHORTER than slot_stop_len; those
        # segments are the base cases and are grounded by the agent's analytic
        # gamma^offset override (whose threshold must be >= slot_stop_len - 1).
        # Default 2 reproduces the legacy `hi - lo <= n` test with n = 1 exactly.
        stop_len = int(self.config["dataset"].get("slot_stop_len", 0) or 0) or (n + 1)
        depth_map = defaultdict(list)

        def recurse(lo, hi, depth):
            if hi - lo < stop_len:
                if include_base:
                    k = (lo + hi) // 2
                    depth_map[depth].append((lo, k, hi))
                return
            k = int(np.random.randint(lo + 1, hi)) if rand_mid else (lo + hi) // 2
            depth_map[depth].append((lo, k, hi))
            recurse(lo, k, depth + 1)
            recurse(k, hi, depth + 1)

        recurse(i, j, 0)
        return self._order_levels(depth_map)

    def _build_schedule(self):
        """Pre-run the slot scheduler for schedule_len steps, once, up front.

        Returns a list of per-step triplet arrays (shape (K_t, 3)), each the
        concatenation of the current-level triplets across all in-flight slots —
        exactly what the live loop in sample() would have produced. Cycled in
        sample() so the children-before-parent ordering holds within each pass.
        Per-step pad/subsample (which uses fresh RNG) is left to sample(), so the
        batch composition still varies on repeat passes.
        """
        n_slots = int(self.config["dataset"]["n_slots"])
        schedule_len = int(self.config["dataset"].get("schedule_len", 10000))
        dc = self.config["dataset"]
        use_max = str(dc.get("slot_split_rule", "midpoint")) == "max"

        if use_max:
            # Trees are built in batches so the critic is queried once per depth
            # per batch rather than once per node.
            stop_len = int(dc.get("slot_stop_len", 0) or 0) or (int(self.config["backup_chunk_size"]) + 1)
            M = int(dc.get("slot_max_m", 10))
            chunk = int(dc.get("slot_tree_chunk", 1024))
            pool, pos = [], 0

            def next_slot():
                nonlocal pool, pos
                if pos >= len(pool):
                    roots = [self._sample_root() for _ in range(chunk)]
                    pool = self._build_trees_max(roots, stop_len, M)
                    pos = 0
                lv = pool[pos]
                pos += 1
                return {"levels": lv, "step": 0}
        else:
            next_slot = self._new_slot

        slots = [next_slot() for _ in range(n_slots)]
        schedule = []
        for _ in range(schedule_len):
            all_triplets = []
            for s_idx in range(n_slots):
                slot = slots[s_idx]
                step = slot["step"]
                if step < len(slot["levels"]):
                    all_triplets.append(slot["levels"][step])
                slot["step"] += 1
                if slot["step"] >= len(slot["levels"]):
                    slots[s_idx] = next_slot()
            triplets = (
                np.concatenate(all_triplets, axis=0)
                if all_triplets else np.empty((0, 3), dtype=np.int64)
            )
            schedule.append(triplets)
        return schedule

    def _build_strict_cohort(self):
        """Build one globally depth-synchronized cohort of recursion trees.

        Unlike the asynchronous slot scheduler, a finished tree is not replaced
        while other trees are still being consumed. Levels are aligned by their
        absolute depth, shuffled within depth, and retained until every tuple at
        that depth has appeared in a returned training batch.
        """
        n_slots = int(self.config["dataset"]["n_slots"])
        emit_order = str(self.config["dataset"].get("emit_order", "deep_first"))
        if emit_order not in ("deep_first", "shallow_first"):
            raise ValueError(f"Unknown emit_order: {emit_order}")

        # _new_slot() follows emit_order. Convert each tree back to absolute
        # depth order (root depth 0 first), then construct global barriers.
        trees = []
        for _ in range(n_slots):
            levels = self._new_slot()["levels"]
            if emit_order == "deep_first":
                levels = list(reversed(levels))
            trees.append(levels)

        max_depth = max((len(levels) for levels in trees), default=0)
        depth_order = (
            range(max_depth)
            if emit_order == "shallow_first"
            else range(max_depth - 1, -1, -1)
        )
        strict_levels = []
        for depth in depth_order:
            arrays = [levels[depth] for levels in trees if depth < len(levels)]
            if not arrays:
                continue
            triplets = np.concatenate(arrays, axis=0)
            # Shuffle once, then slice without replacement across optimizer
            # steps. This prevents the old M>batch_size path from silently
            # dropping scheduled parents or children.
            triplets = triplets[np.random.permutation(len(triplets))]
            strict_levels.append((depth, triplets))

        self._strict_levels = strict_levels
        self._strict_level_pos = 0
        self._strict_tuple_pos = 0
        self._strict_cohort_id += 1
        self._strict_previous_depth = None

    def _next_strict_level_batch(self, batch_size):
        """Return the next exhaustive chunk without crossing a depth barrier."""
        if self._strict_levels is None:
            self._build_strict_cohort()
        if not self._strict_levels:
            raise RuntimeError("Strict scheduler produced an empty cohort")

        depth, level = self._strict_levels[self._strict_level_pos]
        start = self._strict_tuple_pos
        end = min(start + batch_size, len(level))
        triplets = level[start:end]

        prev = self._strict_previous_depth
        emit_order = str(self.config["dataset"].get("emit_order", "deep_first"))
        if prev is not None:
            if emit_order == "shallow_first":
                assert depth >= prev, (prev, depth)
            else:
                assert depth <= prev, (prev, depth)
        self._strict_previous_depth = depth
        self._strict_last_depth = depth
        self._strict_last_cohort = self._strict_cohort_id

        if end == len(level):
            self._strict_level_pos += 1
            self._strict_tuple_pos = 0
            if self._strict_level_pos == len(self._strict_levels):
                # Defer construction until the next sample call. The optimizer
                # therefore consumes this cohort's final chunk before any root
                # from the next cohort can be returned.
                self._strict_levels = None
                self._strict_level_pos = 0
                self._strict_previous_depth = None
        else:
            self._strict_tuple_pos = end
        return triplets

    # ── Public API ────────────────────────────────────────────────────────────

    def sample(self, batch_size, idxs=None, evaluation=False):
        """Return the current pipeline sub-batch (padded/truncated to batch_size)."""
        n = int(self.config["backup_chunk_size"])
        dc = self.config["dataset"]
        pipeline_random = bool(dc.get("pipeline_random_midpoint", False))
        discount = float(self.config["discount"])
        gdisc = float(dc.get("goal_geom_discount") or discount)

        if pipeline_random:
            # i.i.d. sampling per batch: random i, geometric j offset, no
            # depth-stratified scheduling. Two D&C-approach ablations live here:
            #   * pipeline_midpoint="random"  -> k ~ Unif{i,..,j-1}  (random subgoal)
            #   * pipeline_midpoint="bisect"  -> k = (i+j)//2        (curriculum / TRL)
            # pipeline_curriculum_T>0 adds a manual length curriculum: cap j-i to
            # delta*(phase+1) with phase = self._sample_count // T (grow over time).
            i_idxs = self.dataset.get_random_idxs(batch_size)
            final_state_idxs_pre = self.terminal_locs[np.searchsorted(self.terminal_locs, i_idxs)]
            geom_offsets = np.random.geometric(p=1 - gdisc, size=batch_size)
            _fh = int(dc.get("goal_fixed_horizon", 0) or 0)
            if _fh > 0:
                geom_offsets = np.full(batch_size, _fh, dtype=int)
            j_idxs = np.minimum(i_idxs + geom_offsets, final_state_idxs_pre)
            cur_T = int(dc.get("pipeline_curriculum_T", 0))
            if cur_T > 0:
                delta = int(dc.get("pipeline_curriculum_delta", n))
                phase = self._sample_count // cur_T
                max_dist = delta * (phase + 1)
                j_idxs = np.minimum(j_idxs, i_idxs + max_dist)
            safe_high = np.maximum(j_idxs, i_idxs + 1)
            if str(dc.get("pipeline_midpoint", "random")) == "bisect":
                k_idxs = np.clip((i_idxs + j_idxs) // 2, i_idxs, safe_high - 1)
            else:
                k_idxs = np.random.randint(i_idxs, safe_high)
            triplets = np.stack([i_idxs, k_idxs, j_idxs], axis=1).astype(np.int64)
            self._sample_count += 1
        elif self._strict_level_schedule:
            # Strict cohort/barrier mode: this call returns tuples from exactly
            # one absolute tree depth, and no tuple at that depth is dropped.
            triplets = self._next_strict_level_batch(batch_size)
            M = len(triplets)
        elif self._precompute_schedule:
            # Pre-built schedule: O(1) lookup, cycled. Avoids the per-step Python
            # slot loop + tree construction. The depth-stratified ordering holds
            # within each pass and resets cleanly at the wrap. Built lazily on the
            # first sample() of this dataset object.
            if self._schedule is None:
                self._schedule = self._build_schedule()
            triplets = self._schedule[self._schedule_pos]
            self._schedule_pos += 1
            if self._schedule_pos >= len(self._schedule):
                self._schedule_pos = 0
            M = len(triplets)
        else:
            # Legacy live loop: collect current-level triplets from every slot,
            # then advance. Track is_root: True only when a slot is at its final
            # (root) level — the step at which all sub-problems have already been
            # processed and the pipeline critic's Q(i,j) is fully backed up.
            all_triplets = []
            for s_idx, slot in enumerate(self._slots):
                step = slot["step"]
                if step < len(slot["levels"]):
                    all_triplets.append(slot["levels"][step])
                slot["step"] += 1
                if slot["step"] >= len(slot["levels"]):
                    # This slot's tree is exhausted — replace with a new problem.
                    self._slots[s_idx] = self._new_slot()

            triplets = np.concatenate(all_triplets, axis=0) if all_triplets else np.empty((0, 3), dtype=np.int64)
            M = len(triplets)

        if not pipeline_random:
            # Shared across the precomputed-schedule and legacy-loop branches.
            # If pipeline is empty (all problems were trivial base cases), generate
            # fresh random triplets so the batch is never empty.
            if M == 0:
                tmp = self.dataset.get_random_idxs(batch_size)
                final_tmp = self.terminal_locs[np.searchsorted(self.terminal_locs, tmp)]
                max_offs = final_tmp - tmp

                # Uniformly sample offset between n+1 and max_offs
                rand_offs = np.random.randint(n + 1, np.maximum(max_offs + 1, n + 2))
                offs = np.where(max_offs > n, rand_offs, max_offs)
                j_tmp = tmp + offs
                k_tmp = (tmp + j_tmp) // 2
                triplets = np.stack([tmp, k_tmp, j_tmp], axis=1).astype(np.int64)
                M = batch_size

            # Pad or subsample to batch_size for static JAX shapes.
            if M >= batch_size:
                sel = np.random.choice(M, batch_size, replace=False)
                triplets = triplets[sel]
            else:
                pad = np.random.choice(M, batch_size - M, replace=True)
                triplets = np.concatenate([triplets, triplets[pad]], axis=0)

        i_idxs = triplets[:, 0]
        k_idxs = triplets[:, 1]
        j_idxs = triplets[:, 2]
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, i_idxs)]

        # ── Build batch dict ──────────────────────────────────────────────────
        batch = self.dataset.sample(batch_size, i_idxs)

        if self._strict_level_schedule:
            # Stable scalar-in-a-batch diagnostics. Agents may ignore these keys;
            # DCRL logs them to make the ordering auditable from train.csv.
            batch["strict_schedule_depth"] = np.full(
                batch_size, self._strict_last_depth, dtype=np.int32
            )
            batch["strict_schedule_cohort"] = np.full(
                batch_size, self._strict_last_cohort, dtype=np.int32
            )

        batch["value_offsets"] = np.maximum(j_idxs - i_idxs, 0).astype(np.float32)
        batch["value_midpoint_offsets"] = np.maximum(k_idxs - i_idxs, 0).astype(np.float32)

        batch["value_goal_observations"] = self.get_observations(j_idxs)
        batch["value_midpoint_observations"] = self.get_observations(k_idxs)

        if "oracle_reps" in self.dataset:
            batch["value_goals"] = self.dataset["oracle_reps"][j_idxs]
            batch["value_midpoint_goals"] = self.dataset["oracle_reps"][k_idxs]
        else:
            batch["value_goals"] = self.get_observations(j_idxs)
            batch["value_midpoint_goals"] = self.get_observations(k_idxs)

        chunk_offsets = np.arange(n)
        chunk_idxs = np.minimum(i_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["chunk_actions"] = self.dataset["actions"][chunk_idxs].reshape(batch_size, -1)

        mid_chunk_idxs = np.minimum(k_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["midpoint_chunk_actions"] = self.dataset["actions"][mid_chunk_idxs].reshape(batch_size, -1)

        # ── Argmax subgoal candidates (slot_split_rule='max' ablation) ───────
        # With hardmax_k = K > 0 the agent replaces the exact-factorization
        # pipeline target  Q(s_i,a_i,s_k)·Q(s_k,a_k,s_j)  at the single scheduled
        # midpoint k with a hard max over K candidate subgoals w:
        #     Q(s_i,a_i,s_j) ← max_w Q(s_i,a_i,s_w) · Q(s_w,a_w,s_j).
        # Candidates come from the STRICTLY intermediate states {i+1,..,j-1}.
        # w = i is excluded on purpose: it makes the first factor γ⁰=1 and the
        # second factor Q(s_i,a_i,s_j) — the very quantity being regressed — so a
        # max including it would floor on its own EMA target and drift upward.
        # When fewer than K intermediates exist we enumerate ALL of them and pad
        # by repeating the last; max over duplicates == max over the distinct set.
        # Otherwise K-1 are drawn uniformly and slot 0 holds the scheduled
        # midpoint, so the hard-max target dominates the DCRL target it ablates
        # (and K=1 reduces exactly to DCRL).
        # Emits (batch_size, K, ...) tensors; entirely skipped when hardmax_k=0,
        # so every existing run stays bit-identical.
        hardmax_k = int(dc.get("hardmax_k", 0) or 0)
        if hardmax_k > 0:
            K = hardmax_k
            # ``hardmax_candidate_source`` selects where the candidates come from:
            #   "onpath" — strictly intermediate states of THIS segment (default).
            #     The product Q(i,w)Q(w,j) then equals gamma^(j-i) for every w, i.e.
            #     the objective the max runs over is FLAT in w, so the max can only
            #     pick up approximation noise. Measured hardmax_gain ~ 8e-4.
            #   "mixed"  — slot 0 is the scheduled on-path midpoint, slots 1..K-1 are
            #     random (w, a_w) state-action pairs drawn from the whole dataset.
            #     Now the max IS a real operator: gamma^(d(i,w)+d(w,j)) <= gamma^(j-i)
            #     with equality only on a geodesic, so a random w can only win by
            #     being OVERESTIMATED. Slot 0 keeps the target >= DCRL's pointwise
            #     (no deflation) and preserves the gamma^offset anchor on short
            #     segments. This is the overestimation probe.
            #   "random" — all K candidates random; no anchor at all. Divergence
            #     control: with Q == c the target is c^2 < c, so the backup is
            #     self-deflating and the expected outcome is collapse toward 0.
            src = str(dc.get("hardmax_candidate_source", "onpath"))
            span = np.maximum(j_idxs - i_idxs - 1, 1)      # #strictly-intermediate states

            if src == "onpath":
                short = span <= K
                enum_off = np.minimum(np.arange(K)[None, :], (span - 1)[:, None])
                rand_off = (np.random.rand(batch_size, K) * span[:, None]).astype(np.int64)
                rand_off = np.minimum(rand_off, (span - 1)[:, None])   # guard rand()→1⁻
                w_off = np.where(short[:, None], enum_off, rand_off)
                if bool(dc.get("hardmax_include_midpoint", True)):
                    mid_off = np.clip(k_idxs - i_idxs - 1, 0, span - 1)
                    w_off[:, 0] = np.where(short, w_off[:, 0], mid_off)
                w_idxs = np.minimum(i_idxs[:, None] + 1 + w_off, final_state_idxs[:, None])
                is_onpath = np.ones((batch_size, K), dtype=np.float32)
                w_final = np.broadcast_to(final_state_idxs[:, None], (batch_size, K))
            else:
                n_rand = K - 1 if src == "mixed" else K
                r_idxs = self.dataset.get_random_idxs(batch_size * n_rand).reshape(
                    batch_size, n_rand
                )
                if src == "mixed":
                    # Scheduled midpoint ALWAYS in slot 0 (not only on long segments),
                    # so target >= DCRL's target holds unconditionally.
                    mid = np.clip(k_idxs, i_idxs, final_state_idxs)
                    w_idxs = np.concatenate([mid[:, None], r_idxs], axis=1)
                    is_onpath = np.concatenate(
                        [np.ones((batch_size, 1), dtype=np.float32),
                         np.zeros((batch_size, n_rand), dtype=np.float32)], axis=1
                    )
                else:
                    w_idxs = r_idxs
                    is_onpath = np.zeros((batch_size, K), dtype=np.float32)
                # Random w lives in ITS OWN episode -- clip its action chunk to that
                # episode's terminal, not to i's.
                w_final = self.terminal_locs[
                    np.searchsorted(self.terminal_locs, w_idxs.reshape(-1))
                ].reshape(batch_size, K)

            flat_w = w_idxs.reshape(-1)
            batch["value_subgoal_is_onpath"] = is_onpath
            # Temporal offset is only meaningful for on-path candidates. Off-path
            # slots are zeroed (a random w in another episode would give a large
            # negative offset and overflow discount**offset). The agent gates the
            # analytic gamma^offset override on `value_subgoal_is_onpath`, so the
            # zero here is never read as "offset 0 -> gamma^0 = 1".
            _off = (w_idxs - i_idxs[:, None]).astype(np.float32)
            batch["value_subgoal_offsets"] = np.where(is_onpath > 0, _off, 0.0)
            sg_obs = self.get_observations(flat_w)
            batch["value_subgoal_observations"] = jax.tree_util.tree_map(
                lambda a: a.reshape(batch_size, K, *a.shape[1:]), sg_obs
            )
            if "oracle_reps" in self.dataset:
                _sg = self.dataset["oracle_reps"][flat_w]
                batch["value_subgoal_goals"] = _sg.reshape(batch_size, K, *_sg.shape[1:])
            else:
                batch["value_subgoal_goals"] = batch["value_subgoal_observations"]
            sg_chunk_idxs = np.minimum(
                w_idxs[..., None] + chunk_offsets, w_final[:, :, None]
            )
            batch["subgoal_chunk_actions"] = self.dataset["actions"][sg_chunk_idxs].reshape(
                batch_size, K, -1
            )

        batch["is_on_traj"] = np.ones(batch_size, dtype=np.float32)

        # ── Actor goals & actions (independent of the pipeline for diversity) ──
        # Standard n_trl samples actor data uniformly to cover the whole state space.
        actor_idxs = self.dataset.get_random_idxs(batch_size)
        actor_goal_idxs = self.sample_goals(
            actor_idxs,
            dc["actor_p_curgoal"],
            dc["actor_p_trajgoal"],
            dc["actor_p_randomgoal"],
            dc["actor_geom_sample"],
            discount=gdisc,
        )
        _fh = int(dc.get("goal_fixed_horizon", 0) or 0)
        if _fh > 0:
            _af = self.terminal_locs[np.searchsorted(self.terminal_locs, actor_idxs)]
            actor_goal_idxs = np.minimum(actor_idxs + _fh, _af)
        
        batch["observations"] = self.get_observations(actor_idxs)
        if "oracle_reps" in self.dataset:
            batch["actor_goals"] = self.dataset["oracle_reps"][actor_goal_idxs]
            batch["actor_self_goals"] = self.dataset["oracle_reps"][actor_idxs]
        else:
            batch["actor_goals"] = self.get_observations(actor_goal_idxs)

        # We need act_final_idxs for chunk bounding
        act_final_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, actor_idxs)]
        # Hierarchical subgoal s_{i+H_g} for hierarchical_dcrl_nstep's planner.
        # Emitted only when dataset.subgoal_horizon is set; no-op otherwise.
        _H_g = self.config["dataset"].get("subgoal_horizon", None)
        if _H_g is not None:
            _sg_idxs = np.minimum(actor_idxs + int(_H_g), act_final_idxs)
            batch["subgoal_observations"] = self.get_observations(_sg_idxs)
            if "oracle_reps" in self.dataset:
                batch["subgoal_reps"] = self.dataset["oracle_reps"][_sg_idxs]
            else:
                batch["subgoal_reps"] = batch["subgoal_observations"]


        # Short-range pairs: (i, j) with j-i in [1, n-1], analytic target discount^offset.
        # Fills the dead zone that pipeline (enforces j-i > n) and uniform loss (j >= i+n)
        # both skip, giving oracle_critic/V calibration across ALL distances like DQC.
        # When n <= 1 there is no dead zone, so we skip this block entirely.
        if n > 1:
            sr_offsets = np.random.randint(1, n, batch_size)
            sr_j_idxs = np.minimum(actor_idxs + sr_offsets, act_final_idxs)
            sr_offsets = (sr_j_idxs - actor_idxs).astype(np.float32)  # recompute after cap
        else:
            sr_j_idxs = actor_idxs
            sr_offsets = np.zeros(batch_size, dtype=np.float32)
        if "oracle_reps" in self.dataset:
            batch["short_range_goals"] = self.dataset["oracle_reps"][sr_j_idxs]
        else:
            batch["short_range_goals"] = self.get_observations(sr_j_idxs)
        batch["short_range_offsets"] = sr_offsets

        n = self.config["backup_chunk_size"]

        # Sample separate goals for the uniform critic loss, enforcing j >= i+n so that
        # k=i+n is always a valid midpoint (k ≤ j).  Actor BC keeps actor_goal_idxs
        # (unrestricted) to see the full goal-distance distribution.
        uniform_start = np.minimum(actor_idxs + n, act_final_idxs)
        distances = np.random.rand(batch_size)
        uniform_traj_goal_idxs = np.round(
            uniform_start * distances + act_final_idxs * (1 - distances)
        ).astype(int)
        uniform_random_goal_idxs = self.dataset.get_random_idxs(batch_size)
        p_traj = dc["actor_p_trajgoal"] / max(1.0 - dc["actor_p_curgoal"], 1e-8)
        uniform_goal_idxs = np.where(
            np.random.rand(batch_size) < p_traj,
            uniform_traj_goal_idxs,
            uniform_random_goal_idxs,
        )

        if "oracle_reps" in self.dataset:
            batch["value_goals_actor"] = self.dataset["oracle_reps"][uniform_goal_idxs]
        batch["value_goal_observations_actor"] = self.get_observations(uniform_goal_idxs)

        uniform_k_idxs = np.minimum(actor_idxs + n, act_final_idxs)
        batch["value_midpoint_observations_actor"] = self.get_observations(uniform_k_idxs)
        if "oracle_reps" in self.dataset:
            batch["value_midpoint_goals_actor"] = self.dataset["oracle_reps"][uniform_k_idxs]

        uni_mid_chunk_idxs = np.minimum(uniform_k_idxs[:, None] + chunk_offsets, act_final_idxs[:, None])
        batch["midpoint_chunk_actions_actor"] = self.dataset["actions"][uni_mid_chunk_idxs].reshape(batch_size, -1)
        batch["value_midpoint_offsets_actor"] = np.full(batch_size, n, dtype=np.float32)
        batch["value_offsets_actor"] = (uniform_goal_idxs - actor_idxs).astype(np.float32)

        # Actions for actor BC (from the uniform actor_idxs)
        act_chunk_idxs = np.minimum(actor_idxs[:, None] + chunk_offsets, act_final_idxs[:, None])
        batch["chunk_actions"] = self.dataset["actions"][act_chunk_idxs].reshape(batch_size, -1)

        # Action chunks for Critic (from the pipeline i_idxs)
        critic_chunk_idxs = np.minimum(i_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["chunk_actions_critic"] = self.dataset["actions"][critic_chunk_idxs].reshape(batch_size, -1)

        # ── Unified distillation batch: (p_curr, p_traj, p_rand) ──────────────
        # Used by oracle_critic distillation and V loss in conquer_v. Provides
        # controlled (s, g) coverage matching FRS query distribution, with
        # explicit analytic anchors at boundaries:
        #   p_curr → analytic V/Q = 1 (g = s)
        #   p_traj at offset ≤ n → analytic γ^offset
        #   p_traj at offset > n → bootstrap from teacher network
        #   p_rand → bootstrap (≈ 0 in expectation)
        distill_p_curr = float(dc.get("distill_p_curgoal", 0.2))
        distill_p_traj = float(dc.get("distill_p_trajgoal", 0.5))
        # Opt-in: when True, in-traj goals use geometric sampling (j > i guaranteed
        # with trajectory room) and midpoint k ~ Unif{i, ..., j-1} via randint —
        # required by DCRL's transitive expectile uniform loss. When False (default),
        # legacy fixed-step k = i+n is preserved for conquer_v / dcrl_v / conquer_double_v.
        distill_random_midpoint = bool(dc.get("distill_random_midpoint", False))
        # n-step TD: midpoint k = i + distill_n_step (decoupled from backup_chunk_size).
        # Defaults to backup_chunk_size for backward compatibility with existing agents.
        # Used only in the legacy (non-random-midpoint) branch below.
        distill_n_step = int(dc.get("distill_n_step", n))

        distill_obs_idxs = self.dataset.get_random_idxs(batch_size)
        distill_final_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, distill_obs_idxs)]

        u_dist = np.random.rand(batch_size)
        is_curr_mask = u_dist < distill_p_curr
        is_traj_mask = (u_dist >= distill_p_curr) & (u_dist < distill_p_curr + distill_p_traj)

        if distill_random_midpoint:
            # Uniform j ~ Unif{i+1, ..., final}. valid_idxs excludes terminals so
            # distill_obs_idxs < distill_final_idxs, making the half-open range non-empty.
            distill_traj_idxs = np.random.randint(
                distill_obs_idxs + 1, distill_final_idxs + 1
            )
        else:
            traj_alpha = np.random.rand(batch_size)
            distill_traj_idxs = np.round(
                distill_obs_idxs + traj_alpha * (distill_final_idxs - distill_obs_idxs)
            ).astype(np.int64)
        distill_rand_idxs = self.dataset.get_random_idxs(batch_size)

        distill_goal_idxs = np.where(
            is_curr_mask, distill_obs_idxs,
            np.where(is_traj_mask, distill_traj_idxs, distill_rand_idxs),
        )
        distill_offsets_arr = (distill_goal_idxs - distill_obs_idxs).astype(np.float32)

        # Analytic mask: target = γ^offset is exact for (curr) ∪ (in-traj at offset ≤ n-step)
        is_analytic_mask = is_curr_mask | (is_traj_mask & (distill_offsets_arr <= float(distill_n_step)))

        batch["distill_observations"] = self.get_observations(distill_obs_idxs)
        # Full observations at goal idxs (for Q_trans when use_full_obs=True).
        batch["distill_goal_observations"] = self.get_observations(distill_goal_idxs)
        if "oracle_reps" in self.dataset:
            batch["distill_goals"] = self.dataset["oracle_reps"][distill_goal_idxs]
            # Self-goal in the critic's goal representation (oracle_rep at i).
            # Used by TD-n's L^0 anchor: Q(s_i, a_i, s_i) ← 1.
            batch["distill_self_goals"] = self.dataset["oracle_reps"][distill_obs_idxs]
        else:
            batch["distill_goals"] = batch["distill_goal_observations"]
            batch["distill_self_goals"] = batch["distill_observations"]
        batch["distill_offsets"] = distill_offsets_arr
        batch["distill_is_analytic"] = is_analytic_mask.astype(np.float32)

        distill_chunk_idxs = np.minimum(
            distill_obs_idxs[:, None] + chunk_offsets,
            distill_final_idxs[:, None],
        )
        batch["distill_chunk_actions"] = self.dataset["actions"][distill_chunk_idxs].reshape(batch_size, -1)

        # Midpoint k.
        #   - random midpoint mode: k ~ Unif{i, i+1, ..., j-1} when j > i (in-traj),
        #     else k = i (curgoal/randomgoal — first factor → γ^0=1, second factor
        #     carries bootstrap).
        #   - legacy mode: k = min(i + n, final).
        if distill_random_midpoint:
            valid_mid = distill_goal_idxs > distill_obs_idxs  # j > i
            safe_high = np.where(valid_mid, distill_goal_idxs, distill_obs_idxs + 1)
            rand_mid = np.random.randint(
                distill_obs_idxs, np.maximum(safe_high, distill_obs_idxs + 1)
            )
            distill_k_idxs = np.where(valid_mid, rand_mid, distill_obs_idxs)
        else:
            distill_k_idxs = np.minimum(distill_obs_idxs + distill_n_step, distill_final_idxs)

        batch["distill_midpoint_offsets"] = (distill_k_idxs - distill_obs_idxs).astype(np.float32)
        batch["distill_midpoint_observations"] = self.get_observations(distill_k_idxs)
        if "oracle_reps" in self.dataset:
            batch["distill_midpoint_goals"] = self.dataset["oracle_reps"][distill_k_idxs]
        else:
            batch["distill_midpoint_goals"] = batch["distill_midpoint_observations"]

        # Action chunks for distill midpoints (used for Bellman target)
        distill_mid_chunk_idxs = np.minimum(distill_k_idxs[:, None] + chunk_offsets, distill_final_idxs[:, None])
        batch["distill_midpoint_chunk_actions"] = self.dataset["actions"][distill_mid_chunk_idxs].reshape(batch_size, -1)
        
        # Action chunks for Critic Midpoint (from the pipeline k_idxs)
        mid_chunk_idxs = np.minimum(k_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["midpoint_chunk_actions"] = self.dataset["actions"][mid_chunk_idxs].reshape(batch_size, -1)

        # ── Critic triplets (already processed from pipeline) ────────────────
        batch["critic_observations"] = self.get_observations(i_idxs)

        successes = (i_idxs == j_idxs).astype(float)
        batch["masks"] = 1.0 - successes
        # Match GCDataset convention: 0 for success, -1 for failure
        batch["rewards"] = successes - (1.0 if dc["gc_negative"] else 0.0)

        # Diagnostic: distribution of problem sizes in each sub-batch.
        batch["pipeline_j_minus_i"] = (j_idxs - i_idxs).astype(np.float32)

        # ── L1 one-step grounding pairs (s_i, a_i, s_{i+1}) ──────────────────
        # Emitted only when ground_alpha>0, on the pipeline's OWN i_idxs so the
        # anchor lives on the same state distribution the pipeline product is
        # trained on. The agent regresses Q(s_i,a_i,s_{i+1}) -> gamma. Restores the
        # exact base case the recursion's factor override gave for free; needed by
        # the pipeline_random (no-recursion) ablation. No keys when off, so every
        # existing run is bit-identical.
        if float(self.config.get("ground_alpha", 0.0) or 0.0) > 0:
            g_next = np.minimum(i_idxs + 1, final_state_idxs)
            if "oracle_reps" in self.dataset:
                batch["ground_goals"] = self.dataset["oracle_reps"][g_next]
            else:
                batch["ground_goals"] = self.get_observations(g_next)
            batch["ground_observations"] = self.get_observations(i_idxs)
            g_chunk = np.minimum(i_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
            batch["ground_chunk_actions"] = self.dataset["actions"][g_chunk].reshape(batch_size, -1)

        self._maybe_augment_images(batch, evaluation=evaluation)
        return batch


class NStepTRLDataset(GCDataset):
    """GCDataset extension for n-step TRL with optional curriculum learning.

    Phase k trains on pairs (i, j) with |j-i| ≤ n·2^k.  When the primary
    midpoint offset or the second-factor offset exceeds the previous phase's
    d_max = n·2^(k-1), the transitive target is split at sub-midpoints
    p = (i+k)//2  and  q = (k+j)//2, ensuring both sub-factors stay within
    the previously trained range.

    Always-present extra batch fields:
      chunk_actions               : (B, n*action_dim) — n actions from s_i
      midpoint_chunk_actions      : (B, n*action_dim) — n actions from s_k
      left_midpoint_observations  : obs at p = (i+k)//2
      left_midpoint_chunk_actions : n actions from p
      left_midpoint_goals         : oracle_rep at p (or obs if no oracle_reps)
      right_midpoint_observations : obs at q = (k+j)//2
      right_midpoint_chunk_actions: n actions from q
      right_midpoint_goals        : oracle_rep at q
      left_midpoint_offsets       : p - i  (float32)
      right_midpoint_offsets      : q - k  (float32)
      phase_prev_max              : n·2^(k-1); inf when curriculum disabled
    """

    def __post_init__(self):
        super().__post_init__()
        self._sample_count = 0

    def _d_max(self):
        """Current max pair distance based on curriculum phase (None = disabled)."""
        T = self.config["dataset"].get("curriculum_T", 0)
        if T <= 0:
            return None
        n = self.config["chunk_size"]
        phase = self._sample_count // T
        return n * (2 ** int(phase))

    def sample(self, batch_size, idxs=None, evaluation=False):
        self._sample_count += 1
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)

        batch = super().sample(batch_size, idxs=idxs, evaluation=evaluation)

        n = self.config["chunk_size"]
        d_max = self._d_max()
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        chunk_offsets = np.arange(n)

        if d_max is not None:
            is_on_traj = batch["is_on_traj"].astype(bool)

            # Cap j to d_max for on-trajectory goals; leave off-traj goals as-is.
            uncapped_j_offset = batch["value_offsets"].astype(int)
            capped_j_offset = np.minimum(uncapped_j_offset, d_max)
            j_idxs_traj = np.minimum(idxs + capped_j_offset, final_state_idxs)
            j_idxs = np.where(is_on_traj, j_idxs_traj, idxs + uncapped_j_offset)
            j_offset = np.maximum(j_idxs - idxs, 0)

            # Resample midpoint k uniformly in [i, j) for on-traj goals.
            safe_high = np.maximum(j_idxs_traj, idxs + 1)
            k_idxs_on = np.random.randint(idxs, safe_high)
            k_idxs = np.where(
                is_on_traj, k_idxs_on, idxs + batch["value_midpoint_offsets"].astype(int)
            )
            k_offset = k_idxs - idxs

            # Update batch fields with capped goal and new midpoint.
            batch["value_offsets"] = j_offset.astype(np.float32)
            batch["value_midpoint_offsets"] = k_offset.astype(np.float32)
            batch["value_midpoint_observations"] = self.get_observations(k_idxs)
            batch["value_goal_observations"] = self.get_observations(j_idxs)
            if "oracle_reps" in self.dataset:
                batch["value_goals"] = self.dataset["oracle_reps"][j_idxs]
                batch["value_midpoint_goals"] = self.dataset["oracle_reps"][k_idxs]
            else:
                batch["value_goals"] = self.get_observations(j_idxs)
                batch["value_midpoint_goals"] = self.get_observations(k_idxs)

            prev_max = float(d_max) / 2.0
        else:
            j_idxs = idxs + batch["value_offsets"].astype(int)
            k_idxs = idxs + batch["value_midpoint_offsets"].astype(int)
            prev_max = float("inf")

        # n-step chunk from s_i.
        chunk_idxs = np.minimum(idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["chunk_actions"] = self.dataset["actions"][chunk_idxs].reshape(batch_size, -1)

        # n-step chunk from s_k.
        mid_chunk_idxs = np.minimum(k_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["midpoint_chunk_actions"] = self.dataset["actions"][mid_chunk_idxs].reshape(batch_size, -1)

        # Sub-midpoints for recursive curriculum splitting:
        #   p = (i+k)//2  —  between i and k (first factor split point)
        #   q = (k+j)//2  —  between k and j (second factor split point)
        p_idxs = (idxs + k_idxs) // 2
        q_idxs = (k_idxs + j_idxs) // 2

        p_chunk_idxs = np.minimum(p_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["left_midpoint_chunk_actions"] = self.dataset["actions"][p_chunk_idxs].reshape(batch_size, -1)
        batch["left_midpoint_observations"] = self.get_observations(p_idxs)

        q_chunk_idxs = np.minimum(q_idxs[:, None] + chunk_offsets, final_state_idxs[:, None])
        batch["right_midpoint_chunk_actions"] = self.dataset["actions"][q_chunk_idxs].reshape(batch_size, -1)
        batch["right_midpoint_observations"] = self.get_observations(q_idxs)

        if "oracle_reps" in self.dataset:
            batch["left_midpoint_goals"] = self.dataset["oracle_reps"][p_idxs]
            batch["right_midpoint_goals"] = self.dataset["oracle_reps"][q_idxs]
        else:
            batch["left_midpoint_goals"] = self.get_observations(p_idxs)
            batch["right_midpoint_goals"] = self.get_observations(q_idxs)

        batch["left_midpoint_offsets"] = (p_idxs - idxs).astype(np.float32)
        batch["right_midpoint_offsets"] = (q_idxs - k_idxs).astype(np.float32)
        batch["phase_prev_max"] = np.full(batch_size, prev_max, dtype=np.float32)

        next_chunk_idxs = np.minimum(idxs + n, final_state_idxs)
        batch["next_chunk_observations"] = self.get_observations(next_chunk_idxs)
        batch["chunk_valids"] = (idxs[:, None] + chunk_offsets < final_state_idxs[:, None])
        batch["next_observations"] = self.get_observations(np.minimum(idxs + 1, final_state_idxs))

        # Separate goal sampling for Bellman/value losses.
        # Allows curgoal + randomgoal signals while keeping value_* fields
        # purely on-trajectory for the transitive critic.
        bc = self.config["dataset"]
        bellman_goal_idxs = self.sample_goals(
            idxs,
            bc.get("bellman_p_curgoal", 0.2),
            bc.get("bellman_p_trajgoal", 0.5),
            bc.get("bellman_p_randomgoal", 0.3),
            bc.get("bellman_geom_sample", True),
        )
        bellman_is_on_traj = (bellman_goal_idxs > idxs) & (bellman_goal_idxs <= final_state_idxs)
        batch["bellman_is_on_traj"] = bellman_is_on_traj.astype(np.float32)
        batch["bellman_is_curgoal"] = (bellman_goal_idxs == idxs).astype(np.float32)
        batch["bellman_value_offsets"] = np.maximum(bellman_goal_idxs - idxs, 0).astype(np.float32)
        batch["bellman_goal_observations"] = self.get_observations(bellman_goal_idxs)
        if "oracle_reps" in self.dataset:
            batch["bellman_goals"] = self.dataset["oracle_reps"][bellman_goal_idxs]
        else:
            batch["bellman_goals"] = self.get_observations(bellman_goal_idxs)

        # ── Uniform loss batch (obstacle / OOD correction) ───────────────────
        # Only emitted when use_uniform_loss=True in agent config.
        # Goals sampled with j >= i+n so k=i+n is always a valid midpoint (k <= j).
        if self.config.get("use_uniform_loss", False):
            u_idxs = self.dataset.get_random_idxs(batch_size)
            u_final_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, u_idxs)]

            u_start = np.minimum(u_idxs + n, u_final_idxs)
            distances = np.random.rand(batch_size)
            u_traj_goal_idxs = np.round(
                u_start * distances + u_final_idxs * (1 - distances)
            ).astype(int)
            u_random_goal_idxs = self.dataset.get_random_idxs(batch_size)
            p_traj = bc["actor_p_trajgoal"] / max(1.0 - bc.get("actor_p_curgoal", 0.0), 1e-8)
            u_goal_idxs = np.where(
                np.random.rand(batch_size) < p_traj,
                u_traj_goal_idxs,
                u_random_goal_idxs,
            )

            u_k_idxs = np.minimum(u_idxs + n, u_final_idxs)

            batch["uniform_observations"] = self.get_observations(u_idxs)
            batch["uniform_goal_observations"] = self.get_observations(u_goal_idxs)
            batch["uniform_midpoint_observations"] = self.get_observations(u_k_idxs)
            if "oracle_reps" in self.dataset:
                batch["uniform_goals"] = self.dataset["oracle_reps"][u_goal_idxs]
                batch["uniform_midpoint_goals"] = self.dataset["oracle_reps"][u_k_idxs]

            u_act_idxs = np.minimum(u_idxs[:, None] + chunk_offsets, u_final_idxs[:, None])
            batch["uniform_chunk_actions"] = self.dataset["actions"][u_act_idxs].reshape(batch_size, -1)
            u_mid_act_idxs = np.minimum(u_k_idxs[:, None] + chunk_offsets, u_final_idxs[:, None])
            batch["uniform_midpoint_chunk_actions"] = self.dataset["actions"][u_mid_act_idxs].reshape(batch_size, -1)

            batch["uniform_midpoint_offsets"] = np.full(batch_size, n, dtype=np.float32)
            batch["uniform_offsets"] = (u_goal_idxs - u_idxs).astype(np.float32)

        self._maybe_augment_images(batch, evaluation=evaluation)
        return batch
