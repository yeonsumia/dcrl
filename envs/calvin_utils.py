"""CALVIN environment + dataset utilities for the trl/ stack.

Brings the CALVIN long-horizon manipulation benchmark into trl/ so agents like
``dcrl_nstep`` can train / eval on it. The CALVIN simulator and hydra configs
are reused from the in-repo HIQL checkout
(``HIQL/src/envs/{calvin,gym_env}.py`` and ``HIQL/src/envs/conf``) via a lazy
``sys.path`` injection -- nothing is duplicated.

Two public entry points, both called from
``envs.env_utils.make_env_and_datasets`` for ``calvin`` env names:

  - ``load_calvin_dataset(path, val_frac)``: a gzip-pickled list of CALVIN play
    trajectories -> flat ``{observations(21d), actions(7d), terminals}`` train /
    val dicts (mirrors HIQL/main.py's calvin branch).
  - ``make_calvin_env(base_observation)``: a ``gymnasium.Env`` exposing the trl
    eval contract (``task_infos``, ``reset(options=...) -> info["goal"]``, a
    gymnasium 5-tuple ``step``, and ``render()``), wrapping HIQL's old-gym
    ``CalvinEnv``.
"""

import gzip
import os
import pickle
import sys

import numpy as np
import gymnasium
from gymnasium import spaces

# Repo-relative path to the HIQL checkout that ships the CALVIN env + configs.
_HIQL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "HIQL")
)
DEFAULT_CALVIN_GZ = os.path.join(_HIQL_DIR, "data", "calvin.gz")

# Fixed CALVIN evaluation goal (HIQL protocol): the target scene_obs occupies
# state slots [15:21]; the robot slots [:15] keep the dataset's base values.
_CALVIN_GOAL = np.array([0.25, 0.15, 0.0, 0.088, 1.0, 1.0], dtype=np.float32)


def _ensure_hiql_on_path():
    if _HIQL_DIR not in sys.path:
        sys.path.insert(0, _HIQL_DIR)


def load_calvin_dataset(path=None, val_frac=0.05):
    """Load the CALVIN play dataset into flat trl-style dicts.

    Mirrors HIQL/main.py's calvin branch: keep only the first 21 state dims,
    drop incomplete trajectories, build per-trajectory terminals (last step of
    each trajectory == 1), then hold out the last ``val_frac`` of trajectories
    as a validation split. Actions are clipped to (-1, 1).
    """
    if path is None:
        path = DEFAULT_CALVIN_GZ
    path = os.path.expanduser(path)
    with gzip.open(path, "rb") as f:
        data = pickle.load(f)

    trajs = []
    for d in data:
        if len(d["obs"]) < len(d["dones"]):
            continue  # incomplete trajectory
        obs = np.asarray(d["obs"][:, :21], dtype=np.float32)
        acts = np.asarray(d["actions"], dtype=np.float32)
        n = obs.shape[0] - 1
        if n <= 0:
            continue
        terminals = np.zeros(n, dtype=np.float32)
        terminals[-1] = 1.0
        trajs.append(
            dict(observations=obs[:-1], actions=acts[:-1], terminals=terminals)
        )

    if len(trajs) < 2:
        raise ValueError(f"CALVIN dataset at {path} yielded <2 usable trajectories.")

    n_val = max(1, int(len(trajs) * val_frac))
    train_trajs = trajs[:-n_val]
    val_trajs = trajs[-n_val:]

    eps = 1e-5

    def _concat(ts):
        out = {
            k: np.concatenate([t[k] for t in ts], axis=0)
            for k in ("observations", "actions", "terminals")
        }
        out["actions"] = np.clip(out["actions"], -1 + eps, 1 - eps)
        # valids masks out each trajectory's final state (OGBench convention),
        # so random sampling never lands on a terminal idx -- required by the
        # n_trl / NStepTRLDataset assertion `idxs != final_state_idxs`.
        out["valids"] = (1.0 - out["terminals"]).astype(np.float32)
        return out

    return _concat(train_trajs), _concat(val_trajs)


def _build_underlying_calvin_env(cameras="static_only"):
    """Construct HIQL's wrapped (old-gym) CALVIN env via a hydra compose.

    Replicates HIQL/main.py's manual construction (it does NOT use
    ``gym_env.make_env``, whose calvin branch imports via a broken ``from
    envs.calvin`` path). Returns ``ActionNormWrapper(DictWrapper(GymWrapper(
    CalvinEnv)))`` whose ``reset()`` yields ``{'ob': state(21,)}`` and whose
    ``step({'ac': action(7,)})`` returns an old-gym 4-tuple.

    ``cameras`` selects the calvin_conf camera preset. Default "static_only"
    keeps the state-based env fast; the pixel path passes "static_and_gripper"
    to instantiate both the static (200x200) and gripper (84x84) cameras,
    accessible per-frame via ``base_env.cameras[i].render()[0]``.
    """
    _ensure_hiql_on_path()
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.envs.calvin import CalvinEnv
    from src.envs.gym_env import GymWrapper, wrap_env

    conf_dir = os.path.join(_HIQL_DIR, "src", "envs", "conf")
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=conf_dir)
    overrides = ([f"calvin_conf/cameras@cameras={cameras}"]
                 if cameras != "static_only" else [])
    cfg = compose(config_name="calvin", overrides=overrides)
    from omegaconf import OmegaConf
    OmegaConf.update(cfg, "screen_size", [1024, 1024], merge=True)

    env = CalvinEnv(**cfg)
    env.max_episode_steps = cfg.max_episode_steps = 360
    env = GymWrapper(
        env=env,
        from_pixels=cfg.pixel_ob,
        from_state=cfg.state_ob,
        height=cfg.screen_size[0],
        width=cfg.screen_size[1],
        channels_first=False,
        frame_skip=cfg.action_repeat,
        return_state=False,
    )
    env = wrap_env(env, cfg)
    return env


class CalvinGymEnv(gymnasium.Env):
    """Gymnasium adapter exposing the trl eval contract over HIQL's CALVIN env.

    Observations and goals both live in the 21-d state space (full-observation
    goals; ``use_oracle_rep_goals=False``). Following the CALVIN/HIQL protocol a
    single fixed multi-task goal is used: ``info["success"]`` is True only when
    all target subtasks are solved, and the per-step ``reward`` (+1 per newly
    solved subtask) accumulates -- via the trl ``EpisodeMonitor`` -- into
    ``episode.return`` = number of subtasks solved.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, base_observation):
        self._env = _build_underlying_calvin_env()
        self._base_obs = np.asarray(base_observation, dtype=np.float32).copy()
        self._goal_obs = self._base_obs.copy()
        self._goal_obs[15:21] = _CALVIN_GOAL
        # Single combined CALVIN task (trl eval loop iterates task_infos).
        self.task_infos = [{"task_name": "calvin", "task_id": 1}]

        obs_dim = int(self._base_obs.shape[0])
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ob = self._env.reset()
        obs = np.asarray(ob["ob"], dtype=np.float32)
        info = {"goal": self._goal_obs.copy()}
        if options is not None and options.get("render_goal", False):
            try:
                # Force environment to goal state temporarily to render it!
                self._env.unwrapped.reset_to_state(self._goal_obs)
                info["goal_rendered"] = self.render()
                # Restore original state (which is obs)
                self._env.unwrapped.reset_to_state(obs)
            except Exception as e:
                print(f"Failed to render goal: {e}")
                pass
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        ob, reward, done, info = self._env.step({"ac": action})
        obs = np.asarray(ob["ob"], dtype=np.float32)
        info.pop("robot_info", None)
        info.pop("scene_info", None)
        # gymnasium 5-tuple: episode end (all tasks or time limit) -> terminated.
        return obs, float(reward), bool(done), False, info

    def render(self):
        return self._env.render(mode="rgb_array", wh=1024)

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass


def make_calvin_env(base_observation):
    """Build the CALVIN gymnasium env wrapped in trl's EpisodeMonitor."""
    from utils.evaluation import EpisodeMonitor

    return EpisodeMonitor(CalvinGymEnv(base_observation))
