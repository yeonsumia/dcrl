"""Pixel CALVIN (STATIC-only, 128px): previous single-camera setup at higher
resolution (no wrist). Reuses the DUAL shards' `static` channel (128x128) so no
re-render is needed. Obs/goal are FLAT float16 [ static(128*128*3, 0..255) |
proprio(15, std) ]. Encoder: utils/encoders.py:ImpalaStaticGCEncoder
(``--agent.encoder=impala_static``), trained from scratch with the agent.
"""
import os, sys, glob, gzip, pickle
import numpy as np
import cv2
import gymnasium
from gymnasium import spaces

# CALVIN simulator + data live in the HIQL checkout. Point CALVIN_HIQL_DIR at it
# (defaults to the sibling `HIQL/` next to this repo); CALVIN_DATA_DIR overrides
# where the rendered pixel shards / goal / meta files are read from.
_HIQL = os.environ.get(
    "CALVIN_HIQL_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "HIQL")),
)
_DATA = os.environ.get("CALVIN_DATA_DIR", os.path.join(_HIQL, "data"))
_SHARDS = os.path.join(_DATA, "calvin_pixel_shards")
_GZ = os.path.join(_DATA, "calvin.gz")
_GOAL = os.path.join(_DATA, "calvin_pixel_goal.npz")
_META = os.path.join(_DATA, "calvin_pixel_meta.npz")
_SR = 128
_S_FLAT = _SR * _SR * 3
_PROPRIO = 15
_OBS_DIM = _S_FLAT + _PROPRIO
_DTYPE = np.float16


def _proprio_trajs_from_gz():
    data = pickle.load(gzip.open(_GZ, "rb"))
    usable = [d for d in data
              if len(d["obs"]) >= len(d["dones"]) and (len(d["obs"]) - 1) > 0]
    goal_proprio = np.asarray(usable[0]["obs"][0], np.float32)[:15]
    return [np.asarray(d["obs"], np.float32)[:-1, :15] for d in usable], goal_proprio


_CACHE_DIR = os.environ.get(
    "CALVIN_PIXEL_CACHE", os.path.join(_DATA, "calvin_pixel_cache"))


def _cache_paths(split):
    return {k: os.path.join(_CACHE_DIR, f"{split}_{k}.npy")
            for k in ("observations", "actions", "terminals", "valids")}


def _load_cached(val_frac):
    """Return (train, val) memory-mapped from the .npy cache, or None.

    Every job currently rebuilds the ~120GB observation array from 24 pickles:
    unpickle -> reshape/astype -> np.concatenate.  That is single-threaded and
    memory-bandwidth bound, costs 30-120 min per job, and transiently needs ~2x
    the array (source list + destination) -- which is what OOM-killed the first
    actor-reg sweep and stalled the eval arrays on node100.

    With the cache, arrays are mmap'd: startup is seconds, resident memory is
    near zero (pages fault in on demand), and concurrent jobs share the page
    cache instead of each holding a private copy.

    Guarded by a manifest recording val_frac and shapes, so a stale or
    mismatched cache is ignored rather than silently used.
    """
    man = os.path.join(_CACHE_DIR, "manifest.npz")
    if not os.path.isfile(man):
        return None
    try:
        m = np.load(man, allow_pickle=True)
        if float(m["val_frac"]) != float(val_frac):
            return None
        out = []
        for split in ("train", "val"):
            d = {}
            for k, p in _cache_paths(split).items():
                if not os.path.isfile(p):
                    return None
                d[k] = np.load(p, mmap_mode="r")
            if d["observations"].shape[0] != int(m[f"{split}_n"]):
                return None
            out.append(d)
        print(f"[calvin_pixel] using mmap cache at {_CACHE_DIR} "
              f"(train={out[0]['observations'].shape}, val={out[1]['observations'].shape})",
              flush=True)
        return tuple(out)
    except Exception as e:      # corrupt/partial cache -> fall back to rebuild
        print(f"[calvin_pixel] cache unusable ({e}); rebuilding", flush=True)
        return None


def build_calvin_pixel_cache(shards_dir=_SHARDS, val_frac=0.05):
    """Build the .npy cache once. Safe to run while other jobs are training."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    train, val = load_calvin_pixel_dataset(shards_dir, val_frac, _use_cache=False)
    meta = {"val_frac": np.float64(val_frac)}
    for split, d in (("train", train), ("val", val)):
        for k, p in _cache_paths(split).items():
            # np.save appends .npy unless the name already ends in it
            tmp = p + ".tmp.npy"
            np.save(tmp, np.ascontiguousarray(d[k]))
            os.replace(tmp, p)          # atomic: never expose a partial file
        meta[f"{split}_n"] = np.int64(d["observations"].shape[0])
    np.savez(os.path.join(_CACHE_DIR, "manifest.npz"), **meta)
    print(f"[calvin_pixel] cache written to {_CACHE_DIR}", flush=True)
    return train, val


def load_calvin_pixel_dataset(shards_dir=_SHARDS, val_frac=0.05, _use_cache=True):
    if _use_cache:
        cached = _load_cached(val_frac)
        if cached is not None:
            return cached
    files = sorted(glob.glob(os.path.join(shards_dir, "shard_*.pkl")))
    if not files:
        raise FileNotFoundError(f"no dual shards in {shards_dir}")
    img_trajs = []
    for f in files:
        img_trajs.extend(pickle.load(open(f, "rb")))
    proprio_trajs, goal_proprio = _proprio_trajs_from_gz()
    assert len(img_trajs) == len(proprio_trajs), (len(img_trajs), len(proprio_trajs))

    n_val = max(1, int(len(img_trajs) * val_frac))
    n_train = len(img_trajs) - n_val

    train_prop = np.concatenate([proprio_trajs[i] for i in range(n_train)], 0)
    p_mean = train_prop.mean(0).astype(np.float32)
    p_std = (train_prop.std(0) + 1e-5).astype(np.float32)
    np.savez(_META, proprio_mean=p_mean, proprio_std=p_std, goal_proprio=goal_proprio)

    eps = 1e-5

    def build(idxs):
        obs_list, act_list, term_list = [], [], []
        for i in idxs:
            it, pt = img_trajs[i], proprio_trajs[i]
            T = it["static"].shape[0]
            assert T == pt.shape[0], (i, T, pt.shape)
            s = it["static"].reshape(T, -1).astype(_DTYPE)     # static 128, 0..255
            prop = ((pt - p_mean) / p_std).astype(_DTYPE)
            obs_list.append(np.concatenate([s, prop], axis=1))
            act_list.append(np.clip(it["actions"], -1 + eps, 1 - eps).astype(np.float32))
            term_list.append(it["terminals"].astype(np.float32))
        obs = np.concatenate(obs_list, 0)
        out = dict(
            observations=obs,
            actions=np.concatenate(act_list, 0),
            terminals=np.concatenate(term_list, 0),
        )
        out["valids"] = (1.0 - out["terminals"]).astype(np.float32)
        return out

    train = build(range(n_train))
    val = build(range(n_train, len(img_trajs)))
    return train, val


def _goal_flat():
    meta = np.load(_META)
    p_mean, p_std, g_prop = meta["proprio_mean"], meta["proprio_std"], meta["goal_proprio"]
    s = np.load(_GOAL)["static"].reshape(-1).astype(_DTYPE)   # 0..255
    prop = ((g_prop - p_mean) / p_std).astype(_DTYPE)
    return np.concatenate([s, prop], axis=0)


def _base_calvin_env(env):
    e = env
    for _ in range(12):
        if hasattr(e, "cameras"):
            return e
        e = getattr(e, "env", None) or getattr(e, "_env", None)
        if e is None:
            break
    raise RuntimeError("could not find .cameras on the CALVIN env chain")


class CalvinPixelGymEnv(gymnasium.Env):
    """Visual CALVIN (static-only 128): obs = flat [static-128 | proprio(15, std)] fp16."""

    def __init__(self):
        from envs.calvin_utils import _build_underlying_calvin_env
        self._env = _build_underlying_calvin_env(cameras="static_and_gripper")
        self._base = _base_calvin_env(self._env)
        self._cams = {c.name: c for c in self._base.cameras}
        assert "static" in self._cams, list(self._cams)
        self.task_infos = [{"task_name": "calvin", "task_id": 1}]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(_OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        meta = np.load(_META)
        self._p_mean, self._p_std = meta["proprio_mean"], meta["proprio_std"]
        self._goal = _goal_flat()

    def _flat(self, state):
        s = np.asarray(self._cams["static"].render()[0], dtype=np.uint8)  # 200x200x3
        if s.shape[0] != _SR:
            s = cv2.resize(s, (_SR, _SR), interpolation=cv2.INTER_AREA)
        prop = ((np.asarray(state, np.float32)[:15] - self._p_mean) / self._p_std)
        return np.concatenate([s.reshape(-1), prop], axis=0).astype(_DTYPE)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ob = self._env.reset()
        state = np.asarray(ob["ob"], np.float32)
        info = {"goal": self._goal.copy()}
        if options is not None and options.get("render_goal", False):
            info["goal_rendered"] = self.render()
        return self._flat(state), info

    def step(self, action):
        ob, reward, done, info = self._env.step({"ac": np.asarray(action, np.float32)})
        state = np.asarray(ob["ob"], np.float32)
        info.pop("robot_info", None); info.pop("scene_info", None)
        return self._flat(state), float(reward), bool(done), False, info

    def render(self):
        return np.asarray(self._cams["static"].render()[0], dtype=np.uint8)

    def close(self):
        try: self._env.close()
        except Exception: pass


def make_calvin_pixel_env():
    from utils.evaluation import EpisodeMonitor
    return EpisodeMonitor(CalvinPixelGymEnv())
