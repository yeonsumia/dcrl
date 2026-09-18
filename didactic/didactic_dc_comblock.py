"""Distance-space didactic: error accumulation of TD-n vs TRL-n vs DCRL-n.

Option B from the design discussion.  All three methods learn a goal-conditioned
distance d(s,g) directly (L2 regression), NOT Q = sigmoid(logit) with a
multiplicative backup.  This deliberately departs from the shipped
implementation (dcrl_nstep.py:153 uses target = first_q * second_q under BCE)
so that what is measured is the METHOD's error accumulation -- unit gain,
bootstrap depth -- rather than the Q-space loss geometry.  gamma is absent
entirely, so error is unbounded and exponential growth is observable.

Environment: combination-lock chain (Park et al. arXiv:2506.04168 Fig 5).
States are permuted and binary-encoded so the ordering cannot be read off the
representation.  Ground truth on the forward path is exactly d*(s,g) = g - s.

NAMING: these are NOT DCRL-n / TRL-n.  In the paper's nomenclature the "-n"
suffix denotes the n-step PROPAGATION branch (uni_loss: gamma^n * Q_target,
dcrl_nstep.py:240, trl_nstep.py:138).  The arms below carry only the transitive
backup; n enters solely through GROUNDING (exact targets for h <= n, matching
the analytic mask at datasets.py:1661).  They isolate the backup mechanism:
  td       : TD-n proper -- d(s,g) <- n + d(s+n, g),      chain depth (h-n)/n
  trl      : transitive-random    -- d(s,g) <- d(s,k)+d(k,g), k ~ U(s,g)
  dcrl     : transitive-midpoint  -- d(s,g) <- d(s,w)+d(w,g), w = (s+g)//2
  dcrl+deep: transitive-midpoint with deepest(leaf)-first tree scheduling
All are grounded identically at h <= n, so no arm gets more exact supervision.
Expectile kappa>0.5 on the optimistic (shorter-distance) side for TD-n and
TRL-n; symmetric 0.5 for DCRL-n, matching dc_expectile in dcrl_nstep.py:166.

Every method gets the same architecture, the same number of gradient steps and
the same uniform (s,g) sampling, so no method can win by receiving more
effective noise-averaging -- the confound that invalidated the earlier attempt.
"""
import argparse, json, os
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax, jax.numpy as jnp, numpy as np
import flax.linen as nn
import optax


class DNet(nn.Module):
    hidden: tuple = (512, 512, 512)

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.Dense(h)(x); x = nn.LayerNorm()(x); x = nn.gelu(x)
        return nn.Dense(1)(x)[..., 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=int, default=1024)
    p.add_argument("--method", choices=["td", "trl", "dcrl"], required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--kappa", type=float, default=0.7)
    p.add_argument("--transitive_kappa", type=float, default=None,
                   help="expectile for the transitive backup ONLY; falls "
                        "back to --kappa when unset. Set 0.5 to match DCRL "
                        "symmetric transitive backup while keeping the "
                        "n-step propagation branch at --kappa.")
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tur", type=float, default=0.005)
    p.add_argument("--anchor_w", type=float, default=1.0,
                   help="Weight on an explicit exact-target anchor loss over pairs "
                        "with h ~ U[0,n], applied to EVERY batch for ALL methods. "
                        "Mirrors td_n.py:87 loss_0 (curgoal anchor on 100%% of the "
                        "batch) and distill_p_curgoal=0.2 for dcrl/trl. Without it "
                        "the only anchoring is the sampled h<=n fraction, which "
                        "decays as 64/H and makes large-H runs diverge or underfit.")
    p.add_argument("--nstep_branch", action="store_true",
                   help="Add the n-step propagation loss alongside the transitive "
                        "loss, i.e. total_loss = q_loss + uni_loss "
                        "(dcrl_nstep.py:240, trl_nstep.py:138). With this flag the "
                        "arm IS DCRL-n / TRL-n as shipped; without it, the "
                        "transitive backup in isolation.")
    p.add_argument("--schedule", choices=["uniform", "deep"], default="uniform",
                   help="deep = deepest(leaf)-first level ordering, mirroring the "
                        "n_slots tree pipeline in ConquerTRLDataset (levels stored "
                        "deepest-first, one level advanced per step). This is the "
                        "'single injection' mechanism: children converge before parents.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env_seed", type=int, default=12345)
    p.add_argument("--eval_every", type=int, default=200_000)
    p.add_argument("--output_dir", default="eval_results/dc_comblock")
    args = p.parse_args()
    H, n = args.H, args.n

    rng = np.random.default_rng(args.env_seed)
    nbits = int(np.ceil(np.log2(H)))
    perm = rng.permutation(H)
    BITS = jnp.asarray(((perm[:, None] >> np.arange(nbits)[None, :]) & 1).astype(np.float32))

    def feat(s, g):
        return jnp.concatenate([BITS[s], BITS[g]], axis=-1)

    net = DNet()
    key = jax.random.PRNGKey(args.seed)
    params = net.init(key, jnp.zeros((1, 2 * nbits)))
    tgt = params
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(args.lr)); ostate = opt.init(params)
    if args.method == "dcrl":
        kappa = 0.5
    elif args.transitive_kappa is not None:
        kappa = args.transitive_kappa   # transitive backup only
    else:
        kappa = args.kappa

    def targets(params, tgt, s, g, k_rng):
        """Bootstrap target + mask of samples that are exactly grounded."""
        h = g - s
        if args.method == "td":
            grounded = h <= n
            s2 = jnp.minimum(s + n, g)
            boot = n + net.apply(tgt, feat(s2, g))
            return jnp.where(grounded, h.astype(jnp.float32), boot), grounded
        # Ground ALL methods identically at h <= n.  DCRL-n / TRL-n take n-step
        # returns as their leaves (this is precisely why DCRL's depth is
        # log2(H/n) and not log2 H), so giving them 1-step leaves while TD-n gets
        # n-step ones would hand TD-n ~n times more exactly-supervised samples.
        grounded = h <= n
        if args.method == "dcrl":
            w = (s + g) // 2
        else:                                    # trl: uniform interior split
            u = jax.random.uniform(k_rng, s.shape)
            w = s + 1 + jnp.floor(u * jnp.maximum(h - 1, 1)).astype(jnp.int32)
            w = jnp.clip(w, s + 1, jnp.maximum(g - 1, s + 1))
        w = jnp.clip(w, s, g)
        w = jnp.where(grounded, g, w)
        # DCRL takes its LEFT factor from the ONLINE critic (stop_grad), only the
        # right factor from the EMA target -- dcrl_nstep.py:95-100. The
        # deepest-first schedule guarantees sub-problem (s,w) was updated just
        # before, and reading it through a ~200-step EMA lag would discard that,
        # which is exactly what "restoring D&C's O(log T)" refers to. TRL takes
        # BOTH factors from the target (trl_nstep.py:73,84), so it does not get
        # this and must not be given it.
        left_src = params if args.method == "dcrl" else tgt
        boot = (jax.lax.stop_gradient(net.apply(left_src, feat(s, w)))
                + net.apply(tgt, feat(w, g)))
        return jnp.where(grounded, h.astype(jnp.float32), boot), grounded

    def _wloss(y, d, grounded, kap):
        diff = jax.lax.stop_gradient(y) - d
        # kappa on the optimistic (target below current estimate) side; grounded
        # samples are exact, so they are always symmetric.
        w = jnp.where(grounded, 0.5, jnp.where(diff < 0, kap, 1.0 - kap))
        return jnp.mean(2.0 * w * diff ** 2)

    def loss_fn(params, tgt, s, g, k_rng):
        y, grounded = targets(params, tgt, s, g, k_rng)
        d = net.apply(params, feat(s, g))
        total = _wloss(y, d, grounded, kappa)
        if args.anchor_w > 0:
            ka, kb = jax.random.split(k_rng)
            ha = jax.random.randint(ka, (args.batch,), 0, n + 1)
            sa = jax.random.randint(kb, (args.batch,), 0, H - 1) % jnp.maximum(H - ha, 1)
            da = net.apply(params, feat(sa, sa + ha))
            total = total + args.anchor_w * jnp.mean((da - ha.astype(jnp.float32)) ** 2)
        if args.nstep_branch and args.method != "td":
            # uni_loss: n-step Bellman propagation, expectile 0.7 in both agents
            h = g - s
            gr2 = h <= n
            s2 = jnp.minimum(s + n, g)
            y2 = jnp.where(gr2, h.astype(jnp.float32),
                           n + net.apply(tgt, feat(s2, g)))
            total = total + _wloss(y2, d, gr2, args.kappa)
        return total

    LMAX = int(np.ceil(np.log2(max(H / max(n, 1), 2)))) + 1

    def new_roots(key, B):
        k1, k2 = jax.random.split(key)
        h = jax.random.randint(k1, (B,), 1, H)
        s0 = jax.random.randint(k2, (B,), 0, H - 1) % jnp.maximum(H - h, 1)
        depth = jnp.ceil(jnp.log2(jnp.maximum(h / n, 1.0))).astype(jnp.int32)
        return s0, s0 + h, jnp.clip(depth, 0, LMAX - 1)

    def descend(s0, g0, d, key):
        """Walk d midpoint splits down from the root along a random branch."""
        bits = jax.random.bernoulli(key, 0.5, (LMAX, s0.shape[0]))
        a, b = s0, g0
        for k in range(LMAX):
            w = (a + b) // 2
            act = (k < d) & (b - a > 1)
            a = jnp.where(act & bits[k], w, a)
            b = jnp.where(act & (~bits[k]), w, b)
        return a, b

    def step(carry, k):
        params, tgt, ostate, rs, rg, dep = carry
        k1, k2, k3, k4 = jax.random.split(k, 4)
        if args.schedule == "deep":
            # Deepest(leaf)-first within each in-flight tree, mirroring the
            # n_slots pipeline in ConquerTRLDataset: a node is trained only after
            # the level below it, so a parent bootstraps from converged children
            # (the "single injection" mechanism).  depth counts DOWN from the
            # leaf level to the root; exhausted trees are replaced.
            s, g = descend(rs, rg, dep, k1)
            # A tree holds 2^d nodes at depth d, and the real pipeline emits ALL
            # of a level's triplets per step.  Emitting one node per tree per
            # level would sample levels uniformly and starve the leaves (where
            # the grounding is), so advance out of depth d only with prob 2^-d:
            # expected residence ~2^d steps, matching the node counts.
            adv = jax.random.uniform(k4, dep.shape) < jnp.exp2(-dep.astype(jnp.float32))
            dep2 = jnp.where(adv, dep - 1, dep)
            ns, ng, nd = new_roots(k2, args.batch)
            exhausted = dep2 < 0
            rs = jnp.where(exhausted, ns, rs)
            rg = jnp.where(exhausted, ng, rg)
            dep = jnp.where(exhausted, nd, dep2)
        else:
            s = jax.random.randint(k1, (args.batch,), 0, H - 1)
            g = s + 1 + jax.random.randint(k2, (args.batch,), 0, H - 1 - s)
        l, gr = jax.value_and_grad(loss_fn)(params, tgt, s, g, k3)
        upd, ostate = opt.update(gr, ostate)
        params = optax.apply_updates(params, upd)
        tgt = jax.tree_util.tree_map(lambda a_, o: (1 - args.tur) * a_ + args.tur * o, tgt, params)
        return (params, tgt, ostate, rs, rg, dep), l

    @partial(jax.jit, static_argnums=(3,))
    def run(params, tgt, ostate, ksteps, key, tstart):
        return jax.lax.scan(step, (params, tgt, ostate) + tstart, jax.random.split(key, ksteps))

    # evaluation grid: all (s,g) with g-s in a log-spaced set of horizons
    hs = sorted(set(int(x) for x in np.unique(np.round(np.geomspace(1, H - 1, 40)))))
    ev_s, ev_g, ev_h = [], [], []
    for hh in hs:
        ss = np.arange(0, H - hh, max(1, (H - hh) // 128))
        ev_s.append(ss); ev_g.append(ss + hh); ev_h.append(np.full(len(ss), hh))
    ev_s = jnp.asarray(np.concatenate(ev_s)); ev_g = jnp.asarray(np.concatenate(ev_g))
    ev_h = np.concatenate(ev_h)

    @jax.jit
    def predict(params):
        return net.apply(params, feat(ev_s, ev_g))

    key, kr = jax.random.split(key)
    R0, R1, R2 = new_roots(kr, args.batch)
    losses = []
    done = 0
    while done < args.steps:
        ks = min(args.eval_every, args.steps - done)
        key, k = jax.random.split(key)
        (params, tgt, ostate, R0, R1, R2), ls = run(params, tgt, ostate, ks, k, (R0, R1, R2))
        losses.append(np.asarray(ls)); done += ks
        err = np.abs(np.asarray(predict(params)) - ev_h)
        print(f"step {done:>9} loss {losses[-1].mean():.4f} MAE {err.mean():.3f} "
              f"MAE@h>{H//2} {err[ev_h > H//2].mean():.3f}", flush=True)

    err = np.abs(np.asarray(predict(params)) - ev_h)
    by_h = {int(hh): float(err[ev_h == hh].mean()) for hh in hs}
    res = dict(H=H, method=args.method, n=n, seed=args.seed, kappa=kappa, nstep_kappa=args.kappa, transitive_kappa=args.transitive_kappa,
               schedule=args.schedule, nstep_branch=bool(args.nstep_branch),
               anchor_w=args.anchor_w,
               td_loss=float(np.concatenate(losses)[-200_000:].mean()),
               mae=float(err.mean()), error_by_horizon=by_h)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / f"dc-H{H}-{args.method}-{args.schedule}{'-nb' if args.nstep_branch else ''}{'-tk'+str(args.transitive_kappa) if args.transitive_kappa is not None else ''}-n{n}-s{args.seed}.json").write_text(json.dumps(res) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "error_by_horizon"}, indent=2))


if __name__ == "__main__":
    main()
