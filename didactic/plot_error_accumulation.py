"""Plot mean long-range Q-error vs horizon for TD-n / TRL-n / DCRL-n.

Reproduces the error-accumulation figure. Reads the JSON files written by
`didactic_dc_comblock.py` and, for each (method, H), reports

    rawerr = mean over evaluation horizons k >= H/2 of |d_hat - d*|

i.e. the mean absolute value error restricted to the LONG-RANGE half of the
horizon range -- which is where the compounding shows up. Curves are mean +/-
std over seeds.

Usage
-----
    python plot_error_accumulation.py --results_dir eval_results/dc_comblock \
        --out error_accumulation.pdf
"""
import argparse
import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# method key -> (label, line color, fill color)
STYLES = collections.OrderedDict([
    ("td",   ("TD-n",   "#8a8a8a", "#e8e8e8")),
    ("trl",  ("TRL-n",  "#2f6fbb", "#dbe7f6")),
    ("dcrl", ("DCRL-n", "#c1352b", "#f7dedb")),
])


def raw_error(d):
    """Mean |error| over the long-range half of the evaluated horizons."""
    by_h = d["error_by_horizon"]
    ks = sorted(int(k) for k in by_h)
    half = d["H"] // 2
    vals = [by_h[str(k)] for k in ks if k >= half]
    return float(np.mean(vals))


def method_key(d, nstep_branch=False):
    """Map a result record onto one of the three plotted arms, or None.

    Selection is STRICT: the three arms differ only in the backup, so records
    from other schedule / branch settings must not be averaged in. In
    particular `dcrl` is the *recursive* (deepest-first) schedule -- pooling it
    with `--schedule=uniform` runs mixes in a different method entirely.
    """
    if bool(d.get("nstep_branch", False)) != nstep_branch:
        return None
    if d["method"] == "td":
        return "td"
    if d["method"] == "trl" and d.get("schedule") == "uniform":
        return "trl"
    if d["method"] == "dcrl" and d.get("schedule") == "deep":
        return "dcrl"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="eval_results/dc_comblock")
    ap.add_argument("--out", default="error_accumulation.pdf")
    ap.add_argument("--usetex", action="store_true",
                    help="render with LaTeX (needs a working latex install)")
    ap.add_argument("--nstep_branch", action="store_true",
                    help="plot the arms that additionally carry the n-step "
                         "propagation branch (--nstep_branch runs)")
    args = ap.parse_args()

    if args.usetex:
        plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

    # (method, H) -> [rawerr per seed]
    R = collections.defaultdict(list)
    files = sorted(glob.glob(os.path.join(args.results_dir, "*.json")))
    if not files:
        raise SystemExit(f"no result JSONs in {args.results_dir}")
    for f in files:
        d = json.loads(open(f).read())
        k = method_key(d, nstep_branch=args.nstep_branch)
        if k is None:
            continue
        R[(k, d["H"])].append(raw_error(d))

    Hs = sorted({H for (_, H) in R})
    print(f"{'method':8} " + " ".join(f"H={H:<6}" for H in Hs))
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    for key, (label, ec, fc) in STYLES.items():
        if not all((key, H) in R for H in Hs):
            print(f"  [skip {label}: missing some H]")
            continue
        mean = np.array([np.mean(R[(key, H)]) for H in Hs])
        std = np.array([np.std(R[(key, H)]) for H in Hs])
        ax.fill_between(Hs, mean - std, mean + std, color=fc, lw=0)
        ax.plot(Hs, mean, color=ec, lw=2.0, marker="o", ms=4, label=label)
        print(f"{label:8} " + " ".join(f"{m:<8.2f}" for m in mean))

    ax.set_xscale("log", base=2)
    ax.set_xticks(Hs)
    ax.set_xticklabels([str(H) for H in Hs])
    ax.set_xlabel("Horizon $H$")
    ax.set_ylabel("Mean long-range $Q$ error")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
