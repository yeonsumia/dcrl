Recursive Value Learning for Long-Horizon Offline Goal-Conditioned RL
=====================================================================

<table width="100%">
<tr><td align="center">
  <img src="./assets/dcrl_teaser.gif" width="100%">
  <div><em><strong>DCRL</strong> learns short trajectory segments first, then composes them into longer-horizon values.</em></div>
</td></tr>
</table>


> **Recursive Value Learning for Long-Horizon Offline Goal-Conditioned RL**<br>
> [Hyeonseong Jeon](https://github.com/yeonsumia)<sup>1</sup>, [Youngwoon Lee](https://youngwoon.github.io)<sup>2</sup><br>
> <sup>1</sup>Yonsei University, <sup>2</sup>Seoul National University<br>
> **[Project page](https://yeonsumia.github.io/dcrl) / [arXiv](https://arxiv.org/abs/2609.02237) / [BibTeX](#citation)**

---

## Overview

Implementation of **DCRL**, a goal-conditioned value-learning method that
augments *n*-step value propagation with a **recursive, divide-and-conquer
objective**:
a long-horizon value is composed from two half-horizon values,

```
Q(i, j)  <-  Q(i, k) * Q(k, j)          k = midpoint(i, j)
```

recursively, down to adjacent-state base cases that are grounded exactly at
`gamma^offset`. Because every value is assembled from *shorter* values that were
themselves already backed up, the worst-case **bootstrap depth** is `O(log(H / n))`
instead of the `O(H / n)` of flat *n*-step propagation. This shorter dependency
structure empirically corresponds to much slower error accumulation over the
horizon.

The DCRL implementation is at [`agents/dcrl_nstep.py`](agents/dcrl_nstep.py), and the
recursion schedule lives in `ConquerTRLDataset` in
[`utils/datasets.py`](utils/datasets.py).

---

## Installation

Python 3.9+ and JAX. Main dependencies are `jax >= 0.4.26`, `ogbench == 1.2.0`,
`gymnasium == 0.29.1`.

```bash
pip install -r requirements.txt
```

---

## Quick start

```bash
# Standard-horizon OGBench (Fig 7), 1M steps
bash scripts/train_ogbench.sh antmaze-large 1 dcrl

# Long-horizon OGBench, i.e. Table 1 (needs the 1B/100M datasets, see below)
bash scripts/train_ogbench_longhorizon.sh humanoidmaze-giant 1 dcrl

# CALVIN state / pixel (Fig 8)
bash scripts/train_calvin_state.sh 1 dcrl
bash scripts/train_calvin_pixel.sh 1 dcrl
```

Every script takes an optional trailing `method` argument, so the same wrapper
runs DCRL and its baselines with the paper's per-task hyperparameters spelled
out. Each script doubles as documentation of the exact configuration.

## Reproducing the main results

The result subsets implemented in this repository map to the scripts below;
sweep over the specified seeds and aggregate as described after the table.

| Paper item | Script | Methods (`method` arg) |
|---|---|---|
| **Table 1** — 5 hardest long-horizon tasks | `scripts/train_ogbench_longhorizon.sh <task> <seed> <method>` | `dcrl`, `td_n`, `td`, `trl`, `iql` |
| **Fig 7 (left)** — standard state OGBench | `scripts/train_ogbench.sh <env> <seed> <method>` | `dcrl`, `td_n`, `trl` |
| **Table 16** — pixel OGBench | `scripts/train_ogbench_pixel.sh` and `scripts/eval_ogbench_pixel.sh` | `dcrl`, `trl`, `gcfbc` (proposal actor) |
| **Fig 8** — CALVIN state / pixel | `scripts/train_calvin_state.sh <seed> <method>` / `train_calvin_pixel.sh` | state: `dcrl`,`td_n`,`trl`; pixel: `dcrl`,`td_n` |
| **Fig 9 (right)** — error accumulation | `didactic/run_error_accumulation.sh` | `td`, `trl`, `dcrl` (built in) |

For the reported aggregates, use four seeds for Table 1 and Figure 7, eight
seeds for state CALVIN, and four seeds for pixel CALVIN. Table 1 and state
Figure 7 average the 800k, 900k, and 1M checkpoints; pixel Figure 7 averages
the 300k, 400k, and 500k checkpoints. CALVIN uses the final 500k (state) or
200k (pixel) checkpoint.

`<task>` for Table 1 is one of `humanoidmaze-giant`, `puzzle-4x5`, `puzzle-4x6`,
`cube-quadruple`, `cube-octuple`. Hierarchical baselines (**HIQL**, **SHARSA**
in Table 1 / Fig 8) live in a separate codebase — see *Hierarchical baselines*
below.

## Large-scale datasets (Table 1)

The five long-horizon tasks use the **1B** (and one **100M**) OGBench datasets
from [horizon-reduction](https://github.com/seohongpark/horizon-reduction). They
are not bundled with `pip install ogbench`.

**Download the 100M datasets** (1/10 size, enough to reproduce the trends):

```bash
for ds in cube-octuple-play puzzle-4x5-play puzzle-4x6-play humanoidmaze-giant-navigate; do
  wget -r -np -nH --cut-dirs=2 -A "*.npz" \
    https://rail.eecs.berkeley.edu/datasets/ogbench/${ds}-100m-v0/
done
# cube-quadruple-play uses the 100M dataset directly (Table 1).
```

Each is 1000 length-1000 trajectories (humanoidmaze-giant: 25×1000 length-4000).
Point OGBench at the download directory via `OGBENCH_DATASET_DIR`, or pass
`--dataset_dir`.

**Generate the full 1B datasets** (≈1000–1500 CPU-hours, 279–551 GB each) by
cloning OGBench and running its generators, exactly as horizon-reduction
documents:

```bash
git clone https://github.com/seohongpark/ogbench.git && cd ogbench
# cube-octuple / puzzle-4x5 / puzzle-4x6: generate_manipspace.py, i=0..999,
#   1000 episodes of 1001-step trajectories per shard.
# humanoidmaze-giant: download expert policies, set PYTHONPATH to impls/, then
#   generate_locomaze.py, 250 shards of 1000 episodes of 4001-step trajectories.
```

See the horizon-reduction README for the exact per-environment generator
commands and expert-policy links.

---

## The DCRL flags

All DCRL-specific options are under `--agent.` (agent) and `--agent.dataset.`
(recursion schedule). The ones that define the method:

### Recursion schedule (`--agent.dataset.*`)

| Flag | Default | Meaning |
|---|---|---|
| `n_slots` | `128` | **Number of parallel recursion trees** held in flight. Each slot owns one `(i, j)` problem and emits one tree level per gradient step. Larger = more diverse horizons per batch; costs CPU-side tree bookkeeping, not GPU. The paper uses `128` for state-based experiments and `64` for pixel-based experiments. |
| `distill_n_step` | `1` | **Propagation horizon `n`.** Two roles: (i) the independent *n*-step Bellman branch backs up `gamma^n * Q_target(s_{i+n})`; (ii) segments with offset `<= n` are treated as base cases and grounded analytically at `gamma^offset`. The paper uses `100` for humanoidmaze-giant and puzzle-4x5/4x6, and `25` for cube tasks, standard OGBench, and CALVIN. |
| `slot_split_rule` | `midpoint` | Where a node splits. `midpoint` = bisect (the method). `max` = argmax over `slot_max_m` critic-scored candidates (the overestimation ablation). |
| `slot_stop_len` | `0` | Recursion stops below this segment length; `0` resolves to `backup_chunk_size + 1 = 2`, i.e. recurse all the way to adjacent pairs so the exact `gamma^1` grounding is reached. |
| `emit_order` | `deep_first` | `deep_first` = children before parents (**short segments first**, then compose them into long ones — the method). `shallow_first` = parents first (the reverse-schedule ablation). |
| `precompute_schedule` | `False` | `True` builds the tree schedule in batches of `schedule_len` (cheaper per step, required by `slot_split_rule=max`); `False` builds trees live. |
| `schedule_len` | `1000` | Number of steps per precomputed schedule block. |
| `include_base_cases` | `False` | Whether base-case triplets are emitted into the pipeline loss. The paper uses `False`; base cases are instead grounded analytically by the propagation branch. |

### Backup / losses (`--agent.*`)

| Flag | Default | Meaning |
|---|---|---|
| `dc_expectile` | `0.5` | Expectile for the **transitive (divide-and-conquer) backup**. `0.5` is symmetric — the composition is an equality constraint, not a max, so no optimism is injected. |
| `expectile` | `0.7` | Expectile for the ***n*-step propagation branch** (standard IQL-style optimism). |
| `nstep_loss_weight` | `1.0` | Weight on the independent *n*-step branch. `0.0` disables it entirely (the "w/o n-step propagation" ablation); the branch is then skipped at trace time, so it also costs nothing. |
| `first_factor_source` | `online` | Network providing `Q(i,k)` in the product. `online` reads the live critic. |
| `second_factor_source` | `target` | Network providing `Q(k,j)`. `target` = EMA target net (keeps the composition stable). |
| `ensemble_op` | `min` | Ensemble aggregation (`min` / `mean`). |
| `encoder` | `None` | Visual encoder for pixel inputs. Use `impala_static` for pixel CALVIN and `impala` for visual OGBench; trained from scratch with the agent. State tasks leave this unset. |

### Policy extraction

`--agent.pe_type` selects `rpg` (DDPG+BC, weight `--agent.rpg.alpha`) or `frs`
(flow rejection sampling; `--agent.rpg.alpha` is ignored). Standard state
OGBench uses `rpg` with a per-environment alpha; the long-horizon experiments
primarily use `frs` (see `scripts/train_ogbench_longhorizon.sh`); CALVIN uses
`frs`.

---

## Environments

### OGBench (1M steps)

Standard state-based tasks with oracle goal representations
(`--agent.use_oracle_rep_goals=True`). `scripts/train_ogbench.sh` covers the 10
tasks in the paper with their tuned `rpg.alpha` and discount.

### Pixel-based OGBench (Table 16)

Train the DCRL or TRL critic and a separate goal-conditioned flow BC (GCFBC)
actor for each environment and seed. At evaluation, GCFBC proposes eight
actions and the critic selects the highest-scoring one.

```bash
export WANDB_MODE=disabled  # Optional. Local checkpoints are still saved.
for method in dcrl trl gcfbc; do
  bash scripts/train_ogbench_pixel.sh visual-cube-single 1 "$method"
done
bash scripts/eval_ogbench_pixel.sh visual-cube-single 1 dcrl
bash scripts/eval_ogbench_pixel.sh visual-cube-single 1 trl
```

Run seed indices 1–4. The evaluation launcher selects the checkpoints and
pairs each critic with the GCFBC checkpoint at the same seed and step. The
evaluator reports task success rates from 50 episodes per task. For the TRL
column, take the mean and population standard deviation of the pooled N=8
results.

The training launcher lists the settings for all ten environments. The saved
pixel critic runs train with `min(Q1, Q2)` and discount 0.99, except for
visual-antmaze-giant, which uses 0.995. TRL uses `chunk_size=1`, `lam=0`, and
uniform future value goals from the same trajectory. DCRL uses a 25-step
propagation horizon and 64 slots.

**TRL evaluation.** The archived evaluator used `mean(Q1, Q2)` to rank the
GCFBC proposals. The `min` in the training run names refers to the target
reduction used in training. The launcher preserves the historical candidate
sweep before N=8 because the earlier counts consume evaluation RNG draws.

For a custom checkpoint sweep, call `eval_rerank_pixel.py` directly with
`--restore_epochs`, `--num_samples`, and an optional `--ensemble_op`.

### CALVIN (state, 500k steps / pixel, 200k steps)

Both CALVIN variants need the simulator and dataset from a
[HIQL](https://github.com/seohongpark/HIQL) checkout, since CALVIN is not part of
OGBench:

```
<parent>/
├── HIQL/                     # CALVIN env + configs + data
│   ├── src/envs/calvin.py
│   ├── src/envs/conf/
│   └── data/calvin.gz
└── dcrl/                     # this repo
```

`envs/calvin_utils.py` finds `HIQL/` as a sibling directory by default; override
with `CALVIN_HIQL_DIR`. Pixel CALVIN additionally needs pre-rendered image shards
(the dataset ships states, not frames); point `CALVIN_DATA_DIR` at the directory
holding `calvin_pixel_shards/`, `calvin_pixel_goal.npz`, `calvin_pixel_meta.npz`.
The first pixel run builds an mmap cache (`CALVIN_PIXEL_CACHE`) so later runs
start in seconds instead of re-decoding ~120GB of frames.

**Simulator + extra dependencies.** CALVIN is a PyBullet sim not covered by
`requirements.txt`. Install the `calvin_env` that ships with the HIQL checkout —
**use HIQL's fork**, whose `PlayTableSimEnv.render(mode, wh)` supports the render
resolution the eval loop requests (the upstream `calvin_env.render(mode)` raises
`TypeError: unexpected keyword 'wh'`):

```bash
pip install -e HIQL/calvin/calvin_env --no-deps
pip install gym==0.26.2 opencv-python numpy-quaternion hydra-core omegaconf gitpython pybullet
```

**Pixel cache on a network filesystem.** The mmap cache is ~56GB and pixel
training random-reads a batch of rows per step. From a network FS (Lustre/NFS)
that is ~100+ s/step; stage the cache to node-local or RAM-backed storage first
and point `CALVIN_PIXEL_CACHE` at it (~700x faster, restoring ~5 it/s):

```bash
STAGE=/dev/shm/calvin_cache; mkdir -p "$STAGE"
cp "$CALVIN_DATA_DIR"/calvin_pixel_cache/* "$STAGE"/
export CALVIN_PIXEL_CACHE="$STAGE"
```

| | `--env_name` | steps | batch | encoder |
|---|---|---|---|---|
| state | `calvin` | 500k | 1024 | — |
| pixel | `calvin_pixel` | 200k | 256 | `impala_static` |

---

## Reproducing the error-accumulation figure

The central claim — that DCRL's `O(log(H / n))` bootstrap depth (vs `O(H / n)` for
flat *n*-step propagation) empirically yields much slower error accumulation over
the horizon — is isolated in a didactic combination-lock chain, where the
ground-truth distance is known exactly (`d*(s,g) = g - s`) so the *value error
itself* is measurable.
All three arms share architecture, gradient budget, and grounding; they differ
in their **backup mechanism and sampling schedule**:

| arm | backup |
|---|---|
| `td` | `d(s,g) <- n + d(s+n, g)` — chain of depth `(H-n)/n` |
| `trl` | `d(s,g) <- d(s,k) + d(k,g)`, `k ~ U(s,g)` — transitive, random subgoal |
| `dcrl` | `d(s,g) <- d(s,w) + d(w,g)`, `w = midpoint` — transitive, recursive schedule |

```bash
cd didactic
bash run_error_accumulation.sh                       # 3 methods x 7 horizons x 3 seeds
python plot_error_accumulation.py \
    --results_dir eval_results/dc_comblock \
    --out error_accumulation.pdf
```

The plot reports, per horizon `H`, the mean absolute value error over the
**long-range half** of the evaluated horizons (`k >= H/2`), averaged over seeds
with a +/-1 std band. Reference numbers from the paper's sweep:

| H | TD-n | TRL-n | DCRL-n |
|---|---|---|---|
| 512 | 0.23 | 0.44 | 0.19 |
| 1024 | 1.85 | 4.48 | 0.81 |
| 2048 | 12.07 | 40.00 | **3.01** |

Arm selection in the plotting script is deliberately strict (`dcrl` means the
recursive deepest-first schedule, not `--schedule=uniform`), so ablation runs
sharing an output directory are never averaged into the main curves.

---

## Repository layout

```
main.py                       training entry point
agents/
  dcrl_nstep.py               DCRL  (ours)
  trl_nstep.py, td_n.py       TRL-n / TD-n value-learning baselines
  trl.py, crl.py, qrl.py,     baselines from the TRL codebase
  gciql.py, gcfbc.py
utils/
  datasets.py                 GCDataset + ConquerTRLDataset (the recursion schedule)
  networks.py, encoders.py, evaluation.py, flax_utils.py, log_utils.py
envs/
  env_utils.py                OGBench + CALVIN dispatch
  calvin_utils.py             state CALVIN
  calvin_pixel_utils.py       pixel CALVIN (128px static + proprio)
didactic/
  didactic_dc_comblock.py     combination-lock error-accumulation study
  run_error_accumulation.sh   full sweep
  plot_error_accumulation.py  figure
scripts/
  train_ogbench.sh              Fig 7  standard state OGBench (dcrl/td_n/trl)
  train_ogbench_longhorizon.sh  Table 1  five long-horizon tasks (+ td/iql)
  train_calvin_state.sh         Fig 8  state CALVIN (dcrl/td_n/trl)
  train_calvin_pixel.sh         Fig 8  pixel CALVIN (dcrl/td_n)
```

## Hierarchical baselines

The hierarchical baselines in Table 1 and Fig 8 — **HIQL**, **SHARSA** (and
POR) — are not implemented here; they were run from their own codebases, which
also host the large datasets:

- HIQL / SHARSA: [horizon-reduction](https://github.com/seohongpark/horizon-reduction)
  (`agents/hiql.py`, `agents/dsharsa.py`)
- HIQL (original): [HIQL](https://github.com/seohongpark/HIQL)

This repository implements the flat value-learning methods (DCRL, TRL, TD-n, TD,
IQL); use the above to reproduce the hierarchical columns.

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{jeon2026recursive,
  title   = {Recursive Value Learning for Long-Horizon Offline Goal-Conditioned RL},
  author  = {Jeon, Hyeonseong and Lee, Youngwoon},
  journal = {arXiv preprint arXiv:2609.02237},
  year    = {2026}
}
```

## Acknowledgement

This codebase is built upon [trl](https://github.com/aoberai/trl).
