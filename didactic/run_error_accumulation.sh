#!/bin/bash
# Reproduce the error-accumulation study: mean long-range Q-error vs horizon
# for TD-n / TRL-n / DCRL-n on the combination-lock chain.
#
#   3 methods x 7 horizons x 3 seeds = 63 runs (each ~10 min on one GPU).
#
# Usage:
#   bash run_error_accumulation.sh                 # run everything serially
#   OUT=my_results bash run_error_accumulation.sh  # custom output dir
#
# Then plot:
#   python plot_error_accumulation.py --results_dir eval_results/dc_comblock
set -eo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-eval_results/dc_comblock}
STEPS=${STEPS:-5000000}
N=${N:-64}
HS=${HS:-"256 384 512 768 1024 1536 2048"}
SEEDS=${SEEDS:-"0 1 2"}

for H in $HS; do
  for S in $SEEDS; do
    # TD-n: d(s,g) <- n + d(s+n, g)
    python didactic_dc_comblock.py --H=$H --method=td   --n=$N --seed=$S \
      --steps=$STEPS --eval_every=1000000 --output_dir=$OUT
    # TRL-n: transitive backup at a RANDOM subgoal
    python didactic_dc_comblock.py --H=$H --method=trl  --schedule=uniform --n=$N --seed=$S \
      --steps=$STEPS --eval_every=1000000 --output_dir=$OUT
    # DCRL-n: transitive backup at the MIDPOINT, recursive (deepest-first) schedule
    python didactic_dc_comblock.py --H=$H --method=dcrl --schedule=deep    --n=$N --seed=$S \
      --steps=$STEPS --eval_every=1000000 --output_dir=$OUT
  done
done

echo "done -> $OUT"
