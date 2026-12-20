#!/bin/bash
# Table 16: rejection-sampling evaluation on pixel-based OGBench.
#
#   bash scripts/eval_ogbench_pixel.sh <env-key> <seed> [method]
#   e.g. bash scripts/eval_ogbench_pixel.sh visual-cube-single 1 dcrl
#
#   method : dcrl (default) | trl
#
# Run after training both the critic (<method>) and the GCFBC actor for the same
# env and seed with scripts/train_ogbench_pixel.sh. The GCFBC actor proposes
# N=8 actions for the reported scores, with 50 episodes per task. The TRL
# launcher uses the archived mean-Q ranking and exact seed/checkpoint sweeps.
set -eo pipefail
cd "$(dirname "$0")/.."

ENV=${1:-visual-cube-single}
SEED=${2:-1}
METHOD=${3:-dcrl}
case "$SEED" in
  1|2|3|4) RNG_SEED=$((SEED * 100001)) ;;
  *) RNG_SEED=$SEED ;;
esac
case "$METHOD" in
  dcrl) EVAL_OPTIONS=(--restore_epochs=300000,400000,500000 --num_samples=8 --eval_episodes=50) ;;
  trl) EVAL_OPTIONS=(--table16_trl) ;;
  *) echo "unknown critic method '$METHOD'" >&2; exit 1 ;;
esac

case "$ENV" in
  visual-cube-single)    ENV_NAME=visual-cube-single-play-v0 ;;
  visual-cube-double)    ENV_NAME=visual-cube-double-play-v0 ;;
  visual-cube-triple)    ENV_NAME=visual-cube-triple-play-v0 ;;
  visual-scene)          ENV_NAME=visual-scene-play-v0 ;;
  visual-puzzle-3x3)     ENV_NAME=visual-puzzle-3x3-play-v0 ;;
  visual-puzzle-4x4)     ENV_NAME=visual-puzzle-4x4-play-v0 ;;
  visual-puzzle-4x5)     ENV_NAME=visual-puzzle-4x5-play-v0 ;;
  visual-antmaze-medium) ENV_NAME=visual-antmaze-medium-navigate-v0 ;;
  visual-antmaze-large)  ENV_NAME=visual-antmaze-large-navigate-v0 ;;
  visual-antmaze-giant)  ENV_NAME=visual-antmaze-giant-navigate-v0 ;;
  *) echo "unknown env key '$ENV'" >&2; exit 1 ;;
esac

CRITIC_DIR=exp/mrl/${METHOD}-${ENV}/${METHOD}-${ENV}-s${SEED}
ACTOR_DIR=exp/mrl/gcfbc-${ENV}/gcfbc-${ENV}-s${SEED}
for d in "$CRITIC_DIR" "$ACTOR_DIR"; do
  [ -f "$d/flags.json" ] || { echo "missing run: $d (train it first)" >&2; exit 1; }
done

python eval_rerank_pixel.py \
  --env_name=${ENV_NAME} \
  --critic_dir=${CRITIC_DIR} \
  --actor_dir=${ACTOR_DIR} \
  "${EVAL_OPTIONS[@]}" \
  --seed=${RNG_SEED} \
  --output=${CRITIC_DIR}/rerank_N8.json
