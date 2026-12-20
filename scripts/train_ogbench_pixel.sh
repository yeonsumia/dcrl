#!/bin/bash
# Table 16: pixel-based OGBench tasks (5e5 gradient steps, 64x64 images).
#
#   bash scripts/train_ogbench_pixel.sh <env-key> <seed> [method]
#   e.g. bash scripts/train_ogbench_pixel.sh visual-cube-single 1 dcrl
#
#   env-key : visual-cube-{single,double,triple} | visual-scene
#             visual-puzzle-{3x3,4x4,4x5} | visual-antmaze-{medium,large,giant}
#   method  : dcrl (default) | trl | gcfbc
#
# The pixel-based results are produced in two stages:
#   1. Train the critic (dcrl or trl) AND a goal-conditioned flow BC actor
#      (gcfbc) for the same env and seed, using this script.
#   2. Evaluate with rejection sampling: the GCFBC actor proposes N=8 actions
#      and the critic picks the highest-valued one. See
#      scripts/eval_ogbench_pixel.sh.
# The actor that dcrl/trl train internally (pe_type=rpg) is not used for the
# reported numbers.
#
# Shared settings (all methods): Impala encoder (impala_small) trained from
# scratch, batch size 256, MLPs [512]*3, lr 3e-4, policy goal ratio (0,0,1,0),
# random-crop augmentation with p=0.5 on manipulation and 0 on locomotion.
# Critics (dcrl, trl): expectile 0.7, critic target min(Q1,Q2).
# DCRL: n-step length n=25, 64 slots. TRL: uniform on-trajectory value goals.
# The archived TRL evaluation ranks GCFBC proposals by mean(Q1,Q2).
set -eo pipefail
cd "$(dirname "$0")/.."

ENV=${1:-visual-cube-single}
SEED=${2:-1}
METHOD=${3:-dcrl}
case "$SEED" in
  1|2|3|4) RNG_SEED=$((SEED * 100001)) ;;
  *) RNG_SEED=$SEED ;;
esac

# per-env: dataset name, augmentation prob, discount, rpg alpha (DCRL, TRL)
case "$ENV" in
  visual-cube-single)    ENV_NAME=visual-cube-single-play-v0;       PAUG=0.5; DISCOUNT=0.99;  A_DCRL=2.0; A_TRL=2.0 ;;
  visual-cube-double)    ENV_NAME=visual-cube-double-play-v0;       PAUG=0.5; DISCOUNT=0.99;  A_DCRL=0.7; A_TRL=1.0 ;;
  visual-cube-triple)    ENV_NAME=visual-cube-triple-play-v0;       PAUG=0.5; DISCOUNT=0.99;  A_DCRL=0.5; A_TRL=0.7 ;;
  visual-scene)          ENV_NAME=visual-scene-play-v0;             PAUG=0.5; DISCOUNT=0.99;  A_DCRL=1.0; A_TRL=1.0 ;;
  visual-puzzle-3x3)     ENV_NAME=visual-puzzle-3x3-play-v0;        PAUG=0.5; DISCOUNT=0.99;  A_DCRL=2.0; A_TRL=2.0 ;;
  visual-puzzle-4x4)     ENV_NAME=visual-puzzle-4x4-play-v0;        PAUG=0.5; DISCOUNT=0.99;  A_DCRL=1.0; A_TRL=1.0 ;;
  visual-puzzle-4x5)     ENV_NAME=visual-puzzle-4x5-play-v0;        PAUG=0.5; DISCOUNT=0.99;  A_DCRL=0.5; A_TRL=0.5 ;;
  visual-antmaze-medium) ENV_NAME=visual-antmaze-medium-navigate-v0; PAUG=0.0; DISCOUNT=0.99;  A_DCRL=0.3; A_TRL=0.3 ;;
  visual-antmaze-large)  ENV_NAME=visual-antmaze-large-navigate-v0;  PAUG=0.0; DISCOUNT=0.99;  A_DCRL=0.3; A_TRL=0.3 ;;
  visual-antmaze-giant)  ENV_NAME=visual-antmaze-giant-navigate-v0;  PAUG=0.0; DISCOUNT=0.995; A_DCRL=0.3; A_TRL=0.1 ;;
  *) echo "unknown env key '$ENV'" >&2; exit 1 ;;
esac

COMMON="--agent.batch_size=256 \
  --agent.actor_hidden_dims=(512,512,512) \
  --agent.encoder=impala_small \
  --agent.dataset.p_aug=${PAUG} \
  --agent.dataset.actor_geom_sample=False \
  --agent.dataset.actor_p_trajgoal=1.0 \
  --agent.dataset.actor_p_randomgoal=0.0"

CRITIC="--agent.value_hidden_dims=(512,512,512) \
  --agent.discount=${DISCOUNT} \
  --agent.expectile=0.7 \
  --agent.ensemble_op=min \
  --agent.pe_type=rpg \
  --agent.rpg.const_std=True"

case "$METHOD" in
  dcrl)
    AGENT=agents/dcrl_nstep.py
    EX="$CRITIC --agent.rpg.alpha=${A_DCRL} \
        --agent.use_oracle_rep_goals=False \
        --agent.backup_chunk_size=1 \
        --agent.dataset.distill_n_step=25 \
        --agent.dataset.n_slots=64 \
        --agent.dataset.include_base_cases=False" ;;
  trl)
    # TRL with a visual encoder (agents/n_trl.py with chunk_size=1).
    AGENT=agents/n_trl.py
    EX="$CRITIC --agent.rpg.alpha=${A_TRL} \
        --agent.chunk_size=1 \
        --agent.lam=0.0 \
        --agent.dataset.value_geom_sample=False \
        --agent.dataset.value_p_curgoal=0.0 \
        --agent.dataset.value_p_trajgoal=1.0 \
        --agent.dataset.value_p_randomgoal=0.0" ;;
  gcfbc)
    # Flow BC actor used as the proposal distribution at evaluation time.
    AGENT=agents/gcfbc.py
    EX="" ;;
  *) echo "unknown method '$METHOD'" >&2; exit 1 ;;
esac

python main.py \
  --run_group=${METHOD}-${ENV} \
  --run_name=${METHOD}-${ENV}-s${SEED} \
  --env_name=${ENV_NAME} \
  --offline_steps=500000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --log_interval=10000 \
  --eval_episodes=50 \
  --video_episodes=0 \
  --viz_value_interval=0 \
  --seed=${RNG_SEED} \
  --agent=${AGENT} \
  ${COMMON} \
  ${EX} \
  --dataset_replace_interval=1000
