#!/bin/bash
# Fig 7: standard-horizon state OGBench tasks (1e6 gradient steps).
#
#   bash scripts/train_ogbench.sh <env-key> <seed> [method]
#   e.g. bash scripts/train_ogbench.sh antmaze-large 1 dcrl
#
#   method : dcrl (default) | td_n | trl
#
# Hyperparameters follow the paper (Tables 17, 19, 21):
#   - MLP [512]*3, n-step length n = 25, gamma 0.99 (0.995 humanoidmaze)
#   - policy sampling ratio (0,0,1,0); reparam-grad extraction, per-env alpha
#   - critic target min(Q1,Q2) for cube-*, else mean(Q1,Q2)   [DCRL/TD-n]
#
# Note: TRL exposes no ensemble_op / use_oracle_rep_goals flags (it reads
# oracle-rep goals from the `-oraclerep` env and uses its own critic target).
set -eo pipefail
cd "$(dirname "$0")/.."

ENV=${1:-antmaze-large}
SEED=${2:-1}
METHOD=${3:-dcrl}

# per-env oracle-rep name, reparam-grad alpha, discount, critic target (Table 21)
# per-env: oracle-rep name, reparam-grad alpha, discount, critic target, and the
# TRL-only distance re-weighting factor lambda (Table 21; used only by method=trl)
case "$ENV" in
  antmaze-large)       ENV_NAME=antmaze-large-navigate-oraclerep-v0;        ALPHA=0.7; DISCOUNT=0.99;  ENS=mean; LAM=0   ;;
  antsoccer-arena)     ENV_NAME=antsoccer-arena-navigate-oraclerep-v0;      ALPHA=0.3; DISCOUNT=0.99;  ENS=mean; LAM=0.5 ;;
  humanoidmaze-medium) ENV_NAME=humanoidmaze-medium-navigate-oraclerep-v0;  ALPHA=0.1; DISCOUNT=0.995; ENS=mean; LAM=0   ;;
  humanoidmaze-large)  ENV_NAME=humanoidmaze-large-navigate-oraclerep-v0;   ALPHA=0.1; DISCOUNT=0.995; ENS=mean; LAM=0.1 ;;
  pointmaze-large)     ENV_NAME=pointmaze-large-navigate-oraclerep-v0;      ALPHA=2.0; DISCOUNT=0.99;  ENS=mean; LAM=0.7 ;;
  cube-single)         ENV_NAME=cube-single-play-oraclerep-v0;             ALPHA=1.0; DISCOUNT=0.99;  ENS=min;  LAM=0.7 ;;
  cube-double)         ENV_NAME=cube-double-play-oraclerep-v0;             ALPHA=2.0; DISCOUNT=0.99;  ENS=min;  LAM=1   ;;
  puzzle-3x3)          ENV_NAME=puzzle-3x3-play-oraclerep-v0;              ALPHA=2.0; DISCOUNT=0.99;  ENS=mean; LAM=0.5 ;;
  puzzle-4x4)          ENV_NAME=puzzle-4x4-play-oraclerep-v0;              ALPHA=1.0; DISCOUNT=0.99;  ENS=mean; LAM=2   ;;
  scene)               ENV_NAME=scene-play-oraclerep-v0;                   ALPHA=1.0; DISCOUNT=0.99;  ENS=mean; LAM=1   ;;
  *) echo "unknown env key '$ENV'" >&2; exit 1 ;;
esac

RPG="--agent.pe_type=rpg --agent.rpg.alpha=${ALPHA} --agent.rpg.const_std=True --agent.expectile=0.7"
DCFLAGS="--agent.use_oracle_rep_goals=True --agent.ensemble_op=${ENS}"

case "$METHOD" in
  dcrl)
    AGENT=agents/dcrl_nstep.py
    EX="$DCFLAGS $RPG --agent.dc_expectile=0.5 \
        --agent.first_factor_source=online --agent.second_factor_source=target \
        --agent.dataset.n_slots=128 \
        --agent.dataset.slot_split_rule=midpoint --agent.dataset.emit_order=deep_first \
        --agent.dataset.precompute_schedule=False \
        --agent.dataset.distill_n_step=25 --agent.dataset.include_base_cases=False" ;;
  td_n) AGENT=agents/td_n.py; EX="$DCFLAGS $RPG --agent.dataset.distill_n_step=25" ;;
  trl)  AGENT=agents/trl.py;  EX="$RPG --agent.lam=${LAM}" ;;
  *) echo "unknown method '$METHOD'" >&2; exit 1 ;;
esac

python main.py \
  --run_group=${METHOD}-${ENV} \
  --run_name=${METHOD}-${ENV}-s${SEED} \
  --env_name=${ENV_NAME} \
  --offline_steps=1000000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --log_interval=10000 \
  --seed=${SEED} \
  --agent=${AGENT} \
  --agent.batch_size=1024 \
  --agent.actor_hidden_dims="(512, 512, 512)" \
  --agent.value_hidden_dims="(512, 512, 512)" \
  --agent.discount=${DISCOUNT} \
  --agent.dataset.actor_geom_sample=False \
  --agent.dataset.actor_p_trajgoal=1.0 \
  --agent.dataset.actor_p_randomgoal=0.0 \
  ${EX} \
  --dataset_replace_interval=1000
