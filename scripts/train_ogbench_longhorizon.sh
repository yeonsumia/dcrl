#!/bin/bash
# Table 1: the five most challenging long-horizon OGBench tasks.
#
#   bash scripts/train_ogbench_longhorizon.sh <task> <seed> [method]
#
#   task   : humanoidmaze-giant | puzzle-4x5 | puzzle-4x6 | cube-quadruple | cube-octuple
#   method : dcrl (default) | td_n | td | trl | iql
#
# Hyperparameters follow the paper (Tables 17, 18, 21):
#   - 1e6 gradient steps, MLP [1024]*4, gamma 0.999
#   - n-step length n = 100 (humanoidmaze, puzzle), 25 (cube)     [TD-n, DCRL]
#   - critic target min(Q1,Q2) for cube-*, else mean(Q1,Q2)   [DCRL/TD-n]
#   - policy sampling ratio (curr,geom,traj,rand):
#       (0,0,1,0) humanoidmaze/cube, (0,0.5,0,0.5) puzzle
#   - policy extraction (Table 21): rejection sampling N=32 (humanoidmaze,puzzle),
#       N=4 (cube); TRL on humanoidmaze-giant uses reparam-grad alpha=0.1.
#
# Note: TRL and IQL expose a smaller flag surface than DCRL/TD-n (no
# ensemble_op / use_oracle_rep_goals -- TRL/IQL read oracle-rep goals from the
# `-oraclerep` env, and use their own critic-target/actor defaults).
#
# Requires the 1B / 100M datasets -- see the README, "Large-scale datasets".
set -eo pipefail
cd "$(dirname "$0")/.."

TASK=${1:-humanoidmaze-giant}
SEED=${2:-1}
METHOD=${3:-dcrl}

# Point at the downloaded 1B/100M dataset directory (see README). If unset,
# OGBench's default cache is used (which does not hold the long-horizon sets).
#   DATASET_DIR=/path/to/humanoidmaze-giant-navigate-1b-v0 bash scripts/...
DATA=""
[ -n "${DATASET_DIR:-}" ] && DATA="--dataset_dir=${DATASET_DIR}"

# ---------------------------------------------------------------- per-task spec
case "$TASK" in
  humanoidmaze-giant) ENV=humanoidmaze-giant-navigate-oraclerep-v0; N=100; ENS=mean; POLICY=traj ;;
  puzzle-4x5)         ENV=puzzle-4x5-play-oraclerep-v0;             N=100; ENS=mean; POLICY=geomrand ;;
  puzzle-4x6)         ENV=puzzle-4x6-play-oraclerep-v0;             N=100; ENS=mean; POLICY=geomrand ;;
  cube-quadruple)     ENV=cube-quadruple-play-oraclerep-v0;        N=25;  ENS=min;  POLICY=traj ;;
  cube-octuple)       ENV=cube-octuple-play-oraclerep-v0;          N=25;  ENS=min;  POLICY=traj ;;
  *) echo "unknown task '$TASK'" >&2; exit 1 ;;
esac

if [ "$POLICY" = traj ]; then
  PGEOM=False; PTRAJ=1.0; PRAND=0.0     # (0,0,1,0)
else
  PGEOM=True;  PTRAJ=0.5; PRAND=0.5     # (0,0.5,0,0.5)
fi

# policy extraction (Table 21): rejection sampling N per task
case "$TASK" in
  cube-*) NS=4 ;;
  *)      NS=32 ;;
esac
FRS="--agent.pe_type=frs --agent.frs.num_samples=${NS}"
# DCRL/TD-n consume oracle reps + configurable critic target
DCFLAGS="--agent.use_oracle_rep_goals=True --agent.ensemble_op=${ENS}"

# ---------------------------------------------------------------- per-method spec
case "$METHOD" in
  dcrl)
    AGENT=agents/dcrl_nstep.py
    EX="$DCFLAGS $FRS --agent.expectile=0.7 --agent.dc_expectile=0.5 \
        --agent.first_factor_source=online --agent.second_factor_source=target \
        --agent.dataset.n_slots=128 \
        --agent.dataset.slot_split_rule=midpoint --agent.dataset.emit_order=deep_first \
        --agent.dataset.precompute_schedule=True --agent.dataset.schedule_len=250 \
        --agent.dataset.distill_n_step=${N} --agent.dataset.include_base_cases=False" ;;
  td_n) AGENT=agents/td_n.py; EX="$DCFLAGS $FRS --agent.expectile=0.7 --agent.dataset.distill_n_step=${N}" ;;
  td)   AGENT=agents/td_n.py; EX="$DCFLAGS $FRS --agent.expectile=0.7 --agent.dataset.distill_n_step=1" ;;
  trl)
    AGENT=agents/trl.py
    if [ "$TASK" = humanoidmaze-giant ]; then
      EX="--agent.pe_type=rpg --agent.rpg.alpha=0.1 --agent.rpg.const_std=True --agent.expectile=0.7"
    else
      EX="$FRS --agent.expectile=0.7"
    fi ;;
  iql)  AGENT=agents/gciql.py; EX="--agent.expectile=0.9" ;;   # gciql: BC-alpha actor, OGBench defaults
  *) echo "unknown method '$METHOD'" >&2; exit 1 ;;
esac

python main.py \
  --run_group=${METHOD}-${TASK} \
  --run_name=${METHOD}-${TASK}-s${SEED} \
  --env_name=${ENV} \
  --offline_steps=1000000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --log_interval=10000 \
  --seed=${SEED} \
  --agent=${AGENT} \
  --agent.batch_size=1024 \
  --agent.actor_hidden_dims="(1024, 1024, 1024, 1024)" \
  --agent.value_hidden_dims="(1024, 1024, 1024, 1024)" \
  --agent.discount=0.999 \
  --agent.dataset.actor_geom_sample=${PGEOM} \
  --agent.dataset.actor_p_trajgoal=${PTRAJ} \
  --agent.dataset.actor_p_randomgoal=${PRAND} \
  ${EX} ${DATA} \
  --dataset_replace_interval=1000
