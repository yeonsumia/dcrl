#!/bin/bash
# Fig 8: state-based CALVIN (21-d observations), 5e5 gradient steps.
#
#   bash scripts/train_calvin_state.sh <seed> [method]
#   method : dcrl (default) | td_n | trl
#
# Hyperparameters follow the paper (Tables 17, 20): actor MLP [256,256],
# value MLP [512,512,512], gamma 0.99, n = 25, rejection-sampling extraction,
# policy sampling ratio (0,0.5,0,0.5) (the agents' dataset default).
#
# Requires the CALVIN simulator + dataset from the HIQL checkout; see README.
# HIQL itself (the hierarchical baseline in Fig 8) is reproduced from its own
# repository -- see README, "Hierarchical baselines".
set -eo pipefail
cd "$(dirname "$0")/.."

SEED=${1:-1}
METHOD=${2:-dcrl}

case "$METHOD" in
  dcrl)
    AGENT=agents/dcrl_nstep.py
    EX="--agent.use_oracle_rep_goals=False --agent.ensemble_op=min --agent.dc_expectile=0.5 \
        --agent.first_factor_source=online --agent.second_factor_source=target \
        --agent.dataset.n_slots=128 --agent.dataset.distill_n_step=25 \
        --agent.dataset.slot_split_rule=midpoint --agent.dataset.emit_order=deep_first \
        --agent.dataset.precompute_schedule=True --agent.dataset.schedule_len=250 \
        --agent.dataset.include_base_cases=False" ;;
  td_n)
    AGENT=agents/td_n.py
    EX="--agent.use_oracle_rep_goals=False --agent.ensemble_op=min \
        --agent.dataset.n_slots=128 --agent.dataset.distill_n_step=25 \
        --agent.dataset.include_base_cases=False" ;;
  trl)  AGENT=agents/trl.py; EX="" ;;
  *) echo "unknown method '$METHOD'" >&2; exit 1 ;;
esac

python main.py \
  --run_group=${METHOD}-calvin \
  --run_name=${METHOD}-calvin-s${SEED} \
  --env_name=calvin \
  --offline_steps=500000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --log_interval=10000 \
  --eval_episodes=50 \
  --seed=${SEED} \
  --agent=${AGENT} \
  --agent.pe_type=frs \
  --agent.batch_size=1024 \
  --agent.actor_hidden_dims="(256, 256)" \
  --agent.value_hidden_dims="(512, 512, 512)" \
  --agent.discount=0.99 \
  --agent.expectile=0.7 \
  ${EX} \
  --dataset_replace_interval=1000
