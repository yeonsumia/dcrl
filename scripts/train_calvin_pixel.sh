#!/bin/bash
# Fig 8: pixel CALVIN (128x128 static camera + proprio), 2e5 gradient steps.
# The agent trains its own visual encoder (--agent.encoder=impala_static).
#
#   bash scripts/train_calvin_pixel.sh <seed> [method]
#   method : dcrl (default) | td_n
#
# (Plain TRL has no visual encoder in this repo, so it is state-only; the
#  pixel-CALVIN TRL numbers in the paper come from its own codebase.)
#
# Hyperparameters follow the paper (Tables 17, 20): actor MLP [256,256],
# value MLP [512,512,512], gamma 0.99, n = 25, image-aug prob 0.5, batch 256.
#
# Requires the rendered pixel shards; see README (CALVIN section). HIQL (the
# hierarchical baseline in Fig 8) is reproduced from its own repository.
set -eo pipefail
cd "$(dirname "$0")/.."

SEED=${1:-1}
METHOD=${2:-dcrl}

case "$METHOD" in
  dcrl)
    AGENT=agents/dcrl_nstep.py
    EX="--agent.dc_expectile=0.5 \
        --agent.first_factor_source=online --agent.second_factor_source=target \
        --agent.dataset.slot_split_rule=midpoint --agent.dataset.emit_order=deep_first \
        --agent.dataset.precompute_schedule=True --agent.dataset.schedule_len=250 \
        --agent.dataset.include_base_cases=False" ;;
  td_n)
    AGENT=agents/td_n.py
    EX="--agent.dataset.include_base_cases=False" ;;
  trl) echo "plain TRL has no visual encoder in this repo; use state CALVIN, or the TRL codebase for pixel." >&2; exit 1 ;;
  *) echo "unknown method '$METHOD'" >&2; exit 1 ;;
esac

python main.py \
  --run_group=${METHOD}-calvin-pixel \
  --run_name=${METHOD}-calvin-pixel-s${SEED} \
  --env_name=calvin_pixel \
  --offline_steps=200000 \
  --eval_interval=50000 \
  --save_interval=50000 \
  --log_interval=10000 \
  --eval_episodes=100 \
  --seed=${SEED} \
  --agent=${AGENT} \
  --agent.pe_type=frs \
  --agent.batch_size=256 \
  --agent.actor_hidden_dims="(256, 256)" \
  --agent.value_hidden_dims="(512, 512, 512)" \
  --agent.discount=0.99 \
  --agent.expectile=0.7 \
  --agent.ensemble_op=min \
  --agent.use_oracle_rep_goals=False \
  --agent.encoder=impala_static \
  --agent.grad_clip_norm=1.0 \
  --agent.dataset.n_slots=64 \
  --agent.dataset.distill_n_step=25 \
  --agent.dataset.p_aug=0.5 \
  ${EX} \
  --dataset_replace_interval=1000
