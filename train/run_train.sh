#!/usr/bin/env bash
# The training pipeline, stage by stage; every stage skips finished runs.
#   DATA=<extract_traces.py output> RUNS=<run root> LAYER=<l> NUM_LAYERS=<L> bash train/run_train.sh <stage>
# LAYER = floor(L / 10) = 3 for Qwen3-8B (L = 36) and Qwen3.5-9B (L = 32); the L/3 ablation uses 12 / 10.
# Stages:
#   cegrid   CE architecture / regularization grid on val (train/ce_grid.py, seed 0)
#   ce       CE initialization at the chosen configuration, seeds SEEDS (default 0 1 2 3 4)
#   rlgrid   second stage from CE seed 0: GRPO G x lambda x beta, expected reward lambda x beta, CE continuation
#   final    seeds 1.. of the val-selected GRPO / ER configurations and of the CE continuation (seed 0 = the grid)
#   ablate   layer (2, 4, 6) and input (no drafter features / drafter features only) ablations: CE + GRPO, 3 seeds
#            (needs a training set extracted with --layers 2 4 6 <LAYER>)
# GPUS: the cards to spread runs over (default "0 1 2 3"; every run holds the [N, 15, 4096] bf16 features, 12.5 GB).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DATA=${DATA:?DATA}; RUNS=${RUNS:?RUNS}
LAYER=${LAYER:-12}; NUM_LAYERS=${NUM_LAYERS:-36}
LARGS="--layer $LAYER --num-layers $NUM_LAYERS"
read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4}"
# The CE configuration: the lowest val NLL of this run's cegrid stage ($RUNS/ce_grid/selected.args, written at its
# end); without a grid, CE_DEFAULT (the configuration Qwen3-8B chose at l = 12).
CE_DEFAULT="--d-model 64 --enc-layers 2 --heads 4 --dropout 0.3 --in-dropout 0.7 --wd 0.5 --lr 3e-4"
CE_ARGS=${CE_ARGS:-"$(cat "$RUNS/ce_grid/selected.args" 2>/dev/null || echo "$CE_DEFAULT") --epochs 40 --patience 4"}
# Second stage: dropout off, lr 1e-5, 6 epochs, val every 4 rollouts (the pilot: higher lr / dropout on did worse).
RL_ARGS=${RL_ARGS:-"--lr 1e-5 --epochs 6 --eval-every 4 --rollout 2048 --inner-epochs 2 --clip 0.2 --eps-num 1e-4"}
mkdir -p "$RUNS"

gpu() { echo "${GPUS[$(( $1 % ${#GPUS[@]} ))]}"; }
# PER_CARD > 0: a job waits until fewer than PER_CARD of this script's jobs run on its card (2 for Qwen3-8B on 2 cards:
# 8 grid shards x 12.5 GB of features do not fit 4 to a 48 GB card). 0 (default): every job starts at once.
PER_CARD=${PER_CARD:-0}
declare -A PID_CARD=()
job() {  # index log cmd...
  local i=$1 log=$2; shift 2
  local card n p
  card=$(gpu "$i")
  while (( PER_CARD > 0 )); do
    n=0
    for p in $(jobs -rp); do [[ ${PID_CARD[$p]:-} == "$card" ]] && n=$((n + 1)); done
    (( n < PER_CARD )) && break
    sleep 5
  done
  CUDA_VISIBLE_DEVICES=$card "$@" > "$log" 2>&1 &
  PID_CARD[$!]=$card
}

case ${1:?stage} in
  cegrid)
    mkdir -p "$RUNS/ce_grid"
    for s in 0 1 2 3 4 5 6 7; do
      job $s "$RUNS/ce_grid/shard$s.log" $PY train/ce_grid.py --data "$DATA" $LARGS --out "$RUNS/ce_grid" --shard $s/8 \
        --d-model 128 256 --dropout 0.1 0.3 --in-dropout 0 0.2 0.5 --wd 0.05 0.5 --lr 3e-4 1e-4
    done; wait
    for s in 0 1 2 3; do
      job $s "$RUNS/ce_grid/grid2_shard$s.log" $PY train/ce_grid.py --data "$DATA" $LARGS --out "$RUNS/ce_grid" \
        --shard $s/4 --d-model 32 64 128 --dropout 0.3 --in-dropout 0.5 0.7 0.85 --wd 0.05 0.5 --lr 3e-4
    done; wait
    $PY - "$RUNS/ce_grid" > "$RUNS/ce_grid/selected.args" <<'PYEOF'
import json, sys
from pathlib import Path
best = min((json.loads(f.read_text()) for f in Path(sys.argv[1]).glob("*/train.json")), key=lambda t: t["val"]["nll"])
a = best["args"]
print(f"--d-model {a['d_model']} --enc-layers {a['enc_layers']} --heads {a['heads']} --dropout {a['dropout']} "
      f"--in-dropout {a.get('in_dropout', 0.0)} --wd {a['wd']} --lr {a['lr']}")
PYEOF
    cat "$RUNS/ce_grid/selected.args" ;;
  ce)
    i=0
    for seed in "${SEEDS[@]}"; do
      [[ -f $RUNS/ce/s$seed/policy.pt ]] && continue
      mkdir -p "$RUNS/ce/s$seed"
      job $i "$RUNS/ce/s$seed/log" $PY train/train_policy.py ce --data "$DATA" $LARGS $CE_ARGS --seed $seed \
        --out "$RUNS/ce/s$seed"; i=$((i + 1))
    done; wait ;;
  rlgrid)
    mkdir -p "$RUNS/rl_grid/s0"
    I=$RUNS/ce/s0/policy.pt
    job 0 "$RUNS/rl_grid/s0/grpo_G8.log" $PY train/train_policy.py rl --data "$DATA" $LARGS --init "$I" --method grpo --G 8 \
      --lam 0.3 1 3 10 --beta 0 0.01 0.1 $RL_ARGS --seed 0 --out "$RUNS/rl_grid/s0"
    job 1 "$RUNS/rl_grid/s0/grpo_G16.log" $PY train/train_policy.py rl --data "$DATA" $LARGS --init "$I" --method grpo --G 16 \
      --lam 0.3 1 3 10 --beta 0 0.01 0.1 $RL_ARGS --seed 0 --out "$RUNS/rl_grid/s0"
    job 2 "$RUNS/rl_grid/s0/er.log" $PY train/train_policy.py rl --data "$DATA" $LARGS --init "$I" --method er ce \
      --lam 0.3 1 3 10 --beta 0 0.01 0.1 $RL_ARGS --seed 0 --out "$RUNS/rl_grid/s0"
    wait
    $PY train/select_rl.py "$RUNS/rl_grid/s0" > "$RUNS/rl_grid/selected.json"; cat "$RUNS/rl_grid/selected.json" ;;
  final)
    sel=$RUNS/rl_grid/selected.json
    i=0
    for seed in "${SEEDS[@]}"; do
      [[ $seed == 0 ]] && continue
      for method in grpo er ce; do
        flags=$($PY -c 'import json,sys; c=json.load(open(sys.argv[1]))[sys.argv[2]]["cfg"]; print(" ".join(
          ["--method", c["method"]] + (["--G", str(c["G"])] if "G" in c else []) + ["--lam", str(c["lam"]), "--beta", str(c["beta"])]))' "$sel" $method)
        mkdir -p "$RUNS/final/s$seed"
        job $i "$RUNS/final/s$seed/$method.log" $PY train/train_policy.py rl --data "$DATA" $LARGS --init "$RUNS/ce/s$seed/policy.pt" \
          $flags $RL_ARGS --seed $seed --out "$RUNS/final/s$seed"; i=$((i + 1))
        (( i % (2 * ${#GPUS[@]}) == 0 )) && wait
      done
    done; wait ;;
  ablate)
    sel=$RUNS/rl_grid/selected.json
    flags=$($PY -c 'import json,sys; c=json.load(open(sys.argv[1]))["grpo"]["cfg"]; print(" ".join(
      ["--method", "grpo", "--G", str(c["G"]), "--lam", str(c["lam"]), "--beta", str(c["beta"])]))' "$sel")
    i=0
    for variant in l2 l4 l6 nodraft draftonly; do
      case $variant in
        l*) layer=${variant#l}; extra="" ;;
        nodraft) layer=$LAYER; extra="--no-draft" ;;
        draftonly) layer=$LAYER; extra="--no-hidden" ;;
      esac
      for seed in 0 1 2; do
        out=$RUNS/ablate/$variant/s$seed; mkdir -p "$out"
        ( CUDA_VISIBLE_DEVICES=$(gpu $i) $PY train/train_policy.py ce --data "$DATA" --layer $layer --num-layers $NUM_LAYERS $CE_ARGS $extra --seed $seed \
            --out "$out/ce" > "$out/ce.log" 2>&1 &&
          CUDA_VISIBLE_DEVICES=$(gpu $i) $PY train/train_policy.py rl --data "$DATA" --layer $layer --num-layers $NUM_LAYERS --init "$out/ce/policy.pt" \
            $flags $RL_ARGS --seed $seed --out "$out" > "$out/rl.log" 2>&1 ) &
        i=$((i + 1)); (( i % (2 * ${#GPUS[@]}) == 0 )) && wait
      done
    done; wait ;;
  *) echo "unknown stage $1" >&2; exit 2 ;;
esac
echo "STAGE $1 DONE $(date -u +%FT%TZ)"
