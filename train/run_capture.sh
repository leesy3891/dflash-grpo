#!/usr/bin/env bash
# Full-verification traces of the four prompt sets (lbp8k, lbp16k, humaneval, gpqa) for Qwen3-8B and Qwen3.5-9B:
# B = 1, eager full verify, greedy, natural EOS; schedule skip 100, stride 2, 200 measured tokens. Only the target
# hidden-state layers in STATE_LAYERS (comma separated, default 3) are stored.
#   ROOT=<root holding <set>/<model>/prompts.json from `python -m train.collect sets`> CARDS="0 1 2 3" \
#     bash train/run_capture.sh
# CARDS: one GPU (index or UUID) per job queue in QUEUES (default 4 queues). Resumable (--resume).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
ROOT=${ROOT:?ROOT}
STATE_LAYERS=${STATE_LAYERS:-3}
# Models and datasets are read from the HF cache (download them first, see README); set HF_HOME if needed.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONPATH=$PWD
read -r -a CARDS <<< "${CARDS:?CARDS: one GPU per job queue}"
# Job queues, one per card: "<model>:<set> ..." (longest prefill first).
QUEUES=(${QUEUES:-"qwen3-8b:lbp16k,qwen3-8b:humaneval" "qwen3-8b:lbp8k,qwen3-8b:gpqa"
                   "qwen3.5-9b:lbp16k,qwen3.5-9b:humaneval" "qwen3.5-9b:lbp8k,qwen3.5-9b:gpqa"})
mkdir -p "$ROOT/logs"
echo "capture start $(date -u +%FT%TZ), git $(git rev-parse --short HEAD)$(git diff --quiet || echo +dirty), layers $STATE_LAYERS" \
  | tee -a "$ROOT/queue.log"

run_queue() {  # card queue
  local card=$1 job model set rc
  for job in ${2//,/ }; do
    model=${job%%:*}; set=${job#*:}
    echo "launch $model $set on $card at $(date -u +%FT%TZ)" >> "$ROOT/queue.log"
    CUDA_VISIBLE_DEVICES=$card $PY -m train.collect capture --model "$model" --record-dir "$ROOT/$set" \
      --prompt-rows "$ROOT/$set/$model/prompts.json" --requests 0 --state-positions all \
      --state-layer-list "$STATE_LAYERS" --no-affine --calib-requests 6 --eos natural --seed 42 --resume \
      >> "$ROOT/logs/$model.$set.capture.log" 2>&1
    rc=$?
    echo "=== $model $set rc=$rc $(date -u +%FT%TZ) card $card" >> "$ROOT/queue.log"
  done
}
for i in "${!QUEUES[@]}"; do
  run_queue "${CARDS[$i]}" "${QUEUES[$i]}" &
done
wait
echo "CAPTURE DONE $(date -u +%FT%TZ)" >> "$ROOT/queue.log"
