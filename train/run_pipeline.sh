#!/usr/bin/env bash
# One model end to end, after train/run_capture.sh: extract the training set at layer LAYER, train (CE grid -> CE seeds
# -> second-stage grid -> final seeds), evaluate offline on the test split, and copy the seed-0 checkpoints that the
# system runs (test/run_system.sh) use.
#   MODEL=qwen3-8b CAP=<capture root> WORK=<output root> GPUS="0 1" [LAYER=3] [PER_CARD=2] bash train/run_pipeline.sh
# LAYER defaults to floor(L / 10) = 3 (Qwen3-8B L = 36, Qwen3.5-9B L = 32); LAYER = floor(L / 3) (12 / 10) is the
# layer ablation and needs that layer in the capture (STATE_LAYERS of train/run_capture.sh).
# Outputs under $WORK/<model>_l<LAYER>/: data/ (training set), runs/ (every run, driver.log), offline/ (test-split
# metrics), selection/ (grid tables), policies/{ce,grpo,er}_s0.pt.
set -uo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python}
MODEL=${MODEL:?MODEL}
CAP=${CAP:?CAP: the capture root of train/run_capture.sh}
WORK=${WORK:?WORK: the output root}
case $MODEL in qwen3-8b) NL=36 ;; qwen3.5-9b) NL=32 ;; *) echo "unknown model $MODEL" >&2; exit 2 ;; esac
LAYER=${LAYER:-$(( NL / 10 ))}
OUT=$WORK/${MODEL}_l$LAYER
DATA=$OUT/data
RUNS=$OUT/runs
mkdir -p "$RUNS"
LOG=$RUNS/driver.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
say "start $MODEL l=$LAYER/$NL gpus ${GPUS:?GPUS} per_card ${PER_CARD:-0} git $(git rev-parse --short HEAD 2>/dev/null)"

# 1. training set from the four sets' traces of this model (meta.json is written last by a finished capture)
for set in lbp8k lbp16k humaneval gpqa; do
  [[ -f $CAP/$set/$MODEL/meta.json ]] || { say "capture $CAP/$set/$MODEL is missing or unfinished"; exit 1; }
done
[[ -f $DATA/dataset.json ]] || $PY train/extract_traces.py --record "$CAP" --model "$MODEL" --layers "$LAYER" \
  --out "$DATA" > "$RUNS/extract.log" 2>&1 || { say "extract failed (see $RUNS/extract.log)"; exit 1; }
say "extracted: $($PY -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["blocks"], d["blocks_by_split"], d["requests_by_split"])' "$DATA/dataset.json")"

# 2. training
for stage in cegrid ce rlgrid final; do
  DATA=$DATA RUNS=$RUNS LAYER=$LAYER NUM_LAYERS=$NL GPUS="$GPUS" PER_CARD=${PER_CARD:-0} \
    bash train/run_train.sh "$stage" >> "$RUNS/stage_$stage.log" 2>&1 || { say "stage $stage failed"; exit 1; }
  say "stage $stage done"
done

# 3. offline evaluation (test split, 5 seeds), the selection tables and the seed-0 checkpoints
read -r G ER < <($PY -c 'import json,sys,pathlib; s=json.load(open(sys.argv[1]))
print(pathlib.Path(s["grpo"]["dir"]).name, pathlib.Path(s["er"]["dir"]).name)' "$RUNS/rl_grid/selected.json")
read -r -a CARDS <<< "$GPUS"
CUDA_VISIBLE_DEVICES=${CARDS[0]} $PY test/eval_offline.py --data "$DATA" --num-layers "$NL" \
  --group "CE=$RUNS/ce/s*/policy.pt" --group "CE continued (control)=$RUNS/*/s*/cecont/policy.pt" \
  --group "CE+GRPO=$RUNS/*/s*/$G/policy.pt" --group "CE+ER=$RUNS/*/s*/$ER/policy.pt" --out "$OUT/offline" \
  > "$RUNS/eval.log" 2>&1 || { say "eval failed"; exit 1; }
$PY test/paired_seeds.py "$OUT/offline/offline_test.json" >> "$RUNS/eval.log" 2>&1
$PY train/grid_tables.py "$RUNS" --out "$OUT/selection" >> "$RUNS/eval.log" 2>&1
mkdir -p "$OUT/policies"
cp "$RUNS/ce/s0/policy.pt" "$OUT/policies/ce_s0.pt"
cp "$RUNS/rl_grid/s0/$G/policy.pt" "$OUT/policies/grpo_s0.pt"
cp "$RUNS/rl_grid/s0/$ER/policy.pt" "$OUT/policies/er_s0.pt"
say "DONE $MODEL l=$LAYER: grpo $G, er $ER -> $OUT/policies"
