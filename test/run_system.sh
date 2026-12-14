#!/usr/bin/env bash
# System evaluation: continuous-batching serving runs of full-width DFlash (the reference) and of the policy rows on the
# held-out test requests of the trace capture (lbp8k 25 / humaneval 33 / gpqa 40 = 98 requests; at B = 48 two
# shuffled passes, 196 rows), context 8k, output cap 4096, natural EOS, block 16, admit scheduler, CUDA graphs auto.
#
#   MODEL=qwen3-8b B=16 CAP=<capture root> OUT=<record root> POLICY_GRPO=<policy.pt> \
#     [POLICY_CE=<pt> POLICY_ER=<pt>] [MODES="dflash policy-grpo"] bash test/run_system.sh [--dry-run]
#
# Modes: dflash = full-width verify; policy-<name> = the POLICY_<NAME> checkpoint (K = argmax pi at the checkpoint's
# layer, the remaining layers verify the first K inputs per row). Default MODES: dflash plus every policy-<name> whose
# POLICY_<NAME> is set. Records go to $OUT/<model>/b<B>/<mode>/, the layout test/system_tables.py reads, and every mode
# runs the same frozen prompt file (test/testset_prompts.py).
# Placement (as measured, 48 GB cards): Qwen3-8B 4 cards (target on 3, the drafter on its own card); Qwen3.5-9B 3 cards
# at B = 16 / 32 and 4 cards (3 + 1) at B = 48. PLACEMENT overrides it. PICK=1 waits for idle cards before every run
# (test/pick.sh, for shared servers); otherwise CUDA_VISIBLE_DEVICES is used as given.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:?MODEL: qwen3-8b or qwen3.5-9b}
B=${B:?B: batch size (16, 32 or 48)}
CAP=${CAP:?CAP: the capture root of train/run_capture.sh (its split.json / prompts.json fix the test requests)}
OUT=${OUT:?OUT: the record root}
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$PWD

if [[ -z ${MODES:-} ]]; then
  MODES=dflash
  for name in ce grpo er; do
    var=POLICY_$(echo "$name" | tr a-z A-Z)
    [[ -n ${!var:-} ]] && MODES+=" policy-$name"
  done
fi
read -r -a MODES <<< "$MODES"

case $MODEL:$B in
  qwen3-8b:*|qwen3.5-9b:48) DEFAULT_PLACEMENT="--num-gpus 4 --target-gpus 3 --draft-device 3" ;;
  qwen3.5-9b:*) DEFAULT_PLACEMENT="--num-gpus 3" ;;
  *) echo "unknown model $MODEL" >&2; exit 2 ;;
esac
PLACEMENT=${PLACEMENT:-$DEFAULT_PLACEMENT}
CARDS=$(echo "$PLACEMENT" | sed -n 's/.*--num-gpus \([0-9]*\).*/\1/p')
REPEAT=$(( B >= 48 ? 2 : 1 ))
DOCS=$(( 98 * REPEAT ))
BUDGET=$(( 9 * B ))  # report basis only (token budget of the comparison tables); never caps a policy width
COMMON="--models $MODEL $PLACEMENT --context-length 8k --max-new-tokens 4096 --batch-size $B --documents $DOCS
  --block-size 16 --moe-max-dense-pairs 256 --moe-large-kernel fused --output-policy natural --verify-graphs auto
  --scheduler admit --evict-buckets exact"
ROOT=$OUT/$MODEL/b$B

args_for() {  # mode
  local mode=$1 var
  case $mode in
    dflash) echo "$COMMON --mode dflash --record-dir $ROOT/dflash" ;;
    policy-*)
      var=POLICY_$(echo "${mode#policy-}" | tr 'a-z-' 'A-Z_')
      [[ -n ${!var:-} ]] || { echo "need $var for $mode" >&2; return 1; }
      echo "$COMMON --mode policy --cut-params ${!var} --token-budget $BUDGET --record-dir $ROOT/$mode" \
           "--baseline-dir $ROOT/dflash" ;;
    *) echo "unknown mode $mode (dflash or policy-<name>)" >&2; return 1 ;;
  esac
}

if [[ ${1:-} == --dry-run ]]; then
  echo "model $MODEL, B $B, documents $DOCS, cards $CARDS, records $ROOT"
  for mode in "${MODES[@]}"; do
    args=$(args_for "$mode") || exit 1
    echo "== $mode: python -m dflash.batch_sweep $(echo $args)"
    CUDA_VISIBLE_DEVICES= $PY -m dflash.batch_sweep $args --dry-run | $PY -c 'import json,sys; p=json.load(sys.stdin); e=p.get("experiment") or {}
print("   plan:", {k: p.get(k) for k in ("modes", "batch_sizes", "documents", "num_gpus", "scheduler")} | {k: e[k] for k in ("layers", "measurement_kind") if k in e})' || exit 1
  done
  exit 0
fi

# The frozen prompts: the capture's test requests of lbp8k, humaneval and gpqa (lbp16k does not fit B = 32 on one
# 48 GB drafter card), one fixed shuffled order, written into every mode's record directory.
dirs=()
for mode in "${MODES[@]}"; do dirs+=("$ROOT/$mode"); done
TESTSET_SETS=lbp8k,humaneval,gpqa TESTSET_REPEAT=$REPEAT $PY test/testset_prompts.py "$CAP" "$MODEL" "${dirs[@]}" || exit 1

[[ ${PICK:-0} == 1 ]] && source test/pick.sh
echo "system $MODEL B$B: modes ${MODES[*]}, records $ROOT, start $(date -u +%FT%TZ), git $(git rev-parse --short HEAD 2>/dev/null)"
for mode in "${MODES[@]}"; do
  args=$(args_for "$mode") || exit 1
  echo "== $(date -u +%FT%TZ) $MODEL B$B $mode"
  for try in 1 2 3 4; do  # a run that hit OOM (another job on the card) is retried
    [[ ${PICK:-0} == 1 ]] && PICK_WHAT="$MODEL B$B $mode try $try" PICK_LOG="$ROOT/cards_at_pick.log" pick_cards "$CARDS"
    $PY -m dflash.batch_sweep $args --resume > "$ROOT/$mode.log" 2>&1
    code=$?
    status=$($PY -c 'import json,sys,glob; f=glob.glob(sys.argv[1]); print(json.load(open(f[0])).get("status") if f else "absent")' \
             "$ROOT/$mode/$MODEL/s*/b*/*.json")
    echo "   exit $code at $(date -u +%FT%TZ), cards ${CUDA_VISIBLE_DEVICES:-all}, status $status"
    [[ $status == oom ]] || break
  done
done
echo "SYSTEM $MODEL B$B DONE $(date -u +%FT%TZ)"
