# Source me. pick_cards N: wait until N cards (preference order PICK_ORDER, default 1 2 3 0) have stayed idle
# (memory.used < 500 MiB, utilization 0 %) on 3 checks in a row PICK_POLL_S apart (default 60), the same set each
# time; export CUDA_VISIBLE_DEVICES to them and append the pick to PICK_LOG. The machine is shared: other users' jobs
# take cards at any time, so every run boundary picks again (the rule of queue/run_cb_s2_admit.sh).
pick_cards() {
  local n=$1 prev="" streak=0 idle i mem util
  read -r -a order <<< "${PICK_ORDER:-1 2 3 0}"
  while true; do
    idle=""
    local count=0
    for i in "${order[@]}"; do
      read -r mem util < <(nvidia-smi -i "$i" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
      if (( mem < 500 && util == 0 && count < n )); then idle+=${idle:+,}$i; count=$((count + 1)); fi
    done
    if (( count == n )) && [[ $idle == "$prev" ]]; then streak=$((streak + 1)); elif (( count == n )); then streak=1; else streak=0; fi
    prev=$idle
    (( streak >= 3 )) && break
    sleep "${PICK_POLL_S:-60}"
  done
  export CUDA_VISIBLE_DEVICES=$idle
  echo "$(date -u +%FT%TZ) picked $idle ${PICK_WHAT:-}" | tee -a "${PICK_LOG:-/dev/null}"
}
