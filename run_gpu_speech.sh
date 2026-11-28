#!/usr/bin/env bash
# Speech-pretrained encoders (Whisper-small, WavLM Base+) under the identical protocol as the AST runs.
# Pre-registered: docs/PREREGISTRATION_SPEECH_MODELS.md. Resumable: a finished run (test_metrics.json) is skipped,
# an interrupted run resumes from last.pt. last.pt is deleted by ssl_finetune.py when a run finishes.
# Seed-major order (both models get seed 0 first), one job at a time.
# usage: bash run_gpu_speech.sh <python> <data dir (splits.csv)> <waves dir> <runs dir> [seeds...]
#   env: EPOCHS SPE BATCH LR HEAD_LR ; EXTRA=1 adds whisper-medium (exploratory, never part of the decision)
PY=$1; DATA=$2; WV=$3; RUNS=$4; shift 4; SEEDS=${@:-0 1 2}
EPOCHS=${EPOCHS:-4}; SPE=${SPE:-768}; BATCH=${BATCH:-32}; LR=${LR:-3e-5}; HEAD_LR=${HEAD_LR:-1e-3}
MODELS=("whisper_ft whisper openai/whisper-small" "wavlm_ft wavlm microsoft/wavlm-base-plus")
[ "${EXTRA:-0}" = "1" ] && MODELS+=("whispermed_ft whisper openai/whisper-medium")
mkdir -p "$RUNS"
for seed in $SEEDS; do
  for m in "${MODELS[@]}"; do
    set -- $m
    out="$RUNS/${1}_source_disjoint_standard_s${seed}"
    [ -f "$out/test_metrics.json" ] && { echo "skip $out (finished)"; continue; }
    mkdir -p "$out"
    echo "$(date +%T) start $out"
    "$PY" ssl_finetune.py train --arch "$2" --hf-name "$3" --data "$DATA" --cache "$WV" --amp \
      --sampler standard --lr $LR --head-lr $HEAD_LR --seed "$seed" --epochs $EPOCHS --samples-per-epoch $SPE \
      --batch $BATCH --out "$out" >> "$out/train.log" 2>&1
    echo "$(date +%T) $out: $(tail -1 "$out/train.log")"
  done
done
echo SPEECH_DONE
