#!/usr/bin/env bash
# All post-training analyses for AST + Whisper + WavLM with the identical code (resumable: a step with its .done file is skipped).
#   1 dl_report   2 error_clustering   3 edge-fixed background probe 20 dB   4 same 30 dB   5 swap probe   6 comparison (H1-H4)
# usage: bash run_gpu_speech_analysis.sh <python> <data dir> <waves dir> <audio root> <runs dir> <out dir>
PY=$1; DATA=$2; WV=$3; AUDIO=$4; RUNS=$5; OUT=$6
mkdir -p "$OUT/logs"
GL=("ast_ft_source_disjoint_standard_s*" "ast_ft_source_disjoint_source_s*" "ast_ftsc_source_disjoint_standard_s*"
    "ast_ftsc_source_disjoint_source_s*" "whisper_ft_source_disjoint_standard_s*" "wavlm_ft_source_disjoint_standard_s*")
[ "${EXTRA:-0}" = "1" ] && GL+=("whispermed_ft_source_disjoint_standard_s*")
step() {  # step <name> <command...>
  name=$1; shift
  [ -f "$OUT/$name.done" ] && { echo "skip $name (done)"; return; }
  echo "$(date +%T) start $name"
  if "$@" > "$OUT/logs/$name.log" 2>&1; then touch "$OUT/$name.done"; echo "$(date +%T) done  $name"
  else echo "$(date +%T) FAILED $name (see $OUT/logs/$name.log)"; tail -5 "$OUT/logs/$name.log"; fi
}
step dl_report "$PY" dl_report.py --data "$DATA" --runs "$RUNS" --audit docs/results/audit --out "$OUT/report"
step error_clustering "$PY" error_clustering.py --runs "$RUNS" --out "$OUT/error_clustering.csv"
step bg20 "$PY" background_probe.py --data "$DATA" --clips "$WV/clips.csv" --audio-root "$AUDIO" --runs "$RUNS" \
    --run-globs "${GL[@]}" --out "$OUT/background_probe_db20_edgefix" --fg-db 20 --edge-hold --device cuda
step bg30 "$PY" background_probe.py --data "$DATA" --clips "$WV/clips.csv" --audio-root "$AUDIO" --runs "$RUNS" \
    --run-globs "${GL[@]}" --out "$OUT/background_probe_db30_edgefix" --fg-db 30 --edge-hold --device cuda
step swap "$PY" swap_probe.py --data "$DATA" --clips "$WV/clips.csv" --audio-root "$AUDIO" --runs "$RUNS" \
    --run-globs "${GL[@]}" --expect-freeze-k 0 --out "$OUT/swap_probe_edgefix" --device cuda
step compare "$PY" compare_models.py --runs "$RUNS" --data "$DATA" --bg20 "$OUT/background_probe_db20_edgefix" \
    --bg30 "$OUT/background_probe_db30_edgefix" --swap "$OUT/swap_probe_edgefix" \
    --system-comparison "$OUT/report/system_comparison.csv" --out "$OUT/comparison"
echo ANALYSIS_DONE
