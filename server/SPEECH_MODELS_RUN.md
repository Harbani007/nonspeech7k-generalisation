# Speech-pretrained encoders on the college A100 (JupyterLab): step by step

Pre-registration: `docs/PREREGISTRATION_SPEECH_MODELS.md` (committed before any result). Paste the cells in order and send
back the printed output of every cell. Never reinstall or upgrade torch. One GPU job at a time. Everything long runs under
`nohup` and writes log files; every job is resumable (just rerun the same cell).

Layout (created by the earlier session, verified in cell 1): code `/workspace/ns7k-src`, audio `/workspace/data/audio`,
split `/workspace/splits/splits.csv`, AST filterbanks `/workspace/work/fbank_pc200`, 15 AST runs `/workspace/work/runs_k0_pc200`.
New: waveform cache `/workspace/work/waves_pc200_edgefix`, new runs go into the same `runs_k0_pc200`, analyses into
`/workspace/work/speech_analysis`.

Prerequisite on the laptop side: the branch `feature/speech-models` must have been pushed to GitHub (the laptop session asks
the user before every push). Cell 1 stops if the branch cannot be fetched.

## Cell 1: update the code, install, check everything exists
```bash
%%bash
set -e
mkdir -p /workspace/work
python -c "import torch; print(torch.__version__)" > /workspace/work/torch_version.txt   # snapshot BEFORE pip
cat /workspace/work/torch_version.txt
cd /workspace/ns7k-src
echo "--- uncommitted changes (must be empty):"; git status --short | head -20
git fetch -q origin feature/speech-models
git checkout -q feature/speech-models
git pull -q --ff-only origin feature/speech-models
git log --oneline | head -3
# constraint file: pip may not change torch / numpy
pip list --format=freeze | grep -iE '^(torch|torchaudio|torchvision|numpy)==' > /workspace/work/pip_constraints.txt
cat /workspace/work/pip_constraints.txt
pip install -q -c /workspace/work/pip_constraints.txt "transformers>=4.40" soundfile scikit-learn pandas scipy matplotlib
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
python server/check_setup.py --stage pre
```
Expect: `torch version unchanged` PASS, `audio files (expect 7014)` PASS, `finished AST runs (expect 15)` PASS,
`Hugging Face reachable` PASS, final line `ALL CHECKS PASSED`. If anything FAILS, stop and send the output.

## Cell 2: waveform cache with the edge fix (resumable, runs in the background)
```bash
%%bash
cd /workspace/ns7k-src
nohup python ast_finetune.py waves --data /workspace/splits --audio-root /workspace/data/audio --edge-hold \
    --out /workspace/work/waves_pc200_edgefix > /workspace/work/waves.log 2>&1 &
echo started; sleep 20; tail -2 /workspace/work/waves.log
```
Check until the log says `done` (a few minutes; rerun this cell if the process died, it resumes), then:
```bash
%%bash
cd /workspace/ns7k-src
tail -2 /workspace/work/waves.log
python server/check_setup.py --stage waves
```
Expect `same clip selection as the AST runs` PASS and `partition sizes ... = 1355/727/1160` PASS.

## Cell 2b: 3-minute GPU timing and memory check (not a result, output folder is deleted)
```bash
%%bash
cd /workspace/ns7k-src
python server/check_setup.py --stage train
for arch in whisper wavlm; do
  python ssl_finetune.py train --arch $arch --data /workspace/splits --cache /workspace/work/waves_pc200_edgefix --amp \
      --epochs 1 --samples-per-epoch 96 --batch 32 --seed 0 --out /workspace/work/_timing_$arch 2>&1 | grep -E "trainable|ep 1 step|epoch 1|TEST|Error|error"  # epoch line shows peak_gpu | tail -6
  rm -rf /workspace/work/_timing_$arch
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```
If Whisper runs out of memory at batch 32, send the output; the protocol keeps the effective batch at 32 (gradient
accumulation would be added, nothing else changes).

## Cell 3: launch both models, 3 seeds (about 6 runs, in the background, resumable)
```bash
%%bash
cd /workspace/ns7k-src
nohup bash run_gpu_speech.sh python /workspace/splits /workspace/work/waves_pc200_edgefix /workspace/work/runs_k0_pc200 0 1 2 \
    > /workspace/work/speech_train.log 2>&1 &
echo started; sleep 5; cat /workspace/work/speech_train.log
```
Seed-major order: whisper s0, wavlm s0, whisper s1, wavlm s1, whisper s2, wavlm s2. If the notebook server restarts, run this cell
again: finished runs are skipped, an interrupted run resumes from its last epoch.

## Cell 4: progress
```bash
%%bash
cat /workspace/work/speech_train.log
cd /workspace/work/runs_k0_pc200
for d in whisper_ft_* wavlm_ft_*; do [ -d "$d" ] && echo "== $d: $(ls $d | grep -c test_metrics.json) finished | $(grep -E '^epoch' $d/train.log | tail -1)"; done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h /workspace | tail -1
ps aux | grep -E "ssl_finetune|run_gpu_speech" | grep -v grep | wc -l
```
Training is finished when `speech_train.log` ends with `SPEECH_DONE` and every run line shows `1 finished`.

## Cell 5: all analyses for ALL models (AST + Whisper + WavLM), in the background, resumable
```bash
%%bash
cd /workspace/ns7k-src
nohup bash run_gpu_speech_analysis.sh python /workspace/splits /workspace/work/waves_pc200_edgefix /workspace/data/audio \
    /workspace/work/runs_k0_pc200 /workspace/work/speech_analysis > /workspace/work/speech_analysis.log 2>&1 &
echo started; sleep 5; cat /workspace/work/speech_analysis.log
```
Steps: dl_report, error_clustering, background probe 20 dB and 30 dB (both `--edge-hold`), swap probe (all runs), comparison
(H1-H4). Progress: `cat /workspace/work/speech_analysis.log`; each step prints `done` or `FAILED` with the last log lines. The log ends
with `ANALYSIS_DONE`. Rerun the same cell to retry a failed step.

## Cell 6: comparison table (send this output back)
```bash
%%bash
cd /workspace/work/speech_analysis
echo "== reproduction check of the swap probe (agreement must be about 1.0)"; cat swap_probe_edgefix/reproduction_check.csv
echo "== background probe 20 dB"; python -c "import pandas as pd; pd.set_option('display.width',250); d=pd.read_csv('background_probe_db20_edgefix/background_probe_results.csv'); print(d[['system','variant','seeds','test_clips','macro_f1','ci_lo','ci_hi','chance_95']].round(3).to_string(index=False))"
echo "== background probe 30 dB"; python -c "import pandas as pd; pd.set_option('display.width',250); d=pd.read_csv('background_probe_db30_edgefix/background_probe_results.csv'); print(d[['system','variant','seeds','test_clips','macro_f1','ci_lo','ci_hi','chance_95']].round(3).to_string(index=False))"
echo "== swap effects"; python -c "import pandas as pd; pd.set_option('display.width',250); d=pd.read_csv('swap_probe_edgefix/swap_effects.csv'); print(d[d.effect.isin(['swap effect: same - different','manipulation: orig - same'])].round(3).to_string(index=False))"
echo "== pre-registered comparisons"; cat logs/compare.log
echo "== error clustering"; cat logs/error_clustering.log | tail -25
```

## Cell 7: zip the small results (no checkpoints) for download
```bash
%%bash
cd /workspace/ns7k-src
python server/zip_results.py /workspace/work/speech_results.zip /workspace/work/runs_k0_pc200 /workspace/work/speech_analysis /workspace/work/waves_pc200_edgefix
ls -la /workspace/work/speech_results.zip
```
Download `/workspace/work/speech_results.zip` through the JupyterLab file browser and bring it back to the laptop. `/workspace` may be
wiped when the session ends.

## Optional, only after everything above is finished: whisper-medium (exploratory, never part of a decision)
```bash
%%bash
cd /workspace/ns7k-src
EXTRA=1 nohup bash run_gpu_speech.sh python /workspace/splits /workspace/work/waves_pc200_edgefix /workspace/work/runs_k0_pc200 0 1 2 \
    > /workspace/work/speech_train_extra.log 2>&1 &
```
(Skips the finished small runs. Disk: each Whisper-medium best.pt is about 3 GB; delete `best.pt` of runs you no longer need.)

## What each output means
- `runs_k0_pc200/whisper_ft_source_disjoint_standard_s*` and `wavlm_ft_...`: `test_metrics.json`, `test_predictions.csv`,
  `history.csv`, `step_log.csv`, `grad_norms.csv`, `weight_drift.csv`, `test_embeddings.npy`, `best.pt` (not zipped), `train.log`.
- `speech_analysis/comparison/speech_models_comparison.csv`: every pre-registered comparison with its 95% CI (and 97.5% Holm CI)
  and the verdict text of the decision rule; `final_table.md`: the table for STATE.md.
