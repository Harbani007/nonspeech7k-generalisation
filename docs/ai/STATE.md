# Project state (handoff) — 19 Nov 2026

Read this first in a new session, then **docs/ai/NEXT_PLAN.md** (what to do next, in order). Then `professor_demo/RESEARCH_STUDY_GUIDE.md` (START HERE, Ch. 13, professor section),
`RESULTS.md` sections 7-8, `docs/PREREGISTRATION.md`, `docs/NOVELTY_AUDIT.md`.

## Phase 3 status (branch feature/speech-models, 28 Nov 2026) — read this block first
Question: **which pretraining makes a model listen to the vocalisation rather than the recording around it?** Whisper-small encoder and
WavLM Base+ (speech-pretrained) vs the AST already trained, same protocol, same background tests, recording-disjoint split.
- Phase 0 (test-time swap) is DONE, per the user (28 Nov): DETECTED BUT SMALL, +0.051 at 20 dB and +0.031 at 30 dB (AST). The result files are not in this
  branch. Phase 2 (background-swap training) is SKIPPED. GPU = the college A100 server (instructions: `server/SPEECH_MODELS_RUN.md`), not Colab.
- Pre-registered before any result: `docs/PREREGISTRATION_SPEECH_MODELS.md` (commit 4501da8). H1 accuracy, H2 (primary) background-only macro-F1 at 20 dB
  edge-fixed, H3 same at 30 dB, H4 swap delta; decision = 95% recording-level bootstrap CI excludes 0.
- Code written and smoke-tested on the laptop (CPU): `ssl_models.py`, `ssl_finetune.py`, model-agnostic `background_probe.py` / `swap_probe.py` (AST commands
  unchanged), `compare_models.py`, `dl_report.py` rows, `run_gpu_speech.sh`, `run_gpu_speech_analysis.sh`, `server/`.
- **DONE 29 Nov (A100, MIG 40 GB slice): 3 seeds each, same split, all analyses in one server session.** Evidence:
  `docs/results/speech_models/` (SUMMARY.md, compare.log, final_table.md, probe CSVs). Test 1,160 clips / 300 recordings;
  probe subsets 643 clips (20 dB) and 348 (30 dB); 95% recording-level bootstrap CIs, seeds averaged per resample.

| system | acc | macro-F1 [95% CI] | bg-only 20 dB | bg-only 30 dB | swap delta 20 dB |
|---|---|---|---|---|---|
| CNN standard / source-balanced | 0.764 / 0.796 | 0.762 [0.704, 0.812] / 0.792 [0.741, 0.834] | - | - | - |
| AST frozen + linear head | 0.803 | 0.778 [0.710, 0.839] | - | - | - |
| AST-FT ordinary (comparator) | 0.828 | 0.816 [0.767, 0.856] | 0.305 [0.259, 0.343] | 0.197 [0.154, 0.234] | +0.051 [+0.030, +0.077] |
| AST-FT source-balanced | 0.846 | 0.837 [0.791, 0.871] | 0.263 [0.223, 0.298] | 0.162 [0.117, 0.211] | +0.063 [+0.041, +0.088] |
| AST-FT contrastive | 0.823 | 0.812 [0.766, 0.852] | 0.303 [0.260, 0.338] | 0.202 [0.160, 0.235] | +0.063 [+0.039, +0.093] |
| AST-FT combined | 0.846 | 0.835 [0.789, 0.872] | 0.275 [0.230, 0.317] | 0.174 [0.125, 0.224] | +0.046 [+0.026, +0.070] |
| Whisper-small FT | 0.823 | 0.814 [0.751, 0.868] | 0.246 [0.196, 0.302] | 0.140 [0.091, 0.196] | +0.051 [+0.033, +0.072] |
| WavLM Base+ FT | 0.618 | 0.587 [0.528, 0.632] | 0.172 [0.136, 0.209] | 0.119 [0.086, 0.151] | +0.024 [-0.005, +0.053] |

  Pre-registered decisions (B - AST-FT ordinary): H1 accuracy: Whisper -0.001 [-0.037, +0.033] null; WavLM -0.228 [-0.276, -0.188]
  worse. **H2 (primary) bg-only 20 dB: Whisper -0.059 [-0.098, -0.008] supported; WavLM -0.133 [-0.170, -0.091] supported (both also at
  Holm 97.5%).** H3 30 dB: Whisper -0.057 [-0.095, -0.009], WavLM -0.079 [-0.113, -0.037] supported. H4 swap: Whisper +0.000
  [-0.024, +0.023], WavLM -0.027 [-0.060, +0.001], both null.
- **Headline:** Whisper-small is as accurate as AST (also on vocalisation-only clips, +0.003 [-0.033, +0.042]) but scores lower on
  background-only clips at both cuts and has a lower reliance ratio (0.310 vs 0.388; -0.078 [-0.128, -0.013]): modest evidence that
  speech (ASR) pretraining leans less on the background. The test-time swap does NOT confirm it (identical delta), so the probes
  disagree. WavLM's lower background score comes with much lower accuracy (reliance ratio not different from AST), so it is not
  evidence of a different strategy.
- **Limitations:** 3 seeds (CIs = recording sampling only; WavLM seeds range 0.535-0.660); one untuned learning rate and a small
  budget (WavLM's low accuracy is a result of this protocol, not of the model); background-only score cannot separate context from
  faint vocalisation residue; Whisper H2 CI ends at -0.008; Whisper's web pretraining may overlap the test audio (unmeasurable);
  input handling differs (Whisper 30 s padded, WavLM 4 s wave, AST 4 s fbank). Deviations: see the pre-registration.
- **Phase 4 (write-up) DONE 29 Nov:** report (`report/ML_Lab_Project_Report.pdf`, new 7.5 edge-fixed probe + swap, 7.6 speech
  models), slides (18, final), study guide Ch. 14. Rebuild: `report/compute_metrics.py --gpu-runs <unzipped runs_k0_pc200>`, then
  `make_lab_report.py` and `make_presentation.py`. Checkpoints (best.pt, 21 runs) downloaded to the laptop Downloads folder as tars.

## Research question (changed 19 Nov 2026)
**Current:** what do the trained models rely on: the vocalisation, or the recording background around it?
Next experiment (highest priority, approved): test-time background swap on the existing AST checkpoints,
`swap_probe.py`, pre-registered in `docs/PREREGISTRATION_SWAP_PROBE.md` (commit f154c4f, before any result),
Colab steps in `colab/SWAP_PROBE_RUN.md`. Go/no-go decides whether Whisper/WavLM and swap-based training are worth running.
Do NOT start Whisper/WavLM or swap training before the primary swap result is reviewed with the user.

**Earlier (answered, mostly null):** does source-aware training (source-balanced sampling, cross-source supervised contrastive loss) improve a fine-tuned AST
on Nonspeech7k recordings never seen in training? Motivation: website shift exists after corrected source grouping.

## Verified results (evidence in `docs/results/`)
| Finding | Evidence |
|---|---|
| Published File_IDs collide (Aigei counters per filename family); 1,586 reconstructed sources, 1,503 after merging 137 confirmed duplicate pairs | `docs/results/audit/` |
| 52/725 official test clips (7.2%) share a source/duplicate with train; removing them changes baselines by < 0.01 (CIs include 0) | `RESULTS.md` s7 |
| Leave-one-website-out (frozen AST + LR, recordings-matched): gap Aigei 0.057 [0.043, 0.072], Freesound 0.056 [0.035, 0.075] | `docs/results/website_holdout/` |
| **GPU full fine-tuning 2x2 (Colab, FREEZE_K=0, 3 seeds): null.** contrastive -0.006 [-0.013, 0.002]; balanced +0.019 [-0.002, 0.038] | `docs/results/colab_k0_pc200/` |
| Test embeddings cluster by recording: same-recording nearest neighbour 70-72% vs 7.6% chance, for all models, including contrastive | `docs/results/colab_k0_pc200/G9_*.csv` |
| **CPU 2x2 (layer 11 only, 3 seeds): contrastive null -0.002 [-0.005, 0.002]; source-balanced +0.035 [0.012, 0.055] (significant)**; GPU shows the same direction for balanced (+0.019) but its CI touches 0 | `docs/results/cpu_k11_final/ast_2x2_effects.csv` |
| Test errors cluster by recording: error ICC 0.27-0.36 (permutation p < 0.002), design effect about 2, effective test size about half, worst 10% of recordings hold about 80% of errors, clip-bootstrap CIs about 2x too narrow | `docs/results/error_clustering/` |
| Background probe (20 dB cut, 645 clips): fine-tuned AST full 0.79, vocalisation-only 0.73, background-only 0.27-0.30 (chance <= 0.16), random-cut control 0.66; probe trained on background 0.39 | `docs/results/background_probe/SUMMARY.md` |
| **Clean CNN rerun (GPU, 3 seeds): standard 0.762 [0.704, 0.812], source-balanced 0.792 [0.741, 0.834]; balanced - standard +0.030 [+0.005, +0.057] (significant)**. Source-balanced sampling now helps in two architectures (CNN +0.030, AST laptop +0.035; AST full FT +0.019 n.s.) | `docs/results/cnn_gpu/SUMMARY.md` |
| Contrastive loss verified active (pairs, losses, gradients logged; real-data smoke test) | `docs/results/audit/smoke_contrastive_real.txt` |

## In progress / ready to run
- **Phase 0 (now): background-swap probe on Colab** (`run_gpu_swap.sh`, `colab/SWAP_PROBE_RUN.md`). Built and
  smoke-tested on the laptop CPU checkpoints (all 12 load; 'orig' reproduces stored test predictions 1.0); GPU run
  not done; needs a push of this branch (the user pushes). Pre-registration amendment 1 (commit cdee4ce): edge-held
  masks. The smoke check found that `masks_for` leaked ~10 ms of vocalisation at clip edges at about half amplitude
  (zero-padded ramp + unmarked tail samples). The fix is opt-in (`edge_hold=True`), so the PUBLISHED background-probe
  numbers and the cached training masks still carry this small edge leak: a limitation to state when citing them.
  A full CPU (layer-11) swap run would take about 5 h on this laptop (7 targets x 3 models = 174 s); not run.
- **Edge-leak fix now switchable everywhere (28 Nov):** `background_probe.py --edge-hold` and `ast_finetune.py waves --edge-hold`
  (default off reproduces earlier results). Rebuilding the masks with the fix changed 2,508 of 3,242 clips (914 of 1,160
  test clips; 2,305 at the start, 1,147 at the end), only at clip edges. Corrected probe rerun: `colab/EDGE_FIX_RUN.md`
  (20 and 30 dB); until it runs, treat the published 0.27-0.30 background-only score as carrying this leak.
- Whisper note: transformers' WhisperEncoder refuses inputs other than 3000 mel frames (modeling_whisper.py),
  so 4 s inputs need either 30 s padding (faithful) or a validated positional-embedding cut. Not decided.
- Phase 1 DONE (clean CNN rerun, see results table).
- Phase 2: background-swap experiment, 30 dB gate first (`colab/BGSWAP_RUN.md`, `docs/PREREGISTRATION_BGSWAP.md`).
- Phase 3: Whisper-small and WavLM Base+ DONE (see the Phase 3 status block at the top). BEATs / whisper-medium optional, exploratory only.
- Lab report and slides: `report/make_lab_report.py`, `report/make_presentation.py` (regenerate after new results).
- Background probe at 30 dB (does background-only performance plateau above chance, i.e. context, or fall to chance, i.e. vocalisation residue?): `background_probe.py --fg-db 30`.
- EXPLORATORY: recording-adversarial AST (`--adv`, `run_gpu_adv.sh`), also in `colab/MORNING_RUN.md`.

## How to run on a new machine
```bash
# data: Zenodo record 6967442 -> train.zip, test.zip; unzip both into ../data/audio (any folder layout)
pip install -r requirements.txt torch transformers nbformat nbconvert jupyter
python -m unittest discover tests          # 23 tests
mkdir -p ../results/v3/dl && cp docs/results/splits/splits.csv ../results/v3/dl/
# GPU: see colab/README.md (fbank -> run_gpu_suite.sh -> dl_report.py)
```
Demo notebooks (`professor_demo/LIVE_*.ipynb`) need trained checkpoints under `../results/v3/runs/` (not in git;
checkpoints are too large). The `*_executed.ipynb` copies show all outputs without rerunning.

## Rules (from the user)
- Commits under the user's identity, no co-author lines and no AI-assistant names in commits or files. Never push; the user pushes. Branch + PR, never commit to main directly.
- Never tune on the test set; lambda=0.5, tau=0.1 fixed a priori. Report null results. Never claim the loss is novel.
- Source reuse is documented in the original paper (chunking); claim quantification, not discovery.

## Sensible next steps
1. Finish/report the CPU replication (if the old laptop is available).
2. Rerun `website_holdout.py ... --save-preds` to store per-clip predictions behind the 0.057/0.056 gaps.
3. Exploratory (label as such): larger lambda chosen on validation; all training clips (PER_CLASS_TRAIN=100000);
   fine-tuned-AST website hold-out; cross-corpus test (VocalSound).
