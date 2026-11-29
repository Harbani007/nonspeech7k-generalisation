# Speech-pretrained vs general-audio encoders (Phase 3), college A100, 28-29 Nov 2026

Pre-registration: `docs/PREREGISTRATION_SPEECH_MODELS.md` (commit 4501da8, before any result). Code at commit a911fc9.
Server steps: `server/SPEECH_MODELS_RUN.md`. All numbers below are copied from the files in this folder (`compare.log`,
`final_table.md`, the probe CSVs), produced by `run_gpu_speech_analysis.sh` in one server session (ended `ANALYSIS_DONE`).

Test set: 1,160 clips / 300 recordings (source-disjoint split). 95% CIs: recording-level bootstrap, 2,000 resamples,
3 seeds averaged inside every resample. Probe subsets: 643 eligible test clips at 20 dB, 348 at 30 dB (edge-held masks).

## Final table
| system | seeds | accuracy | macro-F1 [95% CI] | background-only 20 dB | full clip 20 dB | background-only 30 dB | swap delta 20 dB |
|---|---|---|---|---|---|---|---|
| CNN standard (from `docs/results/cnn_gpu/SUMMARY.md`) | 3 | 0.764 | 0.762 [0.704, 0.812] | not probed | not probed | not probed | not probed |
| CNN source-balanced (same) | 3 | 0.796 | 0.792 [0.741, 0.834] | not probed | not probed | not probed | not probed |
| AST frozen + linear head | 3 | 0.803 | 0.778 [0.710, 0.839] | not probed | not probed | not probed | not probed |
| AST-FT ordinary (comparator) | 3 | 0.828 | 0.816 [0.767, 0.856] | 0.305 [0.259, 0.343] | 0.787 [0.720, 0.835] | 0.197 [0.154, 0.234] | +0.051 [+0.030, +0.077] |
| AST-FT source-balanced | 3 | 0.846 | 0.837 [0.791, 0.871] | 0.263 [0.223, 0.298] | 0.797 [0.731, 0.844] | 0.162 [0.117, 0.211] | +0.063 [+0.041, +0.088] |
| AST-FT cross-source contrastive | 3 | 0.823 | 0.812 [0.766, 0.852] | 0.303 [0.260, 0.338] | 0.785 [0.719, 0.831] | 0.202 [0.160, 0.235] | +0.063 [+0.039, +0.093] |
| AST-FT combined | 3 | 0.846 | 0.835 [0.789, 0.872] | 0.275 [0.230, 0.317] | 0.790 [0.722, 0.840] | 0.174 [0.125, 0.224] | +0.046 [+0.026, +0.070] |
| **Whisper-small FT** | 3 | 0.823 | 0.814 [0.751, 0.868] | 0.246 [0.196, 0.302] | 0.795 [0.718, 0.852] | 0.140 [0.091, 0.196] | +0.051 [+0.033, +0.072] |
| **WavLM Base+ FT** | 3 | 0.618 | 0.587 [0.528, 0.632] | 0.172 [0.136, 0.209] | 0.533 [0.452, 0.593] | 0.119 [0.086, 0.151] | +0.024 [-0.005, +0.053] |

Chance level of the background-only score (95th percentile of 200 permutations): 20 dB AST 0.138, Whisper 0.110,
WavLM 0.121; 30 dB AST 0.116, Whisper 0.082, WavLM 0.093. Every background-only score is above its chance level.

## Pre-registered comparisons (B - A, paired, 95% recording-level CI)
| ID | metric | Whisper-small - AST-FT | WavLM Base+ - AST-FT |
|---|---|---|---|
| H1 | macro-F1, all test clips | -0.001 [-0.037, +0.033] **no detectable difference** | -0.228 [-0.276, -0.188] **difference (WavLM worse)** |
| **H2 (primary)** | background-only macro-F1, 20 dB | -0.059 [-0.098, -0.008] **supported** (also at Holm 97.5%) | -0.133 [-0.170, -0.091] **supported** (also at Holm 97.5%) |
| H3 | background-only macro-F1, 30 dB | -0.057 [-0.095, -0.009] **supported** | -0.079 [-0.113, -0.037] **supported** |
| H4 | swap delta, 20 dB matched | +0.000 [-0.024, +0.023] **no detectable difference** | -0.027 [-0.060, +0.001] **no detectable difference** |

H1b WavLM - Whisper: -0.227 [-0.283, -0.172]. Secondary (descriptive, unadjusted):
- full-clip macro-F1 on the 20 dB probe subset: Whisper - AST +0.008 [-0.028, +0.043]; WavLM - AST -0.254 [-0.314, -0.207]
- foreground-only (vocalisation-only) 20 dB: Whisper - AST +0.003 [-0.033, +0.042]; WavLM - AST -0.254 [-0.305, -0.198]
- reliance ratio (background / full) 20 dB: AST 0.388, Whisper 0.310, WavLM 0.323; Whisper - AST -0.078 [-0.128, -0.013];
  WavLM - AST -0.065 [-0.122, +0.007]. At 30 dB: Whisper - AST -0.080 [-0.133, -0.015]; WavLM - AST -0.020 [-0.082, +0.063]
- swap delta 30 dB: AST +0.031 [+0.011, +0.052], Whisper +0.014 [-0.000, +0.028], WavLM +0.013 [-0.015, +0.039];
  Whisper - AST -0.017 [-0.036, +0.003], WavLM - AST -0.018 [-0.051, +0.013] (no detectable difference)

## Reading
- **Whisper-small** matches AST on accuracy and on the vocalisation-only clips, yet scores lower when only the background is
  left (-0.06 macro-F1 at 20 and at 30 dB, and a lower reliance ratio). That is the cleanest evidence here for less background
  reliance. The test-time swap does not confirm it (delta identical to AST, +0.051 vs +0.051), so the two probes disagree and
  the claim stays modest. The H2 CI for Whisper ends close to 0 (-0.008).
- **WavLM Base+** has a lower background-only score too, but it is much less accurate overall (macro-F1 0.587), and its
  reliance ratio is not detectably different from AST. Its H2 "support" mostly reflects lower accuracy, not a different
  strategy (pre-registered limitation 2). Its low accuracy is a result of this fixed protocol (one learning rate 3e-5, 4 x 768
  samples, not tuned; limitation 4), not evidence that WavLM cannot do the task.

## Checks
- Swap-probe reproduction ('orig' arm vs stored test predictions): agreement 0.999-1.0 for all 18 runs (`reproduction_check.csv`).
- Training: all 6 new runs finished 4 epochs; peak GPU 21.1 GB (Whisper) and 9.1 GB (WavLM) on a 40 GB MIG slice, batch 32, no
  gradient accumulation. Max relative change of pretrained weights: Whisper 0.016-0.017, WavLM 0.026-0.029 (the weights moved).
- Per-run test macro-F1 (best epoch): Whisper s0 0.815 (4), s1 0.795 (4), s2 0.833 (3); WavLM s0 0.660 (4), s1 0.566 (4),
  s2 0.535 (3). WavLM varies a lot between seeds; Whisper does not.
