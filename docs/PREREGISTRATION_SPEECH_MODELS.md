# Pre-specified analysis: speech-pretrained vs general-audio encoders (written 28 Nov 2026, before any Whisper/WavLM result exists)

Committed before any Whisper or WavLM training run, probe or swap result exists. The only things run before this commit
are code-free: reading the repository. Hypotheses, metrics, fixed settings and the decision rule below cannot be adjusted
after seeing results; every later deviation is listed in the "Deviations" section at the bottom, with its date.

## Question
**Which pretraining makes a model listen to the vocalisation rather than the recording around it?**
Speech-pretrained encoders (Whisper-small encoder, WavLM Base+) are compared with the general-audio AST (AudioSet) that is
already trained, under the identical training protocol and the identical background tests, on recording-disjoint splits.

## What is known and is NOT claimed as new
- Speech-SSL / speech-ASR encoders versus audio models on non-verbal vocalisations have been compared before (Whisper
  tends to win: CEUR Vol-4112, arXiv 2509.02259; voc2vec, arXiv 2502.16298). The accuracy comparison (H1) is a replication on a
  recording-disjoint split, not a discovery.
- Removing the foreground and testing on the background, and swapping backgrounds at test time, are known probing ideas.
  Neither the probes nor the models are claimed as novel. What this study adds is only the *comparison of background
  reliance across pretraining types* with the same probes on the same split.
- Already measured on AST (Phase 0, before this registration): the test-time swap effect is detected but small
  (+0.051 at 20 dB, +0.031 at 30 dB). Background-swap training is skipped. The edge-fixed background probe numbers for
  AST are not used to choose anything here; all models are scored in the same server session.
- Excluded for likely test leakage: voc2vec and LAION-CLAP (trained on data that includes Nonspeech7k).

## Systems
| System | Run-name prefix | Pretrained encoder | Seeds |
|---|---|---|---|
| Comparator: AST-FT ordinary (already trained) | `ast_ft_source_disjoint_standard_s*` | MIT/ast-finetuned-audioset-10-10-0.4593, all 12 layers fine-tuned | 0, 1, 2 |
| Whisper-small | `whisper_ft_source_disjoint_standard_s*` | openai/whisper-small, encoder only | 0, 1, 2 |
| WavLM Base+ | `wavlm_ft_source_disjoint_standard_s*` | microsoft/wavlm-base-plus | 0, 1, 2 |

Reference rows in the final table (not part of any hypothesis): CNN from scratch, the other three AST variants, frozen AST.
Optional, only after the two main models are finished and never part of the decision: whisper-medium, BEATs.

## Fixed settings (no tuning of any of them)
- Clips: <= 200 train clips per class (1,355), all 727 validation, all 1,160 test (300 test recordings); the waveform cache
  built by `ast_finetune.py waves --edge-hold` (16 kHz, 4 s, zero-padded); the identical `clips.csv` as the AST runs.
- Protocol identical to the AST runs: 4 epochs x 768 samples, batch 32, AdamW, OneCycle (pct_start 0.1), encoder learning
  rate 3e-5, new-head learning rate 1e-3, weight decay 0.01, fp16 autocast, standard (clip-uniform) sampler, no augmentation,
  no contrastive term. Checkpoint = the epoch with the best validation macro-F1; the test set is scored once, after training.
- Head: new 7-class linear layer on the mean-pooled encoder output (the AudioSet head of AST was likewise discarded).
- **Whisper-small:** each 4 s clip is padded to 30 s by `WhisperFeatureExtractor` (faithful to pretraining) and passed through
  the encoder (all 1500 output frames are computed). Only the first 200 encoder frames (4 s at 50 frames/s) are mean-pooled. The
  two convolutions and the positional embeddings stay frozen (as AST's patch/position embeddings do); all 12 transformer
  layers and the final LayerNorm are fine-tuned. Positional embeddings are NOT cut.
- **WavLM Base+:** the 4 s waveform goes in directly (per-clip normalisation only if the checkpoint's feature extractor asks
  for it). The CNN feature encoder stays frozen; feature projection, relative position convolution and all 12 transformer
  layers are fine-tuned. Mean-pool over all output frames. `layerdrop` and SpecAugment masking are switched off (the AST runs have
  no stochastic depth or masking); the checkpoint's dropout probabilities are left as shipped.
- Consequence to state with the results: padded-to-4 s zeros are inside the pooled window for clips shorter than 4 s in all
  systems (as for AST); the AST runs used `fbank_pc200`, whose padding is applied after the filterbank, a small difference.
- Probes: `background_probe.py --edge-hold` at **20 dB (primary)** and **30 dB (stricter)**; `swap_probe.py` with its
  registered design (`docs/PREREGISTRATION_SWAP_PROBE.md`), run for every system.

## Hypotheses and metrics
All statistics are computed on the source-disjoint test set; confidence intervals are 95% bootstrap CIs resampling
**recordings** (source groups), 2,000 resamples, with the three seeds averaged inside every resample (the same procedure as
`dl_report.py`). Differences are paired (same recordings, same resamples).

| ID | Hypothesis | Metric | Comparison |
|---|---|---|---|
| H1 | The speech-pretrained models differ from AST in accuracy. | macro-F1 on all 1,160 test clips | Whisper - AST, WavLM - AST (also Whisper - WavLM) |
| **H2 (primary)** | The speech-pretrained models rely less on the background than AST. | **macro-F1 on the vocalisation-removed clips (background only), 20 dB edge-fixed, 645 eligible clips** | Whisper - AST, WavLM - AST |
| H3 | Same, at the stricter cut. | background-only macro-F1, 30 dB edge-fixed | same |
| H4 | The speech-pretrained models are less moved by a foreign background. | swap effect delta = macro-recall(same-class donor) - macro-recall(different-class donors), 20 dB matched arm | Whisper - AST, WavLM - AST |

Secondary, descriptive (no decision attached): full-clip and foreground-only macro-F1 on the probe subset; reliance ratio
= background-only macro-F1 / full-clip macro-F1 (to separate "relies on background" from "is simply less accurate");
the 30 dB swap delta; the donor-attraction statistic and flip rates of the swap probe; chance level of the probe (95th
percentile of 200 permutations); test-embedding same-recording nearest-neighbour rate; error clustering (ICC); per-class
recall. Directional expectation for H2-H4 (speech models lower, i.e. difference < 0) is stated only to define "supported";
tests are two-sided.

## Decision rule
For every comparison (system B - system A) the 95% recording-level bootstrap CI of the paired difference is read as follows:
- CI excludes 0 in the hypothesised direction: **supported**.
- CI excludes 0 in the opposite direction: **opposite effect** (reported as such).
- CI contains 0: **no detectable difference** (reported as a null result; no claim of equivalence is made).

Multiplicity: H2 is the primary family (2 comparisons). Its decisions are the 95% CIs above; each is also checked at the
Holm-adjusted level (97.5% CI) and both are reported. H1, H3, H4 and the secondary items are reported with unadjusted CIs and
labelled as such. Any seed-level standard deviation is reported but not used for a decision (3 seeds only).

## Known limitations, stated in advance
1. Three seeds per system: CIs describe recording sampling, not seed-to-seed variation.
2. Background-only macro-F1 depends on how good the model is overall; hence the reliance ratio and the swap probe as a second view.
3. The background-only score cannot separate class-informative background context from faint residual vocalisation; the 20 vs 30 dB
   comparison and the chance level only help with this. The swap probe's donor-residue audit is reported for every system.
4. One learning rate for all encoders (3e-5, taken from the AST runs); speech models might prefer another. Not tuned, because
   tuning on validation for some systems and not others would break the identical protocol.
5. A 200-clips-per-class training pool and 4 epochs is a small-budget protocol; conclusions hold for that budget only.
6. Whisper sees a 30 s padded input and WavLM a 4 s input, AST a 4 s spectrogram: input handling differs by necessity.
7. The recordings of Nonspeech7k come from web sources (the likely pretraining sources of Whisper): pretraining overlap with the
   test audio cannot be excluded and cannot be measured here.

## Deviations
Recorded 29 Nov 2026, after the runs. None changes a hypothesis, metric, setting or the decision rule.
1. Probe subset size: 643 eligible test clips at 20 dB (348 at 30 dB), not the 645 stated above. The 645 came from the earlier probe
   without edge-held masks; holding the mask edge changes the foreground fraction of a few clips around the 5%/80% eligibility
   bounds. Same masks for every system.
2. Hardware: the A100 was a MIG 3g.40gb slice (40 GB). Batch 32 fitted (peak 21.1 GB Whisper, 9.1 GB WavLM), so no gradient
   accumulation was needed and the protocol ran unchanged.
3. Operational only: the 3-step timing check was rerun in the background with one log per model after a first attempt overlapped
   in one log; its output folders were deleted and it produced no result. The main runs and analyses were each launched once.
