"""Classify audio files with trained checkpoints (CNN, AST, Whisper-small or WavLM: any best.pt from this project).

    python predict.py --ckpt ../results/v3/runs/ast_ft_source_disjoint_standard_s0 clip.wav more_clips/
    python predict.py --ckpt runA/best.pt --ckpt runB/best.pt recordings/ --window 4 --hop 2 --out preds.csv

Inputs are files or folders (searched recursively), at any sample rate and channel count. `--ckpt` takes a best.pt
or a run folder holding one; give several to also get their ensemble (mean of their scores). With `--window` a long
recording is cut into sliding windows and each window is classified, which gives a timeline of what was heard where.

Scores are raw softmax outputs, not calibrated probabilities (see inference.py). The models know only the 7
Nonspeech7k classes, so any input, speech or silence included, still gets one of those 7 labels.
"""
import argparse
import os
import sys

import numpy as np

AUDIO_EXT = (".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff")
SILENT_DBFS = -50.0  # peak level below which a clip is flagged as near-silent


def find_audio(paths):
    """Files as given, folders searched recursively for audio, in a stable order. Missing paths raise."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(AUDIO_EXT)]
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return list(dict.fromkeys(out))  # drop repeats, keep order


def resolve_ckpt(p):
    """A best.pt, or a run folder that holds one."""
    if os.path.isdir(p):
        p = os.path.join(p, "best.pt")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no checkpoint at {p}")
    return p


def model_name(ckpt_path):
    """The run folder's name (e.g. ast_ft_source_disjoint_standard_s0), which says what was trained."""
    return os.path.basename(os.path.dirname(os.path.abspath(ckpt_path))) or os.path.basename(ckpt_path)


def peak_dbfs(x):
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return 20 * np.log10(peak) if peak > 0 else -np.inf


def top_k(scores, classes, k):
    order = np.argsort(scores)[::-1][:k]
    return [(classes[i], float(scores[i])) for i in order]


def classify(wave, models, classes, win_s=None, hop_s=None):
    """Rows of dicts: one per (window, model), plus an 'ensemble' row per window when there are several models."""
    from inference import SR_IN, windows
    spans = windows(len(wave), win_s, hop_s) if win_s else [(0, len(wave))]
    rows = []
    for s, e in spans:
        seg = wave[s:e]
        per = []
        for name, m in models:
            sc, dt = m.predict(seg)
            per.append(sc)
            rows.append(dict(model=name, start_s=s / SR_IN, end_s=e / SR_IN, scores=np.asarray(sc), ms=1000 * dt))
        if len(models) > 1:
            rows.append(dict(model="ensemble", start_s=s / SR_IN, end_s=e / SR_IN, scores=np.mean(per, axis=0), ms=np.nan))
    return rows


def notes_for(wave, win_s):
    from inference import CLIP_S, SR_IN
    notes = []
    dur = len(wave) / SR_IN
    if peak_dbfs(wave) < SILENT_DBFS:
        notes.append("near-silent")
    if dur < 0.3:
        notes.append("very short")
    if not win_s and dur > CLIP_S + 0.5:
        notes.append(f"{dur:.1f} s long: models see only 4 s (use --window)")
    return notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="audio files or folders")
    ap.add_argument("--ckpt", action="append", required=True, help="best.pt or run folder; repeat for an ensemble")
    ap.add_argument("--top", type=int, default=3, help="how many classes to print per prediction (default 3)")
    ap.add_argument("--window", type=float, default=0, help="classify sliding windows of this many seconds (e.g. 4)")
    ap.add_argument("--hop", type=float, default=None, help="seconds between window starts (default: --window)")
    ap.add_argument("--out", help="write every prediction, with all class scores, to this CSV")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--quiet", action="store_true", help="do not print per-file results")
    a = ap.parse_args(argv)
    if a.window < 0 or (a.hop is not None and a.hop <= 0):
        ap.error("--window must be >= 0 and --hop > 0")
    if a.hop and not a.window:
        ap.error("--hop needs --window")

    from inference import load_audio, load_classifier

    files = find_audio(a.inputs)
    if not files:
        ap.error("no audio files found (looked for " + ", ".join(AUDIO_EXT) + ")")
    models = []
    for p in a.ckpt:
        p = resolve_ckpt(p)
        m = load_classifier(p, a.device)
        models.append((model_name(p), m))
        print(f"loaded {m.kind:7s} {model_name(p)}  ({m.n_params / 1e6:.1f} M parameters)", file=sys.stderr)
    classes = models[0][1].classes
    for name, m in models[1:]:
        if m.classes != classes:
            sys.exit(f"{name} was trained on classes {m.classes}, not {classes}: cannot combine them")

    records, failed = [], 0
    for f in files:
        try:
            wave = load_audio(f)
        except Exception as e:  # unreadable or unsupported file: report and go on with the rest
            print(f"SKIP {f}: {e}", file=sys.stderr)
            failed += 1
            continue
        notes = notes_for(wave, a.window)
        rows = classify(wave, models, classes, a.window or None, a.hop)
        if not a.quiet:
            print(f"\n{f}" + (f"   [{'; '.join(notes)}]" if notes else ""))
        for r in rows:
            tk = top_k(r["scores"], classes, a.top)
            if not a.quiet:
                span = f"{r['start_s']:6.1f}-{r['end_s']:5.1f}s " if a.window else ""
                print(f"  {span}{r['model'][:40]:40s} " + "  ".join(f"{c} {s:.2f}" for c, s in tk))
            records.append(dict(file=f, model=r["model"], start_s=round(r["start_s"], 3), end_s=round(r["end_s"], 3),
                                prediction=tk[0][0], score=round(tk[0][1], 4), notes="; ".join(notes),
                                inference_ms=round(r["ms"], 1),
                                **{f"p_{c}": round(float(s), 4) for c, s in zip(classes, r["scores"])}))
    if a.out:
        import pandas as pd
        pd.DataFrame(records).to_csv(a.out, index=False)
        print(f"\nwrote {len(records)} predictions to {a.out}", file=sys.stderr)
    print(f"\n{len(files) - failed} file(s) classified, {failed} skipped. Scores are raw softmax, not calibrated.",
          file=sys.stderr)
    return 1 if failed and failed == len(files) else 0


if __name__ == "__main__":
    sys.exit(main())
