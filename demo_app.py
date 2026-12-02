"""Browser demo: upload or record a sound and see what each trained model hears in it.

    pip install gradio
    python demo_app.py --runs ../results/v3/runs             # every run folder with a best.pt
    python demo_app.py --ckpt runA/best.pt --ckpt runB/best.pt --port 7860

Opens http://127.0.0.1:7860. `--share` gives a temporary public gradio.live link (anyone with it can use the demo
while this process runs). Models load on first use and stay in memory. Scores are raw softmax outputs, not
calibrated probabilities, and every input gets one of the 7 Nonspeech7k labels, speech or silence included.
"""
import argparse
import glob
import os
import sys

import numpy as np

from predict import classify, model_name, notes_for, resolve_ckpt

ENSEMBLE = "Ensemble (mean of all models)"
CAVEAT = ("Scores are **raw softmax outputs, not calibrated probabilities**. The models know only 7 classes "
          "(breath, cough, crying, laugh, screaming, sneeze, yawn), so any sound gets one of them. "
          "Each model sees 4 s of audio; turn on *sliding windows* for longer recordings.")


def discover(runs_dir):
    return sorted(glob.glob(os.path.join(runs_dir, "*", "best.pt")))


def gradio_audio_to_32k(audio):
    """gr.Audio(type='numpy') value (sr, int or float array, mono or channels-last) -> mono float32 at 32 kHz."""
    from inference import to_mono_32k
    sr, x = audio
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    return to_mono_32k(x, sr)


class ModelCache:
    def __init__(self, ckpts, device):
        self.paths = {model_name(p): p for p in ckpts}
        self.device, self.loaded = device, {}

    def get(self, name):
        from inference import load_classifier
        if name not in self.loaded:
            self.loaded[name] = load_classifier(self.paths[name], self.device)
        return self.loaded[name]

    def selected(self, choice):
        names = list(self.paths) if choice == ENSEMBLE else [choice]
        return [(n, self.get(n)) for n in names]


def timeline_figure(rows, classes, model):
    """Heat map of class scores per window for one model (or the ensemble)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = [r for r in rows if r["model"] == model]
    S = np.stack([r["scores"] for r in rs], axis=1)
    edges = [rs[0]["start_s"]] + [r["end_s"] for r in rs]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    centres = [(r["start_s"] + r["end_s"]) / 2 for r in rs]
    im = ax.imshow(S, aspect="auto", origin="upper", cmap="Blues", vmin=0, vmax=1,
                   extent=[min(edges), max(edges), len(classes) - 0.5, -0.5])
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("window centre (s)" if len(rs) > 1 else "time (s)")
    ax.plot(centres, [int(np.argmax(r["scores"])) for r in rs], "o", color="#d1495b", ms=4, label="top class")
    ax.set_title(f"Scores over time: {model}", fontsize=10)
    fig.colorbar(im, ax=ax, label="softmax score", fraction=0.03)
    fig.tight_layout()
    return fig


def build_app(cache):
    import gradio as gr
    from inference import SR_IN

    choices = list(cache.paths) + ([ENSEMBLE] if len(cache.paths) > 1 else [])

    def run(audio, choice, use_windows, win_s, hop_s):
        if audio is None:
            raise gr.Error("Upload or record a sound first.")
        wave = gradio_audio_to_32k(audio)
        if len(wave) == 0:
            raise gr.Error("The recording is empty.")
        models = cache.selected(choice)
        classes = models[0][1].classes
        rows = classify(wave, models, classes, win_s if use_windows else None, hop_s if use_windows else None)
        shown = "ensemble" if len(models) > 1 else models[0][0]  # the row name predict.classify gives the mean
        mine = [r for r in rows if r["model"] == shown]
        mean = np.mean([r["scores"] for r in mine], axis=0)
        label = {c: float(s) for c, s in zip(classes, mean)}
        lines = [f"**{len(wave) / SR_IN:.1f} s** of audio, {len(mine)} window(s)."]
        notes = notes_for(wave, win_s if use_windows else 0)
        if notes:
            lines.append("Note: " + "; ".join(notes) + ".")
        if len(mine) > 1:
            lines.append("The label panel shows the **mean over windows**; the plot shows each window.")
        if len(models) > 1:
            lines.append("\n| model | top class | score | ms / window |\n|---|---|---|---|")
            for n in [n for n, _ in models]:
                mr = [r for r in rows if r["model"] == n]
                sc = np.mean([r["scores"] for r in mr], axis=0)
                i = int(np.argmax(sc))
                lines.append(f"| {n} | {classes[i]} | {sc[i]:.2f} | {np.mean([r['ms'] for r in mr]):.0f} |")
        else:
            lines.append(f"Inference: {np.mean([r['ms'] for r in mine]):.0f} ms per window ({models[0][1].kind}).")
        fig = timeline_figure(rows, classes, shown) if len(mine) > 1 else None
        return label, "\n".join(lines), fig

    with gr.Blocks(title="Nonspeech7k demo") as app:
        gr.Markdown("# Nonspeech7k: which human non-speech sound is this?\n" + CAVEAT)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Sound")
                choice = gr.Dropdown(choices, value=choices[-1], label="Model")
                with gr.Accordion("Long recordings", open=False):
                    use_windows = gr.Checkbox(False, label="Classify sliding windows")
                    win_s = gr.Slider(1, 8, value=4, step=0.5, label="window (s)")
                    hop_s = gr.Slider(0.5, 8, value=2, step=0.5, label="hop (s)")
                go = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=7, label="Scores (raw softmax)")
                info = gr.Markdown()
                plot = gr.Plot(label="Timeline")
        go.click(run, [audio, choice, use_windows, win_s, hop_s], [label, info, plot])
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=[], help="best.pt or run folder (repeatable)")
    ap.add_argument("--runs", help="folder of run folders; every */best.pt is offered")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    a = ap.parse_args(argv)
    ckpts = [resolve_ckpt(p) for p in a.ckpt] + (discover(a.runs) if a.runs else [])
    if not ckpts:
        ap.error("give --ckpt and/or --runs (no best.pt found)")
    cache = ModelCache(ckpts, a.device)
    print(f"{len(cache.paths)} model(s): " + ", ".join(cache.paths), file=sys.stderr)
    build_app(cache).launch(server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
