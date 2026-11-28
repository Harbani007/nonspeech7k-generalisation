"""Existence / sanity checks for the college GPU server. Prints PASS/FAIL lines and exits 1 if any check fails.

  python server/check_setup.py --stage pre     # before anything: GPU, torch unchanged, files from the earlier session, Hugging Face
  python server/check_setup.py --stage waves   # after `ast_finetune.py waves --edge-hold`: cache complete and same clips as the AST runs
  python server/check_setup.py --stage train   # before launching training: waves + free disk
"""
import argparse
import glob
import os
import shutil
import sys

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pre", "waves", "train"], required=True)
    ap.add_argument("--work", default="/workspace/work")
    ap.add_argument("--audio", default="/workspace/data/audio")
    ap.add_argument("--splits", default="/workspace/splits")
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    a = ap.parse_args()
    import torch
    waves, fb, runs = (os.path.join(a.work, d) for d in ("waves_pc200_edgefix", "fbank_pc200", "runs_k0_pc200"))
    if a.stage == "pre":
        check("CUDA available", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
        snap = os.path.join(a.work, "torch_version.txt")
        if os.path.exists(snap):
            check("torch version unchanged since the snapshot", open(snap).read().strip() == torch.__version__,
                  f"{open(snap).read().strip()} -> {torch.__version__}")
        else:
            open(snap, "w").write(torch.__version__)
            print(f"INFO torch version snapshot written: {torch.__version__} (run this stage again after pip install)")
        n_wav = len(glob.glob(os.path.join(a.audio, "**", "*.wav"), recursive=True))
        check("audio files (expect 7014)", n_wav == 7014, n_wav)
        check("splits.csv", os.path.exists(os.path.join(a.splits, "splits.csv")))
        check("AST filterbank clips.csv", os.path.exists(os.path.join(fb, "clips.csv")))
        n_runs = len(glob.glob(os.path.join(runs, "ast_*/test_metrics.json")))
        check("finished AST runs (expect 15)", n_runs == 15, n_runs)
        check("AST best.pt present for all finished runs", len(glob.glob(os.path.join(runs, "ast_*/best.pt"))) >= n_runs)
        try:
            from transformers import AutoConfig, AutoFeatureExtractor
            for name in ("openai/whisper-small", "microsoft/wavlm-base-plus"):
                AutoConfig.from_pretrained(name)
                AutoFeatureExtractor.from_pretrained(name)
            check("Hugging Face reachable (whisper-small, wavlm-base-plus configs)", True)
        except Exception as e:  # noqa: BLE001
            check("Hugging Face reachable", False, repr(e)[:150])
    if a.stage in ("waves", "train"):
        import numpy as np
        import pandas as pd
        done = os.path.join(waves, "waves.f16.done")
        check("waves cache finished", os.path.exists(done))
        if os.path.exists(done):
            c, c0 = pd.read_csv(os.path.join(waves, "clips.csv")), pd.read_csv(os.path.join(fb, "clips.csv"))
            check("waves.f16.done equals number of clips", int(open(done).read()) == len(c), f"{open(done).read()} / {len(c)}")
            check("same clip selection as the AST runs (row, part, filename)",
                  len(c) == len(c0) and (c.row.values == c0.row.values).all() and (c.part.values == c0.part.values).all()
                  and (c.filename.values == c0.filename.values).all(), f"{len(c)} vs {len(c0)} clips")
            check("partition sizes train/val/test = 1355/727/1160 (<=200 per class train)",
                  tuple(c.part.value_counts().reindex(["train", "val", "test"])) == (1355, 727, 1160), dict(c.part.value_counts()))
            W = np.load(os.path.join(waves, "waves.f16"), mmap_mode="r")
            check("waves shape", W.shape == (len(c), 64000), W.shape)
            check("waves not all zero", float(np.abs(np.asarray(W[:50], np.float32)).max()) > 0)
    if a.stage == "train":
        free = shutil.disk_usage(a.work).free / 1e9
        check(f"free disk >= {a.min_free_gb:.0f} GB", free >= a.min_free_gb, f"{free:.0f} GB")
        check("splits.csv", os.path.exists(os.path.join(a.splits, "splits.csv")))
    print("ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
