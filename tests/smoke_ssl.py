"""CPU smoke test of ssl_finetune.py on a tiny real-audio cache: loads, trains a few steps, writes every output file,
and an interrupted run (halted after epoch 1, then resumed) gives the same test probabilities as an uninterrupted run.

  python tests/smoke_ssl.py --arch whisper --audio-root ../data/audio --work <dir> [--tiny]
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from tiny_cache import make_tiny_cache  # noqa: E402

FILES = ["best.pt", "history.csv", "step_log.csv", "test_predictions.csv", "test_embeddings.npy", "test_metrics.json",
         "grad_norms.csv", "weight_drift.csv", "val_predictions.csv"]


def run(args, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "ssl_finetune.py"), "train"] + args, capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--top-n", type=int, default=12)
    a = ap.parse_args()
    cache = os.path.join(a.work, "cache")
    if not os.path.exists(os.path.join(cache, "waves.f16.done")):
        make_tiny_cache(cache, a.audio_root, os.path.join(ROOT, "docs/results/splits/splits.csv"))
    base = ["--arch", a.arch, "--data", os.path.join(cache, "data"), "--cache", cache, "--epochs", "2", "--samples-per-epoch", "8",
            "--batch", "4", "--eval-batch", "8", "--device", "cpu", "--top-n", str(a.top_n)] + (["--tiny"] if a.tiny else [])
    A, B = os.path.join(a.work, f"{a.arch}_A"), os.path.join(a.work, f"{a.arch}_B")
    shutil.rmtree(A, ignore_errors=True); shutil.rmtree(B, ignore_errors=True)
    rc, out = run(base + ["--out", A])
    print("\n".join(out.strip().splitlines()[-6:]))
    assert rc == 0, "uninterrupted run failed"
    missing = [f for f in FILES if not os.path.exists(os.path.join(A, f))]
    assert not missing, f"missing output files {missing}"
    assert not os.path.exists(os.path.join(A, "last.pt")), "last.pt not deleted after a finished run"
    rc, out = run(base + ["--out", B], {"SSL_HALT_AFTER_EPOCH": "1"})
    assert rc != 0 and os.path.exists(os.path.join(B, "last.pt")) and not os.path.exists(os.path.join(B, "test_metrics.json")), out[-500:]
    rc, out = run(base + ["--out", B])
    assert rc == 0 and "resuming after epoch 1" in out, out[-800:]
    pa, pb = pd.read_csv(os.path.join(A, "test_predictions.csv")), pd.read_csv(os.path.join(B, "test_predictions.csv"))
    cols = [c for c in pa.columns if c.startswith("p_")]
    diff = float(np.abs(pa[cols].values - pb[cols].values).max())
    ha, hb = pd.read_csv(os.path.join(A, "history.csv")), pd.read_csv(os.path.join(B, "history.csv"))
    print(f"files ok; last.pt deleted; resumed run printed 'resuming after epoch 1'; max |p_resumed - p_uninterrupted| = {diff:.2e}; "
          f"history rows {len(ha)}/{len(hb)}")
    assert diff < 1e-4 and len(ha) == len(hb) == 2
    print("SMOKE OK", a.arch)


if __name__ == "__main__":
    main()
