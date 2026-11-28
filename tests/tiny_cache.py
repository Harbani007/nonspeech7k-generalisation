"""Build a tiny waveform cache (same format as `ast_finetune.py waves`) from a few real clips, for CPU smoke tests.

  python tests/tiny_cache.py --audio-root ../data/audio --out <dir>   # writes splits.csv, clips.csv, waves.f16, fgmask.f16
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ast_finetune import WAVE_LEN  # noqa: E402


def make_tiny_cache(out, audio_root, splits_csv, n_train=3, n_val=2, n_test=4, edge_hold=True):
    from background_probe import masks_for
    from common import index_audio
    from features import load_mono
    from scipy.signal import resample_poly
    os.makedirs(out, exist_ok=True)
    sp = pd.read_csv(splits_csv)
    idx = index_audio(audio_root)
    sp = sp[sp.filename.isin(idx)]
    sel = []
    for part, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _, d in sp[sp.source_disjoint == part].groupby("y"):
            sel.append(d.head(n).assign(part=part))
    sel = pd.concat(sel)
    rows = sp.index.get_indexer(sel.index)
    full = pd.read_csv(splits_csv)
    rows = full.index[full.filename.isin(sel.filename)].values  # row ids in the ORIGINAL splits.csv
    order = {f: i for i, f in enumerate(sel.filename)}
    rows = np.array(sorted(rows, key=lambda r: order[full.filename.values[r]]))
    parts = sel.set_index("filename").part.loc[full.filename.values[rows]].values
    sp_dir = os.path.join(out, "data")
    os.makedirs(sp_dir, exist_ok=True)
    full.to_csv(os.path.join(sp_dir, "splits.csv"), index=False)
    pd.DataFrame({"row": rows, "part": parts, "filename": full.filename.values[rows]}).to_csv(os.path.join(out, "clips.csv"), index=False)
    W = np.zeros((len(rows), WAVE_LEN), np.float16)
    G = np.zeros_like(W)
    rng = np.random.default_rng(0)
    for i, r in enumerate(rows):
        x = resample_poly(load_mono(idx[full.filename.values[r]])[0], 1, 2).astype(np.float32)
        x = np.pad(x, (0, max(0, WAVE_LEN - len(x))))[:WAVE_LEN]
        g, _, _ = masks_for(x, 20.0, 50.0, rng, edge_hold=edge_hold)
        W[i], G[i] = x, g
    np.save(os.path.join(out, "waves.f16"), W)
    np.save(os.path.join(out, "fgmask.f16"), G)
    for f in ("waves.f16", "fgmask.f16"):  # np.save appends .npy
        os.replace(os.path.join(out, f + ".npy"), os.path.join(out, f))
    open(os.path.join(out, "waves.f16.done"), "w").write(str(len(rows)))
    return sp_dir, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs/results/splits/splits.csv"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(make_tiny_cache(a.out, a.audio_root, a.splits))
