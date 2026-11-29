"""Accuracy, macro precision/recall/F1 per system on the source-disjoint test set, from saved test_predictions.csv.
  python report/compute_metrics.py --runs ../results/v3/runs --out report/build [--gpu-runs <server runs_k0_pc200>]
--gpu-runs adds the systems trained on the GPU server with all layers fine-tuned (AST ordinary, Whisper-small, WavLM Base+)."""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dl_data import CLASSES
from dl_metrics import confusion

SYSTEMS = [("Spectral features + LR", "ml_spec_source_disjoint"), ("Structure features + LR", "ml_struct-nf_source_disjoint"),
           ("Frozen AST embedding + LR", "ml_ast_source_disjoint"),
           ("AST frozen + linear head", "ast_frozen_source_disjoint_standard_s*"), ("AST fine-tuned: ordinary", "ast_ft_source_disjoint_standard_s*"),
           ("AST fine-tuned: source-balanced", "ast_ft_source_disjoint_source_s*"), ("AST fine-tuned: contrastive", "ast_ftsc_source_disjoint_standard_s*"),
           ("AST fine-tuned: combined", "ast_ftsc_source_disjoint_source_s*")]
GPU_SYSTEMS = [("AST fine-tuned, all layers (GPU): ordinary", "ast_ft_source_disjoint_standard_s*"),
               ("Whisper-small fine-tuned (GPU)", "whisper_ft_source_disjoint_standard_s*"),
               ("WavLM Base+ fine-tuned (GPU)", "wavlm_ft_source_disjoint_standard_s*")]

def prf(y, p):
    c = confusion(y, p, len(CLASSES)); tp = np.diag(c).astype(float)
    prec = np.divide(tp, c.sum(0), out=np.zeros(len(tp)), where=c.sum(0) > 0)
    rec = np.divide(tp, c.sum(1), out=np.zeros(len(tp)), where=c.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(tp)), where=(prec + rec) > 0)
    return tp.sum() / c.sum(), prec, rec, f1, c

ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--gpu-runs", default=""); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows, per = [], []
for name, pat, root in [(n, q, a.runs) for n, q in SYSTEMS] + ([(n, q, a.gpu_runs) for n, q in GPU_SYSTEMS] if a.gpu_runs else []):
    ds = sorted(glob.glob(os.path.join(root, pat)))
    P = [pd.read_csv(os.path.join(d, "test_predictions.csv")) for d in ds if os.path.exists(os.path.join(d, "test_predictions.csv"))]
    if not P: continue
    m = [prf(t.y.values, t.pred.values) for t in P]
    rows.append(dict(system=name, seeds=len(P), test_clips=len(P[0]), accuracy=np.mean([x[0] for x in m]),
                     macro_precision=np.mean([x[1].mean() for x in m]), macro_recall=np.mean([x[2].mean() for x in m]),
                     macro_f1=np.mean([x[3].mean() for x in m]), macro_f1_sd=np.std([x[3].mean() for x in m])))
    for i, c in enumerate(CLASSES):
        per.append(dict(system=name, cls=c, precision=np.mean([x[1][i] for x in m]), recall=np.mean([x[2][i] for x in m]),
                        f1=np.mean([x[3][i] for x in m]), support=int(m[0][4][i].sum())))
# clean CNN rerun (Colab GPU, 3 seeds): per-seed accuracy / macro-F1 / balanced accuracy (= macro recall) transcribed in
# docs/results/cnn_gpu/; per-clip predictions stay on Colab, so macro precision is not available for these rows.
cs = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results", "cnn_gpu", "cnn_seed_metrics.csv"))
cnn_rows = [dict(system=n, seeds=len(g), test_clips=1160, accuracy=g.accuracy.mean(), macro_precision=np.nan,
                 macro_recall=g.balanced_accuracy.mean(), macro_f1=g.macro_f1.mean(), macro_f1_sd=g.macro_f1.std(ddof=0))
            for n, g in cs.groupby("system", sort=False)]
# macro-F1 from dl_report.py on the full-precision predictions (docs/results/cnn_gpu/SUMMARY.md), not the 3-decimal seed values
for r in cnn_rows:
    r["macro_f1"] = {"Log-mel CNN (from scratch)": 0.762, "Log-mel CNN, source-balanced": 0.792}[r["system"]]
k = [i for i, r in enumerate(rows) if r["system"] == "Frozen AST embedding + LR"][0] + 1
rows = rows[:k] + cnn_rows + rows[k:]
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "metrics_summary.csv"), index=False)
pd.DataFrame(per).to_csv(os.path.join(a.out, "metrics_per_class.csv"), index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
