"""Cross-model comparison for docs/PREREGISTRATION_SPEECH_MODELS.md (H1-H4) from files written by the other scripts.

Inputs (all optional except --runs):
  --runs   dir with the run folders (test_predictions.csv)                      -> H1  macro-F1, all 1,160 test clips
  --bg20   background_probe.py --edge-hold --fg-db 20 output dir                -> H2  background-only macro-F1 (primary)
  --bg30   same at 30 dB                                                        -> H3
  --swap   swap_probe.py output dir (all systems scored in one invocation)      -> H4  swap effect delta, 20 dB matched arm
Every difference is "system - reference" (default reference: AST-FT ordinary), paired over recordings: one bootstrap
resamples recordings (source groups), the seeds of a system are averaged inside every resample. Verdicts follow the
registered decision rule (95% CI excludes 0 in the hypothesised direction = supported; opposite = opposite effect; else
no detectable difference); the 97.5% CI (Holm for the two primary H2 comparisons) is reported next to it.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from dl_data import CLASSES
from dl_metrics import macro_f1

K = len(CLASSES)
SYSTEMS = {  # run-name prefix (without _s<seed>) -> label
    "ast_ft_source_disjoint_standard": "AST-FT ordinary",
    "whisper_ft_source_disjoint_standard": "Whisper-small FT",
    "wavlm_ft_source_disjoint_standard": "WavLM Base+ FT",
}
REF = "ast_ft_source_disjoint_standard"
ALL_LABELS = {  # for the final table: probe/run prefix -> dl_report label
    **SYSTEMS,
    "ast_ft_source_disjoint_source": "AST-FT source-balanced",
    "ast_ftsc_source_disjoint_standard": "AST-FT cross-source contrastive",
    "ast_ftsc_source_disjoint_source": "AST-FT combined",
}


# ---- pure functions (unit-tested) -------------------------------------------------------------------------------
def verdict(lo, hi, diff, hypothesised=0):
    """hypothesised: -1 (difference expected < 0), +1 (> 0), 0 (any difference)."""
    if not (lo > 0 or hi < 0):
        return "no detectable difference"
    if hypothesised == 0:
        return "difference detected"
    return "supported" if np.sign(diff) == hypothesised else "opposite effect"


def boot_samples(stat, groups, n=2000, seed=12345):
    """stat(ix) -> 1-D array; resample groups with replacement. Returns (point (m,), samples (n, m))."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    pos = [np.where(groups == g)[0] for g in uniq]
    rng = np.random.default_rng(seed)
    point = np.asarray(stat(np.arange(len(groups))), float)
    B = np.array([stat(np.concatenate([pos[j] for j in rng.integers(0, len(uniq), len(uniq))])) for _ in range(n)], float)
    return point, B


def ci(samples, level=95.0):
    a = (100 - level) / 2
    return np.percentile(samples, [a, 100 - a], axis=0)


def mean_f1(y, preds, ix):
    return float(np.mean([macro_f1(y[ix], p[ix], K) for p in preds]))


def macro_recall(y, correct):
    r = [np.mean(correct[y == c]) for c in range(K) if (y == c).any()]
    return float(np.mean(r))


# ---- loading ----------------------------------------------------------------------------------------------------
def prefix(run):
    return run.rsplit("_s", 1)[0]


def load_test_runs(runs):
    """prefix -> (filenames, y, group, [pred arrays aligned to the first run's filename order])"""
    out = {}
    for d in sorted(glob.glob(os.path.join(runs, "*_s[0-9]*"))):
        f = os.path.join(d, "test_predictions.csv")
        if not os.path.exists(f) or not os.path.exists(os.path.join(d, "test_metrics.json")):
            continue
        out.setdefault(prefix(os.path.basename(d)), []).append(pd.read_csv(f))
    res = {}
    for k, L in out.items():
        assert all((x.filename.values == L[0].filename.values).all() for x in L), f"{k}: runs differ in clip order"
        res[k] = (L[0].filename.values, L[0].y.values, L[0].group.values, [x.pred.values for x in L])
    return res


def load_probe(d):
    """(prefix, variant) -> dict(files, y, group, preds[list])  from background_probe_predictions.csv.gz"""
    df = pd.read_csv(os.path.join(d, "background_probe_predictions.csv.gz"))
    res = {}
    for (sysname, v), g in df.groupby(["system", "variant"]):
        runs = [r for _, r in g.groupby("run", sort=True)]
        files = runs[0].filename.values
        assert all((r.filename.values == files).all() for r in runs)
        res[(sysname, v)] = dict(files=files, y=runs[0].y.values, group=runs[0].group.values, preds=[r.pred.values for r in runs])
    return res


def load_swap(d, data):
    """prefix -> dict(arm -> (y, group, same_correct (n,), diff_correct (n,)))"""
    sp = pd.read_csv(os.path.join(data, "splits.csv")).drop_duplicates("filename").set_index("filename")
    per_run = {}
    for f in sorted(glob.glob(os.path.join(d, "runs", "*", "predictions.csv.gz"))):
        df = pd.read_csv(f)
        run = os.path.basename(os.path.dirname(f))
        targets = np.sort(df[df.condition == "orig"].target.unique())
        info = df[df.condition == "orig"].drop_duplicates("target").set_index("target").loc[targets]
        arms = {}
        for arm in ("m20", "m30"):
            same = df[df.condition == f"same_{arm}"].set_index("target").loc[targets]
            dif = df[df.condition.str.match(rf"^diff_\d_{arm}$")]
            dif = dif.assign(ok=(dif.pred == dif.y)).groupby("target").ok.mean().loc[targets]
            arms[arm] = ((same.pred == same.y).astype(float).values, dif.values)
        per_run[run] = (targets, info.y.values, sp.loc[info.target_file.values, "group"].values, arms)
    res = {}
    for run, (t, y, g, arms) in per_run.items():
        e = res.setdefault(prefix(run), dict(t=t, y=y, g=g, runs=[]))
        assert (e["t"] == t).all(), "runs score different targets"
        e["runs"].append(arms)
    out = {}
    for p, e in res.items():
        out[p] = {arm: (e["y"], e["g"], np.mean([r[arm][0] for r in e["runs"]], 0), np.mean([r[arm][1] for r in e["runs"]], 0))
                  for arm in ("m20", "m30")}
    return out


# ---- comparison -------------------------------------------------------------------------------------------------
def paired_rows(hyp, metric, statfns, y_group, labels, ref, hypothesised, n, note=""):
    """statfns: label -> stat(ix) -> float. One row per system vs reference."""
    rows = []
    others = [k for k in labels if k != ref]
    names = [ref] + others
    stat = lambda ix: [statfns[k](ix) for k in names]  # noqa: E731
    point, B = boot_samples(stat, y_group, n)
    lo95, hi95 = ci(B, 95)
    for k, nm in enumerate(names):
        rows.append(dict(hypothesis=hyp, metric=metric, system=labels[nm], comparison="(level)", estimate=point[k],
                         ci_lo=lo95[k], ci_hi=hi95[k], verdict="", note=note))
    for k, nm in enumerate(others, start=1):
        d = B[:, k] - B[:, 0]
        l95, h95 = np.percentile(d, [2.5, 97.5])
        l975, h975 = np.percentile(d, [1.25, 98.75])
        rows.append(dict(hypothesis=hyp, metric=metric, system=labels[nm], comparison=f"{labels[nm]} - {labels[ref]}",
                         estimate=point[k] - point[0], ci_lo=l95, ci_hi=h95, ci_lo_holm=l975, ci_hi_holm=h975,
                         verdict=verdict(l95, h95, point[k] - point[0], hypothesised),
                         verdict_holm=verdict(l975, h975, point[k] - point[0], hypothesised), note=note))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True, help="dir with splits.csv")
    ap.add_argument("--bg20")
    ap.add_argument("--bg30")
    ap.add_argument("--swap")
    ap.add_argument("--system-comparison", help="dl_report.py system_comparison.csv (for the full table)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []

    T = load_test_runs(a.runs)
    have = {k: v for k, v in SYSTEMS.items() if k in T}
    assert REF in have, f"reference system {REF} has no finished runs under {a.runs}"
    print("systems with finished runs:", {SYSTEMS[k]: len(T[k][3]) for k in have})
    f0, y0, g0, _ = T[REF]
    for k in have:
        assert (T[k][0] == f0).all(), f"{k}: different test clips from the reference"
    rows += paired_rows("H1", "macro-F1, all test clips", {k: (lambda ix, k=k: mean_f1(y0, T[k][3], ix)) for k in have}, g0, have,
                        REF, 0, a.boot)
    if len(have) > 2 and "whisper_ft_source_disjoint_standard" in have and "wavlm_ft_source_disjoint_standard" in have:
        w, v = "whisper_ft_source_disjoint_standard", "wavlm_ft_source_disjoint_standard"
        rows += [r for r in paired_rows("H1b", "macro-F1, all test clips", {k: (lambda ix, k=k: mean_f1(y0, T[k][3], ix)) for k in (w, v)},
                                        g0, {w: have[w], v: have[v]}, w, 0, a.boot) if r["comparison"] != "(level)"]

    for tag, d, hyp in (("20 dB", a.bg20, "H2"), ("30 dB", a.bg30, "H3")):
        if not d:
            continue
        P = load_probe(d)
        for var in ("background", "full", "foreground"):
            keys = {k: (k, var) for k in have if (k, var) in P}
            if REF not in keys:
                continue
            ref = P[keys[REF]]
            for k in keys:
                assert (P[keys[k]]["files"] == ref["files"]).all(), f"{k}: different probe clips"
            sf = {k: (lambda ix, k=k: mean_f1(ref["y"], P[keys[k]]["preds"], ix)) for k in keys}
            h = (hyp if var == "background" else hyp + "-sec")
            rows += paired_rows(h, f"{var}-only macro-F1 ({tag}, edge-fixed)" if var != "full" else f"full-clip macro-F1 on the probe subset ({tag})",
                                sf, ref["group"], {k: have[k] for k in keys}, REF, -1 if var == "background" else 0, a.boot,
                                note=f"{len(ref['y'])} eligible clips")
        if all((k, v) in P for k in have for v in ("background", "full")):
            ref = P[(REF, "full")]
            ratio = {k: (lambda ix, k=k: mean_f1(ref["y"], P[(k, "background")]["preds"], ix) /
                         max(mean_f1(ref["y"], P[(k, "full")]["preds"], ix), 1e-9)) for k in have}
            rows += paired_rows(hyp + "-sec", f"reliance ratio background/full macro-F1 ({tag})", ratio, ref["group"], have, REF, 0, a.boot)

    if a.swap:
        S = load_swap(a.swap, a.data)
        for arm, tag, hyp in (("m20", "20 dB matched", "H4"), ("m30", "30 dB matched", "H4-sec")):
            keys = {k: have[k] for k in have if k in S}
            if REF not in keys:
                continue
            y, g, _, _ = S[REF][arm]
            sf = {k: (lambda ix, k=k: macro_recall(S[k][arm][0][ix], S[k][arm][2][ix]) - macro_recall(S[k][arm][0][ix], S[k][arm][3][ix])) for k in keys}
            rows += paired_rows(hyp, f"swap effect delta ({tag})", sf, g, keys, REF, -1 if arm == "m20" else 0, a.boot,
                                note="same-class donor minus different-class donors, macro-recall")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "speech_models_comparison.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    cols = ["hypothesis", "metric", "comparison", "estimate", "ci_lo", "ci_hi", "verdict", "verdict_holm"]
    print(R[cols].round(3).to_string(index=False))

    # one table for STATE.md: accuracy, macro-F1, background reliance, swap effect for every system that has them
    if a.system_comparison and os.path.exists(a.system_comparison):
        sc = pd.read_csv(a.system_comparison)
        sc = sc[sc.evaluation == "source-disjoint test"].set_index("system")
        tab = []
        for label in sc.index:
            r = dict(system=label, seeds=sc.loc[label, "seeds"], accuracy=sc.loc[label, "accuracy"], macro_f1=sc.loc[label, "macro_f1"],
                     macro_f1_ci=f"[{sc.loc[label, 'ci_lo']:.3f}, {sc.loc[label, 'ci_hi']:.3f}]")
            for tag, d in (("bg20", a.bg20), ("bg30", a.bg30)):
                if d:
                    bp = pd.read_csv(os.path.join(d, "background_probe_results.csv"))
                    lab = {v: k for k, v in ALL_LABELS.items()}.get(label)
                    for var in ("background", "full"):
                        m = bp[(bp.system == lab) & (bp.variant == var)]
                        r[f"{tag}_{var}"] = f"{m.macro_f1.iloc[0]:.3f} [{m.ci_lo.iloc[0]:.3f}, {m.ci_hi.iloc[0]:.3f}]" if len(m) else "not probed"
            if a.swap:
                se = pd.read_csv(os.path.join(a.swap, "swap_effects.csv"))
                lab = {v: k for k, v in ALL_LABELS.items()}.get(label)
                m = se[(se.system == lab) & (se.effect == "swap effect: same - different") & (se.arm == "m20")]
                r["swap_delta_20dB"] = f"{m.estimate.iloc[0]:+.3f} [{m.ci_lo.iloc[0]:+.3f}, {m.ci_hi.iloc[0]:+.3f}]" if len(m) else "not probed"
            tab.append(r)
        T2 = pd.DataFrame(tab)
        T2.to_csv(os.path.join(a.out, "final_table.csv"), index=False)
        print("\n" + T2.round(3).to_string(index=False))
        with open(os.path.join(a.out, "final_table.md"), "w") as f:
            f.write("| " + " | ".join(T2.columns) + " |\n|" + "---|" * len(T2.columns) + "\n")
            for _, r in T2.iterrows():
                f.write("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |\n")


if __name__ == "__main__":
    main()
