"""Phase 5: threshold-calibration sensitivity analysis on the 180 stored runs (no retraining).

Thresholds (90/95/99th percentile, NumPy 'linear') are computed ONLY from each run's stored
normal calibration scores. Test labels are used only to REPORT recall / false-positive rate.
The primary decision rule stays the 95th percentile; nothing here selects a threshold.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import figstyle; figstyle.apply()
import matplotlib.pyplot as plt
from mvtec_vae.config import CATEGORIES

QS = (0.90, 0.95, 0.99)
MODELS = ("ae", "vae_0.1", "vae_1", "vae_4")

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

def ks(a, b):
    g = np.sort(np.concatenate([a, b]))
    return float(np.max(np.abs(np.searchsorted(np.sort(a), g, side="right")/len(a)
                               - np.searchsorted(np.sort(b), g, side="right")/len(b))))

def load_preds(p):
    with open(p) as f:
        return list(csv.DictReader(f))

rows, dist = [], []
for cat in CATEGORIES:
    for run in sorted(Path("outputs_all", cat).glob("*_seed*")):
        cal = json.loads((run/"calibration.json").read_text())
        preds = load_preds(run/"evaluation/predictions.csv")
        model, seed = cal["model"], cal["seed"]
        for rule in ("top1", "mean"):
            c = np.array(cal["calibration_scores"][rule])
            s = np.array([float(r[f"{rule}_score"]) for r in preds])
            y = np.array([int(r["is_defective"]) for r in preds], bool)
            normal, defect = s[~y], s[y]
            for q in QS:
                t = float(np.quantile(c, q, method="linear"))
                fp, tp = int((normal > t).sum()), int((defect > t).sum())
                lo, hi = wilson(fp, len(normal))
                rows.append({"category": cat, "model": model, "seed": seed, "rule": rule, "percentile": int(q*100),
                    "n_calibration": len(c), "n_normal_test": len(normal), "n_defective_test": len(defect),
                    "threshold": t, "defect_recall": tp/len(defect), "normal_fpr": fp/len(normal),
                    "normal_fpr_wilson95_low": lo, "normal_fpr_wilson95_high": hi})
            dist.append({"category": cat, "model": model, "seed": seed, "rule": rule, "n_calibration": len(c),
                "n_normal_test": len(normal), "cal_median": float(np.median(c)), "normal_test_median": float(np.median(normal)),
                "defective_test_median": float(np.median(defect)),
                "median_ratio_normal_test_over_cal": float(np.median(normal)/np.median(c)),
                "ks_cal_vs_normal_test": ks(c, normal),
                "p_normal_test_gt_cal": float((normal[:, None] > c[None, :]).mean() + 0.5*(normal[:, None] == c[None, :]).mean()),
                "cal_max_over_normal_test_max": float(c.max()/normal.max())})
assert len(rows) == 180*2*3
def dump(path, data):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
dump("results/threshold_sensitivity_per_run.csv", rows)
dump("results/calibration_vs_test_distribution_per_run.csv", dist)

# aggregate: category-mean over seeds, then macro over categories, by model/percentile (top1 and mean rules)
agg = []
for rule in ("top1", "mean"):
    for m in MODELS:
        for q in (90, 95, 99):
            sel = [r for r in rows if r["rule"] == rule and r["model"] == m and r["percentile"] == q]
            bycat = defaultdict(list)
            for r in sel: bycat[r["category"]].append(r)
            rec = np.mean([np.mean([x["defect_recall"] for x in v]) for v in bycat.values()])
            fpr = np.mean([np.mean([x["normal_fpr"] for x in v]) for v in bycat.values()])
            cells = [np.mean([x["normal_fpr"] for x in v]) for v in bycat.values()]
            agg.append({"rule": rule, "model": m, "percentile": q, "macro_defect_recall": rec, "macro_normal_fpr": fpr,
                        "categories_with_mean_fpr_gt_5pct": int(sum(c > 0.05 for c in cells)),
                        "categories_with_mean_fpr_gt_nominal": int(sum(c > 1 - q/100 for c in cells))})
dump("results/threshold_sensitivity_summary.csv", agg)

# per-category (all models pooled), top1 rule
percat = []
for cat in CATEGORIES:
    d = [r for r in dist if r["category"] == cat and r["rule"] == "top1"]
    entry = {"category": cat, "n_calibration": d[0]["n_calibration"], "n_normal_test": d[0]["n_normal_test"],
             "median_ratio_normal_test_over_cal": float(np.median([x["median_ratio_normal_test_over_cal"] for x in d])),
             "mean_ks": float(np.mean([x["ks_cal_vs_normal_test"] for x in d])),
             "mean_p_normal_test_gt_cal": float(np.mean([x["p_normal_test_gt_cal"] for x in d]))}
    for q in (90, 95, 99):
        s = [r for r in rows if r["category"] == cat and r["rule"] == "top1" and r["percentile"] == q]
        entry[f"fpr_p{q}"] = float(np.mean([x["normal_fpr"] for x in s])); entry[f"recall_p{q}"] = float(np.mean([x["defect_recall"] for x in s]))
    percat.append(entry)
dump("results/threshold_sensitivity_by_category.csv", percat)
for a in agg:
    if a["rule"] == "top1": print(a)
print([(p["category"], round(p["median_ratio_normal_test_over_cal"], 2), round(p["mean_p_normal_test_gt_cal"], 2), p["n_calibration"], p["n_normal_test"], round(p["fpr_p95"], 2), round(p["fpr_p99"], 2)) for p in percat])

# Figure 1: macro recall/FPR vs percentile per model
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for i, m in enumerate(MODELS):
    for k, key in enumerate(("macro_defect_recall", "macro_normal_fpr")):
        v = [a[key] for a in agg if a["rule"] == "top1" and a["model"] == m]
        ax[k].plot([90, 95, 99], v, marker="o", ms=5, lw=1.5, color=figstyle.PAL[i], label=m)
ax[1].plot([90, 95, 99], [.10, .05, .01], ls=":", color="k", lw=1, label="nominal (1 − q)")
ax[0].set_title("Defect recall"); ax[1].set_title("Normal-test false-positive rate")
for a in ax: a.set_xticks([90, 95, 99]); a.set_xlabel("Calibration percentile (primary rule = 95)"); a.set_ylim(0, None)
ax[1].legend(fontsize=8)
fig.suptitle("Threshold sensitivity, top-1% score, macro over 15 categories (mean of 3 seeds); sensitivity analysis only", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/threshold_sensitivity.png")

# Figure 2: calibration vs normal-test vs defective ECDFs for carpet and leather (AE and VAE beta=1, seed 0)
fig, ax = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True)
for i, cat in enumerate(("carpet", "leather")):
    for j, m in enumerate(("ae", "vae_1")):
        run = Path("outputs_all", cat, f"{m}_seed0")
        cal = json.loads((run/"calibration.json").read_text()); preds = load_preds(run/"evaluation/predictions.csv")
        s = np.array([float(r["top1_score"]) for r in preds]); y = np.array([int(r["is_defective"]) for r in preds], bool)
        a = ax[i, j]
        for arr, lab, col in ((np.array(cal["calibration_scores"]["top1"]), f"normal calibration (n={len(cal['calibration_scores']['top1'])})", figstyle.PAL[0]),
                              (s[~y], f"normal test (n={(~y).sum()})", figstyle.PAL[1]), (s[y], f"defective test (n={y.sum()})", figstyle.PAL[5])):
            x = np.sort(arr); a.step(x, np.arange(1, len(x)+1)/len(x), where="post", color=col, lw=1.6, label=lab)
        for q, ls in zip(QS, (":", "-", "--")):
            a.axvline(np.quantile(cal["calibration_scores"]["top1"], q), color="#555", ls=ls, lw=.9)
        a.set_title(f"{cat}, {m}, seed 0"); a.set_xlabel("top-1% score"); a.legend(fontsize=7, loc="lower right")
        if j == 0: a.set_ylabel("ECDF")
fig.suptitle("Vertical lines: 90th (dotted), 95th (solid, primary), 99th (dashed) calibration percentiles", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/calibration_vs_test_ecdf_carpet_leather.png")
