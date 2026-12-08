"""Phase 4 aggregation: tables and figures for the targeted exploratory follow-up (A/B/C).

Exploratory: the four categories were chosen after inspecting the original benchmark results.
All numbers come from outputs_followup/; original outputs are untouched. No configuration is
selected or dropped on test AUROC; every completed run is reported.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import figstyle; figstyle.apply()
import matplotlib.pyplot as plt

CATS = ("carpet", "tile", "leather", "bottle")
CFG = {"A": ("A_std_original_selection", "A: standard, orig. selection"),
       "B": ("B_std_post_warmup", "B: standard, post-warm-up sel."),
       "C": ("C_freebits_post_warmup", "C: free bits λ=0.1, post-warm-up")}
COL = {"A": figstyle.PAL[1], "B": figstyle.PAL[0], "C": figstyle.PAL[2]}
rows = []
for k, (d, _) in CFG.items():
    for cat in CATS:
        for run in sorted(Path("outputs_followup", d, cat).glob("vae_1_seed*")):
            if not (run / "evaluation/metrics.json").is_file():
                continue
            m = json.loads((run / "evaluation/metrics.json").read_text())
            sm = json.loads((run / "training_summary.json").read_text())
            sel = sm["selected_epoch_stats"]
            t, me = m["image"]["top1"], m["image"]["mean"]
            rows.append({"config": k, "category": cat, "seed": m["seed"], "nominal_beta": sm["nominal_beta"],
                "checkpoint_selection": sm["checkpoint_selection"], "free_bits": sm["free_bits"],
                "selected_epoch": sm["selected_epoch"], "effective_beta_at_selected": sm["effective_beta_at_selected_epoch"],
                "epochs_completed": sm["epochs_completed"], "validation_mse": sm["best_validation_mse"],
                "raw_kl_nats_validation": sel["validation_kl_nats"], "raw_kl_nats_train": sel["train_kl_nats"],
                "kl_penalty_nats_train": sel["train_kl_penalty_per_image_value"] * 49152,
                "raw_kl_below_1_nat": int(sel["validation_kl_nats"] < 1.0),
                "active_units": sel["validation_active_units"],
                "auroc_top1": t["auroc"], "auroc_top1_ci_low": t["auroc_ci95"][0], "auroc_top1_ci_high": t["auroc_ci95"][1],
                "auroc_mean": me["auroc"], "pixel_auroc": m["pixel"]["auroc"],
                "defect_recall_top1_p95": t["defect_recall"], "normal_fpr_top1_p95": t["normal_false_positive_rate"]})
if not rows:
    sys.exit("no completed runs")
Path("results/followup").mkdir(parents=True, exist_ok=True)
def dump(p, data):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
dump("results/followup/followup_per_run.csv", rows)
METRICS = ["selected_epoch", "effective_beta_at_selected", "validation_mse", "raw_kl_nats_validation", "active_units",
           "auroc_top1", "auroc_mean", "pixel_auroc", "defect_recall_top1_p95", "normal_fpr_top1_p95"]
seeds_done = sorted({r["seed"] for r in rows})
summ = []
for k in CFG:
    for cat in CATS + ("ALL",):
        r = [x for x in rows if x["config"] == k and (cat == "ALL" or x["category"] == cat)]
        if not r: continue
        e = {"config": k, "category": cat, "n_runs": len(r), "n_raw_kl_below_1_nat": sum(x["raw_kl_below_1_nat"] for x in r)}
        for mname in METRICS:
            v = np.array([x[mname] for x in r], float)
            e[f"{mname}_mean"] = float(v.mean()); e[f"{mname}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        summ.append(e)
dump("results/followup/followup_summary_by_config_category.csv", summ)

# paired differences (same category + seed => same init and data order)
by = {(x["config"], x["category"], x["seed"]): x for x in rows}
pair = []
for a, b in (("B", "A"), ("C", "B"), ("C", "A")):
    for (k, cat, s), x in by.items():
        if k == a and (b, cat, s) in by:
            y = by[(b, cat, s)]
            pair.append({"contrast": f"{a}-{b}", "category": cat, "seed": s,
                         **{f"d_{m}": x[m] - y[m] for m in METRICS}})
if pair: dump("results/followup/followup_paired_differences.csv", pair)
psum = []
for c in ("B-A", "C-B", "C-A"):
    p = [x for x in pair if x["contrast"] == c]
    if p:
        e = {"contrast": c, "n_pairs": len(p)}
        for m in ("auroc_top1", "auroc_mean", "pixel_auroc", "active_units", "raw_kl_nats_validation", "validation_mse"):
            v = np.array([x[f"d_{m}"] for x in p]); e[f"mean_d_{m}"] = float(v.mean())
            e[f"n_pairs_improved_{m}"] = int((v > 0).sum())
        psum.append(e)
if psum: dump("results/followup/followup_paired_summary.csv", psum)
print("seeds with results:", seeds_done, "runs:", len(rows))
for e in summ:
    if e["category"] == "ALL" or True:
        print(e["config"], e["category"], e["n_runs"], "kl<1:", e["n_raw_kl_below_1_nat"], "KL %.1f" % e["raw_kl_nats_validation_mean"], "AU %.1f" % e["active_units_mean"],
              "ep %.0f" % e["selected_epoch_mean"], "AUROC top1 %.3f mean %.3f pix %.3f" % (e["auroc_top1_mean"], e["auroc_mean_mean"], e["pixel_auroc_mean"]))
for e in psum: print(e)

# ---- Figure 1: collapse indicators
def strip(ax, key, ylabel, log=False):
    for ci, cat in enumerate(CATS):
        for j, k in enumerate(CFG):
            r = [x for x in rows if x["config"] == k and x["category"] == cat]
            xs = ci + (j - 1) * 0.26
            ys = [max(x[key], 1e-3) if log else x[key] for x in r]
            ax.scatter([xs] * len(ys) if len(ys) == 1 else xs + np.linspace(-.05, .05, len(ys)), ys, s=26, color=COL[k], lw=0, alpha=.9,
                       label=CFG[k][1] if ci == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels(CATS); ax.set_ylabel(ylabel)
xc = {(r["config"], r["category"], int(r["seed"])): int(r["dims_kl_gt_0.1_nat"])
      for r in csv.DictReader(open("results/followup/followup_kl_dims_crosscheck.csv"))}
for r in rows: r["dims_kl_gt_0.1"] = xc[(r["config"], r["category"], r["seed"])]
dump("results/followup/followup_per_run.csv", rows)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
strip(ax[2], "dims_kl_gt_0.1", "Dims with batch-mean KL > 0.1 nat (of 32)"); ax[2].set_title("Scale-aware cross-check"); ax[2].set_ylim(-1, 33)
strip(ax[0], "raw_kl_nats_validation", "Raw KL on normal validation (nats; floor 1e-3)", log=True); ax[0].set_yscale("log")
ax[0].axhline(1, color="#D55E00", ls="--", lw=1); ax[0].set_title("Raw KL divergence at selected epoch")
strip(ax[1], "active_units", "Active latent dims (of 32)"); ax[1].set_title("Active latent dimensions (var μ > 0.01)"); ax[1].set_ylim(-1, 33)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8)
fig.suptitle(f"Exploratory follow-up, β=1, seeds {seeds_done}: one dot per run. Raw (unadjusted) KL even for free bits", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/followup_collapse_indicators.png")

# ---- Figure 2: AUROC comparison
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
for a, key, title in zip(ax, ("auroc_top1", "auroc_mean", "pixel_auroc"), ("Image AUROC, top-1% score (primary)", "Image AUROC, whole-image mean error", "Pixel AUROC")):
    strip(a, key, "AUROC"); a.axhline(.5, color="#999", lw=.8, ls=":"); a.set_title(title)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8)
fig.suptitle("Exploratory follow-up: does less collapse help detection? (every completed run shown; chance = 0.5)", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/followup_auroc_comparison.png")

# ---- Figure 3: change in active units vs change in AUROC, C - B paired
p = [x for x in pair if x["contrast"] == "C-B"]
if p:
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for ci, cat in enumerate(CATS):
        q = [x for x in p if x["category"] == cat]
        ax.scatter([x["d_active_units"] for x in q], [x["d_auroc_top1"] for x in q], s=30, color=figstyle.PAL[ci], lw=0, label=cat)
    ax.axhline(0, color="#999", lw=.8); ax.axvline(0, color="#999", lw=.8)
    ax.set_xlabel("Δ active units (C − B)"); ax.set_ylabel("Δ image AUROC top-1% (C − B)"); ax.legend(fontsize=7)
    ax.set_title("Paired (same seed): more active dims ⇒ better AUROC?", fontsize=9)
    fig.savefig("results/figures/followup_delta_activeunits_vs_delta_auroc.png")
