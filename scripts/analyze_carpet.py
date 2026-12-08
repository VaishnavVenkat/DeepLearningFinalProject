"""Phase 6: carpet failure diagnostics from existing checkpoints and images (no retraining).

Descriptive only. Test labels are used to *describe* score/statistic differences; nothing here
tunes preprocessing, inverts scores, or selects models. Image statistics are computed on the same
128x128 tensors the models see.
"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import figstyle; figstyle.apply()
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mvtec_vae.checkpoints import load_checkpoint
from mvtec_vae.config import resolve_paths
from mvtec_vae.data import MVTecDataset
from mvtec_vae.metrics import binary_metrics
from mvtec_vae.scoring import score_batch

paths = resolve_paths()
SPLITS = ("train", "validation", "calibration", "test")

def load_groups(cat):
    root, man = paths.category_root(cat), paths.manifest(cat)
    g = {}
    for sp in ("train", "validation", "calibration"):
        ds = MVTecDataset(root, man, sp)
        g[sp] = {"x": torch.stack([ds[i]["image"] for i in range(len(ds))]), "type": ["good"]*len(ds)}
    ds = MVTecDataset(root, man, "test")
    recs = [ds[i] for i in range(len(ds))]
    g["test"] = {"x": torch.stack([r["image"] for r in recs]), "type": [r["defect_type"] for r in recs],
                 "mask": [r["mask"] for r in recs], "path": [r["image_path"] for r in recs]}
    return g

def image_stats(x):
    gray = x.mean(1)
    dx = (gray[:, :, 1:] - gray[:, :, :-1]).abs().mean((1, 2)); dy = (gray[:, 1:] - gray[:, :-1]).abs().mean((1, 2))
    return {"mean_intensity": gray.mean((1, 2)), "contrast_std": gray.std((1, 2)),
            "mean_R": x[:, 0].mean((1, 2)), "mean_G": x[:, 1].mean((1, 2)), "mean_B": x[:, 2].mean((1, 2)),
            "high_freq_energy": dx + dy}

def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def auc(neg, pos):
    return binary_metrics(np.r_[np.zeros(len(neg), bool), np.ones(len(pos), bool)], np.r_[neg, pos])[0]

out = {}
cat = "carpet"
g = load_groups(cat)
te_def = np.array([t != "good" for t in g["test"]["type"]])
groups = {"train": g["train"]["x"], "validation": g["validation"]["x"], "calibration": g["calibration"]["x"],
          "test_normal": g["test"]["x"][~torch.tensor(te_def)], "test_defective": g["test"]["x"][torch.tensor(te_def)]}
print({k: len(v) for k, v in groups.items()})

# ---- 1. image statistics by group, + descriptive AUROC of each statistic (defective vs normal test)
stats = {k: {n: v.numpy() for n, v in image_stats(x).items()} for k, x in groups.items()}
tab = []
for n in stats["train"]:
    row = {"statistic": n}
    for k in groups:
        row[f"{k}_mean"], row[f"{k}_sd"] = float(stats[k][n].mean()), float(stats[k][n].std(ddof=1))
    row["auc_defective_vs_test_normal"] = auc(stats["test_normal"][n], stats["test_defective"][n])
    dev = np.r_[stats["train"][n], stats["validation"][n], stats["calibration"][n]]
    row["auc_test_normal_vs_development_normal"] = auc(dev, stats["test_normal"][n])
    row["auc_calibration_vs_test_normal"] = auc(stats["calibration"][n], stats["test_normal"][n])
    tab.append(row)
with open("results/carpet_image_statistics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=tab[0].keys()); w.writeheader(); w.writerows(tab)
out["image_statistics"] = tab

# ---- 2/3. reconstruction scores for AE and VAE b=1, seeds 0-2, recomputed from checkpoints
scores, maps = {}, {}
for m in ("ae", "vae_1"):
    for s in range(3):
        model, _ = load_checkpoint(f"outputs_all/{cat}/{m}_seed{s}/best.pt", "cpu")
        for k, x in groups.items():
            _, e, sc = score_batch(model, x)
            scores[(m, s, k)] = {r: v.numpy() for r, v in sc.items()}
            if s == 0: maps[(m, k)] = e.numpy()
        # sanity: recomputed test scores equal stored predictions (CPU vs original MPS, tolerance)
        stored = list(csv.DictReader(open(f"outputs_all/{cat}/{m}_seed{s}/evaluation/predictions.csv")))
        full = np.array([float(r["top1_score"]) for r in stored]); lab = np.array([int(r["is_defective"]) for r in stored], bool)
        re = np.r_[scores[(m, s, "test_normal")]["top1"], scores[(m, s, "test_defective")]["top1"]]
        out.setdefault("recompute_check", {})[f"{m}_seed{s}"] = {
            "max_rel_diff_vs_stored_top1": float(np.max(np.abs(np.r_[full[~lab], full[lab]] - re) / np.r_[full[~lab], full[lab]]))}
score_rows = []
for (m, s, k), v in scores.items():
    for r in ("top1", "mean"):
        score_rows.append({"model": m, "seed": s, "group": k, "rule": r, "n": len(v[r]), "median": float(np.median(v[r])),
                           "q25": float(np.quantile(v[r], .25)), "q75": float(np.quantile(v[r], .75))})
with open("results/carpet_score_distributions.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=score_rows[0].keys()); w.writeheader(); w.writerows(score_rows)

diag = []
types = g["test"]["type"]
for m in ("ae", "vae_1"):
    for s in range(3):
        sc = scores[(m, s, "test_normal")]["top1"], scores[(m, s, "test_defective")]["top1"]
        d = {"model": m, "seed": s, "auroc_top1": auc(*sc),
             "auroc_mean": auc(scores[(m, s, "test_normal")]["mean"], scores[(m, s, "test_defective")]["mean"]),
             "auc_calibration_vs_test_normal_top1": auc(scores[(m, s, "calibration")]["top1"], scores[(m, s, "test_normal")]["top1"]),
             "auc_train_vs_test_normal_top1": auc(scores[(m, s, "train")]["top1"], scores[(m, s, "test_normal")]["top1"])}
        te = g["test"]
        allscore = np.r_[scores[(m, s, "test_normal")]["top1"], scores[(m, s, "test_defective")]["top1"]]
        tys = [t for t in te["type"] if t == "good"] + [t for t in te["type"] if t != "good"]
        for t in sorted(set(te["type"]) - {"good"}):
            sel = np.array([x == t for x in tys])
            d[f"auroc_top1_{t}_vs_normal"] = auc(scores[(m, s, "test_normal")]["top1"], allscore[sel])
        for n in stats["train"]:  # Spearman of score with image statistic, within normal test images
            d[f"spearman_top1_vs_{n}_normal_test"] = spearman(scores[(m, s, "test_normal")]["top1"], stats["test_normal"][n])
            d[f"spearman_top1_vs_{n}_defective_test"] = spearman(scores[(m, s, "test_defective")]["top1"], stats["test_defective"][n])
            d[f"spearman_top1_vs_{n}_train"] = spearman(scores[(m, s, "train")]["top1"], stats["train"][n])
        diag.append(d)
with open("results/carpet_model_diagnostics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=diag[0].keys()); w.writeheader(); w.writerows(diag)
out["model_diagnostics"] = diag

# ---- 4. spatial: error inside vs outside defect masks (AE seed 0), mean error maps by group
inside, outside, mean_err_ratio = [], [], []
tm = g["test"]
dmaps = maps[("ae", "test_defective")]
didx = [i for i, t in enumerate(tm["type"]) if t != "good"]
import torch.nn.functional as F
for e, i in zip(dmaps, didx):
    mk = F.interpolate(tm["mask"][i][None, None].float(), size=e.shape, mode="nearest")[0, 0].numpy() > 0
    if mk.sum() and (~mk).sum():
        inside.append(e[mk].mean()); outside.append(e[~mk].mean())
ratio = np.array(inside) / np.array(outside)
out["spatial"] = {"n_defective_with_mask_pixels_at_128": len(ratio), "median_inside_over_outside_error": float(np.median(ratio)),
                  "fraction_images_inside_gt_outside": float((ratio > 1).mean()),
                  "median_mask_area_fraction_at_128": None}
# where is the top-1% of error located in normal test images? (compare mean map of normal vs defective)
cent = lambda a: float(a[:, 32:96, 32:96].mean() / a.mean())
out["spatial"]["center_over_overall_mean_error"] = {k: cent(maps[("ae", k)]) for k in ("train", "test_normal", "test_defective")}
out["spatial"]["overall_mean_error_by_group"] = {k: float(maps[("ae", k)].mean()) for k in ("train", "calibration", "test_normal", "test_defective")}
out["spatial"]["median_pixel_error_p99_by_group"] = {k: float(np.quantile(maps[("ae", k)], .99)) for k in ("train", "calibration", "test_normal", "test_defective")}
json.dump(out, open("results/carpet_diagnostics.json", "w"), indent=2, default=float)

# ---- Figure 1: failure case (AE seed 0)
model, _ = load_checkpoint(f"outputs_all/{cat}/ae_seed0/best.pt", "cpu")
cal = json.loads(open(f"outputs_all/{cat}/ae_seed0/calibration.json").read())
thr, hmax = cal["thresholds"]["top1"], cal["heatmap_scale"]
ts = scores[("ae", 0, "test_normal")]["top1"], scores[("ae", 0, "test_defective")]["top1"]
ni = np.flatnonzero(~te_def); di = np.flatnonzero(te_def)
picks = [("Highest-scoring NORMAL test image", ni[np.argmax(ts[0])]),
         ("Lowest-scoring DEFECTIVE test image", di[np.argmin(ts[1])]),
         ("Median-scoring defective test image", di[np.argsort(ts[1])[len(ts[1])//2]])]
fig = plt.figure(figsize=(12.5, 8.6)); gs = GridSpec(3, 5, figure=fig, width_ratios=[1, 1, 1, .12, 1.7])
for r, (title, i) in enumerate(picks):
    x = tm["x"][i:i+1]
    rec, e, sc = score_batch(model, x)
    axs = [fig.add_subplot(gs[r, c]) for c in range(3)]
    axs[0].imshow(x[0].permute(1, 2, 0).numpy()); axs[1].imshow(rec[0].permute(1, 2, 0).numpy())
    im = axs[2].imshow(e[0].numpy(), cmap="magma", vmin=0, vmax=hmax)
    if tm["mask"][i] is not None:
        mk = F.interpolate(tm["mask"][i][None, None].float(), size=(128, 128), mode="nearest")[0, 0].numpy()
        axs[2].contour(mk, levels=[.5], colors="#56B4E9", linewidths=1); axs[0].contour(mk, levels=[.5], colors="#56B4E9", linewidths=1)
    for a in axs: a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axs[0].set_ylabel(title.replace(" test", "\ntest"), fontsize=8)
    axs[0].set_title(f"input ({tm['type'][i]})" if r else f"input ({tm['type'][i]})", fontsize=8)
    axs[1].set_title("AE reconstruction", fontsize=8)
    axs[2].set_title(f"error; top-1% score {sc['top1'].item():.4f} vs thr {thr:.4f}", fontsize=8)
ax = fig.add_subplot(gs[:, 4])
for arr, lab, col in ((scores[("ae", 0, "calibration")]["top1"], "normal calibration", figstyle.PAL[0]),
                      (ts[0], "normal TEST", figstyle.PAL[1]), (ts[1], "defective test", figstyle.PAL[5])):
    x_ = np.sort(arr); ax.step(x_, np.arange(1, len(x_)+1)/len(x_), where="post", color=col, lw=1.8, label=f"{lab} (n={len(arr)})")
ax.axvline(thr, color="#555", ls="-", lw=.9); ax.text(thr, .02, " 95th-pct threshold", fontsize=7, color="#555")
ax.set_xlabel("top-1% reconstruction score"); ax.set_ylabel("ECDF"); ax.legend(fontsize=8, loc="center right")
ax.set_title(f"Carpet, plain AE seed 0: AUROC {diag[0]['auroc_top1']:.3f}\nnormal test images tend to score ABOVE defective ones", fontsize=9)
fig.suptitle("Carpet failure case (blue outline = ground-truth defect). Error colour scale = calibration 99th-pct pixel error. Extremes + median, chosen by score rank only.", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/carpet_failure_case.png")

# ---- Figure 2: image statistics by group
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, n in zip(ax, ("mean_intensity", "contrast_std", "high_freq_energy")):
    for k, col in zip(("train", "calibration", "test_normal", "test_defective"), (figstyle.PAL[0], figstyle.PAL[2], figstyle.PAL[1], figstyle.PAL[5])):
        v = np.sort(stats[k][n]); a.step(v, np.arange(1, len(v)+1)/len(v), where="post", color=col, lw=1.5, label=f"{k} (n={len(v)})")
    a.set_xlabel(n.replace("_", " ")); a.set_title(n.replace("_", " "))
ax[0].set_ylabel("ECDF"); ax[0].legend(fontsize=7)
fig.suptitle("Carpet: image statistics by group (128×128 model input)", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/carpet_image_statistics.png")
print(json.dumps({k: out[k] for k in ("spatial", "recompute_check")}, indent=1, default=float))
for r in tab: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
for d in diag[:1] + diag[3:4]:
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in d.items() if "train" not in k})
