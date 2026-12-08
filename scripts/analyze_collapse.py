"""Phase 2: posterior-collapse diagnostics for the 135 original VAE runs (outputs_all/).

Uses ONLY training histories, checkpoints and the normal *validation* split; no test data.
Active units = latent dims whose posterior-mean variance across validation images > 0.01
(a heuristic). Low KL (< 1 nat) is a *symptom*, not proof of collapse.
"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import figstyle; figstyle.apply()
import matplotlib.pyplot as plt
from mvtec_vae.checkpoints import RunPaths, load_checkpoint
from mvtec_vae.config import ACTIVE_UNIT_THRESHOLD, CATEGORIES, IMAGE_VALUES, LOW_KL_NATS, resolve_paths
from mvtec_vae.data import MVTecDataset, collate_images
from mvtec_vae.training import posterior_statistics
from torch.utils.data import DataLoader

paths = resolve_paths()
rows = []
for cat in CATEGORIES:
    loader = DataLoader(MVTecDataset(paths.category_root(cat), paths.manifest(cat), "validation"),
                        batch_size=32, collate_fn=collate_images)
    cache = [b for b in loader]
    for run in sorted(Path("outputs_all", cat).glob("vae_*_seed*")):
        rp = RunPaths(run)
        model, ck = load_checkpoint(rp.best, "cpu")
        h = json.loads(rp.history.read_text())
        sel = next(r for r in h if r["epoch"] == ck["best_epoch"])
        st = posterior_statistics(model, cache, torch.device("cpu"))
        s = ck["settings"]
        kl = sel["train_kl_per_image_value"] * IMAGE_VALUES
        rows.append({"category": cat, "model": s["model"], "nominal_beta": s["beta"], "seed": s["seed"],
            "selected_epoch": ck["best_epoch"], "epochs_completed": len(h),
            "effective_beta_at_selected": sel["effective_beta"],
            "selected_before_warmup_end": int(sel["effective_beta"] < s["beta"] - 1e-12),
            "train_reconstruction_mse": sel["train_reconstruction_mse"],
            "validation_mse": sel["validation_reconstruction_mse"],
            "raw_kl_nats_train": kl, "raw_kl_below_1_nat": int(kl < LOW_KL_NATS),
            "validation_kl_nats_checkpoint": st["validation_kl_nats"],
            "active_units_checkpoint": st["validation_active_units"],
            "active_units_le_3": int(st["validation_active_units"] <= 3)})
assert len(rows) == 135, len(rows)
out = Path("results/posterior_collapse_diagnostics.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

summ = []
for beta in (0.1, 1.0, 4.0):
    r = [x for x in rows if x["nominal_beta"] == beta]
    kl = np.array([x["raw_kl_nats_train"] for x in r]); au = np.array([x["active_units_checkpoint"] for x in r])
    summ.append({"model": f"vae_{beta:g}", "n_runs": len(r),
        "n_kl_below_1_nat": int(sum(x["raw_kl_below_1_nat"] for x in r)),
        "n_active_units_le_3": int(sum(x["active_units_le_3"] for x in r)),
        "n_both": int(sum(x["raw_kl_below_1_nat"] and x["active_units_le_3"] for x in r)),
        "n_selected_before_warmup_end": int(sum(x["selected_before_warmup_end"] for x in r)),
        "median_kl_nats": float(np.median(kl)), "min_kl_nats": float(kl.min()),
        "median_active_units": float(np.median(au)), "min_active_units": int(au.min()),
        "median_selected_epoch": float(np.median([x["selected_epoch"] for x in r]))})
with open("results/posterior_collapse_summary_by_beta.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summ[0].keys()); w.writeheader(); w.writerows(summ)
print(json.dumps(summ, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
rng = np.random.default_rng(0)
for i, beta in enumerate((0.1, 1.0, 4.0)):
    r = [x for x in rows if x["nominal_beta"] == beta]
    x = i + rng.uniform(-.18, .18, len(r))
    ax[0].scatter(x, [max(v["raw_kl_nats_train"], 1e-3) for v in r], s=14, color=figstyle.PAL[i], alpha=.8, lw=0)
    ax[1].scatter(x, [v["active_units_checkpoint"] + rng.uniform(-.2, .2) for v in r], s=14, color=figstyle.PAL[i], alpha=.8, lw=0)
    ax[0].hlines(np.median([v["raw_kl_nats_train"] for v in r]), i-.3, i+.3, color=figstyle.INK, lw=1.5)
    ax[1].hlines(np.median([v["active_units_checkpoint"] for v in r]), i-.3, i+.3, color=figstyle.INK, lw=1.5)
ax[0].set_yscale("log"); ax[0].axhline(1, color="#D55E00", lw=1, ls="--")
ax[0].text(2.45, 1.15, "1 nat", color="#D55E00", ha="right", fontsize=8)
ax[0].set_ylabel("Raw KL at selected epoch (nats, 32 dims)"); ax[0].set_title("KL divergence")
ax[1].set_ylabel("Active latent dims (of 32; var of μ > 0.01)"); ax[1].set_title("Active latent dimensions"); ax[1].set_ylim(-1, 33)
for a in ax:
    a.set_xticks(range(3)); a.set_xticklabels(["β=0.1", "β=1", "β=4"]); a.set_xlim(-.5, 2.5)
fig.suptitle("Original study: 135 VAE runs, one dot per run (bar = median). Heuristic indicators, not proof of collapse", fontsize=9, color=figstyle.MUTED)
fig.savefig("results/figures/posterior_collapse_kl_active_units.png"); print("done")
