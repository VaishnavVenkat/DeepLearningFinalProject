"""Scale-aware cross-check of the active-unit heuristic for the 36 follow-up checkpoints.

The mu-variance heuristic ignores posterior width: a dimension with tiny sigma can carry information
while var(mu) < 0.01. Here we count dimensions whose batch-mean KL on normal VALIDATION images exceeds
0.1 nat (= the free-bits lambda). Validation images only; no test data.
"""
import csv, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from mvtec_vae.checkpoints import load_checkpoint
from mvtec_vae.config import resolve_paths
from mvtec_vae.data import MVTecDataset, collate_images

paths = resolve_paths(); rows = []
for cfg in ("A_std_original_selection", "B_std_post_warmup", "C_freebits_post_warmup"):
    for run in sorted(Path("outputs_followup", cfg).glob("*/vae_1_seed*")):
        cat = run.parent.name
        model, ck = load_checkpoint(run / "best.pt", "cpu")
        x = torch.cat(list(DataLoader(MVTecDataset(paths.category_root(cat), paths.manifest(cat), "validation"),
                                      batch_size=64, collate_fn=collate_images)))
        with torch.no_grad():
            _, mu, lv = model(x, sample=False)
        kl = (-0.5 * (1 + lv - mu.square() - lv.exp())).mean(0)
        rows.append({"config": cfg[0], "category": cat, "seed": ck["settings"]["seed"], "selected_epoch": ck["best_epoch"],
                     "dims_kl_gt_0.1_nat": int((kl > 0.1).sum()), "dims_mu_var_gt_0.01": int((mu.var(0, unbiased=False) > 0.01).sum()),
                     "max_dim_kl_nats": float(kl.max()), "median_posterior_sigma": float((0.5 * lv).exp().median()),
                     "total_kl_nats": float(kl.sum())})
with open("results/followup/followup_kl_dims_crosscheck.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(r["config"], r["category"], r["seed"], "ep", r["selected_epoch"], "dimsKL>.1:", r["dims_kl_gt_0.1_nat"], "AU:", r["dims_mu_var_gt_0.01"], "maxdim %.2f" % r["max_dim_kl_nats"], "sigma_med %.3f" % r["median_posterior_sigma"], "KL %.2f" % r["total_kl_nats"])
