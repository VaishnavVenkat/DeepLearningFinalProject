"""Phase 5 supplement: image statistics of leather normal calibration vs normal test (descriptive)."""
import csv, numpy as np, torch
from mvtec_vae.config import resolve_paths
from mvtec_vae.data import MVTecDataset
from mvtec_vae.metrics import binary_metrics
paths = resolve_paths(); rows = []
for cat in ("leather", "carpet"):
    g = {}
    for sp in ("train", "calibration", "test"):
        ds = MVTecDataset(paths.category_root(cat), paths.manifest(cat), sp)
        recs = [ds[i] for i in range(len(ds))]
        keep = [r for r in recs if r["defect_type"] == "good"]
        g[sp] = torch.stack([r["image"] for r in keep])
    def st(x):
        gray = x.mean(1); return {"mean_intensity": gray.mean((1, 2)).numpy(), "contrast_std": gray.std((1, 2)).numpy(),
            "high_freq_energy": ((gray[:, :, 1:] - gray[:, :, :-1]).abs().mean((1, 2)) + (gray[:, 1:] - gray[:, :-1]).abs().mean((1, 2))).numpy()}
    s = {k: st(v) for k, v in g.items()}
    for n in s["train"]:
        a, b = s["calibration"][n], s["test"][n]
        auc = binary_metrics(np.r_[np.zeros(len(a), bool), np.ones(len(b), bool)], np.r_[a, b])[0]
        rows.append({"category": cat, "statistic": n, "n_calibration": len(a), "n_normal_test": len(b),
                     "calibration_mean": a.mean(), "normal_test_mean": b.mean(), "ratio_test_over_cal": b.mean() / a.mean(),
                     "auc_normal_test_vs_calibration": auc})
with open("results/calibration_vs_normal_test_image_stats.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
