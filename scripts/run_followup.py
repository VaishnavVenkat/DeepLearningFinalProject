"""Run the Phase-4 targeted exploratory follow-up (configs A/B/C x 4 categories x seeds).

Runs are written to outputs_followup/<config>/<category>/vae_1_seed<s>/ (never outputs_all/).
The plan is fixed in advance: seed 0 for every (config, category) first, then seeds 1 and 2.
Nothing here reads test metrics to decide what to run next. Re-invoking resumes/skips finished runs.
"""
import argparse, sys
from pathlib import Path
from mvtec_vae.config import ExperimentConfig, Paths, resolve_paths
from mvtec_vae.experiment import run_category
from mvtec_vae.utils import configure_logging, get_logger

CATEGORIES = ("carpet", "tile", "leather", "bottle")
CONFIGS = ("A_std_original_selection", "B_std_post_warmup", "C_freebits_post_warmup")

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--device", default="auto")
ap.add_argument("--out", type=Path, default=Path("outputs_followup"))
ap.add_argument("--epochs", type=int, help="smoke test only")
args = ap.parse_args()
configure_logging("INFO")
log = get_logger("followup")
base = resolve_paths()
for seed in args.seeds:
    for category in CATEGORIES:
        for name in CONFIGS:
            cfg = ExperimentConfig.from_json(f"configs/followup/{name}.json").with_overrides(
                seeds=(seed,), epochs=args.epochs)
            paths = Paths(base.data_root, base.splits_dir, args.out / name)
            log.info("=== seed %d | %s | %s ===", seed, category, name)
            run_category(category, cfg, paths, device=args.device)
log.info("follow-up seeds %s complete", args.seeds)
