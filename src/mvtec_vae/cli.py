"""Command-line interface: ``python -m mvtec_vae <command>`` (or ``mvtec-vae``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .config import BETAS, CATEGORIES, ExperimentConfig, TrainingConfig, resolve_paths
from .utils import available_devices, configure_logging, get_logger


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-root", type=Path, help="Folder with one sub-folder per MVTec AD "
                   "category [env MVTEC_DATA_ROOT, default data/mvtec_ad]")
    p.add_argument("--splits-dir", type=Path, help="Folder with <category>_split_seed42.json "
                   "[env MVTEC_SPLITS_DIR, default configs/splits]")
    p.add_argument("--runs-dir", type=Path, help="Folder for run outputs "
                   "[env MVTEC_RUNS_DIR, default runs]")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--log-level", default="INFO")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mvtec-vae", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("verify-data", help="Validate dataset layout, masks and official counts")
    _common(p)
    p.add_argument("--category", choices=CATEGORIES, help="Default: all 15")

    p = sub.add_parser("prepare-splits", help="Write the seed-42 normal-only split manifests")
    _common(p)
    p.add_argument("--category", choices=CATEGORIES, help="Default: all 15")
    p.add_argument("--force", action="store_true", help="Overwrite a differing manifest "
                   "(invalidates checkpoints trained with it)")

    p = sub.add_parser("train", help="Train one model on one category")
    _common(p)
    p.add_argument("--category", required=True, choices=CATEGORIES)
    p.add_argument("--model", required=True, choices=list(BETAS))
    p.add_argument("--seed", required=True, type=int)
    for name, default in vars(TrainingConfig()).items():
        p.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)

    for name in ("calibrate", "evaluate"):
        p = sub.add_parser(name, help=f"{name.capitalize()} one trained checkpoint")
        _common(p)
        p.add_argument("--category", required=True, choices=CATEGORIES)
        p.add_argument("--checkpoint", required=True, type=Path)
        if name == "calibrate":
            p.add_argument("--output", type=Path, help="Default: calibration.json next to checkpoint")
        else:
            p.add_argument("--calibration", type=Path, help="Default: calibration.json next to checkpoint")
            p.add_argument("--output-dir", type=Path, help="Default: evaluation/ next to checkpoint")
            p.add_argument("--bootstrap-replicates", type=int, default=2000)

    p = sub.add_parser("run", help="Train+calibrate+evaluate a whole experiment grid")
    _common(p)
    p.add_argument("--config", required=True, type=Path, help="e.g. configs/full_200ep.json")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    p.add_argument("--models", nargs="+", choices=list(BETAS), help="Override config models")
    p.add_argument("--seeds", nargs="+", type=int, help="Override config seeds")
    p.add_argument("--epochs", type=int, help="Override epochs (smoke tests)")
    p.add_argument("--bootstrap-replicates", type=int, help="Override bootstrap replicates")
    p.add_argument("--check", action="store_true", help="Preflight only; train nothing")
    p.add_argument("--allow-cpu", action="store_true", help="Permit running on CPU")

    p = sub.add_parser("results", help="Print/write the flat per-run results table")
    p.add_argument("--runs-dir", required=True, type=Path)
    p.add_argument("--output", type=Path, help="CSV destination")
    p.add_argument("--log-level", default="INFO")

    sub.add_parser("devices", help="List available compute devices")
    return parser


def _dump(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Expected failures (bad paths, config, refused overwrites) exit with
    status 1 and a one-line message; unexpected exceptions keep their traceback."""
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level if hasattr(args, "log_level") else "INFO")
    try:
        return _dispatch(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, KeyError) as exc:
        get_logger("cli").error("%s: %s", type(exc).__name__, exc)
        return 1


def _dispatch(args: argparse.Namespace) -> int:
    # Imports are deferred so `--help` and `devices` stay fast.
    if args.command == "devices":
        _dump(available_devices())
        return 0
    if args.command == "results":
        from .experiment import result_rows, write_results_table
        rows = result_rows(args.runs_dir)
        if args.output:
            write_results_table(rows, args.output)
        _dump({"rows": len(rows), "output": str(args.output) if args.output else None})
        return 0

    paths = resolve_paths(args.data_root, args.splits_dir, args.runs_dir)
    if args.command == "verify-data":
        from .data import inventory
        _dump({c: inventory(paths.category_root(c))["counts"]
               for c in ([args.category] if args.category else CATEGORIES)})
    elif args.command == "prepare-splits":
        from .data import write_manifest
        out = {}
        for c in ([args.category] if args.category else CATEGORIES):
            manifest = write_manifest(paths.category_root(c), paths.manifest(c), force=args.force)
            out[c] = {"manifest": str(paths.manifest(c)),
                      "split_sizes": {k: len(v) for k, v in manifest["splits"].items()}}
        _dump(out)
    elif args.command == "train":
        from .training import train
        training = TrainingConfig(**{k: getattr(args, k) for k in vars(TrainingConfig())})
        _dump(train(args.model, args.seed, paths.category_root(args.category),
                    paths.manifest(args.category), paths.runs_dir / args.category, training,
                    device=args.device))
    elif args.command == "calibrate":
        from .evaluation import calibrate
        out = args.output or args.checkpoint.parent / "calibration.json"
        result = calibrate(args.checkpoint, paths.category_root(args.category),
                           paths.manifest(args.category), out, device=args.device)
        _dump({k: v for k, v in result.items() if k != "calibration_scores"})
    elif args.command == "evaluate":
        from .evaluation import evaluate
        _dump(evaluate(args.checkpoint, args.calibration or args.checkpoint.parent / "calibration.json",
                       paths.category_root(args.category), paths.manifest(args.category),
                       args.output_dir or args.checkpoint.parent / "evaluation",
                       bootstrap_replicates=args.bootstrap_replicates, device=args.device))
    elif args.command == "run":
        from .experiment import preflight, run_experiment
        config = ExperimentConfig.from_json(args.config).with_overrides(
            models=tuple(args.models) if args.models else None,
            seeds=tuple(args.seeds) if args.seeds else None, epochs=args.epochs,
            bootstrap_replicates=args.bootstrap_replicates)
        if args.check:
            _dump(preflight(config, paths, args.categories, device=args.device))
        else:
            _dump(run_experiment(config, paths, args.categories, device=args.device,
                                 allow_cpu=args.allow_cpu))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
