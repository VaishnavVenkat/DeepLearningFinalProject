"""Regression tests against the project's real, pre-refactor experiment outputs and the app.

These are skipped automatically when the local artifacts / dataset / streamlit are absent
(e.g. on a fresh clone). Set MVTEC_RUN_SLOW=1 to also re-evaluate a stored checkpoint.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from mvtec_vae.checkpoints import load_checkpoint
from mvtec_vae.config import BETAS, CATEGORIES
from mvtec_vae.metrics import aggregate_runs
from mvtec_vae.utils import sha256_file
from tests.helpers import REPO, CATEGORY, make_paths, official_counts_patched, real_data_available

FULL = REPO / "outputs_all"  # 180 runs: 15 categories x 4 models x 3 seeds, 200 epochs
QUICK = REPO / "outputs"  # 15 runs: vae_1 seed 0, 25 epochs
SPLITS = REPO / "configs/splits"


@unittest.skipUnless(FULL.is_dir(), "original outputs_all/ not present")
class LegacyArtifactTests(unittest.TestCase):
    def test_every_original_checkpoint_loads_with_weights_only_and_matches_its_manifest(self):
        count = 0
        for tree in (FULL, QUICK):
            for best in sorted(tree.glob("*/*/best.pt")):
                model, ckpt = load_checkpoint(best, "cpu")  # strict state_dict + weights_only=True
                settings = ckpt["settings"]
                self.assertEqual(settings["model"], best.parent.name.rsplit("_seed", 1)[0])
                self.assertEqual(settings["category"], best.parent.parent.name)
                manifest = SPLITS / f"{settings['category']}_split_seed42.json"
                self.assertEqual(settings["manifest_sha256"], sha256_file(manifest), best)
                count += 1
        self.assertEqual(count, 195)

    def test_aggregation_reproduces_stored_summaries_exactly(self):
        stored = json.loads((FULL / "all_categories_summary.json").read_text())
        for category in CATEGORIES:
            runs = [json.loads((FULL / category / f"{m}_seed{s}/evaluation/metrics.json").read_text())
                    for m in BETAS for s in range(3)]
            self.assertEqual(aggregate_runs(runs, list(BETAS), [0, 1, 2]),
                             stored["categories"][category], category)

    @unittest.skipUnless(os.environ.get("MVTEC_RUN_SLOW") and real_data_available(),
                         "set MVTEC_RUN_SLOW=1 and provide the dataset")
    def test_reevaluating_a_stored_checkpoint_reproduces_its_metrics(self):
        from mvtec_vae.config import resolve_paths
        from mvtec_vae.evaluation import calibrate, evaluate
        paths = resolve_paths()
        run = FULL / "toothbrush/vae_1_seed0"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            calibrate(run / "best.pt", paths.category_root("toothbrush"), paths.manifest("toothbrush"),
                      out / "calibration.json")
            new = evaluate(run / "best.pt", out / "calibration.json", paths.category_root("toothbrush"),
                           paths.manifest("toothbrush"), out / "evaluation")
        old = json.loads((run / "evaluation/metrics.json").read_text())
        for rule in ("top1", "mean"):
            self.assertAlmostEqual(new["image"][rule]["auroc"], old["image"][rule]["auroc"], places=9)
            self.assertAlmostEqual(new["image"][rule]["threshold"], old["image"][rule]["threshold"], places=9)
        self.assertAlmostEqual(new["pixel"]["auroc"], old["pixel"]["auroc"], places=9)


try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # streamlit is an optional dependency
    AppTest = None


@unittest.skipUnless(AppTest, "streamlit not installed")
class AppTests(unittest.TestCase):
    def test_app_renders_a_run_end_to_end(self):
        from mvtec_vae.checkpoints import RunPaths
        from mvtec_vae.config import TrainingConfig
        from mvtec_vae.evaluation import calibrate
        from mvtec_vae.training import train
        with tempfile.TemporaryDirectory() as folder, official_counts_patched():
            paths = make_paths(Path(folder))
            root, manifest = paths.category_root(CATEGORY), paths.manifest(CATEGORY)
            cfg = TrainingConfig(epochs=2, batch_size=8, warmup_epochs=1, patience=2)
            train("vae_1", 0, root, manifest, paths.runs_dir / CATEGORY, cfg, device="cpu")
            rp = RunPaths(paths.run_dir(CATEGORY, "vae_1", 0))
            calibrate(rp.best, root, manifest, rp.calibration, device="cpu")
            old = {k: os.environ.get(k) for k in ("MVTEC_DATA_ROOT", "MVTEC_SPLITS_DIR", "MVTEC_RUNS_DIR")}
            os.environ.update(MVTEC_DATA_ROOT=str(paths.data_root), MVTEC_SPLITS_DIR=str(paths.splits_dir),
                              MVTEC_RUNS_DIR=str(paths.runs_dir))
            try:
                app = AppTest.from_file(str(REPO / "app/streamlit_app.py"), default_timeout=60).run()
                self.assertFalse(app.exception, app.exception)
                self.assertFalse(app.error, [e.value for e in app.error])
                labels = {m.label for m in app.metric}
                self.assertTrue({"Anomaly score", "Decision", "Test images"} <= labels)
            finally:
                for k, v in old.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_app_reports_missing_checkpoints_gracefully(self):
        with tempfile.TemporaryDirectory() as folder:
            old = os.environ.get("MVTEC_RUNS_DIR")
            os.environ["MVTEC_RUNS_DIR"] = folder
            try:
                app = AppTest.from_file(str(REPO / "app/streamlit_app.py"), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertTrue(any("No checkpoints found" in e.value for e in app.error))
            finally:
                os.environ.pop("MVTEC_RUNS_DIR", None) if old is None else os.environ.__setitem__("MVTEC_RUNS_DIR", old)


class CliTests(unittest.TestCase):
    def test_cli_verify_prepare_and_devices(self):
        import contextlib, io
        from mvtec_vae.cli import main
        with tempfile.TemporaryDirectory() as folder, official_counts_patched():
            paths = make_paths(Path(folder))
            env = dict(MVTEC_DATA_ROOT=str(paths.data_root), MVTEC_SPLITS_DIR=str(paths.splits_dir))
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(main(["verify-data", "--category", CATEGORY]), 0)
                self.assertEqual(json.loads(buf.getvalue())[CATEGORY]["development_good"], 20)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["prepare-splits", "--category", CATEGORY]), 0)  # idempotent
                    self.assertEqual(main(["devices"]), 0)
            finally:
                for k, v in old.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


if __name__ == "__main__":
    unittest.main()
