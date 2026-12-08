# Refactor summary (what changed and why)

Original project preserved verbatim in `legacy/`; nothing deleted; no commits made; nothing pushed.

## Structure
| Before | After |
|---|---|
| `bottle_vae/` (+ `experiment.py` **and** `pipeline.py` doing the same job) | `src/mvtec_vae/` — config, data, models, training, scoring, metrics, evaluation, experiment, checkpoints, inference, visualization, utils, cli |
| `demo.py` | `app/streamlit_app.py` (+ UI-independent `inference.py`, shared `visualization.py`) |
| `config/*.json`, `config/splits/` | `configs/full_200ep.json`, `configs/quick_25ep.json`, `configs/splits/` (byte-identical manifests) |
| `tests/test_project.py` | 6 test modules, 47 tests, no dataset required |
| `scripts/*` | `scripts/export_results.py`, `make_figures.py`, `package_kaggle.py` |
| 5 loose Markdown docs, 2 notebooks, `figures/`, `dist/` | `README.md`, `docs/*`, `notebooks/`, `docs/figures/`; originals in `legacy/` |
| `requirements.txt`, `requirements-demo.txt` | `pyproject.toml` (extras `app`, `figures`, `dev`) + `requirements{,-app,-dev}.txt` |
| `.gitignore` (6 patterns) | covers data, checkpoints, envs, secrets, OS junk, zips |

## Behaviour
* **Preserved:** architecture and state-dict keys, loss, preprocessing, split algorithm, scoring, thresholds, metrics,
  JSON/CSV output formats. Verified: 195/195 checkpoints load; summaries and a full re-evaluation are bit-identical.
* **Fixed:** weights now seeded before init (C1), NumPy seeded, exact resume via per-epoch seeds, `weights_only=True`
  checkpoint loading, manifest overwrite guard, official-count check for all categories, one run-status implementation,
  clean CLI errors, logging instead of print.
* **Changed on purpose (API/CLI only):** CLI is `python -m mvtec_vae <command>` with `--category` + `--data-root` (a folder
  of categories) instead of `--data-root archive/bottle`; default locations `data/mvtec_ad`, `configs/splits`, `runs`
  (env vars `MVTEC_DATA_ROOT/SPLITS_DIR/RUNS_DIR`); class names `ConvAutoencoder`, `MVTecDataset`.
* **Not changed:** the pixel-metric memory profile, evaluation loop speed, the experimental protocols.

## Added
Validation tests (incl. real-artifact regression), results export with SHA-256 checkpoint inventory, regenerated figures
from the authoritative 200-epoch results, audit / reproducibility / license / data docs.

## Files you may want to delete (not done — need your approval)
`legacy/` (after review), `~/.git`, `dist/` (stale zip, regenerable), `__pycache__/`, `.DS_Store`, `.Rhistory`
(0 bytes; unrelated R history), `data/mvtec_ad` symlink (convenience only).

## Remediation pass (after `INDEPENDENT_REVIEW.md`)
Added: seeded-protocol verification, `post_warmup` checkpoint selection, free-bits loss, raw-KL / active-unit logging and
`training_summary.json`; 17 tests (64 total); diagnostics, threshold-sensitivity and carpet analyses; 36-run exploratory follow-up
in `outputs_followup/`; `docs/REMEDIATION_REPORT.md`, updated README / METHODOLOGY / EXPERIMENT_RESULTS / REPORT_HANDOFF /
REPRODUCIBILITY. Changed: config descriptions no longer claim to regenerate the stored outputs; `legacy/` removed from git's index and
git-ignored (files kept on disk). Original results and checkpoints untouched. No commits, nothing pushed.
