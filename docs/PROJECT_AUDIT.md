# Project audit

Audit of the CS462 final project *"unsupervised industrial defect detection with a convolutional
VAE on MVTec AD"* performed before refactoring. Every number below was computed from the files on
disk (commands in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md); tables in
[`RESULTS_INVENTORY.md`](RESULTS_INVENTORY.md)). Nothing was taken from the old README or slides
without being re-derived. Where the old documents and the files disagree, the disagreement is
**flagged, not reconciled**.

## 1. Git state (action needed)

| Finding | Detail |
|---|---|
| The Git root was **`/Users/<you>`** (your home directory) | `git rev-parse --show-toplevel` from the project returned the home folder. The branch `main` had **no commits**, and `git status` listed `.ssh/`, `.zsh_history`, `.claude.json`, `Library/`, … as untracked. Running `git add .`/`git push` from inside the project would have targeted that repository. |
| Action taken | Ran `git init` **inside the project folder** so it is its own repository. Nothing was committed, nothing pushed, no history rewritten. The home-directory repository was not modified. |
| Your decision | Decide whether to delete `~/.git` (it has no commits; it only creates risk). It was left alone. |

## 2. What was in the folder (before refactor)

| Item | Size | Verdict |
|---|---|---|
| `bottle_vae/` (7 modules, ~1,270 lines) | 192 KB | Working code, misnamed (supports all 15 categories); two overlapping run orchestrators (`experiment.py`, `pipeline.py`) |
| `demo.py` | 13 KB | Streamlit app; duplicated helpers; path "safety check" hack |
| `tests/test_project.py` | 6 KB | One file; model/loss/score/metric tests; most data tests need the dataset |
| `scripts/` | 20 KB | Figure script (reads the 25-epoch run only), Kaggle packager |
| `config/` | 380 KB | 2 protocol JSONs + 16 split manifests (15 + a duplicate of bottle's) |
| `archive/` | **4.9 GB** | MVTec AD dataset (CC BY-NC-SA 4.0, 6,612 PNGs) |
| `outputs_all/` | **1.7 GB** | **180 complete runs** (15 categories × 4 models × 3 seeds, 200-epoch protocol) + `all_categories_summary.json`; `full_run.log` is **empty** |
| `outputs/` | 153 MB | 15 complete runs (VAE β=1, seed 0, 25-epoch protocol) + `pipeline_summary.json` |
| `figures/` | 1.8 MB | 5 presentation figures, generated from `outputs/` only |
| 2 notebooks, 5 Markdown docs, `dist/*.zip`, `.venv`, `__pycache__`, `.DS_Store`, empty `.Rhistory` | | docs are partly stale (see §5) |

No credentials, API keys or `.env` files were found in the project folder.
No `resume.pt` leftovers, no half-finished runs: all 195 run directories are complete.

## 3. What the project actually is

**Architecture** (`ConvAutoencoder`; 2,143,299 parameters for `ae`, 2,667,619 for the VAEs):
input 3×128×128 in [0,1] → 4 × [Conv 4×4 stride 2 + ReLU] (32-64-128-256 ch) → flatten 16,384 →
`Linear→32` (μ) and `Linear→32` (log σ², VAEs only) → `z = μ + σ·ε` (training) or `z = μ`
(validation/inference) → `Linear→16,384` → 4 × [nearest ×2 upsample + Conv 3×3 + ReLU] ending in
Conv→3 + sigmoid. No skip connections, no batch-norm, no augmentation.

**Models:** `ae` (β=0, deterministic), `vae_0.1`, `vae_1`, `vae_4`.

**Loss:** `(Σ_pixels(x−x̂)² + β_eff·KL) / (3·128·128)`, batch-averaged; `β_eff = β·min(epoch/warmup, 1)`.

**Training:** Adam, lr 1e-3, batch 16, checkpoint = lowest *deterministic* validation reconstruction MSE
on 60/20/20 normal splits of `train/good` (seed-42 shuffle). Two protocols exist:

| Protocol | Epochs | Warm-up | Patience | Runs | Where |
|---|---|---|---|---|---|
| Full study | ≤200 | 20 | 25 | 180 (4 models × 3 seeds × 15 categories) | `outputs_all/` |
| Quick pipeline | ≤25 | 5 | 8 | 15 (VAE β=1, seed 0) | `outputs/` |

All 195 checkpoints were trained on **Apple MPS**, Python 3.11.6, PyTorch 2.15.0, NumPy 2.4.6,
Pillow 12.3.0 (from each checkpoint's `settings.json`).

**Scoring:** per-pixel squared error averaged over channels; image score = mean of the top 1% pixel errors
(`top1`, primary) or whole-image mean (`mean`); threshold = 95th percentile (NumPy `linear`) of the scores of
the held-out normal *calibration* split; defective iff score > threshold.

**Evaluation:** official MVTec AD test set, 1,725 images total. Image AUROC/AP, 95% stratified-bootstrap
CI (2,000 replicates, seed 42), thresholded recall / FPR, recall per defect type, secondary pixel
AUROC/AP at original resolution.

**Dataset coverage (verified):** all 15 categories present; 3,629 defect-free training images, 467 defect-free
and 1,258 defective test images (matches the published MVTec AD totals); every defective image has exactly
one mask; split manifests regenerate **byte-identically** and their SHA-256 matches the hash stored in all
195 checkpoints.

**Verified integrity of existing results**

| Check | Result |
|---|---|
| All 195 `best.pt` load strictly with `torch.load(weights_only=True)` into the refactored model | ✅ 195/195 |
| `manifest_sha256` in every checkpoint equals the SHA-256 of `configs/splits/<category>_split_seed42.json` | ✅ 195/195 |
| Every run directory passes the strict completeness check (settings, history, calibration, metrics, prediction count) | ✅ 180/180 and 15/15 |
| `all_categories_summary.json` equals aggregation of the 180 per-run `metrics.json` (refactored code) | ✅ exact equality, 15/15 categories |
| `pipeline_summary.json` equals the 15 per-run `metrics.json` | ✅ |
| Re-calibrating and re-evaluating a stored checkpoint (toothbrush, VAE β=1, seed 0) with the refactored code | ✅ every numeric metric identical (max abs. difference 0) |

## 4. Code issues found and how they were handled

| # | Issue | Severity | Resolution |
|---|---|---|---|
| C1 | **Weights were initialised before any seeding.** `train()` constructed the model, *then* called `seed_everything`, so initialisation was never controlled; two runs with the same `--seed` start from different weights. The `seed` therefore only labelled a run, and the "std over 3 seeds" mixes init + data-order randomness. | **High** (reproducibility) | New code seeds before model construction and uses a per-epoch seed so resume is exact (tests: bit-identical re-runs on CPU **and** MPS; interrupted+resumed run equals uninterrupted run). **Existing checkpoints cannot be reproduced bit-for-bit**; they carry no `rng_protocol` field in `settings.json`. |
| C2 | `seed_everything` did not seed NumPy | Low | `set_seed` seeds `random`, NumPy, PyTorch (+CUDA) |
| C3 | Two near-duplicate orchestrators (`experiment.run_status`/`preflight`/`run` vs `pipeline.run_status`/`preflight`/`run_category`), with *different* strictness | Medium | One `experiment.py` with 5-state `run_status` (pending → in_progress → trained → calibrated → complete); both protocols are now JSON configs |
| C4 | Inconsistent defaults: `train()` 25 epochs/5/8 vs CLI 200/20/25 | Medium | Single `TrainingConfig` dataclass (200/20/25 default) + `configs/*.json` |
| C5 | Hardcoded `archive/bottle`, `config/...`, `outputs`; `demo.py` guessed between `outputs`/`outputs_all` with an ad-hoc heuristic | Medium | `MVTEC_DATA_ROOT/SPLITS_DIR/RUNS_DIR` env vars + CLI flags; heuristic removed |
| C6 | `torch.load(..., weights_only=False)` executes arbitrary pickled code from a checkpoint | Medium (security) | `weights_only=True` by default; all 195 checkpoints load that way. `trusted=True` is an explicit opt-in |
| C7 | `bottle_vae.data --all-categories` rewrote every manifest unconditionally although `RUN_LOCAL.md` says it "won't overwrite". A changed manifest would silently orphan checkpoints (hash is stored in each) | Medium | `write_manifest` refuses to replace a *different* file without `--force`; identical rewrite is a no-op (tested; verified on all 15 manifests) |
| C8 | Names say "bottle" everywhere (`BottleDataset`, `BottleAutoencoder`, `bottle_vae`) though all 15 categories are supported | Low | Renamed to `MVTecDataset`, `ConvAutoencoder`, `mvtec_vae`. State-dict keys unchanged → checkpoint-compatible |
| C9 | Official count check only for bottle; `split_sizes` special-cased bottle although the general rule gives the same 125/42/42 | Low | Official counts checked for all 15 categories; special case removed (test asserts 125/42/42) |
| C10 | `load_manifest` hardcoded `seed 42` in validation instead of the manifest's recorded seed | Low | Uses the recorded `split_seed`; default unchanged |
| C11 | `print()` mixed with JSON output | Low | `logging` to stderr; stdout is JSON only. CLI converts expected failures into a one-line error + exit code 1 |
| C12 | `demo.py` duplicated `heatmap`/`outlined`/`.item()` scoring logic; `matplotlib` used by a script but not declared | Low | Shared `visualization.py`/`inference.py`; optional extras in `pyproject.toml` |
| C13 | Dead/duplicated config: `config/bottle_split_seed42.json` duplicates `config/splits/bottle_split_seed42.json` | Low | Kept in `legacy/config/` (verified identical) |
| C14 | `resume.pt` is deleted when its settings differ (progress lost silently) | Low | Kept (it is an intermediate file) but now logged as a warning |
| C15 | Pixel-level metrics concatenate all original-resolution maps (up to ~10⁸ values) | Info | Unchanged on purpose (preserves results); documented as a memory limitation |
| C16 | `full_run.log` is empty (0 bytes) | Info | Preserved; no training log exists for the 200-epoch study other than per-run `history.json` |

## 5. Discrepancies between the old README / slides and the files

*(Old documents are preserved verbatim in `legacy/docs/`. These are **not** corrected there.)*

| # | Old statement | What the files show |
|---|---|---|
| D1 | README "Status": *"No final models have been trained. The official test sets have not been evaluated for the final experiment."* | 180 complete 200-epoch runs with test metrics exist in `outputs_all/`, plus 15 quick runs in `outputs/`. **The README is stale; the 12-run β comparison it describes as planned was in fact finished.** |
| D2 | Slide guide shows only single-seed, 25-epoch VAE β=1 results (`outputs/`) | The β comparison (AE vs β = 0.1/1/4, 3 seeds, 200 epochs) — the README's actual research question — is **absent from the slides**. |
| D3 | Slide 3: "Top-1% … outperforming whole-image mean error across **almost all** categories" | In the quick run top-1% > mean in **9 of 15** categories; in the 200-epoch study, **38 of 60** (category, model) cells (10 of 15 for β=1). |
| D4 | Slide 5: calibrated thresholds give "**guaranteed** low false alarms … ≤ 5% FPR" | No guarantee. Quick run: FPR > 5% in 4 of 15 categories (bottle 10%, metal_nut 13.6%, screw 31.7%, zipper 6.3%). 200-epoch study: FPR > 5% in **30 of 60** cells; leather VAE β=1 flags **100%** of normal test images in all 3 seeds (see §6-F3). |
| D5 | Slide 7: "Rigid 3D objects (Mean AUROC = **0.603**)" | Computed from `pipeline_summary.json`: **0.632** (the texture figure, ≈0.879, matches). |
| D6 | Slide 7: textures ≫ objects ("0.878 vs 0.603") as a deep-learning insight | Does **not** hold in the 200-epoch study: VAE β=1 texture 0.752 vs object 0.781, AE 0.729 vs 0.787. The slide's gap came from one short single-seed run. The explanation offered (pose variation, shadows) was **not tested**. |
| D7 | Slide 3 table, e.g. **Carpet 0.941**, Wood 0.951, Bottle 0.806 | These match `pipeline_summary.json` (25 epochs), but carpet is **0.402 ± 0.129** for the same model with 200 epochs (3 seeds: 0.33/0.55/0.33): below chance. For VAE β=1 seed 0, the Spearman rank correlation between the 15 per-category AUROCs of the 25-epoch and 200-epoch runs is only 0.47. |
| D8 | Slide 4: "training reliably converges between 18–25 epochs"; "plateau stably without overfitting" | 13 of 15 quick runs used all 25 epochs and 11 of 15 had their best epoch ≥ 23 — i.e. they were stopped by the epoch cap, not by convergence. In the 200-epoch study 54/180 runs used all 200 epochs. Over-/under-fitting was not evaluated. |
| D9 | README: "Set `BOTTLE_DATA_ROOT`, `BOTTLE_MANIFEST`, or `BOTTLE_OUTPUT_ROOT`" | `demo.py` never reads `BOTTLE_MANIFEST`; the other two were honoured only if the path existed. Default output root was `outputs/`, so the demo showed the **25-epoch** models, not the 200-epoch study (unless `BOTTLE_OUTPUT_ROOT=outputs_all`). |
| D10 | `RUN_LOCAL.md`: data check is "read-only — it won't overwrite existing manifests" | It rewrote them (identical bytes this time). See C7. |
| D11 | README title/scope: bottle only; "Limitations: only the bottle category" | The repo covers all 15 categories. |
| D12 | `requirements.txt` lists torch/Pillow/numpy only | `scripts/generate_presentation_graphs.py` also needs matplotlib (undeclared). |

## 6. Findings about the results themselves (not code bugs)

* **F1 – β effect is small and mostly within noise.** Mean image AUROC (top-1% score) over 15 categories:
  AE 0.768, β=0.1 0.772, β=1 0.772, β=4 0.735. β=4 is consistently lowest; AE, 0.1 and 1 are
  indistinguishable given per-category std up to 0.15 (leather β=4). The "VAE regularisation helps" hypothesis is **not
  supported** by this data; only "too much KL (β=4) hurts".
* **F2 – Carpet is at or below chance for all four models** in the 200-epoch study. Normal and defective test
  images receive nearly the same score (medians ≈0.046–0.049 vs ≈0.045–0.046). Cause not investigated.
* **F3 – Calibration split is not exchangeable with `test/good`.** For leather VAE β=1 the calibration
  scores have median ≈0.002 (max ≈0.007) while normal *test* images have median ≈0.007 (min ≈0.005): the
  95th-percentile threshold (≈0.003–0.004) lies below every normal test image → FPR = 1.0, although the
  *ranking* is good. The calibration images are a random hold-out of `train/good`, which the model has seen
  near-neighbours of. Only the threshold-dependent metrics (recall/FPR) are affected, not AUROC. Cause beyond
  this observation is not established.
* **F4 – 25-epoch vs 200-epoch results differ materially** per category (VAE β=1 seed 0: carpet −0.62, screw +0.39,
  metal_nut +0.29 AUROC), so the preliminary table should not be cited as the project's result.
* **F5 – Pixel AUROC is computed over all pixels, 88–99.75% of which are normal** (defect pixels are 0.25–11.7% of a category's test pixels); it rewards coarse localisation and
  is not comparable to per-region overlap metrics.
* **F6 – Several category/model cells are below 0.5** in the 25-epoch run (screw whole-image-mean AUROC 0.028,
  metal_nut top-1% AUROC 0.298): the score ordering is *inverted* (defects reconstruct better than normals).
* **F7 – Test set sizes are small** (toothbrush 12 normal + 30 defective; wood 19 normal), so image AUROCs carry
  wide intervals (stored per run in `metrics.json` as `auroc_ci95`).

## 7. Items that need your approval (nothing below was done)

1. **Delete `~/.git`** (empty repository at your home folder).
2. **Whether `legacy/` should be published.** It preserves the old docs, which contain the incorrect claims in
   §5. Recommended: keep locally, add `legacy/` to `.gitignore` before the first public commit (or delete it
   once you are satisfied the originals are not needed).
3. **Whether the old presentation numbers should be corrected** (D3–D8) — the slides themselves were not edited.
4. **License** — see [`LICENSE_DECISION.md`](LICENSE_DECISION.md). None was added.
5. **Re-training**: the 195 existing checkpoints used unseeded initialisation (C1). Re-running the study with the
   fixed seeding would give *reproducible* numbers but different ones; this was not done (it needs many
   GPU-hours) and was not requested.
6. `dist/kaggle_project_source.zip` (old code) was moved to `legacy/dist/`; a fresh one can be built with
   `scripts/package_kaggle.py`.

## 8. Not verified

* The Kaggle notebook (`notebooks/kaggle_category_experiment.ipynb`) was **not executed** (no Kaggle access).
* CUDA was not available; only CPU and Apple MPS were exercised.
* The 200-epoch study was **not re-trained**; its metrics are the ones stored by the original runs (and
  verified for internal consistency and, for one checkpoint, by re-evaluation).
* Wall-clock training times were never recorded by the original code, so none are reported.
