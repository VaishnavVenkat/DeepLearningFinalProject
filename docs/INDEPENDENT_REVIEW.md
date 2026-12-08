# Independent review: reproducibility and scientific audit

Reviewer role: independent ML reviewer / reproducibility engineer. Date: 2026-12-07. Repository state reviewed:
commit `2d98bba` (the working tree was clean when the review started and nothing tracked was modified by it).

Nothing in the repository's own documents was taken as correct. Every number below was either recomputed by
me from the stored per-image predictions and training histories, or is explicitly labelled *not verified*.
My scratch scripts live outside the repository (they are described in §2, not shipped). Where my result differs
from, or goes beyond, what the repository says, it is flagged and not smoothed over.

## 0. Final assessment (read this first)

**Verdict: NOT submission-ready as it stands. No result-invalidating (CRITICAL) defect was found, but four HIGH
issues must be fixed first.** Two are about the scientific narrative, one is about reproducibility, and one is
unfilled placeholders.

What is solid:

* The code is mathematically correct (VAE loss, KL, reparameterisation, warm-up, scoring, metrics).
* There is no train/validation/calibration/test leakage. The model is trained on normal images only, and the
  test set is not used for model selection or thresholds.
* All 180 stored per-run metrics reproduce exactly from the saved `predictions.csv` files.
* All 195 checkpoints match their recorded SHA-256 hashes and load with `weights_only=True`.
* The 47 tests pass. A clean-clone install and a smoke train, calibrate and evaluate run work.
* The README table matches the artifacts.

What is not solid:

* **H1/H2:** posterior collapse is present in a substantial fraction of VAE runs and is mentioned nowhere in the
  repository. Many reported "β = 4" and "β = 1" models were also selected at epochs where the KL weight had not
  reached its nominal value. The β comparison, which is the project's stated research question, is therefore
  confounded.
* **H3:** the headline results cannot be regenerated from the code (disclosed in the README), and
  `configs/full_200ep.json` still claims it "reproduces `outputs_all/`".
* **H4:** the author names, AI-assistance disclosure and license are placeholders. A `legacy/` folder that
  contains documents the project's own audit calls incorrect is tracked in git.

No CRITICAL rating was given because the headline numbers are faithful to the stored artifacts and the README
already hedges its β conclusions ("no clear benefit over a plain AE"). Nothing I found reverses a conclusion the
README states. H1 and H2 do remove the explanatory support for part of it. If the submission is meant to claim
that β = 4 "hurts" for a reason attributable to KL regularisation, that claim would be unsupported (see H1/H2).

Section 6 lists what I could not verify.

## 1. Scope note: requested checks that do not apply to this repository

The review brief mentions Mahalanobis distance, covariance estimation, SSIM, score normalisation and hybrid
scoring. **None of these exist in the project.** A case-insensitive search of all tracked files, excluding `.git`,
data and outputs, finds no occurrence of `mahalanobis`, `ssim`, `hybrid` or `covariance`. Scoring is
pixel-space squared error summarised as the top-1 % mean (`top1`) or whole-image mean (`mean`), thresholded at the
95th percentile of normal calibration scores. There is no score normalisation beyond that. I reviewed what is
there and did not invent a verification of what is not (finding M4). Reference [6] in the README (Bergmann et al.,
SSIM autoencoders) is listed but never cited or implemented.

## 2. Tests performed

| # | Test | Result |
|---|---|---|
| T1 | `python -m unittest discover -s tests -t .` in the working tree | 47 tests, OK (1 skipped; needs the slow flag) |
| T2 | `MVTEC_RUN_SLOW=1 python -m unittest tests.test_artifacts_and_app -v` (all 195 checkpoints load; aggregation reproduces stored summaries; re-evaluating one stored checkpoint reproduces its metrics) | 6 tests, OK. I ran this; I did not independently reimplement the pixel-AUROC check. |
| T3 | Fresh venv, fresh `git clone`, `pip install -e ".[dev]"`, `python -m mvtec_vae --help`, test suite | Install OK; 47 tests OK (3 skipped, as the data and outputs are absent in a clone) |
| T4 | Documented CLI on real data in the clean clone: `train` (2 epochs, CPU, toothbrush, VAE β=1) → `calibrate` → `evaluate` (20 bootstrap reps) | All three commands ran to completion and wrote the expected files |
| T5 | `verify-data` and `prepare-splits` against the local dataset | Official counts OK for all 15 categories. `prepare-splits` rewrote the 15 manifests byte-identically (`git status` clean). |
| T6 | Streamlit: `streamlit run app/streamlit_app.py` headless with `MVTEC_RUNS_DIR=outputs_all` | HTTP 200 and `/_stcore/health` = ok. The app's `streamlit.testing` tests are part of T1/T2. I did not click through the UI. |
| T7 | Independent metric recomputation (§4) | See §4 |
| T8 | Data-integrity checks (§3) | See §3 |
| T9 | Closed-form numeric checks of loss and reparameterisation (§3.1) | Pass |
| T10 | Checkpoint integrity: SHA-256 of all 195 `best.pt` against `results/checkpoint_inventory.csv`; load all with `weights_only=True` | 195/195 match; 195/195 load |
| T11 | Secrets and large-file scan of all tracked files and the git history | See §5 |
| T12 | Statistical comparison of models from stored predictions (§4.3) | See §4.3 |
| T13 | Training-history analysis (posterior collapse, selected epoch vs warm-up) over all 180 `history.json` files | H1, H2 |
| T14 | Visual inspection of all five figures against the numbers | See §4.4 |

## 3. Scientific correctness and data integrity (verified)

### 3.1 Model and objective

* **Architecture:** matches the README. Parameter counts are 2,143,299 (AE) and 2,667,619 (VAE), as stated.
* **Reparameterisation** (`models.py`): `z = μ + exp(½ logσ²)·ε`, `ε ~ N(0, I)`, used only when `sample=True` and a
  variance head exists. I checked numerically that for μ = 0 and σ² = 4 the empirical std is 2.0001 and the gradient
  w.r.t. log σ² is finite.
* **KL:** `−½ Σ(1 + logσ² − μ² − σ²)` summed over the 32 latent dimensions. It matches
  `torch.distributions.kl_divergence(Normal(μ,σ), Normal(0,1))` exactly (difference 0.0).
* **Reconstruction and reduction:** squared error is summed over 3×128×128 values, then both terms are divided by
  D = 49,152 and averaged over the batch. This is exactly `(SSE + β·KL)/D`. The README's interpretation (β acts as
  2σ²_dec, i.e. a Gaussian decoder with fixed variance β/2) is correct. It also means the KL weight is *absolute*,
  not relative to per-pixel error. Even "β = 1" is a strong prior on a 49,152-value image, which is the mechanism
  behind H1.
* **Warm-up:** `β_eff = β·min(epoch/20, 1)` starts at β/20 at epoch 1 and reaches β at epoch 20. It matches the
  README. The 200-epoch histories confirm `effective_beta` = 0.2, 0.4 … 4.0 for β = 4.
* **Validation and scoring** use the posterior mean, which is deterministic and standard.

### 3.2 Leakage and protocol

* Train, validation and calibration are disjoint subsets of `train/good`. All manifests were checked: no overlap in
  any category, and no non-`train/good` path in a development split.
* The test listing contains no `train/` path. **No test image is byte-identical (SHA-256) to any development image.**
  I did not check near-duplicates.
* Model selection uses the lowest deterministic *normal-validation* MSE. `calibrate()` reads only the calibration
  split. `evaluate()` reads the test split only and applies the stored thresholds. Test labels are used only to
  compute metrics. By code reading and by behaviour (T2) there is no test-time leakage into training, selection
  or thresholds.
* Every model, seed and category uses the same manifest. All 180 runs of a category evaluate the identical
  ordered test listing (1,725 images in total, matching the official 467 normal + 1,258 defective).
* **Image–mask alignment:** all 1,258 masks have exactly the size of their image and are binary {0, 255}, and none
  are empty. Images are resized whole to 128×128, and the error map is bilinearly resized back to the original
  resolution for pixel metrics, so image and mask share the same geometry.
* **Preprocessing** is the same function for every split (`load_rgb_tensor`).

### 3.3 Not independently re-derived

The reasons the authors chose the β grid, 20-epoch warm-up, patience 25, 1 % top fraction and 60/20/20 split are
not recorded (M3). A search over these on test data cannot be ruled out from the repository; I have no evidence
for it either.

## 4. Independently verified metrics

### 4.1 Recomputation from saved predictions

For all 180 full-study runs I recomputed image AUROC (Mann-Whitney with mid-ranks, `scipy.stats.rankdata`),
average precision (my own step-sum) and the thresholded recall / normal-FPR directly from `predictions.csv`. I then
compared them with the stored `metrics.json` and with `results/full_200ep_per_run.csv`.

| Check | Result |
|---|---|
| max abs diff, image AUROC and AP vs `metrics.json` (own code, 360 run×rule pairs) | 3.3e-16 |
| the same, using scikit-learn `roc_auc_score` / `average_precision_score` | 4.4e-16 |
| `predicted_defect` column vs `score > threshold` | 0 mismatches |
| recall and FPR recomputed vs stored | identical |
| `results/full_200ep_per_run.csv` AUROC vs recomputed | 0 / 180 mismatches |
| README per-category table (15 × 4 cells, mean ± sample std over 3 seeds) | 0 mismatches |

Not recomputed by me: pixel AUROC / AP (they need the 10⁸-value resized maps; only the repository's own slow test
re-evaluated one checkpoint). Bootstrap CIs were not recomputed either; I used them only as stored.

### 4.2 Aggregation (macro average over 15 categories, then mean over 3 seeds)

| Model | AUROC top-1 % | AUROC mean | Recall | Normal FPR | Texture (5) | Object (10) | Pixel AUROC |
|---|---|---|---|---|---|---|---|
| ae | 0.7679 | 0.7331 | 0.4225 | 0.1262 | 0.729 | 0.787 | 0.814 |
| vae_0.1 | 0.7720 | 0.7405 | 0.4198 | 0.1275 | 0.748 | 0.784 | 0.803 |
| vae_1 | 0.7716 | 0.7254 | 0.4133 | 0.1184 | 0.752 | 0.781 | 0.810 |
| vae_4 | 0.7346 | 0.6939 | 0.3656 | 0.0789 | 0.731 | 0.736 | 0.787 |

These match the README's "Effect of β" table. Category-level and macro aggregation is correct (category mean over
seeds, then mean over categories; `ddof=1` sample std).

Other README quantitative claims I reproduced:

* 30 of 60 (category, model) cells have mean normal-FPR > 5 %.
* β = 4 is the lowest model in 9 of 15 categories.
* Carpet is below 0.5 for all four models.
* Leather VAE β = 1 has FPR = 1.0 in all three seeds. The calibration-score median is ≈0.002 against a
  test-good median of ≈0.007, about 3.5×.
* 54 of 180 runs used all 200 epochs.
* The 25-epoch vs 200-epoch carpet gap is −0.615 and the screw gap is +0.388.
* The quick-run mean AUROC is 0.714.

Two small mismatches (L1): "AE, β = 0.1 and β = 1 differ by ≤ 0.004" is really 0.0041 (rounded 0.768 vs 0.772),
and "all 15 quick runs" are single-seed.

### 4.3 Are the reported differences meaningful? (my analysis; the README says no test was run)

I ran paired tests over the 15 per-category seed-mean AUROCs (top-1 % score). These are post-hoc, uncorrected,
and treat categories as exchangeable units, so read them as indicative only.

| Comparison | Mean Δ AUROC | Categories improved | Wilcoxon p | Paired t p |
|---|---|---|---|---|
| vae_0.1 − ae | +0.0041 | 7 / 15 | 0.72 | 0.58 |
| vae_1 − ae | +0.0037 | 7 / 15 | 0.98 | 0.68 |
| vae_4 − ae | −0.0333 | 3 / 15 | 0.008 | 0.024 |
| vae_1 − vae_4 | +0.0370 | not computed | 0.001 | not computed |
| vae_0.1 − vae_1 | +0.0004 | not computed | 0.64 | not computed |

* The claim "no benefit of β ≤ 1 over a plain AE" is supported. The differences are +0.004 against per-category
  seed std of up to 0.15, and win counts are 7/15.
* "β = 4 hurts" is statistically supported on this data, but H1/H2 undermine the *explanation*.
* Per-seed macro AUROC spreads are small for each model (AE 0.764–0.770, vae_1 0.768–0.777, vae_4 0.725–0.746).
* Stored per-run bootstrap 95 % CIs have mean width 0.167 (max 0.298; toothbrush 0.08, grid 0.28), so single-category
  rankings between models are mostly within noise.
* Only 3 seeds per cell. Because initialisation was unseeded (H3), "seed" does not control the weight initialisation.
  The seeds are independent replicates, not reproducible configurations.

### 4.4 Figures vs results

* `beta_comparison.png`: every bar value matches §4.2 (e.g. 0.768/0.772/0.772/0.735; texture 0.729/0.748/0.752/0.731;
  object 0.787/0.784/0.781/0.736). ✔
* `auroc_by_category_model.png`: ordering and bar heights are consistent with the README table (checked visually on
  all 15 categories, not pixel-extracted). ✔
* `score_distributions.png` and `qualitative_examples.png`: consistent with the stored predictions (e.g. the
  tile panel shows score 0.100 / thr 0.072). Not pixel-checked. These two show only 4 and 5 categories, and the
  qualitative panel is a *flat grey tile reconstruction*, i.e. a collapsed model (see H1, M6).
* `training_curves.png`: shows 3 categories. The "train" curve uses stochastic latent sampling while "validation" is
  deterministic. They are labelled but not like-for-like, and the tile panel's tick labels are cluttered (L5).

## 5. Software quality

* **Credentials and large files:** no matches for API keys, tokens, private keys or `.env` in tracked files. The
  only hits are the ignore pattern `.streamlit/secrets.toml` and a changelog line mentioning it. No `.pt`, `.zip`,
  `.env`, `.DS_Store` or dataset file is tracked, and none appears anywhere in the git history. The largest tracked
  file is 1.0 MB (`docs/figures/qualitative_examples.png`). The `.git` directory is 3.4 MB. `data/`, `archive/`,
  `outputs*/`, `dist/` and `.venv/` are ignored.
* **Git history is a single squashed commit** (`2d98bba`), so incremental development cannot be audited (L2).
* **Checkpoint compatibility:** all 195 checkpoints load strictly with `weights_only=True` through the current
  `ConvAutoencoder`, and each is bound to its split manifest by hash. ✔
* **Install:** `pip install -e ".[dev]"` works in a clean venv. Dependencies are minimal (torch, numpy, Pillow;
  streamlit and matplotlib as extras). Dependency lists appear in three places (`pyproject.toml`,
  `requirements*.txt`) and must be kept in sync (L3). Tests use only the standard library. ✔
* **Unnecessary or confusing files:** `legacy/` (30 tracked files: old package, old slides guide, old READMEs, old
  figures made from the 25-epoch run); an unexecuted Kaggle notebook; `scripts/package_kaggle.py`. See M6/H4.
  Untracked local clutter (`.DS_Store`, `.Rhistory`, `__pycache__`, `dist/`) is ignored.

## 6. Findings

Severity: CRITICAL = invalidates a headline result; HIGH = must be fixed before submission; MEDIUM = should be
fixed or disclosed; LOW = polish. **There are no CRITICAL findings.**

### HIGH

#### H1: Posterior collapse is present in many VAE runs and is never mentioned
* **Files:** `README.md` (no mention of collapse; `grep -i collapse README.md docs/*.md` returns nothing),
  `docs/PROJECT_AUDIT.md`, `src/mvtec_vae/training.py` (the history logs the KL, but nothing checks it).
* **Evidence (`outputs_all/*/vae_*_seed*/history.json`):** at the checkpoint actually selected, the training KL is
  below 1 nat (out of 32 latent dims, i.e. the posterior is essentially the prior) in **12 of 45 β = 4 runs, 6 of 45
  β = 1 runs and 2 of 45 β = 0.1 runs**.
  * β = 4: carpet ×3, tile ×3, wood ×2, grid, leather, pill ×2.
  * β = 1: carpet ×2, tile ×3, wood ×1.
  * β = 0.1: carpet and tile (1 each).
  * `qualitative_examples.png` shows the result directly: the tile "reconstruction" is a flat grey square.
* **Explanation:** a collapsed VAE decodes a near-constant image. Its image score then measures "how far is this
  image from the mean image", which is not reconstruction-based anomaly detection. This is also why tile VAE β = 1
  reaches AUROC 0.923 (the best of all models) while its error heatmap lights up the whole texture, not the
  crack. Mean top-1 % AUROC for collapsed runs is 0.624 (β = 0.1, n = 2), 0.729 (β = 1, n = 6) and 0.695
  (β = 4, n = 12) against 0.779 / 0.778 / 0.749 for the non-collapsed runs. The comparison is confounded by
  category, because collapse concentrates in texture categories, so I report it as description, not as an effect
  size. The README's "(iii) toothbrush, wood, hazelnut, tile and bottle reach 0.98, 0.96, 0.94, 0.92, 0.92" counts a
  collapsed-model result for tile without caveat.
* **Impact:** the β comparison is confounded. "β = 4 hurts" is partly "β = 4 collapses on textures". The README's
  statement that tile is "reconstructed almost flat" understates a documented VAE failure mode.
* **Recommendation:** (a) add a collapse diagnostic (final KL, number of active latent units) to the per-run
  results and flag runs with KL < ~1 nat; (b) report the β comparison with and without collapsed runs; (c) state
  in the README that tile/wood/carpet VAE results are collapsed models; (d) do not present tile as a success
  case; (e) optionally revisit the KL scaling (free bits, a lower β or a longer warm-up).

#### H2: Selected "β = 4" and "β = 1" checkpoints were often trained at a reduced effective β
* **Files:** `src/mvtec_vae/training.py` (selection by minimum validation MSE over *all* epochs including the
  warm-up), `README.md` Method / Protocol.
* **Evidence:** in 10 of 45 β = 4 runs and 3 of 45 β = 1 runs the selected epoch is < 20, i.e. before the KL weight
  reached its nominal value. For β = 4 the effective β at the selected epoch was 0.6, 1.2, 2.2, 2.4, 2.8, 3.0
  or 3.2 in those 10 runs. Selection by reconstruction MSE alone favours the epochs with the weakest KL pressure.
  Across 45 β = 4 runs the median selected KL is 5.6 nats, so the model that is evaluated is effectively a heavily
  regularised AE.
* **Impact:** the label "β = 4" does not describe the model that was evaluated in these runs. The "effect of β"
  table averages models with different actual β. The README does not say this.
* **Recommendation:** select only among epochs with `β_eff == β` (post-warm-up), or select on total validation ELBO.
  Otherwise disclose this and list the affected runs. Re-run after fixing if time allows.

#### H3: The headline study cannot be regenerated, and a config says it can
* **Files:** `configs/full_200ep.json` (`"description": "... (reproduces outputs_all/) ..."`), `README.md`,
  `docs/REPRODUCIBILITY.md`, `outputs_all/*/settings.json`.
* **Evidence:** none of the 195 stored `settings.json` files contains `rng_protocol`. The README itself states
  that the checkpoints used unseeded initialisation, "so they cannot be regenerated bit-for-bit", but the config
  description still says the config reproduces `outputs_all/`. `outputs_all/full_run.log` is empty (0 bytes), so no
  training log or timing exists. The fixed seeding code is covered by the test suite, but the fixed protocol has
  never been used to produce the reported numbers.
* **What I did verify:** every stored artifact is internally consistent (hashes, manifests, predictions → metrics →
  tables → figures; §4), and one checkpoint re-evaluates to its stored metrics. So the *reported numbers* are
  traceable to the *stored checkpoints*, which is a weaker guarantee than reproducibility of the training.
* **Recommendation:** fix the config description. Ideally re-run at least a subset (e.g. 3 categories × 4 models × 3
  seeds) with the fixed seeding and show the same qualitative conclusions, then say in the README which numbers
  come from which protocol. If no re-run is possible, state it as a limitation at the top of the Results section,
  not only in Known limitations.

#### H4: Unfilled placeholders, undecided license, and tracked documents with known-false claims
* **Files:** `README.md` line 3 ("Authors: [add names …]"), "AI-assistance disclosure" and "Acknowledgments"
  placeholders, no `LICENSE`, `legacy/docs/*` (30 tracked files under `legacy/`), `docs/PROJECT_AUDIT.md` §5, §7.
* **Evidence:** the project's own audit lists twelve discrepancies in the old slides and README (D1–D12)
  and recommends adding `legacy/` to `.gitignore` before the first commit. It is tracked. It contains, for example, a
  "guaranteed ≤ 5 % FPR" claim, a 0.603 vs 0.632 object mean, and "No final models have been trained". The legacy
  figures (`legacy/figures/*.png`) come from the 25-epoch single-seed run that the README says not to cite.
* **Impact:** a grader or reader can open the old documents and take the wrong claims as the project's. A
  submission with `[add names]` and an empty AI disclosure is incomplete.
* **Recommendation:** fill in names, course, AI disclosure and license (or state the decision). Remove `legacy/`
  from the submission, or keep it with a banner at the top of each stale document. The old slide deck should be
  corrected to the numbers in this repository.

### MEDIUM

#### M1: Uncertainty is not carried through to the README conclusions
Per-run bootstrap CIs (mean width 0.167) and seed std exist in the CSVs but not in the README text. The README says
"no significance test was run". §4.3 shows the AE ≈ β = 0.1 ≈ β = 1 equivalence and the β = 4 deficit are the only
supportable statements. **Recommendation:** add the paired-test summary above (labelled post-hoc) or keep the
conclusions to those two statements. Per-category "best model" bolding in the table implies winners that mostly are
not distinguishable.

#### M2: Calibrated thresholds are unreliable (disclosed), and the operating point is poor
FPR > 5 % in 30 / 60 cells; leather VAE β = 1 has FPR = 1.0; carpet normal-test median score 0.0496 vs calibration
median 0.0431 for the AE (so the calibration split is systematically "easier" than test/good). Mean recall at the
95th-percentile threshold is only 0.37–0.42 at an FPR of 0.08–0.13. The README discloses this (finding F3) but the
cause is a hypothesis. **Recommendation:** present threshold-free metrics as primary (as the README mostly does),
and state that the threshold-based decision rule in the app is not calibrated to ≈5 % FPR on the real test
distribution.

#### M3: The protocol's design choices are not documented as pre-specified
The primary score rule (`top1`, 1 % fraction), β grid, warm-up (20), patience (25), learning rate and split
ratios have no recorded rationale or tuning log, and both scoring rules were evaluated on the test set before
`top1` was named "primary". The README says "no hyperparameter search was performed". I could not verify this
from the repository, and `full_run.log` is empty. The `mean` rule is reported alongside, which limits the damage.
**Recommendation:** state when and how `top1` was chosen. If it was after seeing test results, say so.

#### M4: Methods named in the review brief are absent
No Mahalanobis scoring, covariance estimation, SSIM, score normalisation or hybrid scoring exists (§1). If the
project report, slides or grading rubric mention them, they are unsupported by this repository. The cited
SSIM-autoencoder paper ([6]) is never used. **Recommendation:** remove the reference or add a sentence on why SSIM
is out of scope.

#### M5: Carpet and metal_nut are at or near chance, and the cause is unexamined
Carpet is 0.33–0.40 for all four models, including the plain AE, so it is not a VAE artefact. For the AE seed 0
the median top-1 score is 0.0431 (calibration), 0.0496 (test-good) and 0.0457 (test-defective). Normal test images
score *higher* than defective ones. This points to a train/test distribution difference in the normal images, or to
pixel-error scoring being unsuited to the texture, not to a model-quality problem. Neither was tested. The README
says the cause is "not investigated", which is honest, but a below-chance category deserves at least one diagnostic.
**Recommendation:** inspect carpet test/good vs train/good (colour or illumination statistics) and add a sentence
or figure.

#### M6: Figures are selective and one is misleading
`score_distributions.png` shows 4 categories and `qualitative_examples.png` shows 5, so 10 and 11 categories
are not shown. The tile panel in the qualitative figure shows a *collapsed* model whose heatmap highlights the
whole texture, yet it is annotated "flagged". The training-curve figure compares stochastic train MSE with
deterministic validation MSE (tile validation > train partly because of this). **Recommendation:** add a caption
explaining the tile panel, and consider a failure-case row (carpet, metal_nut).

### LOW

* **L1:** "AE, β = 0.1 and β = 1 differ by ≤ 0.004" is 0.0041 unrounded (README Results (ii)).
* **L2:** the repository history is one squashed commit; the audit said the home directory had been an accidental git
  root (`~/.git`), and this repo now has the correct root (`git rev-parse --show-toplevel` = project folder).
  Deleting `~/.git` is the author's decision and is not verified here.
* **L3:** dependency declarations are split between `pyproject.toml` and three `requirements*.txt` files.
  `scripts/make_figures.py` needs matplotlib, which is only in the `dev`/`figures` extras.
* **L4:** a clean clone skips 3 tests that need the dataset/outputs (expected; documented). The Kaggle notebook
  is not executed.
* **L5:** figure cosmetics: the legend overlaps bars in `beta_comparison.png`, and the tile panel in
  `training_curves.png` has cluttered log ticks.
* **L6:** the README documents `MVTEC_RUNS_DIR=outputs_all streamlit run …`, which only works with the local
  (untracked, 1.7 GB) outputs. A reader of a clone cannot run the app without the checkpoints (documented in
  `docs/DATA_AND_CHECKPOINTS.md`).

## 7. Unresolved concerns / what I did not verify

* **Not retrained.** The 180-run study was not re-run, so I cannot confirm that the saved checkpoints were produced
  by the code in the repository, only that they are consistent with the saved predictions and loadable by it.
* **Pixel AUROC / AP and bootstrap CIs** were not independently recomputed (only the repository's own re-evaluation
  test of one checkpoint passed).
* **Near-duplicate leakage** (not byte-identical) between train and test images was not checked.
* **CUDA, the Kaggle notebook and the Streamlit UI by hand** were not exercised. Streamlit was checked headless
  (server up, health OK) and through the repository's `streamlit.testing` tests.
* **Why** carpet is below chance, why test/good scores exceed calibration scores, and whether `top1` was chosen
  before or after seeing test results are unresolved (M2, M3, M5).
* **Active latent units** (a finer collapse measure than KL) were not computed. KL < 1 nat is a conservative proxy.

## 8. Submission-readiness checklist

| Item | Status |
|---|---|
| Code correct (loss, KL, reparam, warm-up, scoring, metrics) | ✔ verified |
| No leakage; normal-only training; test not used for selection / calibration | ✔ verified |
| Reported numbers match stored artifacts, README and figures | ✔ verified |
| Tests pass; clean install and CLI smoke run work | ✔ verified |
| No credentials / large files in git | ✔ verified |
| β conclusions free of unreported confounds (collapse, reduced effective β) | ✘ H1, H2 |
| Headline study reproducible from the code; config claims accurate | ✘ H3 |
| Authors, AI disclosure, license, no stale false-claim documents | ✘ H4 |

**Not submission-ready until H1–H4 are fixed (or explicitly disclosed in the README).** After that, the project is an
honest and well-instrumented negative-result study. Its absolute performance (mean image AUROC ≈ 0.77) is modest, and
that is acceptable for a final project as long as the conclusions stay within the evidence in §4.3.
