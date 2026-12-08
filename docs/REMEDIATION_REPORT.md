# Remediation report

Follow-up to `INDEPENDENT_REVIEW.md` (findings H1–H4, M1–M6). Everything here was produced by code in this
repository (`src/mvtec_vae/`, `scripts/`, `tests/`); every number is in a CSV/JSON under `results/`. The 180 original
runs and 195 checkpoints (`outputs/`, `outputs_all/`) were **not modified**; all new runs are in `outputs_followup/`
(git-ignored, 36 checkpoints).

**Bottom line.** The training-protocol defects are now fixed *in code* and tested, and the original study's confounds
are quantified and disclosed. The targeted follow-up did **not** show that either fix improves anomaly detection:
post-warm-up selection lowered the mean AUROC in this small sample, and free bits did not measurably reduce collapse or
change AUROC. Those are negative results and are reported as such. Authors, AI disclosure and license remain
placeholders (they need your input).

## 1. Issues, changes, status

| Finding | What was done | Status |
|---|---|---|
| **H1** posterior collapse unmentioned | Diagnosed all 135 original VAE runs (`results/posterior_collapse_diagnostics.csv`, summary, figure). Added raw-KL and active-unit logging to training. Implemented free bits (λ = 0.1) and tested it in a 36-run follow-up. Collapse now disclosed in README / EXPERIMENT_RESULTS / REPORT_HANDOFF. | **Diagnosed + disclosed; not cured.** Free bits did not reduce collapse (§4). |
| **H2** checkpoint chosen during warm-up | `checkpoint_selection="post_warmup"` option (+ early-stopping guard, 7 tests). Original behaviour kept as default and as follow-up baseline A. 13 original runs (10 of β=4, 3 of β=1) listed as affected. | **Fixed in code; original results unchanged and disclosed.** |
| **H3** headline results not regenerable; config claimed they were | Seeding order verified and tested; two identical runs bit-identical on CPU **and** MPS. `configs/full_200ep.json` / `quick_25ep.json` descriptions corrected. Seeded protocol actually used for 36 new runs. | **Disclosed.** The 180 originals still cannot be regenerated; not retrained (by design). |
| **H4** placeholders, stale docs | `legacy/` removed from git's index and added to `.gitignore` (local copy intact); README no longer points to it. Authors / AI disclosure / license **left as marked placeholders** (not invented). | **Partly resolved; needs author input.** |
| **M2** thresholds unreliable | Percentile sensitivity (90/95/99) from calibration data only; calibration-vs-test shift analysed (§5). 95th percentile remains primary. | **Analysed; limitation remains.** |
| **M5** carpet below chance | Diagnostic analysis + failure figure (§6). | **Characterised; cause not proven.** |
| **M1/M3/M4/M6, L-items** | Not addressed beyond disclosure already in README (M1 paired tests are in EXPERIMENT_RESULTS; M3 `top1` choice history still unknown; no SSIM/Mahalanobis). One failure-case figure added (M6). | Open (see §8). |

## 2. Code changes (all backward compatible)

* `config.py`: `TrainingConfig.checkpoint_selection` (`all_epochs` default | `post_warmup`), `free_bits` (default 0), constants
  `ACTIVE_UNIT_THRESHOLD = 0.01`, `LOW_KL_NATS = 1`.
* `models.py`: `loss_components(..., free_bits=0.0)`; returns raw `kl` and adjusted `kl_penalty`. λ = 0 takes the original path.
* `training.py`: eligibility rule, early-stop guard (`best_epoch > 0`), per-epoch raw KL / penalty / validation KL / active
  units, `training_summary.json` (selected epoch, nominal β, effective β, seed, selection mode, λ, settings), in-memory preload of the
  deterministic train/validation tensors (pure speed-up, bit-identical).
* `experiment.py`: run-status/verification understand the new fields; original `settings.json` (which lack them) still validate.
* Scripts: `check_reproducibility.py`, `analyze_collapse.py`, `run_followup.py`, `analyze_followup.py`, `followup_kl_dims.py`,
  `analyze_thresholds.py`, `analyze_carpet.py`, `analyze_leather_shift.py`, `figstyle.py`. Configs: `configs/followup/{A,B,C}_*.json`.

## 3. Tests performed

| Test | Result |
|---|---|
| Full suite `python -m unittest discover -s tests -t .` | **64 tests OK** (47 original + 17 new in `tests/test_protocol.py`), 1 skipped (slow) |
| `MVTEC_RUN_SLOW=1 … tests.test_artifacts_and_app` on the modified code | 6 tests OK: all 195 original checkpoints load (`weights_only=True`) and match their manifests; aggregation reproduces stored summaries; re-evaluating a stored checkpoint reproduces its metrics |
| Free bits: λ=0 bit-identical to the original loss; closed form (max(λ,·) of batch-mean per-dim KL, summed); batch-mean-before-floor; zero gradient below floor, standard gradient above; raw KL unchanged; AE unaffected; λ<0 rejected; λ=0 training bit-identical | pass |
| Selection: original picks warm-up epoch and may stop inside warm-up; `post_warmup` picks first eligible/best eligible epoch, early stopping cannot fire early, AE unaffected, too-few-epochs rejected, summary/settings/checkpoint record epoch, nominal & effective β, seed | pass |
| Seeding: `set_seed` precedes model init (call-order test); same seed ⇒ identical weights | pass |
| Reproducibility on this hardware (`results/reproducibility_check.json`): 2 identical 3-epoch carpet runs (post-warm-up + free bits) | **bit-identical on CPU and MPS** (weights, history) |
| Recomputation of stored carpet test scores from checkpoints (CPU vs the original MPS run) | max relative difference 7e-7 |
| Phase-2 counts vs the review (KL<1 nat 2/6/12; selected pre-warm-up 0/3/10 for β=0.1/1/4) | match |
| Phase-5 p95 recall/FPR vs stored metrics (AE 0.4225 / 0.1262) | match |
| Streamlit headless, `MVTEC_RUNS_DIR=outputs_all` | HTTP 200, `/_stcore/health` ok. UI not clicked through |
| Data-separation audit (below) | pass |

**No official test data is used to fit anything.** Training, model selection, early stopping and the active-unit /
KL diagnostics use only `train`/`validation` images. Thresholds (original and 90/95/99) use only `calibration` images. Test
labels/images are read only to report metrics and in descriptive diagnostics (Phases 5–6), which select nothing and tune nothing.
Follow-up configurations were fixed before any run and every completed run is reported.

## 4. Original vs corrected results

### 4a. Collapse in the original study (135 VAE runs; `results/posterior_collapse_summary_by_beta.csv`)

| β | runs | raw KL < 1 nat | ≤ 3 active units | both | selected before warm-up end | median KL (nats) | median active units |
|---|---|---|---|---|---|---|---|
| 0.1 | 45 | 2 | 7 | 2 | 0 | 46.1 | 31 |
| 1 | 45 | 6 | 13 | 6 | 3 | 10.1 | 21 |
| 4 | 45 | 12 | 25 | 10 | 10 | 5.6 | 2 |

Low KL is a *symptom*, not a proof of collapse; active units (variance of posterior means > 0.01) is a heuristic that is not
scale-aware (see the bottle caveat below). β = 4 has a median of only 2 active units: heavily compressed, not necessarily useless.

### 4b. Targeted exploratory follow-up (β = 1; carpet, tile, leather, bottle × seeds 0–2 = 36 runs)

*Exploratory: these categories were chosen after seeing the original results. Not a confirmatory experiment.* A, B, C use
identical architecture, splits, preprocessing, Adam lr 1e-3, batch 16, ≤ 200 epochs, 20-epoch warm-up, patience 25, and the same
seed ⇒ the same initialisation and data order. `results/followup/`.

| Config | Mean selected epoch | Raw val. KL (nats) | Active units | KL < 1 nat | dims with KL > 0.1 nat = 0 | Image AUROC top-1 % | Image AUROC mean | Pixel AUROC |
|---|---|---|---|---|---|---|---|---|
| A standard, original selection | 104 | 4.1 | 9.9 | 2/12 | 2/12 | 0.747 | 0.662 | 0.724 |
| B standard, post-warm-up | 128 | 3.6 | 9.9 | 4/12 | 4/12 | 0.702 | 0.610 | 0.722 |
| C free bits λ=0.1, post-warm-up | 136 | 4.4 | 9.6 | 2/12 | 4/12 | 0.701 | 0.615 | 0.721 |

(Macro over 4 categories × 3 seeds. Per-category, per-run values incl. recall, FPR, validation MSE, effective β: `followup_per_run.csv`,
`followup_summary_by_config_category.csv`.)

Per-category image AUROC top-1 % (mean of 3 seeds, A / B / C): carpet 0.509 / 0.325 / 0.325; tile 0.850 / 0.855 / 0.844;
leather 0.760 / 0.760 / 0.761; bottle 0.869 / 0.869 / 0.872.

**What happened, honestly:**

1. **B vs A (post-warm-up selection).** In 10 of 12 pairs the original rule already selected a post-warm-up epoch, so A ≡ B. The
   two that differ are carpet seed 1 (A: epoch 8, β_eff 0.4, AUROC 0.878 → B: epoch 102, 0.325) and tile seed 0 (A: epoch 1, β_eff 0.05,
   0.905 → B: epoch 194, 0.921, a collapsed model). The −0.045 mean difference is entirely the carpet run. The fix makes "β = 1" mean what
   it says; it did **not** improve detection here, and it removed the one carpet run that scored well (a weakly trained early checkpoint).
2. **C vs B (free bits).** Mean AUROC difference −0.002 (top-1 %), +0.005 (mean error), −0.001 (pixel); 6 of 12 pairs up.
   Within seed noise (per-category seed SD up to 0.07). **No detectable benefit.**
3. **Did free bits reduce collapse?** Not in a way that matters. Runs with no latent dimension above 0.1 nat: 4/12 in both B and C
   (carpet ×3, one tile run). Raw KL rises (10 of 12 pairs) but largely because the floor charges λ per dimension: carpet C seeds 1–2 have
   raw KL ≈ 3 nats yet 0 dimensions above 0.1 nat and 0 active units, i.e. a KL value that **hides** collapse (the "KL < 1 nat" flag
   misses it). Free bits did increase the number of dims above 0.1 nat for bottle (14–20 → 28–32) and active units for two of three
   leather seeds (≈21 → 28–30), but leather seed 2 collapsed to 0 active units (AUROC 0.679, the lowest of the leather runs).
4. **Bottle caveat.** Bottle shows 0 "active units" in every config while 14–32 dimensions carry > 0.1 nat of KL and AUROC ≈ 0.87.
   The variance-of-μ heuristic ignores posterior width and undercounts here, so **bottle should not be read as collapsed**; this is why
   `results/followup/followup_kl_dims_crosscheck.csv` exists.
5. **Does less collapse mean better detection?** Not demonstrated. Carpet is collapsed in B/C and at 0.325 in every run, like the plain
   AE (§6). Collapsed tile seed 0 has the *highest* tile AUROC (0.92), reproducing the review's observation that a mean-image-like model
   can score well while its heatmap is not defect-specific. AUROC and collapse indicators are not aligned.

Figures: `results/figures/followup_collapse_indicators.png`, `followup_auroc_comparison.png`,
`followup_delta_activeunits_vs_delta_auroc.png`, `posterior_collapse_kl_active_units.png`.

## 5. Threshold calibration (existing checkpoints; `results/threshold_sensitivity_*.csv`)

Macro over 15 categories, mean of 3 seeds, top-1 % score; thresholds from normal calibration scores only:

| Model | p90 recall / FPR | **p95 (primary)** recall / FPR | p99 recall / FPR |
|---|---|---|---|
| ae | 0.497 / 0.161 | 0.422 / 0.126 | 0.342 / 0.101 |
| vae_0.1 | 0.495 / 0.162 | 0.420 / 0.127 | 0.339 / 0.097 |
| vae_1 | 0.480 / 0.157 | 0.413 / 0.118 | 0.326 / 0.087 |
| vae_4 | 0.416 / 0.118 | 0.366 / 0.079 | 0.285 / 0.058 |

Raising the percentile lowers both recall and FPR, but FPR stays above the nominal 10/5/1 % because the problem is a
**calibration-to-test shift in a few categories**, not the percentile. Leather: median normal-test score ≈ 3.5× the calibration median,
normal-test FPR 0.84 (p95) / 0.76 (p99) averaged over all 12 models/seeds; normal-test images are brighter (AUC 0.98 vs calibration) and
have more high-frequency energy (+47 %, AUC 1.0) (`calibration_vs_normal_test_image_stats.csv`). Metal-nut FPR 0.26 / 0.19. Carpet shifts
only mildly (ratio 1.15; FPR 0.07 / 0.02): there the shift hurts the *ranking* (§6), not the threshold. Calibration sizes: 12 (toothbrush) to 78
(hazelnut) images, normal-test sizes 12–60; with ≈ 50 calibration images the 95th percentile rests on the top 2–3 scores and the 99th is
essentially the maximum, and an FPR measured on ≈ 20–30 normal test images has a 95 % Wilson interval of roughly ±15–20 points
(`normal_fpr_wilson95_*` columns). **Percentile calibration gives no guarantee on test FPR**; the 95th percentile stays the primary rule.
Figures: `threshold_sensitivity.png`, `calibration_vs_test_ecdf_carpet_leather.png`.

## 6. Carpet (`results/carpet_*.csv/json`, `figures/carpet_failure_case.png`, `carpet_image_statistics.png`)

Observed (AE and VAE β = 1, seeds 0–2, recomputed from checkpoints): image AUROC 0.33–0.36.

* **The 28 normal test images are not like the development normals.** Mean intensity 0.371 vs 0.357 (train; SD ≈ 0.008); AUC of
  "test-normal vs development-normal" is 0.91 for intensity and 0.98 for the red channel. Defective test images are in between (0.360).
  Contrast and high-frequency energy differ little between groups (AUC 0.52–0.58).
* **The score tracks image statistics.** Within each group the top-1 % score has Spearman ρ ≈ 0.7–0.8 with mean intensity, 0.8 with
  high-frequency energy and 0.86–0.92 with contrast.
* **The reconstruction carries no carpet structure.** Even the plain AE reconstructs a nearly flat grey patch (see figure), so the
  error map is the input's own texture energy, not a deviation from a learned texture.
* **Per defect type** (AE seed 0, defect vs normal test): color 0.53, hole 0.44, thread 0.43, cut 0.20, metal_contamination 0.00; none above chance.
* **There is weak localisation signal:** error inside the ground-truth mask exceeds error outside in 82 % of defective images (median
  ratio 1.36), consistent with pixel AUROC ≈ 0.60. Image scores built from the top 1 % of pixels are swamped by texture energy.

**Interpretation (not a proven cause):** the below-chance AUROC is consistent with a global brightness/texture-energy shift between the
normal test images and the development images, combined with a reconstruction that does not model the texture, so that the score ranks
by brightness/texture energy and the brighter normal test images outscore the defective ones. No intervention (e.g. brightness
normalisation) was run, because tuning preprocessing against test AUROC is not allowed; the causal claim is therefore untested.
Scores were not inverted.

## 7. What could not be done / limits of the evidence

* The 180 original runs were not retrained (as instructed); no corrected-protocol rerun of the other 11 categories or of β = 4 / 0.1.
* The follow-up has 4 categories × 3 seeds; per-category SDs are as large as the effects of interest, categories were chosen post hoc,
  and no significance test is meaningful at n = 12 correlated runs.
* Active-unit counting is a heuristic (not scale-aware); decoder-sensitivity tests of collapse were not run.
* Free bits was run with one λ (0.1), as specified; other values, schedules or architectures were not tried.
* CUDA, a UI click-through and the Kaggle notebook were not exercised. Wall-clock: follow-up ≈ 1.8 min/run on Apple M2 Pro (MPS).

## 8. Remaining issues

Open: authors/AI disclosure/license (H4, need your input); non-regenerable original checkpoints (H3); M3 (when `top1` was chosen is unknown);
M4 (no SSIM/Mahalanobis; reference [6] uncited); M1 (conclusions should stay at the two supported statements); threshold unreliability on leather /
metal_nut; carpet and metal_nut near/below chance; absolute performance modest; git history is one squashed commit and nothing has been committed
since (the `legacy/` removal is staged, nothing is pushed).
