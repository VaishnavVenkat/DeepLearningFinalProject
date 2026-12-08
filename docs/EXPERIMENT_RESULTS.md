# Experiment results

Three separate bodies of evidence, never to be mixed: **(1)** the original 180-run study (below, unchanged);
**(2)** diagnostics computed from those stored runs (collapse, thresholds, carpet); **(3)** a new, small, *exploratory*
follow-up under a corrected training protocol (36 runs, 4 categories). Full details and the issue-by-issue account are in
`REMEDIATION_REPORT.md`.

## 1. Original 180-run study

Source: `outputs_all/` (180 runs, stored 200-epoch protocol; unseeded initialisation; checkpoint chosen over all epochs). Every number below was independently recomputed
from the saved `predictions.csv` files (`INDEPENDENT_REVIEW.md` §4). Machine-readable versions:
`results/full_200ep_per_run.csv`, `results/full_200ep_by_category_model.csv`.

## Macro average over 15 categories (mean over 3 seeds)

| Model | AUROC top-1 % | AUROC mean | Recall | Normal FPR | Texture (5) | Object (10) | Pixel AUROC |
|---|---|---|---|---|---|---|---|
| ae | 0.7679 | 0.7331 | 0.4225 | 0.1262 | 0.729 | 0.787 | 0.814 |
| vae_0.1 | 0.7720 | 0.7405 | 0.4198 | 0.1275 | 0.748 | 0.784 | 0.803 |
| vae_1 | 0.7716 | 0.7254 | 0.4133 | 0.1184 | 0.752 | 0.781 | 0.810 |
| vae_4 | 0.7346 | 0.6939 | 0.3656 | 0.0789 | 0.731 | 0.736 | 0.787 |

Per-category table: see the README (15 × 4 cells, verified with 0 mismatches).

## Paired comparison vs AE (post-hoc, 15 category means, uncorrected)

| Comparison | Mean Δ AUROC | Categories improved | Wilcoxon p |
|---|---|---|---|
| vae_0.1 − ae | +0.0041 | 7/15 | 0.72 |
| vae_1 − ae | +0.0037 | 7/15 | 0.98 |
| vae_4 − ae | −0.0333 | 3/15 | 0.008 |

## What the data support
* β ≤ 1 gives no measurable benefit over a plain AE. β = 4 is worse.
* Category dominates model choice: toothbrush, wood, hazelnut reach 0.94–0.98; carpet is below 0.5 for every
  model; metal_nut ≈ 0.6.
* Mean per-run bootstrap CI width is 0.167, so most per-category model rankings are within noise.
* The 95th-percentile calibration threshold is unreliable: normal-test FPR exceeds 5 % in 30 of 60
  (category, model) cells; leather VAE β=1 has FPR = 1.0 in all seeds.

## Limitations of the original study (now quantified)
* Posterior collapse indicators (raw KL < 1 nat at the selected epoch) in 12/45 β=4, 6/45 β=1, 2/45 β=0.1 runs, mostly on
  textures; ≤ 3 active latent units in 25/13/7 runs (heuristic; see §2). The tile result for VAEs comes from collapsed models.
* In 10 β=4 and 3 β=1 runs the selected checkpoint predates the end of KL warm-up (β_eff < β).
* The stored checkpoints used unseeded initialisation and cannot be regenerated bit-for-bit.
* These limitations were **not** corrected in the original numbers; they were disclosed and then examined with new experiments.

Details and severity ratings: `INDEPENDENT_REVIEW.md`.

## 2. Diagnostics computed from the stored runs (no retraining)

| Analysis | Result | Files |
|---|---|---|
| Posterior collapse, 135 VAE runs | KL < 1 nat: 2 / 6 / 12 of 45 for β = 0.1 / 1 / 4; median active units 31 / 21 / 2. Low KL is a symptom, not proof. | `results/posterior_collapse_diagnostics.csv`, `posterior_collapse_summary_by_beta.csv`, `figures/posterior_collapse_kl_active_units.png` |
| Threshold sensitivity (p90 / p95 / p99 of calibration scores) | Macro recall / FPR (top-1 %, AE): 0.50/0.16, **0.42/0.13**, 0.34/0.10. FPR stays above nominal because of calibration-to-test shift (leather: normal-test score ≈ 3.5× calibration median, FPR 0.84), not the percentile. No guarantee on test FPR. | `results/threshold_sensitivity_*.csv`, `calibration_vs_*`, `figures/threshold_sensitivity.png`, `figures/calibration_vs_test_ecdf_carpet_leather.png` |
| Carpet (AUROC 0.33–0.36) | Normal test images are brighter than development normals (AUC 0.91 for mean intensity, 0.98 red); scores correlate with brightness/contrast/high-frequency energy (ρ ≈ 0.7–0.9); reconstructions are flat. Consistent with a brightness/texture-energy explanation; **cause not proven**; no intervention tested. | `results/carpet_*.csv/json`, `figures/carpet_failure_case.png` |

Active units = latent dimensions whose posterior-mean variance over normal *validation* images exceeds 0.01 — a heuristic that is not scale-aware.

## 3. Exploratory follow-up under the corrected protocol (β = 1; carpet, tile, leather, bottle; seeds 0–2)

*Targeted and exploratory: categories were chosen after inspecting the original results. Not confirmatory.* A = standard VAE, original
all-epoch selection; B = standard, post-warm-up selection; C = free bits (λ = 0.1 nats/dim), post-warm-up selection. All with seeded
initialisation, identical architecture/splits/optimiser, ≤ 200 epochs, warm-up 20, patience 25.

| Config | Selected epoch | Raw val. KL (nats) | Active units | KL < 1 nat | AUROC top-1 % | AUROC mean | Pixel AUROC |
|---|---|---|---|---|---|---|---|
| A | 104 | 4.1 | 9.9 | 2/12 | 0.747 | 0.662 | 0.724 |
| B | 128 | 3.6 | 9.9 | 4/12 | 0.702 | 0.610 | 0.722 |
| C | 136 | 4.4 | 9.6 | 2/12 | 0.701 | 0.615 | 0.721 |

* Post-warm-up selection (B vs A) changed only 2 of 12 runs; it lowered the mean AUROC by 0.045, entirely because one carpet run that had
  selected epoch 8 (β_eff 0.4, AUROC 0.878) was replaced by a collapsed epoch-102 model (0.325).
* Free bits (C vs B): ΔAUROC −0.002 (top-1 %), +0.005 (mean), −0.001 (pixel): no detectable effect. It did **not** reduce the number of runs with
  no latent dimension above 0.1 nat (4/12 in B and C) and can inflate raw KL without using the latents (carpet: KL ≈ 3 nats, 0 active units).
* Bottle's "0 active units" is a heuristic artefact (14–32 dims carry > 0.1 nat; AUROC ≈ 0.87); it is not a collapsed model.
* The corrected protocol is verified reproducible and correct; it is **not** shown to improve detection.

Per-run and per-category values: `results/followup/`; figures `results/figures/followup_*.png`.

## Preliminary 25-epoch run (`outputs/`, VAE β=1, 1 seed) — do not cite
Mean AUROC 0.714; per-category values differ from the 200-epoch run by up to −0.62 (carpet) and +0.39 (screw).
See `results/quick_25ep_*.csv`.
