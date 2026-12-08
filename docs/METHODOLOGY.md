# Methodology

All statements here were checked against the source in `src/mvtec_vae/` (see `INDEPENDENT_REVIEW.md` §3).

## Task and data
Unsupervised image-level anomaly detection on MVTec AD (15 categories; 3,629 normal training images;
1,725 test images = 467 normal + 1,258 defective, with pixel masks). Dataset is CC BY-NC-SA 4.0 and not
redistributed.

## Data protocol
* Per category, `train/good` is shuffled with `random.Random(42)` and split 60/20/20 into train / validation /
  calibration. Manifests: `configs/splits/<category>_split_seed42.json` (hash-bound into every checkpoint).
* The official test set is untouched and used only to compute metrics.
* Preprocessing (all splits): RGB, whole-image bilinear resize to 128×128, scaled to [0, 1]. No augmentation.
  Masks stay at original resolution; error maps are bilinearly resized up for pixel metrics.

## Models
Convolutional autoencoder (`ae`) and VAEs with β ∈ {0.1, 1, 4} (`vae_0.1`, `vae_1`, `vae_4`).
Encoder: 4×[Conv4×4 s2 + ReLU] (32-64-128-256) → linear heads μ, log σ² (32-D latent). Decoder: linear →
256×8×8 → 4×[nearest ×2 upsample + Conv3×3 + ReLU] → Conv3×3 → sigmoid. 2.14 M (AE) / 2.67 M (VAE) parameters.

## Objective
`L = (SSE + β_eff · KL) / D`, `D = 3·128·128`, batch-averaged; `KL = −½ Σ(1 + log σ² − μ² − σ²)`;
`β_eff = β · min(epoch/20, 1)` (linear warm-up). Reparameterisation `z = μ + exp(½ log σ²) ε` in training, `z = μ`
for validation and scoring. Equivalent to a Gaussian decoder with fixed variance β/2.

## Training
Adam, lr 1e-3, batch 16, ≤200 epochs, patience 25. The checkpoint with the lowest deterministic
normal-validation MSE is kept. Full study: 4 models × 3 seeds × 15 categories = 180 runs.
**Caveats of the ORIGINAL 180 runs:** selection over all epochs (including warm-up) and unseeded weight
initialisation in the stored checkpoints — see `INDEPENDENT_REVIEW.md` H2, H3 and the corrected protocol below.

## Corrected training protocol (code in `src/mvtec_vae/`; used only by the new follow-up, not by the 180 original runs)
Both options are fields of `TrainingConfig` / the config JSON `training` block; defaults reproduce the original
behaviour, so nothing about the original study changes unless an option is switched on.

* **Seeding.** `set_seed(seed)` (Python `random`, NumPy, PyTorch) runs *before* the model is built; PyTorch is
  re-seeded each epoch with `seed*100003 + epoch`. Verified bit-identical on CPU and MPS
  (`results/reproducibility_check.json`, `tests/test_protocol.py`).
* **`checkpoint_selection`** — `all_epochs` (original baseline) or `post_warmup`. With `post_warmup` only epochs
  with `epoch >= warmup_epochs` (i.e. `β_eff == β`) are eligible. No checkpoint exists before warm-up ends and early
  stopping cannot fire while none exists (`best_epoch == 0`); patience is counted from the selected epoch, so
  selection and early-stopping state effectively start when warm-up ends. The plain AE is unaffected.
* **`free_bits` (λ, nats per latent dimension; 0 = off).** For each latent dimension j the KL is averaged over the
  minibatch, floored with `max(λ, KL_j)`, and summed over j; the result is divided by D and multiplied by `β_eff`
  exactly like the standard KL. λ = 0 takes the original code path and is bit-identical to the original loss
  (test). Dimensions whose batch-mean KL is below λ receive no KL gradient. The *raw* KL is logged separately
  (`train_kl_nats`) from the adjusted penalty (`train_kl_penalty_per_image_value`) and is what every collapse
  diagnostic uses. Fixed λ = 0.1 in the follow-up; no sweep.
* **Records.** Each new run writes `training_summary.json` (selected epoch, nominal β, effective β at the selected
  epoch, seed, selection mode, λ, full training settings, the selected epoch's statistics) and extra per-epoch history
  fields: raw KL, KL penalty, deterministic validation KL and active-unit count.

## Posterior-collapse diagnostics (heuristics)
* **Raw KL < 1 nat** (summed over the 32 latent dims) at the selected epoch: a *symptom*. Low KL means the
  posterior is close to the prior; it does not by itself prove that the decoder ignores the latent code.
* **Active units**: a latent dimension is active if the variance across normal *validation* images of its
  posterior mean exceeds 0.01 (Burda et al., 2016 convention). The threshold is a heuristic; a model can have few
  active units and still reconstruct well from them. Only validation images are used (no test data).
* Both indicators together (KL < 1 nat **and** ≤ 3 active units) are reported as the strongest evidence of collapse
  available without decoder-sensitivity experiments, which were not run.

## Threshold sensitivity (analysis, not a new decision rule)
The 90th/95th/99th percentiles are computed only from each run's stored normal calibration scores (NumPy
`linear`). Test labels are used only to report recall and normal FPR. The 95th percentile remains the primary rule.

## Scoring and thresholds
Pixel error = channel-mean squared error of the deterministic reconstruction. Image score `top1` = mean of the
highest ⌈1 %⌉ pixel errors (primary) or `mean` = mean of all pixel errors. Threshold = 95th percentile
(NumPy `linear`) of calibration-split scores. No Mahalanobis, SSIM, covariance or hybrid scoring is used.

## Metrics
Image AUROC and average precision (exact, tie-aware), 95 % stratified bootstrap CI (2,000 replicates, seed 42),
thresholded recall / normal FPR, recall per defect type; secondary pixel AUROC / AP. Per-category results are the
mean ± sample std (ddof=1) over 3 seeds; the macro average is the mean over the 15 categories.
