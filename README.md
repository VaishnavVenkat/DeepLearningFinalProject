# Unsupervised Defect Detection on MVTec AD with a Convolutional (β-)VAE

CS462 Deep Learning final project, Rutgers University. **Author: Vaishnav Venkat.**

A convolutional autoencoder (AE) and variational autoencoders (VAE, β ∈ {0.1, 1, 4}) are trained **only on
defect-free images** of each of the 15 [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
product categories. At test time an image is flagged as defective when its reconstruction error is unusually
high compared with normal images; the per-pixel error map doubles as a coarse defect heatmap. A Streamlit app
lets you browse test images and inspect the reconstruction, error heatmap, score, threshold and decision.

> **Update after the independent review.** An audit (`docs/INDEPENDENT_REVIEW.md`) found posterior collapse, checkpoints
> selected during KL warm-up, and non-regenerable original runs. They were addressed in code (seeded init verified,
> optional post-warm-up selection, optional free bits), diagnosed on all 135 stored VAE runs, and tested in a small
> **exploratory** follow-up (36 runs). Result: the fixes are correct and tested but **did not improve detection**, and free bits did
> not reduce collapse. The original 180-run numbers below are unchanged. See [Remediation](#remediation-and-exploratory-follow-up)
> and [docs/REMEDIATION_REPORT.md](docs/REMEDIATION_REPORT.md).

> **Status in one paragraph.** The full study — 4 models × 3 seeds × 15 categories, up to 200 epochs, **180
> runs** — and a preliminary 15-run pipeline were completed before this repository was organised; their stored
> metrics are what is reported below, cross-checked against the raw per-run files. Results are **modest**
> (mean image AUROC ≈ 0.77; far below published feature-based methods), the KL weight β has **no clear benefit**
> over a plain AE, and several categories behave poorly. See [Known limitations](#known-limitations). The
> existing checkpoints were trained with an initialisation-seeding bug and cannot be regenerated bit-for-bit
> ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)).

## Contents
[Method](#method) · [Dataset](#dataset) · [Installation](#installation) · [Training & evaluation](#training-and-evaluation) ·
[Streamlit app](#streamlit-app) · [Results](#results) · [Repository structure](#repository-structure) · [Tests](#tests) ·
[Known limitations](#known-limitations) · [References](#references) · [License](#license)

## Method

**Architecture** (`src/mvtec_vae/models.py`; 2.14 M parameters for the AE, 2.67 M for the VAEs; 128×128 RGB input):

```
x (3×128×128) → 4×[Conv4×4 s2 + ReLU] (32-64-128-256) → flatten 16 384 ─┬→ Linear → μ (32)
                                                                       └→ Linear → log σ² (32)   (VAE only)
z = μ + σ ⊙ ε, ε ~ N(0, I)  (training)      z = μ  (validation / scoring)
z (32) → Linear → 256×8×8 → 4×[Upsample×2 (nearest) + Conv3×3 + ReLU] → Conv3×3 → Sigmoid → x̂ (3×128×128)
```

**Objective.** With the encoder `q(z|x) = N(μ(x), diag σ²(x))`, prior `p(z) = N(0, I)` and `D = 3·128·128 = 49 152`:

```
L = (1/D) · [ ‖x − x̂‖²  +  β_eff · KL(q(z|x) ‖ p(z)) ],     KL = −½ Σ_j (1 + log σ²_j − μ_j² − σ²_j)
β_eff(epoch) = β · min(epoch / E_warmup, 1)                   (linear KL warm-up)
```

averaged over the batch. For β = 0 (`ae`) the encoder has no variance head and `L` is the plain MSE. Since
`‖x − x̂‖² + β·KL = 2σ²_dec · (−ELBO) + const` for a Gaussian decoder of fixed variance `σ²_dec = β/2`, β acts as the
(assumed) decoder noise level: β = 1 corresponds to σ²_dec = ½.

**Anomaly score.** Pixel error `e(i,j) = (1/3) Σ_c (x − x̂)²_{c,i,j}` using the deterministic reconstruction (`z = μ`).
Image score `s_top1` = mean of the highest ⌈1 %⌉ of pixel errors (164 of 16 384 pixels), or `s_mean` = mean of all
pixel errors. The decision threshold is the **95th percentile of the scores of held-out normal calibration images**
(NumPy `linear` interpolation); an image is defective iff `s > τ`. Scores are not probabilities.

**Protocol.** Per category, `train/good` is shuffled with `random.Random(42)` and split 60 / 20 / 20 into
train / validation / calibration (bottle: 125 / 42 / 42); the official test set is untouched. Adam (lr 10⁻³), batch
16, no augmentation. The checkpoint with the lowest *normal-validation* reconstruction MSE is kept (test data are never
used for model selection or thresholds). Full study: ≤ 200 epochs, 20-epoch warm-up, early-stopping patience 25.

**Metrics.** Image AUROC and average precision (exact, tie-aware), 95 % stratified-bootstrap CI (2,000 replicates,
seed 42), thresholded defect recall / normal false-positive rate, recall per defect type; secondary pixel AUROC / AP on
error maps bilinearly resized to the original resolution.

## Dataset

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann et al., 2019/2021): 5 texture and 10
object categories, 3,629 defect-free training images, 1,725 test images (467 normal + 1,258 defective across 73 defect
types) with pixel masks. Licensed **CC BY-NC-SA 4.0** — it is **not** included in this repository. Download and
layout instructions: [docs/DATA_AND_CHECKPOINTS.md](docs/DATA_AND_CHECKPOINTS.md). The exact split manifests are in
[`configs/splits/`](configs/splits).

## Installation

Python ≥ 3.10. Results were produced with Python 3.11.6, PyTorch 2.15.0, NumPy 2.4.6, Pillow 12.3.0 on Apple MPS;
CPU, MPS and CUDA are supported (`--device auto` picks CUDA → MPS → CPU; CUDA is untested).

```bash
git clone <your-repo-url> && cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + Streamlit app + matplotlib   (".": core only; ".[app]": + Streamlit)
# without installing the package:  pip install -r requirements-dev.txt && export PYTHONPATH=src
```

Put MVTec AD at `data/mvtec_ad/<category>/...` (or set `MVTEC_DATA_ROOT`), then verify:

```bash
python -m mvtec_vae verify-data            # layout, masks, official counts for all 15 categories
python -m mvtec_vae prepare-splits         # no-op: the committed manifests are reproduced byte-for-byte
```

Locations can be set per command (`--data-root`, `--splits-dir`, `--runs-dir`) or via `MVTEC_DATA_ROOT`,
`MVTEC_SPLITS_DIR`, `MVTEC_RUNS_DIR`.

## Training and evaluation

```bash
# one model on one category, then calibrate and evaluate it
# (train defaults to the full 200-epoch protocol; add e.g. `--epochs 2 --warmup-epochs 1` for a quick try)
python -m mvtec_vae train     --category bottle --model vae_1 --seed 0 --runs-dir runs/demo
python -m mvtec_vae calibrate --category bottle --checkpoint runs/demo/bottle/vae_1_seed0/best.pt
python -m mvtec_vae evaluate  --category bottle --checkpoint runs/demo/bottle/vae_1_seed0/best.pt

# a whole experiment grid (train → calibrate → evaluate, resumable, verified, never overwrites)
python -m mvtec_vae run --config configs/full_200ep.json --categories bottle --runs-dir runs/full --check   # preview
python -m mvtec_vae run --config configs/full_200ep.json --categories bottle --runs-dir runs/full           # 12 runs
python -m mvtec_vae run --config configs/quick_25ep.json --runs-dir runs/quick                              # 15 runs, 1 per category

# tables and figures from any runs folder
python -m mvtec_vae results --runs-dir runs/full --output results/my_runs.csv
python scripts/export_results.py --tree full_200ep=runs/full
python scripts/make_figures.py --runs-dir runs/full
```

`run` refuses to train on CPU unless `--allow-cpu` is given (useful for smoke tests together with `--epochs 1
--bootstrap-replicates 20`). Hyperparameters live in `configs/*.json` and `src/mvtec_vae/config.py`.
The full study is long (hours to days on a laptop GPU; the original wall-clock time was not recorded); a Kaggle
notebook is provided ([notebooks/](notebooks), **not executed** in validation). Reproducibility details and the
seeding caveat: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Streamlit app

```bash
MVTEC_RUNS_DIR=outputs_all streamlit run app/streamlit_app.py     # the shipped 180-run study (checkpoints needed, see below)
streamlit run app/streamlit_app.py                                # default runs folder: ./runs
```

Pick a category, a run (model + seed), the scoring rule and a test image; the app shows the original (optional
ground-truth outline), the 128×128 reconstruction, a fixed-scale error heatmap, the score, the calibrated threshold and
the decision. It needs the dataset, the split manifests and, per run, `best.pt` + `calibration.json`. Checkpoints are not
in git — see [docs/DATA_AND_CHECKPOINTS.md](docs/DATA_AND_CHECKPOINTS.md). It browses the **official test images only**
(uploading arbitrary images is not implemented).

## Results

All numbers below are read from the per-run `metrics.json` files by `scripts/export_results.py` (full tables, per-run
CSVs and checkpoint hashes: [docs/RESULTS_INVENTORY.md](docs/RESULTS_INVENTORY.md), [`results/`](results)). Official
test set; thresholds from normal calibration images only; mean ± sample std over **3 seeds**.

### Full study — image AUROC, top-1 % score

| Category | Type | AE | β-VAE β=0.1 | VAE β=1 | β-VAE β=4 |
|---|---|---|---|---|---|
| bottle | object | **0.920 ± 0.046** | 0.873 ± 0.008 | 0.874 ± 0.001 | 0.850 ± 0.037 |
| cable | object | 0.736 ± 0.013 | **0.744 ± 0.007** | 0.723 ± 0.022 | 0.709 ± 0.014 |
| capsule | object | 0.642 ± 0.018 | 0.648 ± 0.021 | **0.657 ± 0.017** | 0.609 ± 0.038 |
| carpet | texture | 0.353 ± 0.046 | **0.403 ± 0.068** | 0.402 ± 0.129 | 0.327 ± 0.001 |
| grid | texture | 0.670 ± 0.009 | 0.662 ± 0.029 | **0.671 ± 0.007** | 0.643 ± 0.041 |
| hazelnut | object | **0.942 ± 0.005** | 0.932 ± 0.008 | 0.921 ± 0.002 | 0.839 ± 0.017 |
| leather | texture | **0.832 ± 0.005** | 0.827 ± 0.010 | 0.812 ± 0.043 | 0.817 ± 0.151 |
| metal_nut | object | 0.598 ± 0.015 | **0.606 ± 0.011** | 0.594 ± 0.006 | 0.598 ± 0.009 |
| pill | object | **0.741 ± 0.008** | 0.722 ± 0.022 | 0.733 ± 0.003 | 0.725 ± 0.012 |
| screw | object | 0.688 ± 0.035 | **0.720 ± 0.018** | 0.713 ± 0.032 | 0.631 ± 0.123 |
| tile | texture | 0.826 ± 0.083 | 0.889 ± 0.070 | **0.923 ± 0.002** | 0.915 ± 0.013 |
| toothbrush | object | 0.957 ± 0.043 | **0.979 ± 0.004** | 0.971 ± 0.014 | 0.963 ± 0.015 |
| transistor | object | 0.810 ± 0.011 | 0.783 ± 0.027 | **0.811 ± 0.011** | 0.715 ± 0.080 |
| wood | texture | **0.964 ± 0.002** | 0.962 ± 0.001 | 0.951 ± 0.010 | 0.954 ± 0.006 |
| zipper | object | **0.838 ± 0.011** | 0.832 ± 0.010 | 0.818 ± 0.010 | 0.723 ± 0.102 |

Bold = highest seed-mean for the category (often within one std of the others).

### Effect of β (averages over categories)

| Model | AUROC top-1% | AUROC mean-error | Pixel AUROC | Defect recall | Normal FPR | Texture AUROC (5) | Object AUROC (10) |
|---|---|---|---|---|---|---|---|
| ae | 0.768 | 0.733 | 0.814 | 0.422 | 0.126 | 0.729 | 0.787 |
| vae_0.1 | 0.772 | 0.740 | 0.803 | 0.420 | 0.127 | 0.748 | 0.784 |
| vae_1 | 0.772 | 0.725 | 0.810 | 0.413 | 0.118 | 0.752 | 0.781 |
| vae_4 | 0.735 | 0.694 | 0.787 | 0.366 | 0.079 | 0.731 | 0.736 |

![AUROC per category and model](docs/figures/auroc_by_category_model.png)
![Effect of beta](docs/figures/beta_comparison.png)

**What the data support.** (i) β = 4 has the lowest mean AUROC overall and is the lowest model in 9 of 15 categories. (ii) AE, β = 0.1 and β = 1
differ by ≤ 0.004 in mean AUROC over categories, far less than the per-category seed std (up to 0.15); no significance
test was run, and no model is consistently best. (iii) Category matters far more than model: with the best model per category, toothbrush, wood,
hazelnut, tile and bottle reach 0.98, 0.96, 0.94, 0.92 and 0.92 (the tile VAE results come from **collapsed** models, see below), whereas carpet is **below chance (≈0.33–0.40) for every model**, metal nut
≈0.6 and capsule ≈0.65. (iv) The image-level threshold (95th percentile of normal calibration scores) often does *not*
give ≈5 % false positives on the official test set: in 30 of the 60 (category, model) cells the normal-test FPR exceeds
5 %, and for leather VAE β = 1 it is 100 % in all three seeds although its AUROC is good (calibration scores are ≈3×
lower than normal test scores; see the audit, finding F3). Per-defect-type recall, AP, pixel AUROC and bootstrap CIs are
in the per-run CSVs.

**Caveats on the table above (diagnosed after the review).** Posterior collapse indicators (raw KL < 1 nat at the selected epoch) occur
in 12/45 β = 4, 6/45 β = 1 and 2/45 β = 0.1 runs, mostly on textures; in 10 β = 4 and 3 β = 1 runs the selected checkpoint predates the end of KL
warm-up (β_eff < β). The β comparison is therefore confounded and "β = 4 hurts" must not be attributed to KL regularisation.

![Qualitative examples](docs/figures/qualitative_examples.png)
![Score distributions](docs/figures/score_distributions.png)
![Training curves](docs/figures/training_curves.png)

## Remediation and exploratory follow-up

Everything in this section is **new** and separate from the 180-run study; code in `src/mvtec_vae/`, outputs in `results/` and
(git-ignored) `outputs_followup/`.

* **Corrected protocol (options, defaults = original behaviour):** seeding before model init (bit-reproducible on CPU and MPS);
  `checkpoint_selection: post_warmup` (no selection or early stop before β_eff = β); `free_bits: λ` (per-dimension floor on the
  batch-mean KL, λ = 0 recovers the original loss exactly; raw KL is logged separately). See [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
* **Collapse diagnostics** for the 135 original VAE runs: `results/posterior_collapse_diagnostics.csv` (KL < 1 nat and active
  latent units are *heuristics*, not proof of collapse).
* **Exploratory follow-up** (categories carpet, tile, leather, bottle chosen *after* seeing the original results; β = 1; seeds 0–2; 36 runs):

| Config | Image AUROC top-1 % | Image AUROC mean | Pixel AUROC | Runs with raw KL < 1 nat |
|---|---|---|---|---|
| A standard VAE, original selection | 0.747 | 0.662 | 0.724 | 2/12 |
| B standard VAE, post-warm-up selection | 0.702 | 0.610 | 0.722 | 4/12 |
| C free bits λ = 0.1, post-warm-up selection | 0.701 | 0.615 | 0.721 | 2/12 |

  Neither change improved detection here, and free bits did not reduce collapse (e.g. carpet stays at 0.325 in every B/C run). The B-vs-A drop is
  caused by one carpet run whose early, weakly trained checkpoint scored 0.878. Small sample, post-hoc categories: treat as negative exploratory evidence.
  ![Follow-up AUROC](results/figures/followup_auroc_comparison.png)
* **Threshold sensitivity** (p90/p95/p99 from calibration data only; 95th stays primary): the calibration-to-test shift, not the percentile,
  drives high FPR (leather: normal test scores ≈ 3.5× calibration, FPR 0.84). No FPR guarantee.
* **Carpet:** normal test images are brighter than the development images and scores track brightness/texture energy; reconstructions are flat.
  Consistent with, but not proof of, an explanation of the below-chance AUROC. ![Carpet failure case](results/figures/carpet_failure_case.png)

### Preliminary 25-epoch pipeline (single VAE β=1 run per category) — *do not cite as the project result*

These 15 runs (`outputs/`) are what the original presentation figures were made from. They are single-seed, 13 of 15
stopped at the 25-epoch cap, and per-category AUROC differs from the 200-epoch run of the same model and seed by up to
−0.62 (carpet 0.94 → 0.33) and +0.39 (screw). Full table: [docs/RESULTS_INVENTORY.md](docs/RESULTS_INVENTORY.md).

## Repository structure

```
.
├── README.md  pyproject.toml  requirements*.txt  .gitignore
├── src/mvtec_vae/          # library
│   ├── config.py           #   constants, TrainingConfig/ExperimentConfig, path resolution
│   ├── data.py             #   inventory, split manifests, MVTecDataset, preprocessing
│   ├── models.py           #   ConvAutoencoder (AE / VAE) and the β-VAE loss
│   ├── training.py         #   seeded training loop, early stopping, resume
│   ├── scoring.py          #   error maps, image scores, thresholds
│   ├── metrics.py          #   AUROC / AP, bootstrap CI, seed aggregation
│   ├── evaluation.py       #   calibrate() and evaluate()
│   ├── experiment.py       #   run grids, run status checks, result tables
│   ├── checkpoints.py      #   safe checkpoint loading, run-directory layout
│   ├── inference.py        #   UI-independent single-image inference
│   ├── visualization.py    #   heatmap / outline / image helpers
│   ├── utils.py  cli.py  __main__.py
├── app/streamlit_app.py    # Streamlit application
├── configs/                # full_200ep.json, quick_25ep.json (original protocols), followup/{A,B,C}_*.json (new), splits/ (15)
├── scripts/                # export_results.py, make_figures.py, package_kaggle.py; analysis: analyze_*.py, run_followup.py, check_reproducibility.py
├── notebooks/              # Kaggle notebook (not executed in validation)
├── tests/                  # 64 unit/integration tests (stdlib unittest; synthetic data, no dataset needed)
├── results/                # curated CSVs: per-run metrics, by-category summaries, checkpoint inventory (SHA-256)
├── docs/                   # METHODOLOGY, EXPERIMENT_RESULTS, REMEDIATION_REPORT, REPORT_HANDOFF, INDEPENDENT_REVIEW, REPRODUCIBILITY, ...
# git-ignored, local only: data/ archive/ (dataset), outputs/ outputs_all/ outputs_followup/ runs/ (checkpoints), legacy/ (stale
# pre-refactor project, kept locally and excluded from the submission), .venv/
```

## Tests

```bash
python -m unittest discover -s tests -t . -v
MVTEC_RUN_SLOW=1 python -m unittest tests.test_artifacts_and_app -v   # + re-evaluates a stored checkpoint (needs data)
```

Cover: model output shapes / checkpoint key format, VAE loss closed forms, scoring, metrics (vs pairwise definition),
preprocessing, manifests (tamper / overwrite guards), seeded bit-reproducibility, resume equivalence, early stopping, free-bits loss
(closed form, gradients, λ = 0 backward compatibility), post-warm-up selection and the early-stopping guard,
calibrate→evaluate end-to-end, checkpoint round-trip and safe loading, run-status guards, the CLI and the Streamlit app
(`streamlit.testing`). If the original outputs/dataset are present, they also check that all 195 original checkpoints
load and that aggregation reproduces the stored summaries exactly.

## Known limitations

* **Weak absolute performance.** Mean image AUROC ≈ 0.77. Feature-embedding methods such as PatchCore
  (Roth et al., 2022) report ≈ 99 % mean image AUROC on MVTec AD. Pixel-space MSE with a 32-D bottleneck produces
  blurry reconstructions (e.g. tile textures are reconstructed almost flat, so the whole image scores high).
* **Carpet is at or below chance** for all models in the full study. A diagnostic (see Remediation) shows its normal test images differ in brightness
  from the development images and the score tracks brightness/texture energy; this is consistent with, not proof of, the cause.
* **Calibrated thresholds are unreliable**: the calibration split is a random hold-out of `train/good`, which is not
  exchangeable with `test/good` in several categories (FPR > 5 % in half of the cells; leather 100 %).
  Threshold-free AUROC is unaffected.
* **Small test sets** (e.g. toothbrush 12 normal / 30 defective images; calibration 12 images) → wide CIs.
* **Reproducibility:** the 195 existing checkpoints used unseeded weight initialisation, so they cannot be regenerated
  bit-for-bit (fixed in the refactored code and verified; the 180 originals were not retrained). 54 of 180 full-study runs used all 200 epochs (not converged).
* **128×128 whole-image resizing** loses small defects (e.g. screws); no augmentation, no alignment for pose changes.
* **Pixel metrics** are dominated by normal pixels (88–99.75 % of test pixels) and need substantial RAM at full
  resolution.
* **No test-time comparison to published baselines** was run here; no hyperparameter search was performed; the
  explanations for why categories differ (textures vs rigid objects, pose variation) are hypotheses, not findings.
* The Streamlit app only browses official test images; the Kaggle notebook and CUDA were not tested.
* The original slide deck/README contain statements not supported by the data; they are itemised, not corrected, in
  [docs/PROJECT_AUDIT.md](docs/PROJECT_AUDIT.md).

## AI-assistance disclosure
Claude (an AI assistant from Anthropic, used through Claude Code) did a substantial part of the
implementation and analysis in this repository. This covers the refactor into the `mvtec_vae`
package, the tests, the post-hoc remediation work (training-protocol fixes, posterior-collapse
diagnostics, free bits, the exploratory follow-up, threshold and carpet analyses, figures) and
most of the documentation. The project topic, the research direction and the decision to
remediate and disclose the issues were set by the author, who ran and reviewed the work.

*[Author to edit: add specifically what you personally did (e.g. original experiments, design
choices, review) and check this wording against the course's AI policy before submitting.]*

## References

1. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised
   Anomaly Detection.* CVPR 2019.
2. P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *The MVTec Anomaly Detection Dataset: A Comprehensive
   Real-World Dataset for Unsupervised Anomaly Detection.* International Journal of Computer Vision 129, 2021.
3. D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* ICLR 2014.
4. I. Higgins et al. *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR 2017.
5. S. R. Bowman et al. *Generating Sentences from a Continuous Space.* CoNLL 2016 (KL annealing).
6. P. Bergmann, S. Löwe, M. Fauser, D. Sattlegger, C. Steger. *Improving Unsupervised Defect Segmentation by Applying
   Structural Similarity to Autoencoders.* VISAPP 2019.
7. D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization.* ICLR 2015.
8. K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly
   Detection.* CVPR 2022.

**Acknowledgments.** MVTec Software GmbH for the dataset (CC BY-NC-SA 4.0, © 2019 MVTec Software GmbH). The Kaggle
mirror `ipythonx/mvtec-ad` was used to obtain the data. [Add course, instructor, teammates.]

## License

**Undecided — no `LICENSE` file has been added.** See [docs/LICENSE_DECISION.md](docs/LICENSE_DECISION.md). The
dataset and any weights trained on it remain subject to CC BY-NC-SA 4.0.
