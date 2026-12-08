# Reproducibility

What can and cannot be reproduced, exactly, and how to check it. All statements were tested on the machine
that produced the original results (Apple Silicon, MPS) unless stated otherwise.

## 1. Environment

| Item | Original runs (from every `settings.json`) | Supported by this repo |
|---|---|---|
| Python | 3.11.6 | ≥ 3.10 |
| PyTorch | 2.15.0 | ≥ 2.2, < 3 |
| NumPy / Pillow | 2.4.6 / 12.3.0 | ≥ 1.26 / ≥ 10 |
| Device | Apple MPS (all 195 runs) | CPU, Apple MPS, CUDA (`--device auto` prefers CUDA > MPS > CPU) |

Only CPU and MPS were exercised; CUDA is untested.

## 2. Determinism, level by level

| Stage | Reproducible? | Evidence |
|---|---|---|
| Dataset inventory, mask pairing, official counts | Yes, exact | `verify-data`; unit tests on synthetic data; real dataset verified (3,629 / 467 / 1,258 images) |
| Train/validation/calibration split | **Yes, byte-exact.** `random.Random(42).shuffle` over *sorted* `train/good` names | `prepare-splits` regenerated all 15 manifests identically; SHA-256 equals the hash recorded in all 195 checkpoints |
| Evaluation / calibration **given a checkpoint** | **Yes, exact** | Re-running both on `outputs_all/toothbrush/vae_1_seed0/best.pt` reproduced every numeric metric with max abs. difference 0 (MPS). Regression test: `MVTEC_RUN_SLOW=1 python -m unittest tests.test_artifacts_and_app` |
| Aggregation (mean/std over seeds) | Yes, exact | Refactored `aggregate_runs` equals the stored `all_categories_summary.json` for all 15 categories (test) |
| Bootstrap CIs | Yes (`numpy` generator, seed 42, 2,000 replicates, stratified by class) | Part of the exact re-evaluation above |
| **Training with the refactored code** | **Yes, bit-identical** for the same seed, device and library versions | Test: two 2-epoch runs on synthetic data; and two 3-epoch runs on real toothbrush data gave identical weights on **CPU and MPS** (max abs. difference 0). Interrupted-then-resumed run == uninterrupted run (test) |
| **Training of the 195 existing checkpoints** | **No** | See §3 |
| Across different devices / PyTorch versions | Not guaranteed | CPU, MPS and CUDA kernels differ numerically; compare metrics, not bits |

## 3. The seeding bug in the original runs (important)

The original `train()` built the model **before** seeding, so the initial weights of every run in `outputs/` and
`outputs_all/` were drawn from an uncontrolled RNG state. Consequences:

* Re-running `--seed 0` with the original code would **not** reproduce the stored checkpoint.
* The "seed" label of the existing runs identifies a run, not a random state. The std over seeds reported in
  `RESULTS_INVENTORY.md` is a genuine estimate of run-to-run variability (initialisation + data order), but the
  individual runs cannot be regenerated.
* The refactored code seeds `random`, NumPy and PyTorch with `seed` **before** constructing the model, and
  re-seeds PyTorch at the start of every epoch with `seed * 100003 + epoch` (shuffling and the VAE's latent
  noise are then a pure function of `(seed, epoch)`, which is why resume is exact). New runs record
  `"rng_protocol"` in `settings.json`; the old ones do not, so the two kinds are distinguishable
  (`results/checkpoint_inventory.csv`, column `seeded_init`: false for all 195 existing checkpoints).

Retraining with the fixed seeding would yield reproducible but **different** numbers from the ones in the
README. The 180-run study has not been retrained. Only the 36-run exploratory follow-up (§7) used the fixed seeding.
`configs/full_200ep.json` and `configs/quick_25ep.json` describe the original *protocols*; their descriptions no longer
claim to regenerate `outputs_all/` / `outputs/`.

## 4. Protocols and the commands that reproduce them

Both are plain JSON in `configs/`; the training length is the only difference.

| Config | Models × seeds | Epochs / warm-up / patience | Corresponds to |
|---|---|---|---|
| `configs/full_200ep.json` | `ae, vae_0.1, vae_1, vae_4` × `0,1,2` | 200 / 20 / 25 | `outputs_all/` (180 runs) |
| `configs/quick_25ep.json` | `vae_1` × `0` | 25 / 5 / 8 | `outputs/` (15 runs) |

Shared: Adam, lr 1e-3, batch 16, 128×128 bilinear resize, no augmentation, checkpoint = lowest normal-validation
reconstruction MSE, threshold = 95th percentile of normal calibration scores, 2,000 bootstrap replicates.

```bash
# environment
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                       # or: pip install -r requirements-dev.txt && export PYTHONPATH=src

# data + fixed splits (see docs/DATA_AND_CHECKPOINTS.md for the dataset download)
python -m mvtec_vae verify-data               # reads data/mvtec_ad (or $MVTEC_DATA_ROOT)
python -m mvtec_vae prepare-splits            # idempotent; refuses to overwrite a differing manifest

# one category of the full study (12 runs); add --check first to preview without training
python -m mvtec_vae run --config configs/full_200ep.json --categories bottle --runs-dir runs/full

# everything (180 runs; many hours on a laptop GPU - original wall-clock time was not recorded)
python -m mvtec_vae run --config configs/full_200ep.json --runs-dir runs/full

# rebuild the curated tables/figures from any runs tree
python scripts/export_results.py --tree full_200ep=runs/full
python scripts/make_figures.py --runs-dir runs/full
```

Runs are resumable (`resume.pt` per epoch); completed runs are verified and reused; a directory that holds
anything unexpected raises instead of being overwritten.

## 4b. Corrected-protocol options and the follow-up

`TrainingConfig` gained `checkpoint_selection` (`all_epochs` | `post_warmup`) and `free_bits` (λ); defaults reproduce the original
behaviour, and original `settings.json` files (without these keys) still pass `run --check`. New runs additionally write
`training_summary.json`. Re-check on this machine (`python scripts/check_reproducibility.py`, output
`results/reproducibility_check.json`): two identical 3-epoch carpet runs with post-warm-up selection and free bits were **bit-identical on
CPU and on MPS** (weights and history). The tested guarantee is same seed + same device + same library versions (torch 2.15.0).

```bash
# exploratory follow-up: A/B/C x {carpet,tile,leather,bottle}; seed 0 first, then 1 2 (~1.8 min/run on an M2 Pro, MPS)
PYTHONPATH=src python scripts/run_followup.py --seeds 0 1 2 --device mps       # writes outputs_followup/
PYTHONPATH=src python scripts/followup_kl_dims.py && PYTHONPATH=src python scripts/analyze_followup.py
# diagnostics of the stored runs (need outputs_all/ and the dataset)
PYTHONPATH=src python scripts/analyze_collapse.py && PYTHONPATH=src python scripts/analyze_thresholds.py
PYTHONPATH=src python scripts/analyze_carpet.py && PYTHONPATH=src python scripts/analyze_leather_shift.py
```

Training now preloads the (deterministic) train/validation tensors once instead of re-decoding images each epoch; this changes no values.

## 5. Verifying the shipped numbers without retraining

```bash
python -m unittest discover -s tests -t . -v                          # 64 tests (+1 slow, see below)
MVTEC_RUN_SLOW=1 python -m unittest tests.test_artifacts_and_app -v   # re-evaluates a stored checkpoint, needs the dataset
python -m mvtec_vae run --config configs/full_200ep.json --runs-dir outputs_all --check   # 180/180 'complete'
python -m mvtec_vae run --config configs/quick_25ep.json --runs-dir outputs --check       # 15/15 'complete'
python scripts/export_results.py --tree full_200ep=outputs_all --tree quick_25ep=outputs  # regenerates results/ and docs/RESULTS_INVENTORY.md
```

`results/checkpoint_inventory.csv` lists the SHA-256 and size of every checkpoint so downloaded copies can be
verified (`shasum -a 256 best.pt`).

## 5b. Data separation (checked)

Development statistics (training, validation selection, early stopping, KL / active-unit diagnostics) use only `train` and `validation`
splits; thresholds (95th percentile and the 90/99th sensitivity values) use only `calibration`. Official test images and labels are used
only to report metrics and in descriptive diagnostics that select or tune nothing. The follow-up configurations were fixed before any run.

## 6. Residual sources of non-determinism / things to keep in mind

* MPS/CUDA kernels can be non-deterministic for some ops; the tests found none for this model on MPS, but this is
  not guaranteed on other hardware or after a PyTorch upgrade. `torch.use_deterministic_algorithms` is not enabled
  (it would change performance and, on MPS, is not fully supported).
* `DataLoader(num_workers=0)` is used deliberately; worker processes would add RNG streams.
* The device string is part of the resume-compatibility check; a run started on MPS cannot be resumed on CPU
  (it restarts, with a warning).
* Library versions are recorded in `settings.json` but not enforced when resuming.
* Training time per run was never recorded by the original code.
