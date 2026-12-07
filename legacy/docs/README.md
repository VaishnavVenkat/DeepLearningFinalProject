# Detecting Defective Bottles with Autoencoders

Research question: How does VAE regularization affect defect detection compared with a standard convolutional autoencoder? The planned comparison is a deterministic autoencoder and VAEs with β = 0.1, 1, and 4, each trained at seeds 0, 1, and 2. No result is assumed.

For copy-and-paste local commands, start with [RUN_LOCAL.md](RUN_LOCAL.md).
For the new all-object pipeline, use [RUN_ALL_CATEGORIES.md](RUN_ALL_CATEGORIES.md).

## Status

The original bottle experiment remains intact. The same pipeline now supports all 15 MVTec AD object categories with separate per-category models, splits, thresholds, results, and demo selection. Single-epoch bottle and toothbrush pipeline trials were run; these are **not final trained models or detection results**. The official test sets have **not** been evaluated for the final experiment. No final models have been trained. The local demo labels short checkpoints as trials.

## Data and setup

Use the original [MVTec AD Kaggle dataset](https://www.kaggle.com/datasets/ipythonx/mvtec-ad). Place its `bottle` directory at `archive/bottle`, or pass its location to the command. Data and future checkpoints are Git ignored.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m bottle_vae.data --data-root archive/bottle --manifest config/bottle_split_seed42.json
```

The command checks the official counts (209 development good, 20 test good, 63 test defective) and exact defect-mask filenames before writing. It sorts development filenames, shuffles with Python `random.Random(42)`, and saves 125 train, 42 validation, and 42 calibration filenames. The official test list is unchanged. The loader converts images to RGB, resizes the whole image to 128 × 128, and returns float tensors in [0,1]. Test masks are read at original resolution.

The current manifest is tied to this split algorithm. Python version and library versions should be recorded in future training runs.

## Training

The four predefined configurations are `ae`, `vae_0.1`, `vae_1`, and `vae_4`. Final runs use seeds 0, 1, and 2. Run each combination with the shared command:

```bash
.venv/bin/python -m bottle_vae.train --model vae_1 --seed 0 \
  --data-root archive/bottle --manifest config/bottle_split_seed42.json \
  --output-dir outputs
```

Defaults: RGB 128 × 128, no augmentation, Adam at 0.001, batch size 16, at most 200 epochs, 20-epoch linear KL warm-up, and 25-epoch early stopping patience. The encoder has four stride-2 convolutions (32, 64, 128, 256 channels), a 32-dimensional bottleneck, and a four-stage nearest-neighbor decoder. The VAE samples only during training; validation and inference decode the posterior mean. No skip connections are used.

For each image, reconstruction is squared error **summed** over all 3 × 128 × 128 values. KL is **summed** over 32 latent dimensions. The weighted sum is divided by 3 × 128 × 128, then averaged across the batch. Logs report reconstruction MSE and KL divided by the same image-value count. The checkpoint is selected by the lowest deterministic reconstruction MSE on the 42 normal validation images. Training reads only the saved train and validation splits. Each run saves `settings.json`, `history.json`, and `best.pt`; settings include the device, dependency versions, seed, and manifest hash.

The earlier agent-side one-epoch trials used CPU. The deterministic autoencoder completed in about 10 seconds and produced a reloadable checkpoint; its validation MSE reproduced after reload. A β=1 VAE trial took 10.4 seconds and reached 572 MiB peak process RSS. A later user-run one-epoch checkpoint recorded Apple MPS, so local accelerator availability should be checked from the user's terminal; this agent's sandbox currently reports CPU. These trials are pipeline and resource checks, not defect-detection results. Full 12-run training has not started.

To check your local environment and fixed 12-run plan without training, run:

```bash
.venv/bin/python -m bottle_vae.experiment --check
```

If that command reports `"device": "mps"` or `"cuda"` and `"full_training_ready": true`, the complete local experiment can be started with `.venv/bin/python -m bottle_vae.experiment --output-dir outputs`. It uses the same shared code and configuration as the Kaggle notebook. The command refuses to launch the full experiment on CPU. Reserve enough time for 12 training runs and exact pixel-level evaluation; do not treat the one-epoch demo checkpoint as a final model.

The preflight lists each run as `pending` or `complete`. Completed runs that match the fixed settings and saved manifest are reused. An incomplete or incompatible run stops the command before any new training; preserve it and choose a fresh `--output-dir` if you need to restart. A direct `bottle_vae.train` command also refuses to overwrite an existing run directory.

Run the small verification suite with `.venv/bin/python -m unittest discover -s tests -v`. It checks the saved split, mask loading, model shapes and gradients, deterministic checkpoint reload, scoring math, and run-directory guards.

## Calibration and evaluation

After training each of the 12 runs, calibrate and evaluate its saved checkpoint:

```bash
.venv/bin/python -m bottle_vae.evaluate calibrate \
  --checkpoint outputs/vae_1_seed0/best.pt \
  --data-root archive/bottle --manifest config/bottle_split_seed42.json \
  --output outputs/vae_1_seed0/calibration.json
.venv/bin/python -m bottle_vae.evaluate evaluate \
  --checkpoint outputs/vae_1_seed0/best.pt \
  --calibration outputs/vae_1_seed0/calibration.json \
  --data-root archive/bottle --manifest config/bottle_split_seed42.json \
  --output-dir outputs/vae_1_seed0/evaluation
```

The pixel error is squared RGB reconstruction error averaged over channels. The primary image score is the mean of the highest-error 1% of pixels (count rounded up); the secondary score is whole-image mean error. Each run and rule gets its own threshold from the empirical 95th percentile of **normal calibration** scores, using NumPy's `method="linear"` quantile. A fixed heatmap maximum is the 99th percentile of calibration error-map pixels. A score strictly above the threshold is called defective; scores are not probabilities.

Evaluation writes per-image `predictions.csv` and machine-readable `metrics.json`: image AUROC, average precision, thresholded defect recall, normal false-positive rate, recall by defect type, and stratified image-bootstrap 95% AUROC intervals (2,000 replicates, seed 42). Secondary pixel AUROC and average precision compare bilinearly resized error maps with masks at original image dimensions. Pixels are never treated as independent bootstrap samples. Pixel metrics use an exact sort over the full original-size test maps and may require substantial RAM.

When all 12 metrics files exist, aggregate them with `python -m bottle_vae.evaluate summarize --metrics outputs/*/evaluation/metrics.json --output outputs/summary.json`. This requires every predefined model and seed, and reports mean and sample standard deviation across seeds. No configuration is selected using test results.

## Run the full experiment on Kaggle

1. From this project directory, run `python3 scripts/package_kaggle.py`. This creates `dist/kaggle_project_source.zip`, which contains only the Python package and the two configuration files. It contains no images or checkpoints.
2. On Kaggle, create a **private** Dataset and upload that ZIP. Kaggle extracts uploaded ZIP contents, so the mounted Dataset should contain `bottle_vae/` and `config/`.
3. Import [kaggle_bottle_experiment.ipynb](kaggle_bottle_experiment.ipynb) as a Kaggle Notebook. In **Add Input**, attach both your private source Dataset and the original `ipythonx/mvtec-ad` Dataset. In **Settings → Accelerator**, enable GPU.
4. Run the first code cell. It must print the device and the official bottle counts before training. It stops if the source, manifest, bottle data, or GPU is missing.
5. Run the experiment cell or use **Save & Run All**. It executes the 12 predefined model/seed runs from `config/experiment.json`. The output is `/kaggle/working/outputs/`, including each run's checkpoint, calibration, predictions, and metrics, plus `summary.json`. Save the notebook version with outputs and download the output folder for local use.

Kaggle's [Notebook guide](https://www.kaggle.com/docs/notebooks) documents **Add Input**, GPU settings, and saved `/kaggle/working` outputs. Its [Dataset guide](https://www.kaggle.com/docs/datasets) documents private Datasets and ZIP extraction. Full training has not been launched here.

## Run the local demo

After copying the Kaggle `outputs/` directory into this project, launch the [demo](demo.py):

```bash
.venv/bin/pip install -r requirements-demo.txt
.venv/bin/streamlit run demo.py
```

The demo reads checkpoints under `outputs/` and corresponding `calibration.json` files. Set `BOTTLE_DATA_ROOT`, `BOTTLE_MANIFEST`, or `BOTTLE_OUTPUT_ROOT` if they live elsewhere. It shows a dataset example gallery, model and image selectors, original/reconstruction/error map, score, threshold, decision, and an optional ground-truth outline. The heatmap scale comes from normal calibration images and stays fixed across examples for a run. The demo has been exercised with a one-epoch trial checkpoint; no detection claim follows from that trial.

See [PRESENTATION.md](PRESENTATION.md) for a short talk outline and AI-assistance disclosure template. Limitations: only the bottle category, full-image resizing to 128 × 128, a small normal train split, and potentially high memory use for exact pixel-level metrics. Report all β settings and seed variation even if the VAE underperforms.
