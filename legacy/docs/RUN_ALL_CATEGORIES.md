# Run MVTec AD object categories

This pipeline supports all 15 categories in `archive/`: bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, and zipper. It trains **separate models per category**; it does not train one universal model across all objects. Each category gets its own saved normal-only split, checkpoints, calibration thresholds, test metrics, and demo examples.

## Prepare and verify all categories

```bash
cd "/Users/vaishnavvenkat/Downloads/deep learning final project"
.venv/bin/python -m bottle_vae.data --all-categories --data-root archive
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m bottle_vae.experiment --all-categories --check --output-dir outputs_all
```

The preflight should report 15 categories and 180 planned runs (4 models × 3 seeds × 15 categories). It refuses full training when it sees CPU. Bottle keeps its original 125/42/42 split. Other categories use a seeded 60%/20%/remainder split of normal development images; the official test sets remain unchanged.

## Run one category locally

The following example runs all 12 predefined experiments for **toothbrush**. Change the category name in all three paths to use another object.

```bash
.venv/bin/python -m bottle_vae.experiment --check \
  --data-root archive/toothbrush \
  --manifest config/splits/toothbrush_split_seed42.json \
  --output-dir outputs_all/toothbrush
```

If preflight shows `mps` or `cuda` and `full_training_ready: true`, start the full category run:

```bash
.venv/bin/python -m bottle_vae.experiment \
  --data-root archive/toothbrush \
  --manifest config/splits/toothbrush_split_seed42.json \
  --output-dir outputs_all/toothbrush
```

Results go to `outputs_all/toothbrush/summary.json`, with per-model checkpoints and predictions underneath. A complete run is reused if you rerun the command; an incomplete run stops before overwriting files.

## Run every category locally

This starts **180 training and evaluation runs** and may take much longer than one notebook session or laptop session. Use only after the preflight passes and you have sufficient accelerator time and storage.

```bash
.venv/bin/python -m bottle_vae.experiment --all-categories --output-dir outputs_all
```

Each category has its own summary in `outputs_all/<category>/summary.json`. The root `outputs_all/all_categories_summary.json` collects those per-category results without pooling scores or thresholds across objects.

## Use Kaggle one category at a time

```bash
python3 scripts/package_kaggle.py
```

Upload `dist/kaggle_project_source.zip` as a private Kaggle Dataset, attach it and the original `ipythonx/mvtec-ad` dataset to [kaggle_category_experiment.ipynb](kaggle_category_experiment.ipynb), enable GPU, set `CATEGORY` in the first code cell, then **Save & Run All**. Repeat for each category. This keeps a category's 12 runs together and avoids trying to fit 180 runs into one Kaggle session. The source ZIP contains all 15 split manifests, code, and experiment settings; it contains no images or checkpoints.

## Open the demo

After results are under `outputs_all/<category>/`, run:

```bash
BOTTLE_OUTPUT_ROOT=outputs_all .venv/bin/streamlit run demo.py
```

Choose the object category, model, and test image in the demo. It shows original, reconstruction, fixed-scale heatmap, score, threshold, decision, and optional ground-truth outline. Do not use the official test images to choose hyperparameters or thresholds.

No full all-category models have been trained or evaluated yet. A one-epoch toothbrush run was used only to verify the generalized pipeline.
