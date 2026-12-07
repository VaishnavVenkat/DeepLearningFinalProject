# Run the defect detection pipeline locally

This project trains a **VAE (β=1)** for each of the 15 MVTec AD product
categories and evaluates defect detection on the official test sets.

---

## Prerequisites

- Python 3.10+ with a GPU available (Apple MPS or CUDA)
- The MVTec AD dataset already lives in `archive/` (all 15 categories)

---

## 1. Open the project directory

```bash
cd "/Users/vaishnavvenkat/Downloads/deep learning final project"
```

## 2. Set up the Python environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-demo.txt
```

## 3. Verify the data splits

Split manifests for all 15 categories are pre-generated in `config/splits/`.
Confirm they are intact and the data looks correct:

```bash
.venv/bin/python -m bottle_vae.data --all-categories --data-root archive
```

This checks every category's image/mask layout and verifies counts. It is
read-only — it won't overwrite existing manifests.

## 4. Check your environment and run plan

```bash
.venv/bin/python -m bottle_vae.pipeline --check
```

Look for:
- `"ready_to_train": true`  — requires MPS or CUDA (not CPU)
- 15 categories all showing `"pending"` or `"complete"`

If `"ready_to_train"` is `false`, use a Kaggle GPU notebook instead.

## 5. Train, calibrate, and evaluate all 15 categories

```bash
.venv/bin/python -m bottle_vae.pipeline --output-dir outputs
```

This runs one VAE per category (up to 200 epochs each with 25-epoch early
stopping). It will print a results table when done and save
`outputs/pipeline_summary.json`.

Already-completed runs are **reused automatically**. If a run is interrupted,
re-running the same command resumes from the next pending category.

### Run a single category first (recommended test)

```bash
.venv/bin/python -m bottle_vae.pipeline --category bottle --output-dir outputs
```

## 6. View results

```bash
python3 -m json.tool outputs/pipeline_summary.json
```

Per-category details:
```bash
python3 -m json.tool outputs/bottle/vae_1_seed0/evaluation/metrics.json
```

## 7. Launch the interactive demo

```bash
.venv/bin/streamlit run demo.py
```

Or, if your data/outputs are elsewhere:

```bash
DATA_ROOT=archive OUTPUT_ROOT=outputs .venv/bin/streamlit run demo.py
```

The demo shows:
- Category and model selector (sidebar)
- Sample gallery of good + defective images
- Per-image: original / reconstruction / error heatmap
- Anomaly score vs. calibrated threshold → DEFECTIVE / Normal decision
- Optional ground-truth defect outline overlay
- Full cross-category results table (from `pipeline_summary.json`)

Press **Ctrl+C** to stop the demo.

---

## Output layout

```
outputs/
├── pipeline_summary.json          ← Cross-category AUROC table
├── bottle/
│   └── vae_1_seed0/
│       ├── best.pt                ← Best checkpoint (by validation MSE)
│       ├── settings.json
│       ├── history.json           ← Per-epoch loss curve
│       ├── calibration.json       ← Thresholds from normal images
│       └── evaluation/
│           ├── predictions.csv    ← Per-image scores and decisions
│           └── metrics.json       ← AUROC, AP, recall, FPR, pixel metrics
├── cable/
│   └── vae_1_seed0/ ...
...
```

## Configuration

Training hyperparameters are in [`config/simple_experiment.json`](config/simple_experiment.json).
To change the model or seed, edit that file (then use a fresh `--output-dir`).
