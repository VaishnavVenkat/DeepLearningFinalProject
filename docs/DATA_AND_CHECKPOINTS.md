# Dataset and checkpoint acquisition

## Dataset: MVTec AD (not included, not redistributable here)

* 15 categories (5 textures: carpet, grid, leather, tile, wood; 10 objects), 3,629 defect-free training images,
  1,725 test images (467 defect-free, 1,258 defective) with pixel-accurate masks.
* **License: CC BY-NC-SA 4.0** (non-commercial, share-alike, attribution). It is the dataset owner's, not this
  project's. Do not commit or redistribute the images; download them yourself.
* Official page: <https://www.mvtec.com/company/research/datasets/mvtec-ad>
  The author of this project used the Kaggle mirror `ipythonx/mvtec-ad` (same folder layout, plus a
  `license.txt` / `readme.txt` per category).
* Required layout (`data/mvtec_ad` is the default; override with `--data-root` or `MVTEC_DATA_ROOT`):

```
data/mvtec_ad/<category>/train/good/*.png
data/mvtec_ad/<category>/test/good/*.png
data/mvtec_ad/<category>/test/<defect_type>/*.png
data/mvtec_ad/<category>/ground_truth/<defect_type>/<image>_mask.png
```

* This machine: the dataset lives in `archive/` (gitignored); `data/mvtec_ad` is a symlink to it
  (`ln -s ../archive data/mvtec_ad`).
* Verify: `python -m mvtec_vae verify-data` checks the layout, one-to-one image/mask pairing and the official counts
  for every category.

## Split manifests (included)

`configs/splits/<category>_split_seed42.json` (15 files, 380 KB) list the exact train/validation/calibration images.
They are **part of the experiment**: each checkpoint stores the SHA-256 of its manifest and evaluation refuses a
mismatch. Do not edit or regenerate with `--force`; `prepare-splits` is idempotent and leaves them untouched.

## Checkpoints (not included)

| Tree | Content | Size | Included in git? |
|---|---|---|---|
| `outputs_all/` | 180 runs of the full study + calibration + predictions + metrics | 1.7 GB | No (`.gitignore`) |
| `outputs/` | 15 runs of the quick pipeline | 153 MB | No |

Each `best.pt` is ≈10 MB (≈2.1–2.7 M parameters). Options for sharing them (your decision):

1. **Recommended:** upload a zip of the trees you want to share as a **GitHub Release asset** (limit 2 GB per file),
   Hugging Face, Zenodo or Google Drive, and link it here. Add the SHA-256 from
   `results/checkpoint_inventory.csv`. Mention the dataset's non-commercial/share-alike terms next to the link,
   since the weights were trained on that data.
2. Regenerate them: `python -m mvtec_vae run --config configs/full_200ep.json` (see `REPRODUCIBILITY.md`; new runs
   will differ from the originals).

To use downloaded checkpoints: unpack so the layout is `<runs-dir>/<category>/<model>_seed<n>/best.pt` (with its
`calibration.json`, and `evaluation/` if you want the metrics), then set `MVTEC_RUNS_DIR=<runs-dir>`.

Checkpoints are loaded with `torch.load(weights_only=True)`; they contain tensors and plain metadata only.
