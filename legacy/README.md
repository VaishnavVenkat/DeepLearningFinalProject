# `legacy/` — pre-refactor snapshot (preserved verbatim, not maintained)

Everything here is the project exactly as it was before the refactor, moved (not edited) so that no
original work was lost. **Nothing here is imported by the current code.**

| Path | What it was | Superseded by |
|---|---|---|
| `bottle_vae/` | original package (`data`, `models`, `train`, `evaluate`, `experiment`, `pipeline`) | `src/mvtec_vae/` |
| `demo.py` | original Streamlit app | `app/streamlit_app.py` |
| `tests/` | original unittest file | `tests/` |
| `scripts/` | figure + Kaggle packaging scripts | `scripts/` |
| `docs/` | original README, RUN_*.md, presentation outline and slide guide | `README.md`, `docs/` |
| `notebooks/` | original Kaggle notebooks | `notebooks/kaggle_category_experiment.ipynb` |
| `config/` | `experiment.json`, `simple_experiment.json`, `bottle_split_seed42.json` | `configs/` |
| `figures/` | 5 presentation figures (from the 25-epoch single-run results) | `docs/figures/` |
| `dist/` | stale Kaggle source zip (old code) | regenerate with `scripts/package_kaggle.py` |
| `requirements*.txt`, `gitignore.original` | original dependency / ignore files | repo root |

**Several statements in these old documents are wrong or out of date** (for example "No final models
have been trained", and several claims in the slide guide). They are itemised in
[`docs/PROJECT_AUDIT.md`](../docs/PROJECT_AUDIT.md). Review whether you want this folder in the public
repository; it is kept so that the audit's findings can be checked against the originals.
