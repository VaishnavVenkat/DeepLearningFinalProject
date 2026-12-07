# License decision (for your review) — **no license has been added**

You asked not to have a license chosen on your behalf. The repository therefore has **no `LICENSE` file**.
Until you add one, the default under copyright law applies: others may view and fork it on GitHub but have no
right to reuse, modify or redistribute the code.

## Constraints to consider

1. **Dataset** — MVTec AD is CC BY-NC-SA 4.0. It is not in this repository and its terms do not automatically bind
   your *code*, but model weights trained on it and results derived from it are plausibly subject to the
   non-commercial / share-alike conditions. Do not describe the weights as freely commercial-use without checking
   with MVTec (they invite licensing enquiries for commercial use).
2. **Course / university policy** — Rutgers or the CS462 instructor may have rules on publishing coursework
   (academic-integrity, student-work or IP policy). Check before making the repository public, and cite any
   disclosure requirement (see the AI-assistance placeholder in `README.md`).
3. **Co-authors** — if the project had teammates, every author must agree to the license.
4. **Dependencies** — PyTorch (BSD-3), NumPy (BSD-3), Pillow (HPND), Streamlit (Apache-2.0), Matplotlib (PSF-style):
   all permissive; they do not restrict your choice.

## Options

| Option | Effect | Fits when |
|---|---|---|
| MIT or Apache-2.0 (code) | Anyone may reuse, including commercially; Apache-2.0 adds a patent grant | You want maximum reuse; then state separately that the *dataset* and *any released weights* are under MVTec's terms |
| GPL-3.0 | Derivatives must stay open | You want to enforce openness |
| CC BY-NC-SA 4.0 | Aligns the whole repo with the dataset's terms (non-commercial) | You want one consistent non-commercial regime; not usually recommended for code |
| No license (current) | All rights reserved | You only want it viewable for grading / a portfolio |

**Suggested default if you have no strong preference:** MIT (or Apache-2.0) for the code, plus a README note that
MVTec AD and weights derived from it stay under CC BY-NC-SA 4.0. This is a suggestion, not a decision.

To adopt one: add `LICENSE`, add `license = {text = "MIT"}` to `pyproject.toml` `[project]`, and fill in the
README's License section. The author names for the copyright line are yours to supply.
