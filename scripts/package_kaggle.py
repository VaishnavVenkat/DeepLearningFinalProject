"""Bundle only source code and configs for a private Kaggle Dataset (no images, no checkpoints).

Usage: python scripts/package_kaggle.py [--output dist/kaggle_project_source.zip]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/kaggle_project_source.zip")
    args = parser.parse_args()
    files = sorted((ROOT / "src/mvtec_vae").glob("*.py")) + sorted((ROOT / "configs").rglob("*.json"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, {len(files)} files)")


if __name__ == "__main__":
    main()
