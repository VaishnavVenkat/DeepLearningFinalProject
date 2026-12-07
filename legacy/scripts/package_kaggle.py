"""Bundle only source and fixed configuration for a private Kaggle Dataset."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "dist/kaggle_project_source.zip"
FILES = (sorted((ROOT / "bottle_vae").glob("*.py")) +
         sorted((ROOT / "config").rglob("*.json")))


def main():
    DESTINATION.parent.mkdir(exist_ok=True)
    with ZipFile(DESTINATION, "w", ZIP_DEFLATED) as archive:
        for path in FILES:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"Wrote {DESTINATION} ({DESTINATION.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
