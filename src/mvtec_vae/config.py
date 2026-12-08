"""Central configuration: protocol constants, dataclasses and path resolution.

Every hyperparameter of the experimental protocol lives here or in a JSON file
under ``configs/``; no other module hardcodes one. Constants that define the
*measurement* (image size, latent size, scoring rules, quantiles) are fixed
because checkpoints and calibration files depend on them.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

# --- Model / input constants (checkpoint-defining) --------------------------
IMAGE_SIZE: int = 128
IMAGE_CHANNELS: int = 3
IMAGE_VALUES: int = IMAGE_CHANNELS * IMAGE_SIZE * IMAGE_SIZE
LATENT_DIM: int = 32
#: Model name -> KL weight (beta). ``ae`` is the deterministic autoencoder.
BETAS: dict[str, float] = {"ae": 0.0, "vae_0.1": 0.1, "vae_1": 1.0, "vae_4": 4.0}

# --- Scoring / evaluation protocol ------------------------------------------
SCORING_RULES: tuple[str, ...] = ("top1", "mean")
TOP_FRACTION: float = 0.01  # "top1" rule: mean of the highest 1% of pixel errors
THRESHOLD_QUANTILE: float = 0.95  # normal-calibration quantile used as threshold
HEATMAP_QUANTILE: float = 0.99  # calibration pixel-error quantile for heatmap scale
QUANTILE_METHOD: str = "NumPy linear interpolation (method='linear')"
BOOTSTRAP_SEED: int = 42
DEFAULT_BOOTSTRAP_REPLICATES: int = 2000
SPLIT_SEED: int = 42
SPLIT_FRACTIONS: tuple[float, float] = (0.6, 0.2)  # train, validation; rest = calibration
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "calibration")
SELECTION_RULE: str = "minimum deterministic normal-validation reconstruction MSE"
#: Checkpoint-selection modes. ``all_epochs`` is the original protocol (any epoch may be
#: selected, including warm-up epochs); ``post_warmup`` only considers epochs with
#: ``beta_eff == beta`` (epoch >= warmup_epochs) and never early-stops before one exists.
SELECTION_MODES: tuple[str, ...] = ("all_epochs", "post_warmup")
#: Active-latent-unit heuristic: a dimension is "active" if the variance (across normal
#: validation images) of its posterior mean exceeds this threshold (Burda et al., 2016).
ACTIVE_UNIT_THRESHOLD: float = 0.01
#: Raw KL (nats, summed over the 32 latent dims) below this is flagged as "low KL".
LOW_KL_NATS: float = 1.0

# --- Dataset inventory -------------------------------------------------------
CATEGORIES: tuple[str, ...] = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood",
    "zipper",
)
TEXTURE_CATEGORIES: frozenset[str] = frozenset({"carpet", "grid", "leather", "tile", "wood"})
OBJECT_CATEGORIES: frozenset[str] = frozenset(CATEGORIES) - TEXTURE_CATEGORIES
#: (defect-free training images, defect-free test images, defective test images).
#: These match the counts in the saved split manifests and the published
#: MVTec AD totals (3,629 train / 467 good test / 1,258 defective test).
OFFICIAL_COUNTS: dict[str, tuple[int, int, int]] = {
    "bottle": (209, 20, 63), "cable": (224, 58, 92), "capsule": (219, 23, 109),
    "carpet": (280, 28, 89), "grid": (264, 21, 57), "hazelnut": (391, 40, 70),
    "leather": (245, 32, 92), "metal_nut": (220, 22, 93), "pill": (267, 26, 141),
    "screw": (320, 41, 119), "tile": (230, 33, 84), "toothbrush": (60, 12, 30),
    "transistor": (213, 60, 40), "wood": (247, 19, 60), "zipper": (240, 32, 119),
}

# --- Environment variables that override default locations -------------------
ENV_DATA_ROOT = "MVTEC_DATA_ROOT"
ENV_SPLITS_DIR = "MVTEC_SPLITS_DIR"
ENV_RUNS_DIR = "MVTEC_RUNS_DIR"
DEFAULT_DATA_ROOT = Path("data/mvtec_ad")
DEFAULT_SPLITS_DIR = Path("configs/splits")
DEFAULT_RUNS_DIR = Path("runs")


@dataclass(frozen=True)
class TrainingConfig:
    """Optimisation hyperparameters for one training run."""

    epochs: int = 200
    batch_size: int = 16
    learning_rate: float = 0.001
    warmup_epochs: int = 20
    patience: int = 25
    #: ``all_epochs`` reproduces the original protocol; see ``SELECTION_MODES``.
    checkpoint_selection: str = "all_epochs"
    #: Free-bits lambda in nats per latent dimension; 0 disables it (original loss).
    free_bits: float = 0.0

    def __post_init__(self) -> None:
        if self.checkpoint_selection not in SELECTION_MODES:
            raise ValueError(f"checkpoint_selection must be one of {SELECTION_MODES}")
        if self.free_bits < 0:
            raise ValueError("free_bits must be >= 0")
        if min(self.epochs, self.batch_size, self.warmup_epochs, self.patience) < 1:
            raise ValueError("epochs, batch_size, warmup_epochs and patience must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentConfig:
    """A grid of (model, seed) runs trained per category with shared settings."""

    name: str
    models: tuple[str, ...]
    seeds: tuple[int, ...]
    training: TrainingConfig = field(default_factory=TrainingConfig)
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES
    description: str = ""

    def __post_init__(self) -> None:
        unknown = [m for m in self.models if m not in BETAS]
        if unknown or not self.models:
            raise ValueError(f"Unknown or empty model list: {self.models} (valid: {list(BETAS)})")
        if not self.seeds or any(s < 0 for s in self.seeds):
            raise ValueError("Seeds must be a non-empty list of non-negative integers")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be positive")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        return cls(name=str(data["name"]), models=tuple(data["models"]),
                   seeds=tuple(int(s) for s in data["seeds"]),
                   training=TrainingConfig(**data.get("training", {})),
                   bootstrap_replicates=int(data.get("bootstrap_replicates",
                                                     DEFAULT_BOOTSTRAP_REPLICATES)),
                   description=str(data.get("description", "")))

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_overrides(self, *, models: tuple[str, ...] | None = None,
                       seeds: tuple[int, ...] | None = None,
                       epochs: int | None = None,
                       bootstrap_replicates: int | None = None) -> "ExperimentConfig":
        """Return a copy with selected fields replaced (used for smoke tests)."""
        training = self.training
        if epochs is not None:
            training = TrainingConfig(**{**training.to_dict(), "epochs": epochs,
                                         "warmup_epochs": min(training.warmup_epochs, epochs),
                                         "patience": min(training.patience, epochs)})
        return ExperimentConfig(
            name=self.name, models=models or self.models, seeds=seeds or self.seeds,
            training=training, description=self.description,
            bootstrap_replicates=bootstrap_replicates or self.bootstrap_replicates)


@dataclass(frozen=True)
class Paths:
    """Resolved filesystem locations (CLI argument > environment > default)."""

    data_root: Path
    splits_dir: Path
    runs_dir: Path

    def category_root(self, category: str) -> Path:
        return self.data_root / category

    def manifest(self, category: str) -> Path:
        return self.splits_dir / f"{category}_split_seed{SPLIT_SEED}.json"

    def run_dir(self, category: str, model: str, seed: int) -> Path:
        return self.runs_dir / category / f"{model}_seed{seed}"


def resolve_paths(data_root: str | Path | None = None, splits_dir: str | Path | None = None,
                  runs_dir: str | Path | None = None) -> Paths:
    """Resolve locations with precedence: explicit argument > env var > default."""
    def pick(value: str | Path | None, env: str, default: Path) -> Path:
        return Path(value or os.environ.get(env) or default).expanduser()

    return Paths(pick(data_root, ENV_DATA_ROOT, DEFAULT_DATA_ROOT),
                 pick(splits_dir, ENV_SPLITS_DIR, DEFAULT_SPLITS_DIR),
                 pick(runs_dir, ENV_RUNS_DIR, DEFAULT_RUNS_DIR))
