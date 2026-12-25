"""Train a small classifier on lip vectors; save it as plain numbers.

scikit-learn trains the model. Prediction needs only NumPy: the saved file
holds the scaler and the logistic-regression weights, not a pickle, so loading
it can never run code.
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lipcmd.errors import NotEnoughSamples


@dataclass(frozen=True)
class Prediction:
    label: str | None  # None means "unknown"
    confidence: float
    scores: dict[str, float]


@dataclass
class CommandModel:
    version: int
    labels: list[str]
    mean: np.ndarray  # scaler: one mean and one scale per feature
    scale: np.ndarray
    coef: np.ndarray  # shape (labels, features)
    intercept: np.ndarray  # shape (labels,)
    info: dict = field(default_factory=dict)  # accuracy, samples, trained_at

    def predict(self, vector: np.ndarray, min_confidence: float) -> Prediction:
        # TODO Step 2: Scale with mean/scale, logits = coef @ z + intercept, softmax;
        #   label None when the best probability is below min_confidence.
        raise NotImplementedError("TODO Step 2")

    def save(self, path: Path) -> None:
        """Temporary file, then rename: a reader never sees half a model."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                mean=self.mean,
                scale=self.scale,
                coef=self.coef,
                intercept=self.intercept,
                labels=np.array(self.labels),
                meta=np.array(json.dumps({"version": self.version, **self.info})),
            )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "CommandModel":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            version = meta.pop("version")
            return cls(
                version,
                data["labels"].tolist(),
                data["mean"],
                data["scale"],
                data["coef"],
                data["intercept"],
                meta,
            )


def check_counts(counts: dict[str, int], min_samples: int) -> None:
    """At least two commands, each with at least min_samples recordings."""
    short = {name: n for name, n in counts.items() if n < min_samples}
    if len(counts) < 2 or short:
        raise NotEnoughSamples(
            f"Training needs at least 2 commands with {min_samples} samples each. "
            f"Too few: {short or 'only ' + str(len(counts)) + ' command(s)'}."
        )


def train_model(
    vectors: dict[str, list[np.ndarray]],
    version: int,
    min_samples: int,
    folds: int,
) -> CommandModel:
    """Cross-validate for an honest accuracy, then fit on all samples."""
    # TODO Step 2: check_counts; build x, y; cross_val_predict with StratifiedKFold
    #   for an honest accuracy and confusion; fit; copy the scaler and
    #   logistic-regression numbers into a CommandModel (2 classes: 2 rows).
    raise NotImplementedError("TODO Step 2")
