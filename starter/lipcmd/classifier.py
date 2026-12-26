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
from sklearn.metrics import accuracy_score, confusion_matrix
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
        z = (vector - self.mean) / self.scale
        logits = self.coef @ z + self.intercept

        exp = np.exp(logits - np.max(logits))
        probabilities = exp / exp.sum()

        best = np.argmax(probabilities)
        confidence = float(probabilities[best])
        label = self.labels[best] if confidence >= min_confidence else None

        scores = {
            label: round(float(prob), 4)
            for label, prob in zip(self.labels, probabilities)
        }

        return Prediction(label, confidence, scores)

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
    counts = {name: len(items) for name, items in vectors.items()}
    check_counts(counts, min_samples)

    labels = sorted(vectors)
    x = np.array([v for name in labels for v in vectors[name]])
    y = [name for name in labels for _ in vectors[name]]

    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )

    k = min(folds, min(counts.values()))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    y_pred = cross_val_predict(pipeline, x, y, cv=cv)

    info = {
        "accuracy": round(float(accuracy_score(y, y_pred)), 3),
        "samples": len(y),
        "folds": k,
        "confusion": confusion_matrix(y, y_pred, labels=labels).tolist(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    pipeline.fit(x, y)
    scaler = pipeline.named_steps["standardscaler"]
    model = pipeline.named_steps["logisticregression"]

    coef = model.coef_
    intercept = model.intercept_

    if len(labels) == 2:
        coef = np.vstack([-coef / 2, coef / 2])
        intercept = np.concatenate([-intercept / 2, intercept / 2])

    return CommandModel(
        version=version,
        labels=labels,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=coef,
        intercept=intercept,
        info=info,
    )
