"""The steps the API, record.py and evaluate.py share. No HTTP here."""

import sqlite3
from pathlib import Path

import numpy as np

from lipcmd import db
from lipcmd.classifier import CommandModel, Prediction, check_counts, train_model
from lipcmd.config import AppConfig, FeaturesConfig
from lipcmd.features import to_vector
from lipcmd.landmarks import LipTrack, LipTracker
from lipcmd.video import read_upload


def track_upload(
    stream, suffix: str, config: AppConfig, tracker: LipTracker
) -> LipTrack:
    """Uploaded bytes -> lip track. The video is deleted inside read_upload."""
    clip = read_upload(
        stream,
        suffix,
        config.service.max_upload_bytes,
        config.service.max_clip_seconds,
    )
    return tracker.track(clip.frames, clip.fps)


def vectors(
    tracks: dict[str, list[np.ndarray]], features: FeaturesConfig
) -> dict[str, list[np.ndarray]]:
    return {
        name: [to_vector(t, features.steps, features.trim) for t in items]
        for name, items in tracks.items()
    }


def train_and_save(conn: sqlite3.Connection, config: AppConfig) -> CommandModel:
    """Train on every enabled command, save the file, record the version."""
    # Every enabled command must be ready, even one with no samples at all:
    # disable a command (PATCH) to leave it out on purpose.
    # TODO Step 4: check_counts on every enabled command; next_version;
    #   train_model on vectors(tracks_by_command); save to model_dir;
    #   db.add_model.
    raise NotImplementedError("TODO Step 4")


def load_latest(conn: sqlite3.Connection) -> CommandModel | None:
    row = db.latest_model(conn)
    if row is None or not Path(row["path"]).exists():
        return None
    return CommandModel.load(Path(row["path"]))


def recognize(track: LipTrack, model: CommandModel, config: AppConfig) -> Prediction:
    vector = to_vector(track.points, config.features.steps, config.features.trim)
    return model.predict(vector, config.recognize.min_confidence)
