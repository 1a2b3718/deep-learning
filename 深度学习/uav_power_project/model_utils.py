"""Small Python interface for task 3/4 integration; not a submission CLI."""
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

from features import build_features


def load_full_model(artifact_dir=None):
    directory = Path(artifact_dir) if artifact_dir else Path(__file__).resolve().parent / "artifacts"
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    model = CatBoostRegressor()
    model.load_model(str(directory / "models" / "best_full_data.cbm"))
    return model, metadata


def predict_frame(df, model, metadata, threads=10):
    features = build_features(df, metadata["feature_mode"])
    features = features[metadata["feature_columns"]]
    prediction = np.maximum(0, model.predict(features, thread_count=threads))
    if not np.isfinite(prediction).all() or len(prediction) != len(df):
        raise ValueError("Invalid predictions")
    return prediction
