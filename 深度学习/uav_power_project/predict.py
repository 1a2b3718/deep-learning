"""Offline CPU prediction CLI. Never fits any parameters on input data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import KEYS, build_features

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(HERE):
        parser.error("Output must be outside the submission/script directory")
    if not args.input.is_dir():
        parser.error("Input must be a directory")
    files = sorted(args.input.glob("*.csv"))
    if not files:
        parser.error("Input directory has no CSV files")
    frames = [pd.read_csv(path) for path in files]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        parser.error("No input rows")
    if "power" in df.columns:
        df = df.drop(columns="power")
    selection = json.loads((HERE / "artifacts" / "selection.json").read_text(encoding="utf-8"))
    alpha = selection["neural_weight"]
    prediction = np.zeros(len(df))
    if alpha < 1:
        from model_utils import load_full_model, predict_frame
        model, metadata = load_full_model()
        prediction += (1 - alpha) * predict_frame(df, model, metadata, args.threads)
    if alpha > 0:
        import torch
        from neural_model import load_neural, transform, infer
        torch.set_num_threads(args.threads)
        folder = HERE / "artifacts" / "neural"
        metadata = json.loads((folder / "best_full_data.json").read_text(encoding="utf-8"))
        model = load_neural(folder / "best_full_data.pt", metadata)
        features = build_features(df, metadata["feature_mode"])
        prediction += alpha * infer(model, transform(features, metadata["preprocessor"]))
    if len(prediction) != len(df) or not np.isfinite(prediction).all():
        raise ValueError("Prediction coverage or finiteness check failed")
    result = df[KEYS].copy()
    result["power_pred"] = np.maximum(0, prediction)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(json.dumps(dict(rows=len(result), flights=int(result.flight.nunique()), model=selection["type"], output=str(output))))


if __name__ == "__main__":
    main()
