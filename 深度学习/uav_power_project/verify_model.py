"""Integration checks using real flight CSVs, without the target column."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import load_training
from model_utils import load_full_model, predict_frame

ROOT = Path(__file__).resolve().parent


def main():
    df = load_training(ROOT.parent / "期末考核数据集.zip")
    split = pd.read_csv(ROOT / "artifacts" / "flight_split.csv")
    flights = split.loc[split.split == "validation", "flight"].iloc[:3].tolist()
    probe = df.loc[df.flight.isin(flights)].drop(columns="power").reset_index(drop=True)
    model, metadata = load_full_model()
    combined = predict_frame(probe, model, metadata)
    separate = np.empty(len(probe))
    for _, group in probe.groupby("flight", sort=False):
        separate[group.index] = predict_frame(group, model, metadata)
    np.testing.assert_allclose(combined, separate, rtol=1e-10, atol=1e-8)
    shuffled = probe.sample(frac=1, random_state=42)
    shuffled_prediction = predict_frame(shuffled, model, metadata)
    aligned = pd.Series(shuffled_prediction, index=shuffled.index).sort_index().to_numpy()
    np.testing.assert_allclose(combined, aligned, rtol=1e-10, atol=1e-8)
    report = {"flights_checked": flights, "rows_checked": len(probe),
              "target_column_removed": True, "batch_vs_separate_flights_match": True,
              "shuffled_input_alignment_match": True,
              "finite_nonnegative_predictions": bool(np.isfinite(combined).all() and (combined >= 0).all()),
              "minimum_prediction_w": float(combined.min()), "maximum_prediction_w": float(combined.max())}
    (ROOT / "artifacts" / "model_integration_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
