"""Shared metrics: primary score gives every flight equal weight."""
import numpy as np
import pandas as pd


def flight_weights(df):
    counts = df.groupby("flight")["flight"].transform("size")
    weights = 1.0 / counts.to_numpy()
    return weights / weights.mean()


def evaluate(df, prediction):
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != (len(df),) or not np.isfinite(prediction).all():
        raise ValueError("Predictions must be finite and match every input row")
    y = df["power"].to_numpy(dtype=float)
    table = df[["flight", "platform", "payload_level", "segment", "t"]].copy()
    table["actual"] = y
    table["prediction"] = prediction
    table["absolute_error"] = np.abs(y - prediction)
    table["squared_error"] = (y - prediction) ** 2
    per_flight = table.groupby("flight").agg(
        platform=("platform", "first"), payload_level=("payload_level", "first"),
        rows=("actual", "size"), mae_w=("absolute_error", "mean"),
        mse_w2=("squared_error", "mean"),
    )
    per_flight["rmse_w"] = np.sqrt(per_flight.pop("mse_w2"))
    energies = []
    for flight, part in table.groupby("flight", sort=False):
        true_energy = pred_energy = 0.0
        for _, seg in part.groupby("segment"):
            seg = seg.sort_values("t")
            true_energy += float(np.trapezoid(seg["actual"], seg["t"]))
            pred_energy += float(np.trapezoid(seg["prediction"], seg["t"]))
        energies.append({"flight": flight, "actual_energy_j": true_energy,
                         "predicted_energy_j": pred_energy,
                         "energy_relative_error": abs(pred_energy - true_energy) / abs(true_energy)
                         if abs(true_energy) > 1e-9 else np.nan})
    per_flight = per_flight.join(pd.DataFrame(energies).set_index("flight"))
    denominator = np.sum((y - y.mean()) ** 2)
    summary = {
        "flight_macro_mae_w": float(per_flight["mae_w"].mean()),
        "row_mae_w": float(np.abs(y - prediction).mean()),
        "row_rmse_w": float(np.sqrt(((y - prediction) ** 2).mean())),
        "row_r2": float(1 - np.sum((y - prediction) ** 2) / denominator) if denominator else None,
        "mean_absolute_energy_relative_error": float(per_flight["energy_relative_error"].mean()),
        "zero_power_mae_w": float(np.abs(prediction[y == 0]).mean()) if (y == 0).any() else None,
        "positive_power_mae_w": float(np.abs(y[y > 0] - prediction[y > 0]).mean()) if (y > 0).any() else None,
    }
    return summary, per_flight.reset_index()
