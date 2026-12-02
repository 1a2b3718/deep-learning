"""Shared deterministic features. No fitting, targets, or future rows are used."""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

KEYS = ["flight", "segment", "t"]
RAW_FEATURES = [
    "platform", "payload_level", "cmd_speed", "cmd_alt", "speed_varies",
    "alt_varies", "v_fwd", "v_right", "v_up", "h_rel", "pitch", "roll",
    "yaw_rate", "wind_speed", "wind_dir",
]


def load_training(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = sorted(n for n in archive.namelist()
                           if "/train/" in n and n.lower().endswith(".csv"))
            if not names:
                raise ValueError("Archive contains no train/*.csv")
            frames = [pd.read_csv(archive.open(name)) for name in names]
    else:
        train_dir = path / "train" if (path / "train").is_dir() else path
        files = sorted(train_dir.glob("*.csv"))
        if not files:
            raise ValueError(f"No CSV files under {train_dir}")
        frames = [pd.read_csv(name) for name in files]
    return pd.concat(frames, ignore_index=True)


def build_features(df, mode="engineered"):
    """Return features in input row order, including for shuffled input.

    Time is used only to sort. Derivatives use the documented 0.2 s interval.
    All rolling windows
    are trailing windows within (flight, segment), including the current row.
    """
    if mode not in {"raw", "engineered"}:
        raise ValueError(f"Unknown feature mode: {mode}")
    required = KEYS + RAW_FEATURES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate alignment keys")
    data = df[required].reset_index(drop=True).copy()
    data["_position"] = np.arange(len(data))
    data = data.sort_values(KEYS, kind="stable").reset_index(drop=True)
    out = data[RAW_FEATURES].copy()
    out["platform"] = out["platform"].fillna("unknown").astype(str)
    if mode == "engineered":
        rad = np.deg2rad(data["wind_dir"])
        out["wind_head"] = data["wind_speed"] * np.cos(rad)
        out["wind_side"] = data["wind_speed"] * np.sin(rad)
        out["wind_dir_sin"] = np.sin(rad)
        out["wind_dir_cos"] = np.cos(rad)
        out["speed_horizontal"] = np.hypot(data["v_fwd"], data["v_right"])
        out["speed_total"] = np.hypot(out["speed_horizontal"], data["v_up"])
        out["speed_horizontal_sq"] = out["speed_horizontal"] ** 2
        out["tilt_magnitude"] = np.hypot(data["pitch"], data["roll"])
        out["abs_yaw_rate"] = data["yaw_rate"].abs()
        out["abs_v_up"] = data["v_up"].abs()
        out["pitch_cos"] = np.cos(np.deg2rad(data["pitch"]))
        out["roll_cos"] = np.cos(np.deg2rad(data["roll"]))
        out["cmd_speed_unspecified"] = (data["cmd_speed"] == -1).astype(float)
        out["cmd_alt_unspecified"] = (data["cmd_alt"] == -1).astype(float)
        out["platform_payload"] = out["platform"] + "_" + data["payload_level"].astype(str)
        group_keys = [data["flight"], data["segment"]]
        for col in ["v_fwd", "v_right", "v_up", "h_rel", "pitch", "roll"]:
            out[col + "_rate"] = data[col].groupby(group_keys, sort=False).diff() / 0.2
        for col in ["v_up", "h_rel", "wind_speed", "speed_horizontal", "tilt_magnitude"]:
            grouped = out[col].groupby(group_keys, sort=False)
            out[col + "_lag1"] = grouped.shift(1)
            for window in [5, 15]:
                rolled = grouped.rolling(window, min_periods=1).mean()
                out[f"{col}_mean{window}"] = rolled.reset_index(level=[0, 1], drop=True).reindex(out.index)
    numeric = out.select_dtypes(include="number").columns
    out[numeric] = out[numeric].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    out["_position"] = data["_position"].to_numpy()
    out = out.sort_values("_position").drop(columns="_position").reset_index(drop=True)
    assert not set(KEYS + ["power"]) & set(out.columns)
    return out
