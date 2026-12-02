"""Task 1: audit original data and create reproducible flight-level splits."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from features import RAW_FEATURES, KEYS, load_training

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT.parent / "期末考核数据集.zip")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    df = load_training(args.data)
    numeric = df.select_dtypes(include="number")
    flight_table = df.groupby("flight", sort=True).agg(
        platform=("platform", "first"), payload_level=("payload_level", "first"),
        rows=("t", "size"), segments=("segment", "nunique"),
        duration_s=("t", lambda x: x.max() - x.min()),
        power_mean_w=("power", "mean"), power_max_w=("power", "max"),
    ).reset_index()
    if args.data.is_file():
        with zipfile.ZipFile(args.data) as archive:
            metadata_name = next(n for n in archive.namelist() if n.endswith("/flights.csv"))
            source_metadata = pd.read_csv(archive.open(metadata_name))
    else:
        meta_path = args.data / "flights.csv"
        if not meta_path.exists():
            meta_path = args.data.parent / "flights.csv"
        source_metadata = pd.read_csv(meta_path)
    merged = flight_table.merge(source_metadata, on="flight", suffixes=("_actual", "_source"),
                                validate="one_to_one", how="outer", indicator=True)
    if len(merged) != len(flight_table) or not (merged["_merge"] == "both").all():
        raise ValueError("flights.csv does not cover the actual training flights")
    for col in ["platform", "payload_level", "rows", "segments", "duration_s"]:
        actual, source = merged[col + "_actual"], merged[col + "_source"]
        matches = np.allclose(actual, source, rtol=0, atol=1e-6) if col == "duration_s" else (actual == source).all()
        if not matches:
            raise ValueError(f"flights.csv inconsistent with actual records: {col}")
    flight_table["split"] = "train"
    rng = np.random.default_rng(args.seed)
    for _, group in flight_table.groupby(["platform", "payload_level"], sort=True):
        if len(group) >= 2:
            count = max(1, min(len(group) - 1, round(len(group) * 0.2)))
            flight_table.loc[rng.choice(group.index.to_numpy(), count, replace=False), "split"] = "validation"
    flight_table.to_csv(output / "flight_split.csv", index=False)
    split_summary = flight_table.groupby(["platform", "payload_level", "split"]).size().unstack(fill_value=0).reset_index()
    split_summary.to_csv(output / "split_summary.csv", index=False)
    numeric.describe(percentiles=[.01, .5, .99]).T.to_csv(output / "numeric_summary.csv")
    static_inconsistency = {}
    for col in ["platform", "payload_level", "cmd_speed", "cmd_alt", "speed_varies", "alt_varies"]:
        bad = df.groupby("flight")[col].nunique(dropna=False)
        static_inconsistency[col] = bad[bad > 1].index.tolist()
    sorted_df = df.sort_values(KEYS)
    dt = sorted_df.groupby(["flight", "segment"])["t"].diff().dropna()
    report = {
        "rows": len(df), "flights": len(flight_table), "columns": list(df.columns),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "infinity_by_column": {k: int(v) for k, v in np.isinf(numeric).sum().items()},
        "duplicate_keys": int(df.duplicated(KEYS).sum()),
        "flight_metadata_reconciled": True,
        "flight_setting_inconsistency": static_inconsistency,
        "flights_with_multiple_segments": int((flight_table.segments > 1).sum()),
        "time_delta_counts": {str(k): int(v) for k,v in dt.round(6).value_counts().items()},
        "power_zero_rows": int(df.power.eq(0).sum()), "power_negative_rows": int(df.power.lt(0).sum()),
        "platform_summary": df.groupby("platform").agg(rows=("flight", "size"), flights=("flight", "nunique"),
            mean_power_w=("power", "mean"), max_power_w=("power", "max")).reset_index().to_dict("records"),
        "feature_input_columns": RAW_FEATURES, "excluded_feature_columns": KEYS + ["power"],
        "split_seed": args.seed, "split_flights": flight_table.split.value_counts().to_dict(),
        "split_rows": flight_table.groupby("split").rows.sum().to_dict(),
        "notes": [
            "A/payload=2 has only two flights: one in each split; estimates for this cell are uncertain.",
            "D/payload=2 is absent from the supplied training data.",
            "No target-based cleaning or removal of ground rows is applied.",
            "Validation is for model selection, not an independent final test estimate.",
        ],
    }
    if report["duplicate_keys"] or sum(report["missing_by_column"].values()) or any(static_inconsistency.values()):
        raise ValueError("Unexpected data integrity issue; inspect source before training")
    (output / "data_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
