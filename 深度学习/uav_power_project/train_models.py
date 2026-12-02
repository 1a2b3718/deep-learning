"""Task 2: flight-weighted baselines, CatBoost comparison, and full-data refit."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from evaluation import evaluate, flight_weights
from features import KEYS, build_features, load_training

ROOT = Path(__file__).resolve().parent


def weighted_median(values, weights):
    order = np.argsort(values)
    sorted_weights = np.asarray(weights)[order]
    return float(np.asarray(values)[order][np.searchsorted(np.cumsum(sorted_weights), sorted_weights.sum() / 2)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT.parent / "期末考核数据集.zip")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--raw-iterations", type=int, default=600)
    parser.add_argument("--engineered-iterations", type=int, default=1000)
    args = parser.parse_args()
    output = ROOT / "artifacts"
    models = output / "models"
    models.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(output / "flight_split.csv")
    df = load_training(args.data)
    training_flights = set(splits.loc[splits.split == "train", "flight"])
    validation_flights = set(splits.loc[splits.split == "validation", "flight"])
    if training_flights & validation_flights or training_flights | validation_flights != set(df.flight.unique()):
        raise ValueError("Split must cover all flights exactly once")
    train_mask = df.flight.isin(training_flights).to_numpy()
    train = df.loc[train_mask].reset_index(drop=True)
    valid = df.loc[~train_mask].reset_index(drop=True)
    train_weights, valid_weights = flight_weights(train), flight_weights(valid)
    scores = []
    predictions = valid[KEYS + ["power"]].copy()

    def record(name, pred, extra=None):
        pred = np.maximum(0, np.asarray(pred))
        summary, per_flight = evaluate(valid, pred)
        row = {"model": name, **summary, **(extra or {})}
        scores.append(row)
        predictions[name] = pred
        per_flight.to_csv(output / f"{name}_per_flight.csv", index=False)
        pd.DataFrame(scores).to_csv(output / "model_comparison.csv", index=False)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    record("constant_mean", np.repeat(np.average(train.power, weights=train_weights), len(valid)))
    median = weighted_median(train.power.to_numpy(), train_weights)
    record("constant_median", np.repeat(median, len(valid)))
    group_medians = {}
    for key, group in train.groupby(["platform", "payload_level"]):
        group_medians[key] = weighted_median(group.power.to_numpy(), train_weights[group.index])
    record("platform_payload_median", np.array([group_medians.get((p, l), median)
           for p, l in valid[["platform", "payload_level"]].itertuples(index=False, name=None)]))

    trained = {}
    for mode, iterations in [("raw", args.raw_iterations), ("engineered", args.engineered_iterations)]:
        started = time.perf_counter()
        features = build_features(df, mode=mode)
        categorical = list(features.select_dtypes(exclude="number").columns)
        training_pool = Pool(features.loc[train_mask], train.power, cat_features=categorical, weight=train_weights)
        validation_pool = Pool(features.loc[~train_mask], valid.power, cat_features=categorical, weight=valid_weights)
        params = dict(iterations=iterations, depth=7, learning_rate=0.08,
                      loss_function="MAE", eval_metric="MAE", random_seed=20261202,
                      thread_count=args.threads, l2_leaf_reg=5, allow_writing_files=False)
        model = CatBoostRegressor(**params)
        print(f"Training {mode}: {features.shape[1]} features, max {iterations} iterations", flush=True)
        model.fit(training_pool, eval_set=validation_pool, early_stopping_rounds=100, verbose=100)
        name = "catboost_" + mode
        model.save_model(str(models / f"{name}_validation.cbm"))
        predict_started = time.perf_counter()
        pred = model.predict(validation_pool, thread_count=args.threads)
        predict_seconds = time.perf_counter() - predict_started
        record(name, pred, {"iterations": model.tree_count_, "features": features.shape[1],
                           "training_and_features_seconds": time.perf_counter() - started,
                           "validation_prediction_seconds": predict_seconds})
        importance = pd.DataFrame({"feature": features.columns, "importance": model.feature_importances_})
        importance.sort_values("importance", ascending=False).to_csv(output / f"{name}_importance.csv", index=False)
        trained[name] = {"mode": mode, "params": params, "iterations": model.tree_count_,
                         "feature_columns": list(features.columns), "categorical_features": categorical}
        del model, features, training_pool, validation_pool

    predictions.to_csv(output / "validation_predictions.csv", index=False)
    winner = min((s for s in scores if s["model"] in trained), key=lambda s: s["flight_macro_mae_w"])
    config = trained[winner["model"]]
    config["params"]["iterations"] = config["iterations"]
    print(f"Full-data refit: {winner['model']} at {config['iterations']} iterations", flush=True)
    started = time.perf_counter()
    all_features = build_features(df, mode=config["mode"])
    final = CatBoostRegressor(**config["params"])
    final.fit(Pool(all_features, df.power, cat_features=config["categorical_features"], weight=flight_weights(df)), verbose=100)
    final.save_model(str(models / "best_full_data.cbm"))
    # Round-trip validates the deliverable model, including its categorical schema.
    loaded = CatBoostRegressor()
    loaded.load_model(str(models / "best_full_data.cbm"))
    probe = all_features.iloc[:1000]
    np.testing.assert_allclose(loaded.predict(probe), final.predict(probe), rtol=1e-10, atol=1e-10)
    metadata = {
        "selected_validation_model": winner["model"], "validation_score": winner,
        "feature_mode": config["mode"], "feature_columns": config["feature_columns"],
        "categorical_features": config["categorical_features"], "parameters": config["params"],
        "train_flights": len(training_flights), "validation_flights": len(validation_flights),
        "final_refit_flights": int(df.flight.nunique()), "final_refit_rows": len(df),
        "final_refit_seconds": time.perf_counter() - started,
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest() if args.data.is_file() else None,
        "feature_code_sha256": hashlib.sha256((ROOT / "features.py").read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "package_versions": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "catboost"]},
        "prediction_postprocessing": "clip predictions below zero to zero",
        "energy_metric": "per-segment trapezoidal integration, summed per flight; zero-energy relative errors excluded",
        "limitations": ["Scores use one fixed flight holdout also used for model selection.",
                       "A/payload=2 has only one flight on each side of the split.",
                       "No deep learning or predict.py submission CLI is included in tasks 1-2."],
    }
    (output / "model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("COMPLETED " + json.dumps(winner), flush=True)


if __name__ == "__main__":
    main()
