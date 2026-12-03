"""Task 3: two MLP configurations, bounded blend comparison and full-data refit."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation import evaluate, flight_weights
from features import build_features, load_training, KEYS
from neural_model import fit_preprocessor, transform, make_network, infer

ROOT = Path(__file__).resolve().parent


def train(matrix, target, weights, config, epochs, validation=None):
    torch.manual_seed(config["seed"])
    model = make_network(matrix.shape[1], config["hidden"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    x = torch.from_numpy(matrix)
    y = torch.tensor(target / 300., dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    best, best_epoch, state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x))
        total = 0.
        for index in permutation.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = (torch.abs(model(x[index]).squeeze(1) - y[index]) * w[index]).mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        entry = dict(epoch=epoch, weighted_train_mae_w=total / len(x) * 300.)
        if validation is not None:
            vx, vy, vw = validation
            prediction = infer(model, vx)
            score = float(np.average(np.abs(prediction - vy), weights=vw))
            entry["validation_flight_macro_mae_w"] = score
            if score < best:
                best, best_epoch = score, epoch
                state = copy.deepcopy(model.state_dict())
            print(json.dumps(entry), flush=True)
            if epoch - best_epoch >= 8:
                history.append(entry)
                break
        elif epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print("refit " + json.dumps(entry), flush=True)
        history.append(entry)
    if validation is not None:
        model.load_state_dict(state)
    return model, best_epoch if validation is not None else epochs, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT.parent / "期末考核数据集.zip")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = ROOT / "artifacts" / "neural"
    out.mkdir(parents=True, exist_ok=True)
    data = load_training(args.data)
    split = pd.read_csv(ROOT / "artifacts" / "flight_split.csv")
    train_flights = set(split.loc[split.split == "train", "flight"])
    valid_flights = set(split.loc[split.split == "validation", "flight"])
    if train_flights & valid_flights or train_flights | valid_flights != set(data.flight):
        raise ValueError("Invalid flight split")
    mask = data.flight.isin(train_flights).to_numpy()
    train_df, valid_df = data.loc[mask].reset_index(drop=True), data.loc[~mask].reset_index(drop=True)
    features = build_features(data)
    preprocessor = fit_preprocessor(features.loc[mask])
    matrix = transform(features, preprocessor)
    xtrain, xvalid = matrix[mask], matrix[~mask]
    wtrain, wvalid = flight_weights(train_df), flight_weights(valid_df)
    configs = [dict(name="mlp_128_64", hidden=[128, 64], lr=.001, batch_size=4096, seed=20261203),
               dict(name="mlp_256_128_64", hidden=[256, 128, 64], lr=.0005, batch_size=4096, seed=20261203)]
    scores, metadata_by_name = [], {}
    predictions = valid_df[KEYS + ["power"]].copy()
    for config in configs:
        started = time.perf_counter()
        print("CONFIG " + json.dumps(config), flush=True)
        model, epoch, history = train(xtrain, train_df.power.to_numpy(), wtrain, config, args.epochs,
                                    (xvalid, valid_df.power.to_numpy(), wvalid))
        pred = infer(model, xvalid)
        score, per_flight = evaluate(valid_df, pred)
        name = config["name"]
        scores.append(dict(model=name, **score, best_epoch=epoch, seconds=time.perf_counter() - started))
        predictions[name] = pred
        per_flight.to_csv(out / f"{name}_per_flight.csv", index=False)
        pd.DataFrame(history).to_csv(out / f"{name}_history.csv", index=False)
        torch.save(model.state_dict(), out / f"{name}_validation.pt")
        meta = dict(config=config, input_dim=matrix.shape[1], preprocessor=preprocessor,
                    best_epoch=epoch, maximum_epochs=args.epochs, early_stopping_patience=8,
                    feature_mode="engineered", torch_version=torch.__version__)
        (out / f"{name}_validation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        metadata_by_name[name] = meta
        pd.DataFrame(scores).to_csv(out / "comparison.csv", index=False)
        print("SCORE " + json.dumps(scores[-1]), flush=True)
    winner = min(scores, key=lambda item: item["flight_macro_mae_w"])
    selected_meta = metadata_by_name[winner["model"]]
    base = pd.read_csv(ROOT / "artifacts" / "validation_predictions.csv")
    joined = predictions.merge(base[KEYS + ["catboost_engineered"]], on=KEYS, validate="one_to_one")
    if len(joined) != len(predictions):
        raise ValueError("Validation prediction alignment failed")
    truth = joined.power.to_numpy()
    # All candidates are compared on the same saved validation flights; this is selection, not an independent test.
    blends = []
    for alpha in [0., .25, .5, .75, 1.]:
        pred = (1 - alpha) * joined.catboost_engineered.to_numpy() + alpha * joined[winner["model"]].to_numpy()
        score = pd.Series(np.abs(pred - truth)).groupby(joined.flight).mean().mean()
        blends.append(dict(neural_weight=alpha, flight_macro_mae_w=float(score)))
    chosen = min(blends, key=lambda item: item["flight_macro_mae_w"])
    pd.DataFrame(blends).to_csv(out / "blend_comparison.csv", index=False)
    predictions.to_csv(out / "validation_predictions.csv", index=False)
    print("REFIT " + winner["model"] + " " + str(selected_meta["best_epoch"]), flush=True)
    full_preprocessor = fit_preprocessor(features)
    full_matrix = transform(features, full_preprocessor)
    final, _, history = train(full_matrix, data.power.to_numpy(), flight_weights(data),
                              selected_meta["config"], selected_meta["best_epoch"])
    torch.save(final.state_dict(), out / "best_full_data.pt")
    full_meta = {**selected_meta, "preprocessor": full_preprocessor, "refit_rows": len(data),
                 "refit_flights": int(data.flight.nunique()), "validation_score": winner,
                 "feature_code_sha256": hashlib.sha256((ROOT / "features.py").read_bytes()).hexdigest()}
    (out / "best_full_data.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(out / "full_refit_history.csv", index=False)
    selection = dict(type="catboost" if chosen["neural_weight"] == 0 else "mlp" if chosen["neural_weight"] == 1 else "blend",
                     **chosen, selected_neural_model=winner["model"], validation_flights=len(valid_flights),
                     note="Selected on fixed validation flights; no independent test score.")
    (ROOT / "artifacts" / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print("COMPLETED " + json.dumps(selection), flush=True)


if __name__ == "__main__":
    main()
