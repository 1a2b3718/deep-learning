"""Portable CPU MLP and train-fitted numeric/category preprocessing."""
import numpy as np
import torch
from torch import nn


def fit_preprocessor(features):
    numeric = list(features.select_dtypes(include="number").columns)
    categories = {c: sorted(features[c].astype(str).unique().tolist())
                  for c in features.columns if c not in numeric}
    values = features[numeric].to_numpy(dtype=np.float32)
    lower, upper = np.quantile(values, [.001, .999], axis=0)
    clipped = np.clip(values, lower, upper)
    mean, std = clipped.mean(axis=0), clipped.std(axis=0)
    std[std < 1e-6] = 1
    return dict(numeric=numeric, categories=categories, lower=lower.tolist(),
                upper=upper.tolist(), mean=mean.tolist(), std=std.tolist())


def transform(features, state):
    values = features[state["numeric"]].to_numpy(dtype=np.float32)
    values = (np.clip(values, state["lower"], state["upper"]) - state["mean"]) / state["std"]
    parts = [values]
    for col, levels in state["categories"].items():
        current = features[col].astype(str).to_numpy()
        parts.append(np.column_stack([current == level for level in levels]))
    return np.concatenate(parts, axis=1).astype(np.float32)


def make_network(input_dim, hidden):
    layers = []
    for width in hidden:
        layers += [nn.Linear(input_dim, width), nn.ReLU()]
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, 1))


@torch.inference_mode()
def infer(model, matrix, batch_size=16384):
    model.eval()
    outputs = [model(torch.from_numpy(matrix[i:i + batch_size])).squeeze(1).numpy()
               for i in range(0, len(matrix), batch_size)]
    return np.maximum(0, np.concatenate(outputs) * 300.0) if outputs else np.empty(0)


def load_neural(model_path, metadata):
    model = make_network(metadata["input_dim"], metadata["config"]["hidden"])
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model.eval()
