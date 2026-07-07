"""Small self-contained training and evaluation utilities for release checks."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path


def synthetic_dataset(seed: int = 42, n: int = 50, feature_dim: int = 16, num_classes: int = 5):
    rng = random.Random(seed)
    rows = []
    for idx in range(n):
        label = idx % num_classes
        features = [rng.gauss(0.0, 0.35) for _ in range(feature_dim)]
        features[label] += 1.8
        features[(label + 5) % feature_dim] += 0.8
        rows.append((features, label))
    return rows


def _softmax(logits: list[float]) -> list[float]:
    offset = max(logits)
    exps = [math.exp(v - offset) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


def _predict_one(weights: list[list[float]], bias: list[float], features: list[float]) -> tuple[int, list[float]]:
    logits = []
    for row, b in zip(weights, bias):
        logits.append(sum(w * x for w, x in zip(row, features)) + b)
    probs = _softmax(logits)
    pred = max(range(len(probs)), key=lambda i: probs[i])
    return pred, probs


def train_smoke(output_dir: Path, seed: int = 42, epochs: int = 12, lr: float = 0.18) -> dict:
    dataset = synthetic_dataset(seed=seed)
    feature_dim = len(dataset[0][0])
    num_classes = 5
    weights = [[0.0 for _ in range(feature_dim)] for _ in range(num_classes)]
    bias = [0.0 for _ in range(num_classes)]

    last_loss = 0.0
    for _ in range(epochs):
        for features, label in dataset:
            _, probs = _predict_one(weights, bias, features)
            last_loss = -math.log(max(probs[label], 1e-12))
            for cls in range(num_classes):
                grad = probs[cls] - (1.0 if cls == label else 0.0)
                for j, value in enumerate(features):
                    weights[cls][j] -= lr * grad * value
                bias[cls] -= lr * grad

    metrics, predictions = evaluate_model(weights, bias, dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "checkpoint.pt"
    payload = {
        "format": "neurocap_release_smoke_linear",
        "seed": seed,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "weights": weights,
        "bias": bias,
        "final_loss": last_loss,
        "metrics": metrics,
    }
    checkpoint.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_metrics(output_dir / "train_metrics.csv", metrics)
    write_predictions(output_dir / "train_predictions.csv", predictions)
    return {"checkpoint": str(checkpoint), **metrics}


def load_checkpoint(path: Path) -> tuple[list[list[float]], list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["weights"], payload["bias"]


def evaluate_smoke(checkpoint: Path, output_dir: Path, seed: int = 3407) -> dict:
    weights, bias = load_checkpoint(checkpoint)
    dataset = synthetic_dataset(seed=seed)
    metrics, predictions = evaluate_model(weights, bias, dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(output_dir / "metrics.csv", metrics)
    write_predictions(output_dir / "predictions.csv", predictions)
    return metrics


def evaluate_model(weights: list[list[float]], bias: list[float], dataset) -> tuple[dict, list[dict]]:
    num_classes = len(weights)
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    predictions = []
    for idx, (features, label) in enumerate(dataset):
        pred, probs = _predict_one(weights, bias, features)
        confusion[label][pred] += 1
        predictions.append(
            {
                "index": idx,
                "label": label,
                "pred": pred,
                "confidence": max(probs),
            }
        )
    correct = sum(confusion[i][i] for i in range(num_classes))
    total = sum(sum(row) for row in confusion)
    f1_values = []
    for cls in range(num_classes):
        tp = confusion[cls][cls]
        fp = sum(confusion[row][cls] for row in range(num_classes) if row != cls)
        fn = sum(confusion[cls][col] for col in range(num_classes) if col != cls)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values),
        "n": total,
    }, predictions


def write_metrics(path: Path, metrics: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


def write_predictions(path: Path, predictions: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "label", "pred", "confidence"])
        writer.writeheader()
        writer.writerows(predictions)
