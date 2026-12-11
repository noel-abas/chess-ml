"""Train a regularized logistic baseline on the saved longer-mate dataset."""

import argparse
import csv
from pathlib import Path

import numpy as np


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


def fit(points, labels, lambda_reg=0.1, positive_weight=0.5):
    # Give the two classes equal total weight because positive examples are rare.
    # Control how much each class contributes to the loss.
    weights = np.where(
        labels == 1,
        positive_weight / labels.sum(),
        (1 - positive_weight) / (1 - labels).sum()
    )

    penalty = np.full(points.shape[1], lambda_reg)
    penalty[0] = 0
    coefficients = np.zeros(points.shape[1])
    for _ in range(50):
        predicted = sigmoid(points @ coefficients)
        gradient = points.T @ (weights * (predicted - labels)) + penalty * coefficients
        curvature = weights * predicted * (1 - predicted)
        hessian = points.T @ (points * curvature[:, None]) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        coefficients -= step
        if np.linalg.norm(step) < 1e-8:
            return coefficients
    raise RuntimeError("Logistic fit did not converge.")


def average_precision(scores, labels):
    order = np.argsort(-scores)
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(labels) - 1]
    hits = np.cumsum(sorted_labels)[ends]
    return float(np.sum(np.diff(hits, prepend=0) * hits / (ends + 1)) / labels.sum())


def choose_threshold(scores, labels, budget):
    best = (0, 0)
    threshold = np.inf
    for candidate in np.unique(scores):
        alerts = scores >= candidate
        if alerts.mean() > budget:
            continue
        result = (int(labels[alerts].sum()), -int(alerts.sum()))
        if result > best:
            best, threshold = result, candidate
    return threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path,
                        default=Path("data/datasets/longer_mate_dataset_expanded.csv"))
    parser.add_argument("--alert-budget", type=float, default=0.05,
                        help="Maximum share of validation moves to flag (default 0.05).")

    parser.add_argument(
        "--lambda-reg",
        type=float,
        default=0.1,
        help="L2 regularization strength."
    )

    parser.add_argument(
        "--positive-weight",
        type=float,
        default=0.5,
        help="Total training weight assigned to positive examples."
    )

    args = parser.parse_args()

    if not 0 < args.positive_weight < 1:
        parser.error("--positive-weight must be between 0 and 1.")

    if not np.isfinite(args.lambda_reg) or args.lambda_reg <= 0:
        parser.error("--lambda-reg must be finite and positive.")

    if not 0 < args.alert_budget <= 1:
        parser.error("--alert-budget must be greater than zero and at most one.")
    with args.dataset.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        numeric = [key for key in reader.fieldnames
                   if key.startswith("feature_") and key != "feature_piece_type"]
        # Include negative examples and newly introduced mates in 2-5.
        rows = [
            row for row in reader
            if row["target_longer_mate"] == "0"
               or (
                       row["target_longer_mate"] == "1"
                       and 2 <= int(row["opponent_mate_in"]) <= 5
               )
        ]

    split_names = ("train", "validation", "test")
    splits = {name: np.array([row["split"] == name for row in rows]) for name in split_names}
    games = {name: {(row["batch"], row["game_number"]) for row, keep in zip(rows, mask) if keep}
             for name, mask in splits.items()}
    if sum(map(len, games.values())) != len(set().union(*games.values())):
        parser.error("A game appears in more than one split.")
    labels = np.array([int(row["target_longer_mate"]) for row in rows])
    if not all(set(labels[mask]) == {0, 1} for mask in splits.values()):
        parser.error("Each split must contain both positive and negative examples.")
    train = splits["train"]
    values = np.array([[float(row[key]) for key in numeric] for row in rows])
    scale = values[train].std(axis=0)
    values = (values - values[train].mean(axis=0)) / np.where(scale > 0, scale, 1)
    pieces = np.array([row["feature_piece_type"] for row in rows])
    points = np.column_stack([np.ones(len(rows)), values,
                              *(pieces == piece for piece in np.unique(pieces[train]))])

    coefficients = fit(
        points[train],
        labels[train],
        args.lambda_reg,
        args.positive_weight
    )

    scores = points @ coefficients

    checks = np.array([int(row["feature_opponent_check_replies"]) for row in rows])
    validation = splits["validation"]

    print(f"Validation alert budget: {args.alert_budget:.1%}")
    print(f"Regularization lambda: {args.lambda_reg}")
    print(f"Positive class weight: {args.positive_weight:.1%}")
    print(f"Negative class weight: {1 - args.positive_weight:.1%}")
    print()
    print("Method       Split       Moves  Positives  Caught  False alarms  Alerts     AP")

    for method, ranking in (("Logistic", scores), ("Checks only", checks)):
        threshold = choose_threshold(ranking[validation], labels[validation], args.alert_budget)

        for name in ("validation",):
            mask = splits[name]
            truth = labels[mask]
            alerts = ranking[mask] >= threshold
            tp = int(truth[alerts].sum())
            fp = int(alerts.sum()) - tp

            print(f"{method:12} {name:10} {len(truth):6} {truth.sum():10} {tp:7} {fp:13} "
                  f"{alerts.mean():7.1%} {average_precision(ranking[mask], truth):6.3f}")

if __name__ == "__main__":
    main()
