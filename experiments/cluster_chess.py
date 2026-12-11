"""Fit and compare K-means models on a chess feature CSV (requires NumPy)."""

import argparse
import csv
from collections import Counter

import numpy as np


CONTINUOUS = ("legal_moves_before", "total_material_remaining",
              "material_balance_calculated")
CATEGORICAL = ("game_phase", "piece_moved")
FLAGS = ("move_was_capture", "played_move_gave_check", "best_move_was_capture",
         "best_move_gave_check", "player_in_check_before")


def preprocess(rows, training, continuous, categorical):
    numeric = np.array([[float(row[key]) for key in continuous] for row in rows])
    if continuous:
        center = numeric[training].mean(axis=0)
        scale = numeric[training].std(axis=0)
        numeric = (numeric - center) / np.where(scale == 0, 1, scale)
    indicators = [
        [int(row[key] == level) for row in rows]
        for key in categorical
        for level in sorted({row[key] for row in rows})
    ]
    flags = [[int(row[key]) for row in rows] for key in FLAGS]
    return np.column_stack([numeric, *indicators, *flags])


def squared_distances(points, centers):
    return ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def fit(points, k, rng, starts=20):
    best_loss = np.inf
    best_centers = None
    for _ in range(starts):
        centers = [points[rng.integers(len(points))]]
        for _ in range(1, k):
            weights = squared_distances(points, np.array(centers)).min(axis=1)
            centers.append(points[rng.choice(len(points), p=weights / weights.sum())])
        centers = np.array(centers)
        previous = None
        for _ in range(300):
            distances = squared_distances(points, centers)
            labels = distances.argmin(axis=1)
            if np.array_equal(previous, labels):
                break
            previous = labels
            for index in range(k):
                members = points[labels == index]
                centers[index] = (members.mean(axis=0) if len(members)
                                  else points[rng.integers(len(points))])
        loss = squared_distances(points, centers).min(axis=1).sum()
        if loss < best_loss:
            best_loss, best_centers = loss, centers.copy()
    return best_centers, best_loss


def silhouette(distances, labels, k):
    means = np.column_stack([
        distances[:, labels == index].mean(axis=1) for index in range(k)
    ])
    index = np.arange(len(labels))
    sizes = np.bincount(labels)[labels]
    within = means[index, labels] * sizes / np.maximum(sizes - 1, 1)
    means[index, labels] = np.inf
    between = means.min(axis=1)
    denominator = np.maximum(within, between)
    scores = np.divide(between - within, denominator,
                       out=np.zeros(len(labels)), where=denominator > 0)
    return np.where(sizes > 1, scores, 0).mean()


def adjusted_rand(first, second, k):
    table = np.bincount(first * k + second, minlength=k * k).reshape(k, k)
    def pairs(counts):
        return np.sum(counts * (counts - 1) / 2)

    if len(first) < 2:
        return 1.0
    a, b = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = a * b / pairs(len(first))
    denominator = (a + b) / 2 - expected
    return (pairs(table) - expected) / denominator if denominator else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="feature_dataset.csv")
    parser.add_argument("--middlegame", action="store_true",
                        help="Cluster middlegame events using only piece type and move flags.")
    parser.add_argument("--reply-feature", action="store_true",
                        help="Also use reply_material_loss from extract_reply_features.py.")
    parser.add_argument("--output", help="Save the events and their cluster assignments as CSV.")
    args = parser.parse_args()
    with open(args.dataset, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        fields = reader.fieldnames
    continuous, categorical = CONTINUOUS, CATEGORICAL
    if args.middlegame:
        rows = [row for row in rows if row["game_phase"] == "middlegame"]
        continuous, categorical = (), ("piece_moved",)
    if args.reply_feature:
        if "reply_material_loss" not in (fields or ()):
            parser.error("--reply-feature requires a CSV from extract_reply_features.py.")
        continuous = (*continuous, "reply_material_loss")
    games = np.array([row["game_number"] for row in rows])
    unique_games = np.unique(games)
    if args.middlegame:
        print(f"Middlegame: {len(rows)} events from {len(unique_games)} games")
    rng = np.random.default_rng(42)
    subsets = [
        np.isin(games, rng.choice(unique_games, int(0.8 * len(unique_games)), replace=False))
        for _ in range(20)
    ]
    points = preprocess(rows, slice(None), continuous, categorical)
    distances = np.sqrt(squared_distances(points, points))
    results = []
    print("k  silhouette  inertia  median ARI  ARI 10th pct  sizes")
    for k in range(2, 9):
        centers, loss = fit(points, k, rng)
        labels = squared_distances(points, centers).argmin(axis=1)
        score = silhouette(distances, labels, k)
        stability = []
        for training in subsets:
            subset_points = preprocess(rows, training, continuous, categorical)
            sample_centers, _ = fit(subset_points[training], k, rng)
            held_out = ~training
            predicted = squared_distances(subset_points[held_out], sample_centers).argmin(axis=1)
            stability.append(adjusted_rand(labels[held_out], predicted, k))
        sizes = sorted(np.bincount(labels).tolist(), reverse=True)
        print(f"{k}  {score:10.3f}  {loss:7.1f}  {np.median(stability):10.3f}"
              f"  {np.quantile(stability, 0.1):12.3f}  {sizes}")
        results.append((score, k, labels))

    _, k, labels = max(results, key=lambda result: result[0])
    print(f"\nHighest silhouette at k={k}. Profiles in descending cluster size:")
    ordered_clusters = Counter(labels).most_common()
    cluster_numbers = {label: number for number, (label, _) in enumerate(ordered_clusters, 1)}
    for number, (label, size) in enumerate(ordered_clusters, 1):
        group = [row for row, assigned in zip(rows, labels) if assigned == label]
        print(f"Cluster {number} (n={size})")
        for key in categorical:
            print(f"  {key}: {dict(Counter(row[key] for row in group).most_common())}")
        for key in (*continuous, *FLAGS):
            print(f"  {key}: {np.mean([float(row[key]) for row in group]):.2f}")
        mate = sum(any(abs(float(row[key])) >= 990 for key in
                       ("best_move_evaluation", "actual_move_evaluation")) for row in group)
        print(f"  mate-score rows: {mate}")
        reasons = Counter(reason for row in group for reason in row["event_reason"].split("|"))
        print(f"  event reason flags: {dict(reasons.most_common())}")

    if args.output:
        try:
            with open(args.output, "x", newline="", encoding="utf-8") as destination:
                writer = csv.DictWriter(destination, fieldnames=["cluster", *fields])
                writer.writeheader()
                for row, label in zip(rows, labels):
                    writer.writerow({**row, "cluster": cluster_numbers[label]})
        except FileExistsError:
            parser.error(f"{args.output} already exists. Choose a new output filename.")
        print(f"Saved {len(rows)} cluster assignments to {args.output}")


if __name__ == "__main__":
    main()
