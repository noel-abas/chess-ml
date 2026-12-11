
"""Predict mating risk using a previously trained model."""

from pathlib import Path
from functools import lru_cache

import numpy as np
import chess

from features.mate_features import move_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "outputs/mate_model_combined.npz"


@lru_cache(maxsize=4)
def load_model(model_path=DEFAULT_MODEL):
    """Load and cache trained model parameters."""

    with np.load(model_path) as model:
        return {
            key: model[key]
            for key in model.files
        }


def predict_board_move(before, move, model):
    """Predict mating risk for a board and legal move."""

    if move not in before.legal_moves:
        raise ValueError("Illegal chess move.")

    after = before.copy()
    after.push(move)

    features = move_features(before, move, after)

    numeric = np.array([
        float(features[key])
        for key in model["numeric_features"]
    ])

    numeric = (
        numeric - model["mean"]
    ) / model["scale"]

    piece_encoding = [
        int(features["feature_piece_type"] == piece)
        for piece in model["piece_categories"]
    ]

    points = np.array([
        1.0,
        *numeric,
        *piece_encoding
    ])

    logit = float(points @ model["coefficients"])

    score = float(
        1 / (1 + np.exp(-np.clip(logit, -40, 40)))
    )

    threshold = float(model["threshold"].item())

    return {
        "score": score,
        "logit": logit,
        "threshold": threshold,
        "prediction": int(logit >= threshold - 1e-10),
        "features": features,
        "fen_after": after.fen()
    }


def predict_mate(
    fen,
    move_san,
    model_path=DEFAULT_MODEL
):
    """Predict mating risk from FEN and SAN notation."""

    model = load_model(Path(model_path).resolve())

    before = chess.Board(fen)
    move = before.parse_san(move_san)

    return predict_board_move(
        before,
        move,
        model
    )
