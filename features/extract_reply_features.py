"""Measure material lost to Stockfish's reply in non-mate candidate events."""

import argparse
import csv
from pathlib import Path

import chess
import chess.engine


FEATURE = "reply_material_loss"
VALUES = dict(zip(chess.PIECE_TYPES, (1, 3, 3, 5, 9, 0)))
FIELDS = (
    "reply_search_depth", "opponent_reply", "player_response",
    "opponent_reply_material_cost", "actual_line_material_balance",
    "recommended_line_material_balance", FEATURE,
)


def material(board, player):
    return sum(
        value * (len(board.pieces(piece, player)) - len(board.pieces(piece, not player)))
        for piece, value in VALUES.items()
    )


def reply_line(engine, board, move, depth):
    position = board.copy()
    position.push(move)
    if position.is_game_over():
        return position, []
    info = engine.analyse(position, chess.engine.Limit(depth=depth))
    return position, info["pv"][:2]


def extract(row, engine, depth):
    board = chess.Board(row["fen_before"])
    player = board.turn
    actual, line = reply_line(engine, board, board.parse_san(row["move_played"]), depth)
    if actual.fen() != chess.Board(row["fen_after"]).fen():
        raise ValueError(f"Played move does not match FEN in game {row['game_number']}, "
                         f"move {row['move_number']}")
    best, best_line = reply_line(
        engine, board, board.parse_san(row["stockfish_best_move"]), depth
    )
    reply = response = ""
    reply_cost = 0
    if line:
        reply = actual.san(line[0])
        before_reply = material(actual, player)
        actual.push(line[0])
        reply_cost = before_reply - material(actual, player)
    if len(line) == 2:
        response = actual.san(line[1])
        actual.push(line[1])
    for move in best_line:
        best.push(move)
    actual_balance = material(actual, player)
    best_balance = material(best, player)
    # Count only reply losses that survive the player's response, leave the
    # player down material relative to the starting balance, and were avoidable.
    loss = max(0, min(reply_cost, material(board, player) - actual_balance,
                      best_balance - actual_balance))
    return dict(zip(FIELDS, (depth, reply, response, reply_cost,
                             actual_balance, best_balance, loss)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default="feature_dataset.csv")
    parser.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("reply_features.csv"))
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("--depth must be positive.")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output filename.")
    with open(args.dataset, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [field for field in reader.fieldnames or () if field != "cluster"]
        rows = [{field: row[field] for field in fields} for row in reader
                if all(abs(float(row[key])) < 990 for key in
                       ("best_move_evaluation", "actual_move_evaluation"))]
    if not rows:
        parser.error("No non-mate candidate events found.")
    with chess.engine.SimpleEngine.popen_uci(args.stockfish) as engine:
        print(f"{engine.id['name']} · depth {args.depth} · {len(rows)} positions", flush=True)
        for count, row in enumerate(rows, 1):
            row.update(extract(row, engine, args.depth))
            if count % 100 == 0:
                print(f"Analyzed {count}/{len(rows)} positions", flush=True)
    with args.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[*fields, *FIELDS])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} positions to {args.output}")


if __name__ == "__main__":
    main()
