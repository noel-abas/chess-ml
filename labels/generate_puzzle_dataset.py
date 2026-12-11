"""Generate supervised learning examples from mating puzzles."""

import argparse
import csv
import random

from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import chess
import chess.engine

from features.mate_features import FEATURE_COLUMNS, move_features


FIELDS = (
    "puzzle_id",
    "source_game",
    "batch",
    "split",
    "game_number",
    "player_color",
    "move_played",
    "fen_before",
    *FEATURE_COLUMNS,
    "label_status",
    "target_longer_mate",
    "opponent_mate_in",
    "engine",
    "search_depth",
    "confirmation_depth",
)


def mate_score(engine, board, player, depth):
    analysis = engine.analyse(
        board,
        chess.engine.Limit(depth=depth)
    )

    return analysis["score"].pov(player).mate()


def source_game_id(url):
    parts = urlsplit(url).path.strip("/").split("/")

    if parts[0] == "game":
        return parts[1][:8]

    return parts[0][:8]


def make_row(
    puzzle,
    before,
    move,
    target,
    distance,
    status,
    engine,
    args
):
    after = before.copy()
    after.push(move)

    return {
        "puzzle_id": puzzle["PuzzleId"],
        "source_game": source_game_id(puzzle["GameUrl"]),
        "batch": "lichess_puzzles",
        "split": "train",
        "game_number": source_game_id(puzzle["GameUrl"]),
        "player_color": "White" if before.turn else "Black",
        "move_played": before.san(move),
        "fen_before": before.fen(),
        **move_features(before, move, after),
        "label_status": status,
        "target_longer_mate": target,
        "opponent_mate_in": distance,
        "engine": engine.id["name"],
        "search_depth": args.depth,
        "confirmation_depth": args.confirmation_depth,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/puzzles/mate_puzzles_sample.csv")
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--stockfish",
        default="/opt/homebrew/bin/stockfish"
    )

    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--confirmation-depth", type=int, default=18)
    parser.add_argument("--negatives", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output file already exists.")

    if args.negatives < 1:
        parser.error("--negatives must be positive.")

    if not 1 <= args.depth <= args.confirmation_depth:
        parser.error("Invalid search depths.")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    rng = random.Random(args.seed)
    counts = Counter()

    with args.input.open(newline="", encoding="utf-8") as source:
        puzzles = list(csv.DictReader(source))

    rng.shuffle(puzzles)

    if args.limit is not None:
        puzzles = puzzles[:args.limit]

    seen_games = set()
    seen_positions = set()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", newline="", encoding="utf-8") as destination:

        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()

        with chess.engine.SimpleEngine.popen_uci(args.stockfish) as engine:

            for index, puzzle in enumerate(puzzles, 1):

                counts["processed"] += 1

                game_id = source_game_id(puzzle["GameUrl"])

                before = chess.Board(puzzle["FEN"])
                position_key = " ".join(before.fen().split()[:4])

                if (
                    game_id in seen_games
                    or position_key in seen_positions
                ):
                    counts["duplicates"] += 1
                    continue

                actual_move = chess.Move.from_uci(
                    puzzle["Moves"].split()[0]
                )

                if actual_move not in before.legal_moves:
                    counts["illegal_move"] += 1
                    continue

                opponent = not before.turn

                after = before.copy()
                after.push(actual_move)

                # Confirm that the actual move allows mate in 2-5.
                mate = mate_score(
                    engine, after, opponent,
                    args.confirmation_depth
                )

                if mate is None or not 2 <= mate <= 5:
                    counts["mate_not_confirmed"] += 1
                    continue

                # Reject positions where mate was already forced.
                already = mate_score(
                    engine, before, opponent,
                    args.confirmation_depth
                )

                if already is not None and already > 0:
                    counts["already_forced_mate"] += 1
                    continue

                # Find alternative moves that avoid forced mate.
                alternatives = [
                    move for move in before.legal_moves
                    if move != actual_move
                ]

                rng.shuffle(alternatives)

                safe_moves = []

                for alternative in alternatives:

                    alternative_board = before.copy()
                    alternative_board.push(alternative)

                    result = mate_score(
                        engine,
                        alternative_board,
                        opponent,
                        args.depth
                    )

                    if result is not None and result > 0:
                        continue

                    confirmed = mate_score(
                        engine,
                        alternative_board,
                        opponent,
                        args.confirmation_depth
                    )

                    if confirmed is None or confirmed <= 0:
                        safe_moves.append(alternative)

                    if len(safe_moves) >= args.negatives:
                        break

                if not safe_moves:
                    counts["no_safe_alternative_found"] += 1
                    continue

                # Positive training example.
                writer.writerow(
                    make_row(
                        puzzle, before, actual_move,
                        1, mate,
                        "longer_mate_after_move",
                        engine, args
                    )
                )

                counts["positive"] += 1

                # Negative training examples.
                for alternative in safe_moves:
                    writer.writerow(
                        make_row(
                            puzzle, before, alternative,
                            0, "",
                            "no_opponent_mate_found",
                            engine, args
                        )
                    )

                    counts["negative"] += 1

                seen_games.add(game_id)
                seen_positions.add(position_key)

                destination.flush()

                print(
                    f"Puzzle {index}/{len(puzzles)} | "
                    f"Positives: {counts['positive']} | "
                    f"Negatives: {counts['negative']}",
                    flush=True
                )

    print("\nDATASET SUMMARY")

    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")

    print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()