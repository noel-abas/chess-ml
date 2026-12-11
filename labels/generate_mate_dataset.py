"""Generate board features and Stockfish labels for longer forced mates."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import chess.engine

from label_utils import game_keys, read_games, mating_replies


BATCHES = (
    ("original", "train", "data/games/games.pgn"),
    ("fresh", "validation", "data/games/fresh_analyzed.pgn"),
    ("third", "test", "data/games/third_analyzed.pgn"),
)
FEATURE_COLUMNS = (
    "feature_move_number", "feature_piece_type", "feature_is_capture",
    "feature_gives_check", "feature_king_rank", "feature_king_moved",
    "feature_king_adjacent_enemy_attacks_before", "feature_king_adjacent_enemy_attacks_after",
    "feature_king_adjacent_friendly_pieces_after", "feature_king_adjacent_empty_after",
    "feature_opponent_check_replies", "feature_opponent_capture_replies",
    "feature_opponent_legal_replies",
)
FIELDS = (
    "batch", "split", "game_number", "player_color", "move_played", "fen_before",
    *FEATURE_COLUMNS, "label_status", "target_longer_mate", "opponent_mate_in",
    "engine", "search_depth", "confirmation_depth",
)


def king_zone(board, player):
    king = board.king(player)
    neighbors = chess.SquareSet(chess.BB_KING_ATTACKS[king])
    attacked = sum(board.is_attacked_by(not player, square) for square in neighbors)
    friendly = len(neighbors & chess.SquareSet(board.occupied_co[player]))
    empty = len(neighbors & ~chess.SquareSet(board.occupied))
    return chess.square_rank(king) if player else 7 - chess.square_rank(king), attacked, friendly, empty


def move_features(before, move, after):
    player = before.turn
    piece = before.piece_type_at(move.from_square)
    _, attacked_before, _, _ = king_zone(before, player)
    rank, attacked_after, friendly, empty = king_zone(after, player)
    replies = list(after.legal_moves)
    values = (
        before.fullmove_number, chess.piece_name(piece), int(before.is_capture(move)),
        int(after.is_check()), rank + 1, int(piece == chess.KING), attacked_before,
        attacked_after, friendly, empty, sum(after.gives_check(reply) for reply in replies),
        sum(after.is_capture(reply) for reply in replies), len(replies),
    )
    return dict(zip(FEATURE_COLUMNS, values))


def mate_score(engine, board, opponent, depth):
    return engine.analyse(board, chess.engine.Limit(depth=depth))["score"].pov(opponent).mate()


def classify(engine, before, after, depth, confirmation):
    if after.is_game_over():
        return "game_over", 0, ""
    if mating_replies(after):
        return "immediate_mate", "", 1
    opponent = after.turn
    mate = mate_score(engine, after, opponent, depth)
    if mate is None or mate <= 0:
        return "no_opponent_mate_found", 0, ""
    confirmed = mate_score(engine, after, opponent, confirmation)
    if confirmed is None or confirmed < 2:
        return "unconfirmed_mate", "", ""

    # Exclude mating distances outside the project's scope.
    if confirmed > 5:
        return "mate_outside_scope", "", confirmed

    already = mate_score(engine, before, opponent, confirmation)
    if already is not None and already > 0:
        return "already_forced_mate", "", confirmed
    return "longer_mate_after_move", 1, confirmed


def select_games(project, player, limit):
    selected = []
    seen = set()
    for batch, split, relative in BATCHES:
        count = 0
        for number, game in enumerate(read_games(project / relative), 1):
            players = [game.headers.get(color, "").casefold() for color in ("White", "Black")]
            if player.casefold() not in players:
                continue
            keys = game_keys(game)
            if keys & seen:
                raise ValueError(f"Duplicate game across inputs: {relative}, game {number}")
            seen.update(keys)
            selected.append((batch, split, number, game, players[0] == player.casefold()))
            count += 1
            if count == limit:
                break
        if not count:
            raise ValueError(f"No games found for {player} in {relative}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--player", default="Professor_Jelly")
    parser.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--confirmation-depth", type=int, default=18)
    parser.add_argument("--limit-per-batch", type=int, help="Use a small subset to test the generator.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.depth <= args.confirmation_depth:
        parser.error("Use a positive search depth and at least that depth for confirmation.")
    if args.limit_per_batch is not None and args.limit_per_batch < 1:
        parser.error("--limit-per-batch must be positive.")
    if args.output.exists():
        parser.error("Choose a new output file.")

    games = select_games(args.project_dir, args.player, args.limit_per_batch)
    counts = Counter()
    with TemporaryDirectory(dir=args.output.parent) as staging:
        pending = Path(staging) / "dataset.csv"
        with pending.open("x", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=FIELDS)
            writer.writeheader()
            with chess.engine.SimpleEngine.popen_uci(args.stockfish) as engine:
                for index, (batch, split, number, game, color) in enumerate(games, 1):
                    board = game.board()
                    for move in game.mainline_moves():
                        if board.turn != color:
                            board.push(move)
                            continue
                        before = board.copy()
                        san = before.san(move)
                        board.push(move)
                        status, target, distance = classify(
                            engine, before, board, args.depth, args.confirmation_depth
                        )
                        writer.writerow({
                            "batch": batch, "split": split, "game_number": number,
                            "player_color": "White" if color else "Black", "move_played": san,
                            "fen_before": before.fen(), **move_features(before, move, board),
                            "label_status": status, "target_longer_mate": target,
                            "opponent_mate_in": distance, "engine": engine.id["name"],
                            "search_depth": args.depth, "confirmation_depth": args.confirmation_depth,
                        })
                        counts[split, status] += 1
                    if index % 25 == 0 or index == len(games):
                        print(f"Analyzed {index}/{len(games)} games", flush=True)
        args.output.hardlink_to(pending)
    for _, split, _ in BATCHES:
        print(f"{split}: {dict((status, count) for (group, status), count in counts.items() if group == split)}")
    print(f"Saved {sum(counts.values())} moves to {args.output}")


if __name__ == "__main__":
    main()
