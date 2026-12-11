
"""Import PGN files and identify players and unique games."""

import io
import hashlib
from collections import Counter

import chess.pgn


def game_identifier(game):
    """Generate a unique identifier for duplicate detection."""

    parts = [
        game.headers.get("White", "").casefold(),
        game.headers.get("Black", "").casefold(),
        game.board().fen(),
        " ".join(move.uci() for move in game.mainline_moves())
    ]

    return hashlib.sha256(
        "|".join(parts).encode("utf-8")
    ).hexdigest()


def import_pgn_files(files):
    """Read games from one or multiple uploaded PGN files."""

    games = []
    seen = set()
    errors = []

    duplicates = 0

    for filename, content in files:

        text = content.decode("utf-8-sig", errors="replace")
        source = io.StringIO(text)

        while True:

            try:
                game = chess.pgn.read_game(source)

            except Exception as error:
                errors.append(f"{filename}: {error}")
                break

            if game is None:
                break

            if game.errors:
                errors.append(f"{filename}: Invalid game")
                continue

            if not game.board().is_valid():
                errors.append(f"{filename}: Invalid starting position")
                continue

            if not any(game.mainline_moves()):
                continue

            if game.headers.get("Variant", "Standard") not in {
                "Standard", "Chess", "Normal"
            }:
                errors.append(f"{filename}: Unsupported variant")
                continue

            identifier = game_identifier(game)

            if identifier in seen:
                duplicates += 1
                continue

            seen.add(identifier)

            games.append({
                "id": identifier,
                "filename": filename,
                "game": game,
                "white": game.headers.get("White", "Unknown"),
                "black": game.headers.get("Black", "Unknown"),
                "date": game.headers.get("Date", "Unknown"),
                "result": game.headers.get("Result", "*"),
                "event": game.headers.get("Event", ""),
                "site": game.headers.get("Site", ""),
                "opening": game.headers.get("Opening", "")
            })

    return {
        "games": games,
        "duplicates": duplicates,
        "errors": errors
    }


def get_players(games):
    """Identify players and count their imported games."""

    counts = Counter()
    names = {}

    for game in games:

        for name in {game["white"], game["black"]}:

            key = name.casefold()

            if key in {"unknown", "?", ""}:
                continue

            names.setdefault(key, name)
            counts[key] += 1

    return [
        {
            "username": names[key],
            "games": count
        }
        for key, count in counts.most_common()
    ]


def filter_player_games(games, username):
    """Return games containing the selected player."""

    username = username.casefold()

    return [
        game for game in games
        if username in {
            game["white"].casefold(),
            game["black"].casefold()
        }
    ]
