import hashlib
from urllib.parse import urlsplit

import chess
import chess.pgn


def read_games(path):
    """Read chess games from a PGN file."""
    with path.open(encoding="utf-8-sig") as source:
        while (game := chess.pgn.read_game(source)) is not None:
            if game.errors:
                raise ValueError(
                    f"Invalid game in {path}: {game.errors[0]}"
                )
            yield game


def game_keys(game):
    """Generate identifiers to detect duplicate games."""
    players = [
        game.headers.get(color, "").strip().casefold()
        for color in ("White", "Black")
    ]

    moves = [move.uci() for move in game.mainline_moves()]
    content = " ".join([*players, game.board().fen(), *moves])

    keys = {hashlib.sha256(content.encode()).hexdigest()}

    for header in ("Link", "Site"):
        url = urlsplit(game.headers.get(header, ""))

        if url.scheme in {"http", "https"} and url.hostname and url.path.strip("/"):
            keys.add((
                url.hostname.removeprefix("www."),
                url.path.rstrip("/")
            ))

    return keys


def mating_replies(board):
    """Return legal moves that immediately result in checkmate."""
    mates = []

    for move in list(board.legal_moves):
        if not board.gives_check(move):
            continue

        san = board.san(move)

        if san.endswith("#"):
            mates.append(san)

    return mates