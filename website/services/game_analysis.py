
"""Analyze historical chess games using trained ML inference."""

import time

import chess

from models.predict_mate import (
    load_model,
    predict_board_move
)

from website.services.pgn_import import filter_player_games


def get_player_result(result, color):
    """Convert PGN result into the selected player's result."""

    if result == "1/2-1/2":
        return "Draw"

    if result == "1-0":
        return "Win" if color == chess.WHITE else "Loss"

    if result == "0-1":
        return "Win" if color == chess.BLACK else "Loss"

    return "Unknown"


def analyze_game(game_record, username, model):
    """Replay one game and analyze the selected player's moves."""

    game = game_record["game"]

    username_key = username.casefold()

    if game_record["white"].casefold() == username_key:

        player_color = chess.WHITE
        opponent = game_record["black"]

    elif game_record["black"].casefold() == username_key:

        player_color = chess.BLACK
        opponent = game_record["white"]

    else:
        raise ValueError("Player not found in game.")

    board = game.board()

    moves = []
    alerts = []

    analyzed_count = 0
    highest_score = None

    for ply, move in enumerate(game.mainline_moves(), 1):

        san = board.san(move)

        move_number = board.fullmove_number
        move_color = board.turn

        move_record = {
            "ply": ply,
            "move_number": move_number,
            "san": san,
            "uci": move.uci(),
            "color": "White" if move_color else "Black",
            "fen_before": board.fen(),
            "is_player_move": move_color == player_color,
            "score": None,
            "flagged": False,
            "features": None
        }

        # Only analyze moves belonging to the selected player.
        if move_color == player_color:

            prediction = predict_board_move(
                board,
                move,
                model
            )

            score = prediction["score"]
            flagged = bool(prediction["prediction"])

            move_record.update({
                "score": score,
                "logit": prediction["logit"],
                "threshold": prediction["threshold"],
                "flagged": flagged,
                "features": prediction["features"]
            })

            analyzed_count += 1

            if highest_score is None or score > highest_score:
                highest_score = score

        board.push(move)

        move_record["fen_after"] = board.fen()

        moves.append(move_record)

        if move_record["flagged"]:
            alerts.append(move_record)

    return {
        "id": game_record["id"],
        "white": game_record["white"],
        "black": game_record["black"],
        "username": username,
        "opponent": opponent,
        "player_color": (
            "White" if player_color else "Black"
        ),
        "date": game_record["date"],
        "result": get_player_result(
            game_record["result"],
            player_color
        ),
        "pgn_result": game_record["result"],
        "opening": game_record["opening"],
        "site": game_record["site"],
        "initial_fen": game.board().fen(),
        "total_moves": len(moves),
        "analyzed_moves": analyzed_count,
        "alert_count": len(alerts),
        "alert_rate": (
            len(alerts) / analyzed_count
            if analyzed_count else 0
        ),
        "highest_score": highest_score,
        "moves": moves,
        "alerts": alerts
    }


def analyze_games(
    games,
    username,
    color="Both colors",
    progress_callback=None
):
    """Analyze a batch of games for a selected player."""

    start_time = time.perf_counter()

    model = load_model()

    selected_games = filter_player_games(
        games,
        username
    )

    if color == "White":
        selected_games = [
            game for game in selected_games
            if game["white"].casefold() == username.casefold()
        ]

    elif color == "Black":
        selected_games = [
            game for game in selected_games
            if game["black"].casefold() == username.casefold()
        ]

    results = []
    errors = []

    total = len(selected_games)

    for index, game in enumerate(selected_games, 1):

        try:
            result = analyze_game(
                game,
                username,
                model
            )

            results.append(result)

        except Exception as error:

            errors.append({
                "game_id": game["id"],
                "error": str(error)
            })

        if progress_callback:
            progress_callback(index, total)

    elapsed = time.perf_counter() - start_time

    return {
        "username": username,
        "games": results,
        "games_analyzed": len(results),
        "moves_analyzed": sum(
            game["analyzed_moves"]
            for game in results
        ),
        "total_alerts": sum(
            game["alert_count"]
            for game in results
        ),
        "errors": errors,
        "elapsed_seconds": elapsed
    }
