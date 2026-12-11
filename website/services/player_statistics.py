
"""Aggregate game predictions into player statistics."""

from collections import defaultdict
from collections import Counter


def alert_rate(alerts, moves):
    """Calculate the fraction of analyzed moves flagged."""

    return alerts / moves if moves else 0.0


def game_phase(move_number):
    """Approximate game phase using move number."""

    if move_number <= 10:
        return "Opening"

    if move_number <= 30:
        return "Middlegame"

    return "Endgame"


def summarize_player(analysis):
    """Generate overall player performance statistics."""

    games = analysis["games"]

    moves = analysis["moves_analyzed"]
    alerts = analysis["total_alerts"]

    outcomes = Counter(
        game["result"] for game in games
    )

    games_with_alerts = sum(
        game["alert_count"] > 0
        for game in games
    )

    return {
        "username": analysis["username"],
        "games_analyzed": len(games),
        "moves_analyzed": moves,
        "total_alerts": alerts,
        "unflagged_moves": moves - alerts,
        "alert_rate": alert_rate(alerts, moves),
        "games_with_alerts": games_with_alerts,
        "games_without_alerts": (
            len(games) - games_with_alerts
        ),
        "average_alerts_per_game": (
            alerts / len(games) if games else 0
        ),
        "wins": outcomes["Win"],
        "losses": outcomes["Loss"],
        "draws": outcomes["Draw"],
        "unknown_results": outcomes["Unknown"],
        "elapsed_seconds": analysis["elapsed_seconds"]
    }


def group_move_statistics(analysis, grouping):
    """Aggregate analyzed moves by a selected characteristic."""

    groups = defaultdict(
        lambda: {"moves": 0, "alerts": 0}
    )

    for game in analysis["games"]:

        for move in game["moves"]:

            if not move["is_player_move"]:
                continue

            if move["score"] is None:
                continue

            group = grouping(game, move)

            groups[group]["moves"] += 1

            if move["flagged"]:
                groups[group]["alerts"] += 1

    return [
        {
            "category": category,
            "moves": values["moves"],
            "alerts": values["alerts"],
            "alert_rate": alert_rate(
                values["alerts"],
                values["moves"]
            )
        }
        for category, values in groups.items()
    ]


def statistics_by_piece(analysis):
    """Compare alert rates across moved piece types."""

    results = group_move_statistics(
        analysis,
        lambda game, move:
            move["features"]["feature_piece_type"].title()
    )

    return sorted(
        results,
        key=lambda row: row["alert_rate"],
        reverse=True
    )


def statistics_by_color(analysis):
    """Compare performance as White and Black."""

    return group_move_statistics(
        analysis,
        lambda game, move: game["player_color"]
    )


def statistics_by_phase(analysis):
    """Compare alert rates across approximate game phases."""

    results = group_move_statistics(
        analysis,
        lambda game, move:
            game_phase(move["move_number"])
    )

    order = {
        "Opening": 0,
        "Middlegame": 1,
        "Endgame": 2
    }

    return sorted(
        results,
        key=lambda row: order[row["category"]]
    )


def statistics_by_result(analysis):
    """Compare alert rates across game outcomes."""

    return group_move_statistics(
        analysis,
        lambda game, move: game["result"]
    )


def statistics_over_time(analysis):
    """Calculate monthly mating risk alert rates."""

    def month_group(game, move):
        date = game["date"]

        parts = date.split(".")

        if (
            len(parts) >= 2
            and parts[0].isdigit()
            and parts[1].isdigit()
            and 1 <= int(parts[1]) <= 12
        ):
            return f"{parts[0]}-{parts[1].zfill(2)}"

        return "Unknown"

    results = group_move_statistics(
        analysis,
        month_group
    )

    return sorted(
        results,
        key=lambda row: row["category"]
    )


def critical_moments(analysis):
    """Collect and rank all flagged moves."""

    moments = []

    for game in analysis["games"]:

        for move in game["alerts"]:

            moments.append({
                "game_id": game["id"],
                "opponent": game["opponent"],
                "date": game["date"],
                "result": game["result"],
                "player_color": game["player_color"],
                "ply": move["ply"],
                "move_number": move["move_number"],
                "san": move["san"],
                "score": move["score"],
                "piece": move["features"][
                    "feature_piece_type"
                ],
                "fen_before": move["fen_before"],
                "fen_after": move["fen_after"],
                "features": move["features"]
            })

    return sorted(
        moments,
        key=lambda moment: moment["score"],
        reverse=True
    )


def build_player_statistics(analysis):
    """Generate all statistics needed by the website."""

    return {
        "summary": summarize_player(analysis),
        "by_piece": statistics_by_piece(analysis),
        "by_color": statistics_by_color(analysis),
        "by_phase": statistics_by_phase(analysis),
        "by_result": statistics_by_result(analysis),
        "over_time": statistics_over_time(analysis),
        "critical_moments": critical_moments(analysis)
    }
