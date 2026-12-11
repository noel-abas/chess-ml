
"""Individual game replay and ML mating risk analysis."""

import numpy as np
import pandas as pd
import streamlit as st

from website.components.chessboard import render_chessboard
from website.components.navigation import navigate


def move_notation(move):

    separator = (
        "." if move["color"] == "White" else "..."
    )

    return (
        f"{move['move_number']}{separator} {move['san']}"
    )


def render():

    st.title("Game Analysis")

    analysis = st.session_state.get("analysis")

    if not analysis:

        st.info("Import and analyze your chess games first.")

        if st.button("Import Games"):

            navigate("Import Games")
            st.rerun()

        return

    games = analysis["games"]

    if not games:

        st.warning("No analyzed games available.")
        return

    games_by_id = {
        game["id"]: game for game in games
    }

    game_ids = list(games_by_id)

    selected_id = st.session_state.get(
        "selected_game",
        game_ids[0]
    )

    if selected_id not in games_by_id:
        selected_id = game_ids[0]

    def game_label(game_id):

        game = games_by_id[game_id]

        return (
            f"{game['date']} | "
            f"vs. {game['opponent']} | "
            f"{game['result']} | "
            f"{game['alert_count']} alerts"
        )

    game_id = st.selectbox(
        "Select game",
        game_ids,
        index=game_ids.index(selected_id),
        format_func=game_label,
        key=f"game_selector_{selected_id}"
    )

    if game_id != selected_id:

        st.session_state["selected_game"] = game_id
        st.session_state["selected_ply"] = 0
        st.rerun()

    st.session_state["selected_game"] = game_id

    game = games_by_id[game_id]

    moves = game["moves"]

    total_plies = len(moves)

    ply = st.session_state.get("selected_ply", 0)

    ply = max(0, min(ply, total_plies))

    st.session_state["selected_ply"] = ply

    st.subheader(
        f"{game['white']} vs. {game['black']}"
    )

    st.caption(
        f"{game['date']} | "
        f"Playing {game['player_color']} | "
        f"{game['result']}"
    )

    a, b, c = st.columns(3)

    a.metric("Moves analyzed", game["analyzed_moves"])
    b.metric("Mating risk alerts", game["alert_count"])
    c.metric("Alert rate", f"{game['alert_rate']:.2%}")

    st.divider()

    left, right = st.columns([1.1, 1])

    with left:

        if ply == 0:

            fen = game["initial_fen"]
            last_move = None

            st.subheader("Starting position")

        else:

            current = moves[ply - 1]

            fen = current["fen_after"]
            last_move = current["uci"]

            st.subheader(move_notation(current))

        render_chessboard(
            fen,
            player_color=game["player_color"],
            last_move=last_move
        )

        def change_ply(new_ply):

            st.session_state["selected_ply"] = (
                max(0, min(new_ply, total_plies))
            )

            st.rerun()

        a, b, c, d = st.columns(4)

        if a.button(
            "First",
            disabled=ply == 0
        ):
            change_ply(0)

        if b.button(
            "Previous",
            disabled=ply == 0
        ):
            change_ply(ply - 1)

        if c.button(
            "Next",
            disabled=ply == total_plies
        ):
            change_ply(ply + 1)

        if d.button(
            "Last",
            disabled=ply == total_plies
        ):
            change_ply(total_plies)

        position = st.slider(
            "Game position",
            min_value=0,
            max_value=total_plies,
            value=ply,
            key=f"position_{game_id}_{ply}"
        )

        if position != ply:
            change_ply(position)

        alert_plies = [
            move["ply"] for move in game["alerts"]
        ]

        previous_alerts = [
            value for value in alert_plies
            if value < ply
        ]

        next_alerts = [
            value for value in alert_plies
            if value > ply
        ]

        a, b = st.columns(2)

        if a.button(
            "Previous Alert",
            disabled=not previous_alerts,
            use_container_width=True
        ):
            change_ply(max(previous_alerts))

        if b.button(
            "Next Alert",
            disabled=not next_alerts,
            use_container_width=True
        ):
            change_ply(min(next_alerts))

    with right:

        st.subheader("Mating Risk Analysis")

        if ply == 0:

            st.info(
                "Navigate through the game to examine "
                "the player's moves."
            )

        else:

            current = moves[ply - 1]

            if not current["is_player_move"]:

                st.info(
                    "This is the opponent's move. "
                    "Only the selected player's moves "
                    "are analyzed."
                )

            elif current["score"] is not None:

                score = current["score"]

                st.metric(
                    "Mating risk score",
                    f"{score:.4f}"
                )

                st.progress(score)

                if current["flagged"]:

                    st.warning(
                        "Potential mating vulnerability"
                    )

                    st.write(
                        "The model identified characteristics "
                        "associated with moves that introduce "
                        "opponent forced mates in 2–5 moves."
                    )

                else:

                    st.success("Move not flagged")

                    st.write(
                        "The model did not flag this move "
                        "as a potential mating vulnerability."
                    )

                st.caption(
                    "The model estimates mating risk. "
                    "It does not confirm a forced mate."
                )

                features = current["features"]

                st.divider()

                st.subheader("Position Characteristics")

                a, b = st.columns(2)

                a.metric(
                    "Opponent checks",
                    features[
                        "feature_opponent_check_replies"
                    ]
                )

                b.metric(
                    "Opponent captures",
                    features[
                        "feature_opponent_capture_replies"
                    ]
                )

                c, d = st.columns(2)

                c.metric(
                    "Attacked king neighbors",
                    features[
                        "feature_king_adjacent_enemy_attacks_after"
                    ]
                )

                d.metric(
                    "Opponent legal moves",
                    features[
                        "feature_opponent_legal_replies"
                    ]
                )

                with st.expander("View position before move"):

                    render_chessboard(
                        current["fen_before"],
                        player_color=game["player_color"],
                        size=350
                    )

                with st.expander("View technical details"):

                    threshold = (
                        1 / (
                            1 + np.exp(
                                -current["threshold"]
                            )
                        )
                    )

                    st.write(
                        f"Decision threshold: "
                        f"{threshold:.4f}"
                    )

                    st.write(
                        f"Model logit: "
                        f"{current['logit']:.4f}"
                    )

                    st.table([
                        {
                            "Feature": name.removeprefix(
                                "feature_"
                            ).replace("_", " ").title(),

                            "Value": str(value)
                        }
                        for name, value in features.items()
                    ])

    st.divider()

    st.subheader("Mating Risk Throughout the Game")

    player_moves = [
        move for move in moves
        if move["score"] is not None
    ]

    if player_moves:

        threshold = (
            1 / (
                1 + np.exp(
                    -player_moves[0]["threshold"]
                )
            )
        )

        frame = pd.DataFrame([
            {
                "Move": move["move_number"],
                "Risk score": move["score"],
                "Alert threshold": threshold
            }
            for move in player_moves
        ])

        st.line_chart(
            frame,
            x="Move",
            y=["Risk score", "Alert threshold"],
            color=["#5787b5", "#cf6262"]
        )

    st.divider()

    st.subheader("Game Move List")

    move_rows = []

    for move in moves:

        move_rows.append({
            "Move": move_notation(move),
            "Player": (
                game["username"]
                if move["is_player_move"]
                else game["opponent"]
            ),
            "Risk score": (
                round(move["score"], 4)
                if move["score"] is not None
                else None
            ),
            "Alert": (
                "Flagged" if move["flagged"] else ""
            )
        })

    event = st.dataframe(
        pd.DataFrame(move_rows),
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"move_table_{game_id}"
    )

    if event.selection.rows:

        selected_move = event.selection.rows[0] + 1

        if st.button(
            "Jump to Selected Move"
        ):

            st.session_state["selected_ply"] = (
                selected_move
            )

            st.rerun()
