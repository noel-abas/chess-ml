
"""Review flagged moves across all analyzed games."""

import pandas as pd
import streamlit as st

from website.components.navigation import navigate
from website.components.chessboard import render_chessboard


def render():

    st.title("Critical Moments")

    st.caption(
        "Discover and review positions associated "
        "with potential mating vulnerabilities."
    )

    statistics = st.session_state.get("statistics")

    if not statistics:

        st.info("Import and analyze your games first.")

        if st.button("Import Games"):
            navigate("Import Games")
            st.rerun()

        return

    moments = statistics["critical_moments"]

    if not moments:

        st.info(
            "No mating risk alerts were generated "
            "for your analyzed games."
        )

        return

    a, b, c = st.columns(3)

    a.metric("Critical moments", len(moments))

    b.metric(
        "Games affected",
        statistics["summary"]["games_with_alerts"]
    )

    c.metric(
        "Highest risk score",
        f"{moments[0]['score']:.4f}"
    )

    st.caption(
        "These are model-generated alerts, "
        "not confirmed forced checkmates."
    )

    st.divider()

    a, b, c, d = st.columns(4)

    opponent_filter = a.text_input("Search opponent")

    piece_filter = b.selectbox(
        "Piece moved",
        [
            "All",
            "King",
            "Queen",
            "Rook",
            "Bishop",
            "Knight",
            "Pawn"
        ]
    )

    color_filter = c.selectbox(
        "Player color",
        ["All", "White", "Black"]
    )

    result_filter = d.selectbox(
        "Game result",
        ["All", "Win", "Loss", "Draw", "Unknown"]
    )

    minimum_score = st.slider(
        "Minimum risk score",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01
    )

    sort_order = st.selectbox(
        "Sort by",
        ["Highest risk", "Most recent", "Lowest risk"]
    )

    filtered = []

    for moment in moments:

        if opponent_filter.casefold() not in (
            moment["opponent"].casefold()
        ):
            continue

        if piece_filter != "All":
            if moment["piece"].title() != piece_filter:
                continue

        if color_filter != "All":
            if moment["player_color"] != color_filter:
                continue

        if result_filter != "All":
            if moment["result"] != result_filter:
                continue

        if moment["score"] < minimum_score:
            continue

        filtered.append(moment)

    if sort_order == "Highest risk":

        filtered.sort(
            key=lambda moment: moment["score"],
            reverse=True
        )

    elif sort_order == "Most recent":

        filtered.sort(
            key=lambda moment: moment["date"],
            reverse=True
        )

    else:

        filtered.sort(
            key=lambda moment: moment["score"]
        )

    st.write(
        f"Showing {len(filtered)} of "
        f"{len(moments)} critical moments"
    )

    if not filtered:

        st.warning("No moments match the selected filters.")
        return

    rows = []

    for moment in filtered:

        separator = (
            "." if moment["player_color"] == "White"
            else "..."
        )

        rows.append({
            "Date": moment["date"],
            "Opponent": moment["opponent"],
            "Move": (
                f"{moment['move_number']}"
                f"{separator} {moment['san']}"
            ),
            "Piece": moment["piece"].title(),
            "Color": moment["player_color"],
            "Result": moment["result"],
            "Risk score": round(moment["score"], 4)
        })

    event = st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key="critical_moments_table",
        column_config={
            "Risk score": st.column_config.ProgressColumn(
                "Risk score",
                min_value=0,
                max_value=1,
                format="%.4f"
            )
        }
    )

    selected = event.selection.rows

    if selected and selected[0] < len(filtered):

        moment = filtered[selected[0]]

        st.divider()

        st.subheader("Position Preview")

        left, right = st.columns(2)

        with left:

            render_chessboard(
                moment["fen_after"],
                player_color=moment["player_color"],
                size=400
            )

        with right:

            st.subheader(
                f"Against {moment['opponent']}"
            )

            st.metric(
                "Mating risk score",
                f"{moment['score']:.4f}"
            )

            st.warning("Potential mating vulnerability")

            st.write(
                f"Move played: {moment['san']}"
            )

            st.write(
                f"Game result: {moment['result']}"
            )

            features = moment["features"]

            st.write(
                "Opponent checking moves:",
                features["feature_opponent_check_replies"]
            )

            st.write(
                "Attacked king neighbors:",
                features[
                    "feature_king_adjacent_enemy_attacks_after"
                ]
            )

            if st.button(
                "Review Full Game",
                type="primary"
            ):

                st.session_state["selected_game"] = (
                    moment["game_id"]
                )

                st.session_state["selected_ply"] = (
                    moment["ply"]
                )

                navigate("Game Analysis")
                st.rerun()
