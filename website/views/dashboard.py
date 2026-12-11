
"""Main player performance dashboard."""

import pandas as pd
import streamlit as st

from website.components.navigation import navigate


def render():

    st.title("Performance Overview")

    statistics = st.session_state.get("statistics")

    if not statistics:

        st.write(
            "Discover potential mating vulnerabilities "
            "across your historical chess games."
        )

        st.info(
            "Import your chess games to generate "
            "your personal performance dashboard."
        )

        if st.button(
            "Import Games",
            type="primary"
        ):

            navigate("Import Games")
            st.rerun()

        return

    summary = statistics["summary"]

    st.subheader(summary["username"])

    st.caption(
        "Personal chess performance and mating risk analysis"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Games analyzed",
        f"{summary['games_analyzed']:,}"
    )

    b.metric(
        "Moves analyzed",
        f"{summary['moves_analyzed']:,}"
    )

    c.metric(
        "Mating risk alerts",
        f"{summary['total_alerts']:,}"
    )

    d.metric(
        "Alert rate",
        f"{summary['alert_rate']:.2%}"
    )

    e, f, g, h = st.columns(4)

    e.metric(
        "Games with alerts",
        summary["games_with_alerts"]
    )

    f.metric(
        "Games without alerts",
        summary["games_without_alerts"]
    )

    g.metric(
        "Alerts per game",
        f"{summary['average_alerts_per_game']:.2f}"
    )

    h.metric(
        "Analysis time",
        f"{summary['elapsed_seconds']:.2f}s"
    )

    st.caption(
        "Alerts indicate potential mating vulnerabilities, "
        "not confirmed forced checkmates."
    )

    st.divider()

    st.subheader("Game Results")

    a, b, c = st.columns(3)

    a.metric("Wins", summary["wins"])
    b.metric("Losses", summary["losses"])
    c.metric("Draws", summary["draws"])

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Mating Risk by Piece")

        frame = pd.DataFrame(
            statistics["by_piece"]
        )

        if not frame.empty:

            frame["Alert rate (%)"] = (
                frame["alert_rate"] * 100
            )

            st.bar_chart(
                frame,
                x="category",
                y="Alert rate (%)"
            )

    with right:

        st.subheader("Mating Risk Over Time")

        frame = pd.DataFrame(
            statistics["over_time"]
        )

        if not frame.empty:

            frame = frame[
                frame["category"] != "Unknown"
            ].copy()

            frame["Alert rate (%)"] = (
                frame["alert_rate"] * 100
            )

            if not frame.empty:

                st.line_chart(
                    frame,
                    x="category",
                    y="Alert rate (%)"
                )

    st.divider()

    st.subheader("Critical Moments")

    moments = statistics["critical_moments"][:5]

    if not moments:

        st.info(
            "The model did not flag any moves "
            "in this analysis."
        )

    for moment in moments:

        with st.container(border=True):

            left, middle, right = st.columns(
                [3, 2, 1]
            )

            notation = (
                f"{moment['move_number']}."
                if moment["player_color"] == "White"
                else f"{moment['move_number']}..."
            )

            left.write(
                f"**{notation} {moment['san']}**"
            )

            left.caption(
                f"Opponent: {moment['opponent']}"
            )

            middle.metric(
                "Risk score",
                f"{moment['score']:.4f}"
            )

            if right.button(
                "Review",
                key=(
                    f"dashboard_"
                    f"{moment['game_id']}_"
                    f"{moment['ply']}"
                )
            ):

                st.session_state["selected_game"] = (
                    moment["game_id"]
                )

                st.session_state["selected_ply"] = (
                    moment["ply"]
                )

                navigate("Game Analysis")
                st.rerun()

    if st.button("View All Critical Moments"):

        navigate("Critical Moments")
        st.rerun()
