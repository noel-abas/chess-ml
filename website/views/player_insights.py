
"""Personalized player statistics and gameplay patterns."""

import pandas as pd
import streamlit as st

from website.components.navigation import navigate


def render_statistics(rows, title, description):

    st.subheader(title)

    st.caption(description)

    frame = pd.DataFrame(rows)

    if frame.empty:

        st.info("Not enough data available.")
        return

    frame["Alert rate (%)"] = (
        frame["alert_rate"] * 100
    )

    st.bar_chart(
        frame,
        x="category",
        y="Alert rate (%)"
    )

    table = pd.DataFrame({
        "Category": frame["category"],
        "Moves analyzed": frame["moves"],
        "Flagged moves": frame["alerts"],
        "Alert rate": frame["alert_rate"].map(
            lambda rate: f"{rate:.2%}"
        )
    })

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )


def render():

    st.title("Player Insights")

    st.caption(
        "Explore recurring mating risk patterns "
        "across your historical games."
    )

    statistics = st.session_state.get("statistics")

    if not statistics:

        st.info("Import and analyze your games first.")

        if st.button("Import Games"):
            navigate("Import Games")
            st.rerun()

        return

    summary = statistics["summary"]

    st.subheader(summary["username"])

    a, b, c = st.columns(3)

    a.metric(
        "Moves analyzed",
        f"{summary['moves_analyzed']:,}"
    )

    b.metric(
        "Flagged moves",
        f"{summary['total_alerts']:,}"
    )

    c.metric(
        "Overall alert rate",
        f"{summary['alert_rate']:.2%}"
    )

    st.caption(
        "These insights describe model alert patterns, "
        "not verified mistakes or definitive weaknesses."
    )

    st.divider()

    st.header("Your Gameplay Patterns")

    left, right = st.columns(2)

    with left:

        render_statistics(
            statistics["by_piece"],
            "By Piece",
            "Compare the fraction of moves flagged "
            "for each piece type."
        )

    with right:

        render_statistics(
            statistics["by_phase"],
            "By Game Phase",
            "Approximate phases based on move number: "
            "opening 1–10, middlegame 11–30, "
            "endgame 31 and later."
        )

    st.divider()

    left, right = st.columns(2)

    with left:

        render_statistics(
            statistics["by_color"],
            "White vs. Black",
            "Compare mating risk alert rates "
            "for each playing color."
        )

    with right:

        render_statistics(
            statistics["by_result"],
            "By Game Outcome",
            "Compare alerts across wins, losses and draws."
        )

    st.divider()

    st.subheader("Performance Over Time")

    timeline = pd.DataFrame(
        statistics["over_time"]
    )

    if not timeline.empty:

        timeline = timeline[
            timeline["category"] != "Unknown"
        ].copy()

        timeline["Alert rate (%)"] = (
            timeline["alert_rate"] * 100
        )

        if not timeline.empty:

            st.line_chart(
                timeline,
                x="category",
                y="Alert rate (%)"
            )

            st.dataframe(
                timeline[[
                    "category",
                    "moves",
                    "alerts",
                    "Alert rate (%)"
                ]],
                hide_index=True,
                use_container_width=True
            )

    st.divider()

    st.header("Recommended Review Areas")

    if not summary["total_alerts"]:

        st.info(
            "No positions were flagged in this analysis."
        )

        return

    pieces = [
        row for row in statistics["by_piece"]
        if row["moves"] >= 10 and row["alerts"] > 0
    ]

    phases = [
        row for row in statistics["by_phase"]
        if row["moves"] >= 10 and row["alerts"] > 0
    ]

    if pieces:

        highest_piece = max(
            pieces,
            key=lambda row: row["alert_rate"]
        )

        with st.container(border=True):

            st.subheader("Piece-specific review")

            st.write(
                f"Your {highest_piece['category'].lower()} "
                f"moves had the highest observed alert rate "
                f"among sufficiently represented pieces."
            )

            st.metric(
                "Alert rate",
                f"{highest_piece['alert_rate']:.2%}"
            )

            st.caption(
                f"{highest_piece['alerts']} alerts across "
                f"{highest_piece['moves']} moves."
            )

    if phases:

        highest_phase = max(
            phases,
            key=lambda row: row["alert_rate"]
        )

        with st.container(border=True):

            st.subheader("Game phase review")

            st.write(
                f"The highest observed alert rate was in "
                f"the {highest_phase['category'].lower()}."
            )

            st.metric(
                "Alert rate",
                f"{highest_phase['alert_rate']:.2%}"
            )

            st.caption(
                "Game phase is approximated by move number. "
                "Move number is also a model feature, "
                "which may influence this pattern."
            )

    if st.button(
        "Review Critical Moments",
        type="primary"
    ):

        navigate("Critical Moments")
        st.rerun()
