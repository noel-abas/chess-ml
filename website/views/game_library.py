
"""Browse and filter analyzed chess games."""

import pandas as pd
import streamlit as st

from website.components.navigation import navigate


def render():

    st.title("Game Library")

    st.caption(
        "Browse your analyzed games and review "
        "potential mating vulnerabilities."
    )

    analysis = st.session_state.get("analysis")

    if not analysis:

        st.info("Import and analyze your games first.")

        if st.button("Import Games"):

            navigate("Import Games")
            st.rerun()

        return

    games = analysis["games"]

    a, b, c = st.columns(3)

    a.metric("Games", len(games))

    b.metric(
        "Games with alerts",
        sum(game["alert_count"] > 0 for game in games)
    )

    c.metric(
        "Total alerts",
        analysis["total_alerts"]
    )

    st.divider()

    a, b, c, d = st.columns(4)

    search = a.text_input("Search opponent")

    result_filter = b.selectbox(
        "Game result",
        ["All", "Win", "Loss", "Draw", "Unknown"]
    )

    color_filter = c.selectbox(
        "Player color",
        ["All", "White", "Black"]
    )

    sort_option = d.selectbox(
        "Sort by",
        [
            "Most recent",
            "Most alerts",
            "Highest risk score",
            "Fewest alerts"
        ]
    )

    alerts_only = st.checkbox(
        "Only show games with mating risk alerts"
    )

    filtered = []

    for game in games:

        if search.casefold() not in game["opponent"].casefold():
            continue

        if result_filter != "All":
            if game["result"] != result_filter:
                continue

        if color_filter != "All":
            if game["player_color"] != color_filter:
                continue

        if alerts_only and game["alert_count"] == 0:
            continue

        filtered.append(game)

    if sort_option == "Most recent":

        filtered.sort(
            key=lambda game: game["date"],
            reverse=True
        )

    elif sort_option == "Most alerts":

        filtered.sort(
            key=lambda game: game["alert_count"],
            reverse=True
        )

    elif sort_option == "Highest risk score":

        filtered.sort(
            key=lambda game: game["highest_score"] or 0,
            reverse=True
        )

    else:

        filtered.sort(
            key=lambda game: game["alert_count"]
        )

    st.write(
        f"Showing {len(filtered)} of {len(games)} games"
    )

    if not filtered:

        st.warning("No games match the selected filters.")
        return

    rows = []

    for game in filtered:

        rows.append({
            "Date": game["date"],
            "Opponent": game["opponent"],
            "Color": game["player_color"],
            "Result": game["result"],
            "Moves": game["analyzed_moves"],
            "Alerts": game["alert_count"],
            "Alert rate": round(
                game["alert_rate"] * 100, 2
            ),
            "Highest risk": (
                round(game["highest_score"], 4)
                if game["highest_score"] is not None
                else None
            )
        })

    frame = pd.DataFrame(rows)

    event = st.dataframe(
        frame,
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key="game_library_table",
        column_config={
            "Alert rate": st.column_config.NumberColumn(
                "Alert rate",
                format="%.2f%%"
            ),
            "Highest risk": st.column_config.ProgressColumn(
                "Highest risk",
                min_value=0,
                max_value=1,
                format="%.3f"
            )
        }
    )

    selected = event.selection.rows

    if selected:

        game = filtered[selected[0]]

        st.divider()

        st.subheader(
            f"{game['username']} vs. {game['opponent']}"
        )

        a, b, c = st.columns(3)

        a.metric("Result", game["result"])
        b.metric("Moves", game["analyzed_moves"])
        c.metric("Alerts", game["alert_count"])

        if st.button(
            "Review Selected Game",
            type="primary"
        ):

            st.session_state["selected_game"] = game["id"]

            st.session_state["selected_ply"] = 0

            navigate("Game Analysis")
            st.rerun()
