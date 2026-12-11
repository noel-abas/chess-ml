
"""PGN upload and batch analysis page."""

import streamlit as st

from website.services.pgn_import import (
    import_pgn_files,
    get_players
)

from website.services.game_analysis import analyze_games

from website.services.player_statistics import (
    build_player_statistics
)

from website.components.navigation import navigate


def render():

    st.title("Import Games")

    st.write(
        "Upload your historical chess games to identify "
        "potential mating vulnerabilities and positions "
        "worth reviewing."
    )

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload PGN files",
        type=["pgn"],
        accept_multiple_files=True,
        help="Upload one or more chess game archives."
    )

    if uploaded_files and st.button(
        "Load Games",
        type="primary"
    ):

        with st.spinner("Importing chess games..."):

            files = [
                (file.name, file.getvalue())
                for file in uploaded_files
            ]

            st.session_state["imported"] = (
                import_pgn_files(files)
            )

    imported = st.session_state.get("imported")

    if imported is None:

        st.info(
            "Upload your PGN files and select Load Games "
            "to begin."
        )

        return

    games = imported["games"]

    st.subheader("Import Summary")

    a, b, c = st.columns(3)

    a.metric("Games imported", len(games))
    b.metric("Duplicates removed", imported["duplicates"])
    c.metric("Import errors", len(imported["errors"]))

    if imported["errors"]:

        with st.expander("View import errors"):

            for error in imported["errors"]:
                st.write(error)

    if not games:

        st.warning("No valid games were imported.")
        return

    players = get_players(games)

    if not players:

        st.warning("No player usernames were found.")
        return

    st.divider()

    st.subheader("Select Player")

    player_names = [
        player["username"]
        for player in players
    ]

    player_counts = {
        player["username"]: player["games"]
        for player in players
    }

    username = st.selectbox(
        "Chess username",
        player_names,
        format_func=lambda name: (
            f"{name} ({player_counts[name]} games)"
        )
    )

    color = st.radio(
        "Analyze games played as",
        ["Both colors", "White", "Black"],
        horizontal=True
    )

    st.write(
        "The model will examine the selected player's "
        "moves and identify potential mating risks."
    )

    if st.button(
        "Analyze Games",
        type="primary",
        use_container_width=True
    ):

        progress = st.progress(0)
        status = st.empty()

        def update_progress(current, total):

            progress.progress(
                current / total if total else 0
            )

            status.write(
                f"Analyzing game {current} of {total}"
            )

        try:

            analysis = analyze_games(
                games,
                username,
                color=color,
                progress_callback=update_progress
            )

            statistics = build_player_statistics(
                analysis
            )

            st.session_state["analysis"] = analysis
            st.session_state["statistics"] = statistics

            st.session_state.pop("selected_game", None)
            st.session_state.pop("selected_ply", None)

            progress.progress(1.0)

            status.success("Analysis complete.")

        except Exception as error:

            st.error(str(error))

    analysis = st.session_state.get("analysis")

    if analysis:

        st.divider()

        st.subheader("Latest Analysis")

        st.caption(
            f"Player: {analysis['username']}"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Games analyzed",
            analysis["games_analyzed"]
        )

        b.metric(
            "Moves analyzed",
            analysis["moves_analyzed"]
        )

        c.metric(
            "Mating risk alerts",
            analysis["total_alerts"]
        )

        st.caption(
            f"Analysis completed in "
            f"{analysis['elapsed_seconds']:.2f} seconds."
        )

        if analysis["errors"]:

            with st.expander("View analysis errors"):

                for error in analysis["errors"]:
                    st.write(error)

        if st.button("View Performance Dashboard"):

            navigate("Overview")
            st.rerun()
