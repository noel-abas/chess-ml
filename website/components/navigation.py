
"""Main website navigation."""

import streamlit as st


PAGES = [
    "Overview",
    "Import Games",
    "Game Library",
    "Game Analysis",
    "Critical Moments",
    "Player Insights",
    "Model & Methodology"
]


def navigate(page):
    """Request navigation to another page."""

    st.session_state["next_page"] = page


def render_navigation():

    if "next_page" in st.session_state:
        st.session_state["current_page"] = (
            st.session_state.pop("next_page")
        )

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Overview"

    with st.sidebar:

        st.title("Chess ML")
        st.caption("Personal Chess Analytics")

        st.divider()

        page = st.radio(
            "Navigation",
            PAGES,
            key="current_page",
            label_visibility="collapsed"
        )

        st.divider()

        analysis = st.session_state.get("analysis")

        if analysis:

            st.caption("CURRENT PLAYER")
            st.subheader(analysis["username"])

            st.caption(
                f"{analysis['games_analyzed']:,} games analyzed"
            )

            st.caption(
                f"{analysis['total_alerts']:,} mating risk alerts"
            )

        else:

            st.caption("No games analyzed yet.")

        st.divider()

        st.caption("Chess ML — Version 1.0")
        st.caption("Mating Risk Analysis")

    return page
