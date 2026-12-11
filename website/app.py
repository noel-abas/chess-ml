
"""Chess ML - Personal Chess Analytics."""

import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from website.components.navigation import render_navigation

from website.views import dashboard
from website.views import import_games
from website.views import game_library
from website.views import game_review
from website.views import critical_moments
from website.views import player_insights
from website.views import model_details


st.set_page_config(
    page_title="Chess ML | Personal Chess Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)


PAGES = {
    "Overview": dashboard.render,
    "Import Games": import_games.render,
    "Game Library": game_library.render,
    "Game Analysis": game_review.render,
    "Critical Moments": critical_moments.render,
    "Player Insights": player_insights.render,
    "Model & Methodology": model_details.render
}


page = render_navigation()

PAGES[page]()
