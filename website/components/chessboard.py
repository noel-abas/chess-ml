
"""Reusable chessboard visualization component."""

import chess
import chess.svg
import streamlit as st


def render_chessboard(
    fen,
    player_color="White",
    last_move=None,
    size=480
):
    """Display a chess position from the player's perspective."""

    board = chess.Board(fen)

    orientation = (
        chess.WHITE
        if player_color == "White"
        else chess.BLACK
    )

    move = (
        chess.Move.from_uci(last_move)
        if last_move
        else None
    )

    svg = chess.svg.board(
        board=board,
        orientation=orientation,
        lastmove=move,
        size=size,
        colors={
            "square light": "#ebecd0",
            "square dark": "#779556",
            "square light lastmove": "#f5f682",
            "square dark lastmove": "#b9ca43"
        }
    )

    st.image(svg, width=size)
