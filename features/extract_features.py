import csv

import chess


# --------------------------------------------------
# 1. FILE SETTINGS
# --------------------------------------------------

INPUT_CSV = "candidate_events.csv"
OUTPUT_CSV = "feature_dataset.csv"


# --------------------------------------------------
# 2. STANDARD PIECE VALUES
# --------------------------------------------------

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9
}


# --------------------------------------------------
# 3. DETERMINE GAME PHASE
# --------------------------------------------------

def determine_game_phase(board):
    """
    Estimate whether a position is in the
    opening, middlegame, or endgame.

    This is currently a simple heuristic.
    """

    non_pawn_material = 0

    for piece_type, value in PIECE_VALUES.items():

        if piece_type == chess.PAWN:
            continue

        white_count = len(
            board.pieces(
                piece_type,
                chess.WHITE
            )
        )

        black_count = len(
            board.pieces(
                piece_type,
                chess.BLACK
            )
        )

        non_pawn_material += (
            white_count + black_count
        ) * value

    # Simple first version:
    # First 10 moves are considered opening.
    if board.fullmove_number <= 10:
        return "opening"

    # Very little non-pawn material remains.
    if non_pawn_material <= 20:
        return "endgame"

    return "middlegame"


# --------------------------------------------------
# 4. COUNT PIECES
# --------------------------------------------------

def count_pieces(board, color):
    """
    Count each piece type belonging
    to the specified player.
    """

    return {
        "pawns": len(
            board.pieces(
                chess.PAWN,
                color
            )
        ),

        "knights": len(
            board.pieces(
                chess.KNIGHT,
                color
            )
        ),

        "bishops": len(
            board.pieces(
                chess.BISHOP,
                color
            )
        ),

        "rooks": len(
            board.pieces(
                chess.ROOK,
                color
            )
        ),

        "queens": len(
            board.pieces(
                chess.QUEEN,
                color
            )
        )
    }


# --------------------------------------------------
# 5. CALCULATE MATERIAL
# --------------------------------------------------

def calculate_material(board, color):
    """
    Calculate the total standard material
    value belonging to one player.
    """

    total = 0

    for piece_type, value in PIECE_VALUES.items():

        count = len(
            board.pieces(
                piece_type,
                color
            )
        )

        total += count * value

    return total


# --------------------------------------------------
# 6. GET PIECE MOVED
# --------------------------------------------------

def get_piece_moved(move_notation):
    """
    Determine which type of piece was moved
    using standard algebraic notation.

    Examples:
        Nf3  -> knight
        Bxc5 -> bishop
        Qe2  -> queen
        e4   -> pawn
    """

    if move_notation.startswith("N"):
        return "knight"

    if move_notation.startswith("B"):
        return "bishop"

    if move_notation.startswith("R"):
        return "rook"

    if move_notation.startswith("Q"):
        return "queen"

    if move_notation.startswith(("K", "O-O")):
        return "king"

    return "pawn"


# --------------------------------------------------
# 7. EXTRACT FEATURES FROM ONE CANDIDATE EVENT
# --------------------------------------------------

def extract_event_features(row):
    """
    Convert one candidate event into
    a richer feature representation.
    """

    # Reconstruct the positions saved by main.py.
    board_before = chess.Board(
        row["fen_before"]
    )

    board_after = chess.Board(
        row["fen_after"]
    )

    # Determine which side belongs to our player.
    player_color = (
        chess.WHITE
        if row["player_color"] == "White"
        else chess.BLACK
    )

    opponent_color = not player_color


    # --------------------------------------------------
    # 8. POSITION / GAME FEATURES
    # --------------------------------------------------

    game_phase = determine_game_phase(
        board_before
    )

    legal_moves_before = len(
        list(board_before.legal_moves)
    )


    # --------------------------------------------------
    # 9. MATERIAL FEATURES
    # --------------------------------------------------

    player_material = calculate_material(
        board_before,
        player_color
    )

    opponent_material = calculate_material(
        board_before,
        opponent_color
    )

    total_material_remaining = (
        player_material
        + opponent_material
    )

    material_balance = (
        player_material
        - opponent_material
    )


    # --------------------------------------------------
    # 10. PIECE COUNT FEATURES
    # --------------------------------------------------

    player_pieces = count_pieces(
        board_before,
        player_color
    )

    opponent_pieces = count_pieces(
        board_before,
        opponent_color
    )


    # --------------------------------------------------
    # 11. CHECK FEATURES
    # --------------------------------------------------

    # Because board_before represents the position
    # before our move, board_before.turn is our player.
    player_in_check_before = int(
        board_before.is_check()
    )

    # After our move, it is the opponent's turn.
    opponent_in_check_after = int(
        board_after.is_check()
    )


    # --------------------------------------------------
    # 12. MOVE FEATURES
    # --------------------------------------------------

    move_played = row["move_played"]

    best_move = row[
        "stockfish_best_move"
    ]

    piece_moved = get_piece_moved(
        move_played
    )

    move_was_capture = int(
        "x" in move_played
    )

    best_move_was_capture = int(
        "x" in best_move
    )

    played_move_gave_check = int(
        "+" in move_played
        or "#" in move_played
    )

    best_move_gave_check = int(
        "+" in best_move
        or "#" in best_move
    )


    # --------------------------------------------------
    # 13. CREATE FEATURE ROW
    # --------------------------------------------------

    feature_row = dict(row)

    feature_row.update({

        # Position context
        "game_phase":
            game_phase,

        "legal_moves_before":
            legal_moves_before,

        # Played move
        "piece_moved":
            piece_moved,

        "move_was_capture":
            move_was_capture,

        "played_move_gave_check":
            played_move_gave_check,

        # Stockfish best move
        "best_move_was_capture":
            best_move_was_capture,

        "best_move_gave_check":
            best_move_gave_check,

        # Check status
        "player_in_check_before":
            player_in_check_before,

        "opponent_in_check_after":
            opponent_in_check_after,

        # Material
        "player_material_total":
            player_material,

        "opponent_material_total":
            opponent_material,

        "material_balance_calculated":
            material_balance,

        "total_material_remaining":
            total_material_remaining,

        # Player pieces
        "player_pawns":
            player_pieces["pawns"],

        "player_knights":
            player_pieces["knights"],

        "player_bishops":
            player_pieces["bishops"],

        "player_rooks":
            player_pieces["rooks"],

        "player_queens":
            player_pieces["queens"],

        # Opponent pieces
        "opponent_pawns":
            opponent_pieces["pawns"],

        "opponent_knights":
            opponent_pieces["knights"],

        "opponent_bishops":
            opponent_pieces["bishops"],

        "opponent_rooks":
            opponent_pieces["rooks"],

        "opponent_queens":
            opponent_pieces["queens"]
    })

    return feature_row


# --------------------------------------------------
# 14. MAIN PROGRAM
# --------------------------------------------------

def main():

    feature_rows = []


    # --------------------------------------------------
    # 15. READ CANDIDATE EVENTS
    # --------------------------------------------------

    with open(
        INPUT_CSV,
        "r",
        encoding="utf-8"
    ) as input_file:

        reader = csv.DictReader(
            input_file
        )

        for row in reader:

            feature_row = (
                extract_event_features(
                    row
                )
            )

            feature_rows.append(
                feature_row
            )


    # --------------------------------------------------
    # 16. MAKE SURE DATA EXISTS
    # --------------------------------------------------

    if not feature_rows:

        print(
            "No candidate events found."
        )

        return


    # --------------------------------------------------
    # 17. SAVE FEATURE DATASET
    # --------------------------------------------------

    field_names = list(
        feature_rows[0].keys()
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=field_names
        )

        writer.writeheader()

        writer.writerows(
            feature_rows
        )


    # --------------------------------------------------
    # 18. SUMMARY
    # --------------------------------------------------

    print(
        f"Candidate events processed: "
        f"{len(feature_rows)}"
    )

    print(
        f"Feature dataset saved to: "
        f"{OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()