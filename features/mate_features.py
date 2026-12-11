"""Extract board and move features for mating risk prediction."""

import chess


FEATURE_COLUMNS = (
    "feature_move_number",
    "feature_piece_type",
    "feature_is_capture",
    "feature_gives_check",
    "feature_king_rank",
    "feature_king_moved",
    "feature_king_adjacent_enemy_attacks_before",
    "feature_king_adjacent_enemy_attacks_after",
    "feature_king_adjacent_friendly_pieces_after",
    "feature_king_adjacent_empty_after",
    "feature_opponent_check_replies",
    "feature_opponent_capture_replies",
    "feature_opponent_legal_replies",
)


def king_zone(board, player):
    king = board.king(player)
    neighbors = chess.SquareSet(chess.BB_KING_ATTACKS[king])

    attacked = sum(
        board.is_attacked_by(not player, square)
        for square in neighbors
    )

    friendly = len(
        neighbors & chess.SquareSet(board.occupied_co[player])
    )

    empty = len(
        neighbors & ~chess.SquareSet(board.occupied)
    )

    rank = (
        chess.square_rank(king)
        if player
        else 7 - chess.square_rank(king)
    )

    return rank, attacked, friendly, empty


def move_features(before, move, after):
    player = before.turn
    piece = before.piece_type_at(move.from_square)

    _, attacked_before, _, _ = king_zone(before, player)

    rank, attacked_after, friendly, empty = king_zone(
        after, player
    )

    replies = list(after.legal_moves)

    values = (
        before.fullmove_number,
        chess.piece_name(piece),
        int(before.is_capture(move)),
        int(after.is_check()),
        rank + 1,
        int(piece == chess.KING),
        attacked_before,
        attacked_after,
        friendly,
        empty,
        sum(after.gives_check(reply) for reply in replies),
        sum(after.is_capture(reply) for reply in replies),
        len(replies),
    )

    return dict(zip(FEATURE_COLUMNS, values))