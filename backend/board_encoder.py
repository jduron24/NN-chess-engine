import numpy as np
from board import Board

def encode_board(board, is_white):
    """
    Encode board state to neural network input.
    Returns feature vector of size 774.
    
    Features:
    - 12 bitboards (12 * 64 = 768 bits)
    - Castling rights (4 bits)
    - En passant (1 bit)
    - Side to move (1 bit)
    """
    features = []
    
    # Encode each piece type bitboard
    piece_types = ['WP', 'WN', 'WB', 'WR', 'WQ', 'WK',
                   'BP', 'BN', 'BB', 'BR', 'BQ', 'BK']
    
    for piece_type in piece_types:
        bitboard = getattr(board, piece_type)
        # Convert 64-bit integer to 64 binary features
        for i in range(64):
            features.append(1.0 if (bitboard >> i) & 1 else 0.0)
    
    # Castling rights (4 bits)
    castling = board.castling_rights
    features.append(1.0 if (castling & 0b1000) else 0.0)  # White king-side
    features.append(1.0 if (castling & 0b0100) else 0.0)  # White queen-side
    features.append(1.0 if (castling & 0b0010) else 0.0)  # Black king-side
    features.append(1.0 if (castling & 0b0001) else 0.0)  # Black queen-side
    
    # En passant target (1 bit)
    features.append(1.0 if board.en_passant_target is not None else 0.0)
    
    # Side to move (1 bit)
    features.append(1.0 if is_white else 0.0)
    
    return np.array([features], dtype=np.float32)

def encode_move(move, max_moves=4096):
    """
    Encode a move (from_square, to_square) to a one-hot vector.
    Move encoding: from_square * 64 + to_square
    """
    from_sq, to_sq = move
    move_index = from_sq * 64 + to_sq
    
    if move_index >= max_moves:
        return None
    
    one_hot = np.zeros(max_moves)
    one_hot[move_index] = 1.0
    return one_hot

def decode_move(move_index):
    """Decode move index back to (from_square, to_square)."""
    from_sq = move_index // 64
    to_sq = move_index % 64
    return (from_sq, to_sq)

def moves_to_policy_vector(legal_moves, max_moves=4096):
    """
    Convert list of legal moves to policy vector.
    Returns normalized probability distribution over moves.
    """
    policy = np.zeros(max_moves)
    
    for move in legal_moves:
        from_sq, to_sq = move
        move_index = from_sq * 64 + to_sq
        if move_index < max_moves:
            policy[move_index] = 1.0
    
    # Normalize
    total = np.sum(policy)
    if total > 0:
        policy = policy / total
    
    return policy