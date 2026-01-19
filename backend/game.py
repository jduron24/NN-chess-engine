from board import Board

class Game:
    """Manages a chess game, including turns, move validation, and game state."""
    
    def __init__(self):
        self.board = Board()
        self.side_to_move = True  # True = White, False = Black
        self.move_history = []
        self.game_over = False
        self.winner = None  # 'white', 'black', or None
        self.halfmove_clock = 0  # Moves since last capture/pawn move
        self.fullmove_number = 1
        self.position_history = []  # For threefold repetition
    
    def get_current_player(self):
        """Get the current player ('white' or 'black')."""
        return 'white' if self.side_to_move else 'black'
    
    def make_move(self, from_square, to_square):
        """Make a move. Returns (success, message) tuple."""
        if self.game_over:
            return (False, "Game is over!")
        
        # Check if it's the correct player's turn
        current_player = self.get_current_player()
        
        # Check if move is legal
        if not self.board.is_legal_move(from_square, to_square, self.side_to_move):
            return (False, "Illegal move!")
        
        # Execute the move on the board
        captured_piece = self.board.execute_move(from_square, to_square)
        
        # Record the move
        self.move_history.append((from_square, to_square))
        
        # Update move counters
        self.halfmove_clock += 1
        piece_type_from = None
        for pt in ['WP', 'WN', 'WB', 'WR', 'WQ', 'WK', 'BP', 'BN', 'BB', 'BR', 'BQ', 'BK']:
            if self.board._get_bit(getattr(self.board, pt), from_square):
                piece_type_from = pt
                break
        
        if captured_piece or piece_type_from in ['WP', 'BP']:
            self.halfmove_clock = 0
        if not self.side_to_move:  # After black's move
            self.fullmove_number += 1
        
        # Track position for repetition
        self.position_history.append(self._get_position_hash())
        
        # Switch turns
        self.side_to_move = not self.side_to_move
        
        # Check for draws
        is_draw, draw_reason = self.is_draw()
        if is_draw:
            self.game_over = True
            return (True, draw_reason)
        
        # Check game status (for the player who just moved)
        status = self.get_game_status_internal()
        
        if status == 'checkmate':
            self.game_over = True
            # Winner is the player who just moved (opposite of current side_to_move)
            self.winner = 'black' if self.side_to_move else 'white'
            return (True, f"Checkmate! {self.winner.capitalize()} wins!")
        elif status == 'stalemate':
            self.game_over = True
            return (True, "Stalemate! Game is a draw.")
        elif status == 'check':
            # Check is for the current player (after turn switch)
            return (True, f"{self.get_current_player().capitalize()} is in check!")
        else:
            return (True, "Move successful.")
    
    def get_legal_moves(self):
        """Get all legal moves for the current player."""
        return self.board.get_all_moves(self.side_to_move)
    
    def get_game_status_internal(self):
        """Get the current game status for the current player. Returns 'checkmate', 'stalemate', 'check', or 'ongoing'."""
        if self.board.is_checkmate(self.side_to_move):
            return 'checkmate'
        elif self.board.is_stalemate(self.side_to_move):
            return 'stalemate'
        elif self.board.is_in_check(self.side_to_move):
            return 'check'
        else:
            return 'ongoing'
    
    def get_status(self):
        """Get current game status as a human-readable string."""
        if self.game_over:
            if self.winner:
                return f"Game Over - {self.winner.capitalize()} wins!"
            else:
                return "Game Over - Draw!"
        
        status = self.get_game_status_internal()
        current_player = self.get_current_player()
        
        if status == 'check':
            return f"{current_player.capitalize()} is in check"
        elif status == 'checkmate':
            return f"{current_player.capitalize()} is in checkmate"
        elif status == 'stalemate':
            return "Stalemate"
        else:
            return f"{current_player.capitalize()} to move"
    
    def square_to_notation(self, square):
        """Convert square index (0-63) to chess notation (e.g., 'e4')."""
        row = square // 8
        col = square % 8
        file = chr(97 + col)  # a-h
        rank = 8 - row  # 1-8 (inverted because row 0 is top)
        return f"{file}{rank}"
    
    def notation_to_square(self, notation):
        """Convert chess notation (e.g., 'e4') to square index (0-63)."""
        if len(notation) != 2:
            return None
        file = notation[0].lower()
        rank = int(notation[1])
        
        if not ('a' <= file <= 'h') or not (1 <= rank <= 8):
            return None
        
        col = ord(file) - ord('a')
        row = 8 - rank  # Inverted because row 0 is top
        return row * 8 + col
    
    def make_move_notation(self, from_notation, to_notation):
        """Make a move using chess notation (e.g., 'e2', 'e4')."""
        from_square = self.notation_to_square(from_notation)
        to_square = self.notation_to_square(to_notation)
        
        if from_square is None or to_square is None:
            return (False, "Invalid notation!")
        
        return self.make_move(from_square, to_square)
    
    def _get_position_hash(self):
        """Get a simple position hash for repetition detection."""
        return hash((
            self.board.WP, self.board.WN, self.board.WB, self.board.WR, self.board.WQ, self.board.WK,
            self.board.BP, self.board.BN, self.board.BB, self.board.BR, self.board.BQ, self.board.BK,
            self.board.castling_rights, self.board.en_passant_target, self.side_to_move
        ))
    
    def is_draw(self):
        """Check for draw conditions."""
        # 50-move rule
        if self.halfmove_clock >= 100:
            return True, "Draw by 50-move rule"
        
        # Threefold repetition
        pos_hash = self._get_position_hash()
        if self.position_history.count(pos_hash) >= 3:
            return True, "Draw by threefold repetition"
        
        # Insufficient material
        if self._insufficient_material():
            return True, "Draw by insufficient material"
        
        return False, None
    
    def _insufficient_material(self):
        """Check if neither side has enough material to checkmate."""
        def count_pieces(bb):
            return bin(bb).count('1')
        
        wp, wn, wb, wr, wq = count_pieces(self.board.WP), count_pieces(self.board.WN), count_pieces(self.board.WB), count_pieces(self.board.WR), count_pieces(self.board.WQ)
        bp, bn, bb, br, bq = count_pieces(self.board.BP), count_pieces(self.board.BN), count_pieces(self.board.BB), count_pieces(self.board.BR), count_pieces(self.board.BQ)
        
        white_material = wp + wn + wb + wr + wq
        black_material = bp + bn + bb + br + bq
        
        # King vs King
        if white_material == 0 and black_material == 0:
            return True
        
        # King + minor vs King
        if (white_material == 1 and (wn == 1 or wb == 1) and black_material == 0) or \
           (black_material == 1 and (bn == 1 or bb == 1) and white_material == 0):
            return True
        
        # King + Bishop vs King + Bishop (same color)
        if white_material == 1 and black_material == 1 and wb == 1 and bb == 1:
            return True
        
        return False