class Board:
    def __init__(self):
        # Initialize 12 bitboards (one for each piece type)
        # Each is a 64-bit integer where each bit represents a square
        # Square numbering: row 0, col 0 = bit 0, row 0, col 7 = bit 7, etc.
        # Row 0 = white back rank, Row 7 = black back rank
        self.WP = 0  # White Pawns
        self.WN = 0  # White Knights
        self.WB = 0  # White Bishops
        self.WR = 0  # White Rooks
        self.WQ = 0  # White Queen
        self.WK = 0  # White King
        
        self.BP = 0  # Black Pawns
        self.BN = 0  # Black Knights
        self.BB = 0  # Black Bishops
        self.BR = 0  # Black Rooks
        self.BQ = 0  # Black Queen
        self.BK = 0  # Black King
        
        self.en_passant_target = None  # Square behind pawn that just moved 2 squares
        self.castling_rights = 0b1111  # Bits: WK, WQ, BK, BQ
        
        self._initialize_starting_position()
        self._init_move_tables()

    
    def _square_to_bit(self, row, col):
        """Convert row, col to bit position (0-63)."""
        return row * 8 + col
    
    def _set_bit(self, bitboard, bit):
        """Set a bit in a bitboard."""
        return bitboard | (1 << bit)
    
    def _get_bit(self, bitboard, bit):
        """Check if a bit is set in a bitboard."""
        return (bitboard >> bit) & 1
    
    def _initialize_starting_position(self):
        """Initialize board with standard chess starting position."""
        # White back rank (row 0): R, N, B, Q, K, B, N, R
        back_rank_white = [
            ('WR', 0, 0), ('WN', 0, 1), ('WB', 0, 2), ('WQ', 0, 3),
            ('WK', 0, 4), ('WB', 0, 5), ('WN', 0, 6), ('WR', 0, 7)
        ]
        
        for piece_type, row, col in back_rank_white:
            bit = self._square_to_bit(row, col)
            setattr(self, piece_type, self._set_bit(getattr(self, piece_type), bit))
        
        # White pawns (row 1)
        for col in range(8):
            bit = self._square_to_bit(1, col)
            self.WP = self._set_bit(self.WP, bit)
        
        # Black pawns (row 6)
        for col in range(8):
            bit = self._square_to_bit(6, col)
            self.BP = self._set_bit(self.BP, bit)
        
        # Black back rank (row 7): R, N, B, Q, K, B, N, R
        back_rank_black = [
            ('BR', 7, 0), ('BN', 7, 1), ('BB', 7, 2), ('BQ', 7, 3),
            ('BK', 7, 4), ('BB', 7, 5), ('BN', 7, 6), ('BR', 7, 7)
        ]
        
        for piece_type, row, col in back_rank_black:
            bit = self._square_to_bit(row, col)
            setattr(self, piece_type, self._set_bit(getattr(self, piece_type), bit))
    
    def print_board(self):
        """Print the board using bitboards with checkered pattern."""
        # ANSI color codes for checkered pattern
        LIGHT_SQ = '\033[47m'  # White background
        DARK_SQ = '\033[100m'  # Dark gray background
        RESET = '\033[0m'      # Reset color
        
        piece_names = {
            'WP': 'WP', 'WN': 'WN', 'WB': 'WB', 'WR': 'WR',
            'WQ': 'WQ', 'WK': 'WK',
            'BP': 'BP', 'BN': 'BN', 'BB': 'BB', 'BR': 'BR',
            'BQ': 'BQ', 'BK': 'BK'
        }
        
        # Print column labels
        print("   ", end="")
        for col in range(8):
            print(f"  {chr(97 + col)} ", end="")  # a-h
        print()
        
        for row in range(8):
            # Print row number (8-row for standard chess notation)
            print(f" {8 - row} ", end="")
            
            for col in range(8):
                bit = self._square_to_bit(row, col)
                piece_found = False
                piece_symbol = "   "
                
                # Find piece at this square
                for piece_code in piece_names.keys():
                    if self._get_bit(getattr(self, piece_code), bit):
                        piece_symbol = piece_names[piece_code]
                        piece_found = True
                        break
                
                if not piece_found:
                    piece_symbol = " · "
                
                # Determine square color (checkered pattern)
                is_light = (row + col) % 2 == 0
                bg_color = LIGHT_SQ if is_light else DARK_SQ
                
                # Print square with background color and fixed width
                print(f"{bg_color}{piece_symbol:3} {RESET}", end="")
            
            # Print row number on right side
            print(f" {8 - row}")
        
        # Print column labels at bottom
        print("   ", end="")
        for col in range(8):
            print(f"  {chr(97 + col)} ", end="")  # a-h
        print()
    
    def get_piece(self, row, col):
        """Get the piece type at a given square. Returns O(1)."""
        bit = self._square_to_bit(row, col)
        
        piece_map = {
            'WP': 'White Pawn', 'WN': 'White Knight', 'WB': 'White Bishop',
            'WR': 'White Rook', 'WQ': 'White Queen', 'WK': 'White King',
            'BP': 'Black Pawn', 'BN': 'Black Knight', 'BB': 'Black Bishop',
            'BR': 'Black Rook', 'BQ': 'Black Queen', 'BK': 'Black King'
        }
        
        for piece_code, piece_name in piece_map.items():
            if self._get_bit(getattr(self, piece_code), bit):
                return piece_name
        
        return "Empty"
    

    def _init_move_tables(self):
        """Pre-compute move tables for knights and kings."""
        # Knight moves: 8 possible directions
        self.knight_moves = [0] * 64
        self.king_moves = [0] * 64
        
        knight_offsets = [
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1)
        ]
        
        king_offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        
        for square in range(64):
            row, col = square // 8, square % 8
            
            # Knight moves
            knight_bb = 0
            for dr, dc in knight_offsets:
                nr, nc = row + dr, col + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    bit = self._square_to_bit(nr, nc)
                    knight_bb |= (1 << bit)
            self.knight_moves[square] = knight_bb
            
            # King moves
            king_bb = 0
            for dr, dc in king_offsets:
                nr, nc = row + dr, col + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    bit = self._square_to_bit(nr, nc)
                    king_bb |= (1 << bit)
            self.king_moves[square] = king_bb
     
     
     
    def _get_rook_moves(self, square, occupied):
        """Get rook moves using ray-based generation."""
        moves = 0
        row, col = square // 8, square % 8
        
        # Directions: up, down, left, right
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        for dr, dc in directions:
            for i in range(1, 8):
                nr, nc = row + dr * i, col + dc * i
                if not (0 <= nr < 8 and 0 <= nc < 8):
                    break
                
                bit = self._square_to_bit(nr, nc)
                moves |= (1 << bit)
                
                # Stop if we hit a piece
                if self._get_bit(occupied, bit):
                    break
        
        return moves

    def _get_bishop_moves(self, square, occupied):
        """Get bishop moves using ray-based generation."""
        moves = 0
        row, col = square // 8, square % 8
        
        # Directions: diagonals
        directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        
        for dr, dc in directions:
            for i in range(1, 8):
                nr, nc = row + dr * i, col + dc * i
                if not (0 <= nr < 8 and 0 <= nc < 8):
                    break
                
                bit = self._square_to_bit(nr, nc)
                moves |= (1 << bit)
                
                if self._get_bit(occupied, bit):
                    break
        
        return moves       
    
    
    def _get_pawn_moves(self, square, is_white, occupied, enemy_pieces, en_passant_target=None):
        """Get pawn moves including en passant."""
        moves = 0
        row, col = square // 8, square % 8
        
        if is_white:
            if row < 7:
                bit = self._square_to_bit(row + 1, col)
                if not self._get_bit(occupied, bit):
                    moves |= (1 << bit)
                    if row == 1:
                        bit2 = self._square_to_bit(row + 2, col)
                        if not self._get_bit(occupied, bit2):
                            moves |= (1 << bit2)
            
            for dc in [-1, 1]:
                if 0 <= col + dc < 8 and row < 7:
                    bit = self._square_to_bit(row + 1, col + dc)
                    if self._get_bit(enemy_pieces, bit):
                        moves |= (1 << bit)
            
            if en_passant_target is not None and row == 4:
                ep_row, ep_col = en_passant_target // 8, en_passant_target % 8
                if ep_row == row + 1 and abs(ep_col - col) == 1:
                    moves |= (1 << en_passant_target)
        else:
            if row > 0:
                bit = self._square_to_bit(row - 1, col)
                if not self._get_bit(occupied, bit):
                    moves |= (1 << bit)
                    if row == 6:
                        bit2 = self._square_to_bit(row - 2, col)
                        if not self._get_bit(occupied, bit2):
                            moves |= (1 << bit2)
            
            for dc in [-1, 1]:
                if 0 <= col + dc < 8 and row > 0:
                    bit = self._square_to_bit(row - 1, col + dc)
                    if self._get_bit(enemy_pieces, bit):
                        moves |= (1 << bit)
            
            if en_passant_target is not None and row == 3:
                ep_row, ep_col = en_passant_target // 8, en_passant_target % 8
                if ep_row == row - 1 and abs(ep_col - col) == 1:
                    moves |= (1 << en_passant_target)
        
        return moves
    
    def get_all_moves(self, is_white):
        """Get all legal moves for a side. Returns list of (from_square, to_square) tuples.
        Filters out moves that leave the king in check."""
        moves = []
        occupied = self._get_all_occupied()
        friendly = self._get_friendly_pieces(is_white)
        enemy = self._get_enemy_pieces(is_white)
        enemy_attacks = self._get_all_attacks(not is_white, occupied)
        
        # Generate pseudo-legal moves for each piece type
        if is_white:
            moves.extend(self._get_pawn_moves_list(self.WP, True, occupied, enemy, self.en_passant_target))
            moves.extend(self._get_knight_moves_list(self.WN, occupied, friendly))
            moves.extend(self._get_bishop_moves_list(self.WB, occupied, friendly))
            moves.extend(self._get_rook_moves_list(self.WR, occupied, friendly))
            moves.extend(self._get_queen_moves_list(self.WQ, occupied, friendly))
            moves.extend(self._get_king_moves_list(self.WK, occupied, friendly))
            moves.extend(self._get_castling_moves(True, occupied, friendly, enemy_attacks))
        else:
            moves.extend(self._get_pawn_moves_list(self.BP, False, occupied, enemy, self.en_passant_target))
            moves.extend(self._get_knight_moves_list(self.BN, occupied, friendly))
            moves.extend(self._get_bishop_moves_list(self.BB, occupied, friendly))
            moves.extend(self._get_rook_moves_list(self.BR, occupied, friendly))
            moves.extend(self._get_queen_moves_list(self.BQ, occupied, friendly))
            moves.extend(self._get_king_moves_list(self.BK, occupied, friendly))
            moves.extend(self._get_castling_moves(False, occupied, friendly, enemy_attacks))
        
        # Filter out moves that leave the king in check
        legal_moves = [move for move in moves if self.is_legal_move(move[0], move[1], is_white)]
        
        return legal_moves
    
    def _get_pawn_moves_list(self, pawn_bitboard, is_white, occupied, enemy_pieces, en_passant_target=None):
        """Convert pawn bitboard to list of (from, to) moves."""
        moves = []
        pawn_squares = self._bitboard_to_squares(pawn_bitboard)
        
        for from_square in pawn_squares:
            move_bitboard = self._get_pawn_moves(from_square, is_white, occupied, enemy_pieces, en_passant_target)
            to_squares = self._bitboard_to_squares(move_bitboard)
            
            for to_square in to_squares:
                moves.append((from_square, to_square))
        
        return moves
    
    def _get_knight_moves_list(self, knight_bitboard, occupied, friendly):
        """Convert knight bitboard to list of (from, to) moves."""
        moves = []
        knight_squares = self._bitboard_to_squares(knight_bitboard)
        
        for from_square in knight_squares:
            # Get all possible knight moves from lookup table
            move_bitboard = self.knight_moves[from_square]
            # Filter out friendly pieces
            move_bitboard &= ~friendly
            to_squares = self._bitboard_to_squares(move_bitboard)
            
            for to_square in to_squares:
                moves.append((from_square, to_square))
        
        return moves
    
    def _get_bishop_moves_list(self, bishop_bitboard, occupied, friendly):
        """Convert bishop bitboard to list of (from, to) moves."""
        moves = []
        bishop_squares = self._bitboard_to_squares(bishop_bitboard)
        
        for from_square in bishop_squares:
            move_bitboard = self._get_bishop_moves(from_square, occupied)
            # Filter out friendly pieces
            move_bitboard &= ~friendly
            to_squares = self._bitboard_to_squares(move_bitboard)
            
            for to_square in to_squares:
                moves.append((from_square, to_square))
        
        return moves
    
    def _get_rook_moves_list(self, rook_bitboard, occupied, friendly):
        """Convert rook bitboard to list of (from, to) moves."""
        moves = []
        rook_squares = self._bitboard_to_squares(rook_bitboard)
        
        for from_square in rook_squares:
            move_bitboard = self._get_rook_moves(from_square, occupied)
            # Filter out friendly pieces
            move_bitboard &= ~friendly
            to_squares = self._bitboard_to_squares(move_bitboard)
            
            for to_square in to_squares:
                moves.append((from_square, to_square))
        
        return moves
    
    def _get_queen_moves_list(self, queen_bitboard, occupied, friendly):
        """Convert queen bitboard to list of (from, to) moves. Queen = Rook + Bishop."""
        moves = []
        queen_squares = self._bitboard_to_squares(queen_bitboard)
        
        for from_square in queen_squares:
            # Queen moves = rook moves + bishop moves
            rook_moves = self._get_rook_moves(from_square, occupied)
            bishop_moves = self._get_bishop_moves(from_square, occupied)
            move_bitboard = rook_moves | bishop_moves
            # Filter out friendly pieces
            move_bitboard &= ~friendly
            to_squares = self._bitboard_to_squares(move_bitboard)
            
            for to_square in to_squares:
                moves.append((from_square, to_square))
        
        return moves
    
    def _get_king_moves_list(self, king_bitboard, occupied, friendly):
        """Convert king bitboard to list of (from, to) moves."""
        moves = []
        king_squares = self._bitboard_to_squares(king_bitboard)
        
        for from_square in king_squares:
            # Get all possible king moves from lookup table
            move_bitboard = self.king_moves[from_square]
            # Filter out friendly pieces
            move_bitboard &= ~friendly
            to_squares = self._bitboard_to_squares(move_bitboard)
            
            for to_square in to_squares:
                moves.append((from_square, to_square))
        
        return moves
    
    def _get_castling_moves(self, is_white, occupied, friendly, enemy_attacks):
        """Get castling moves."""
        moves = []
        king_square = self._get_king_square(is_white)
        if king_square is None:
            return moves
        
        if is_white:
            # King-side (O-O): e1 -> g1
            if self.castling_rights & 0b1000 and not self._get_bit(occupied, 5) and not self._get_bit(occupied, 6):
                if not self._get_bit(enemy_attacks, 4) and not self._get_bit(enemy_attacks, 5) and not self._get_bit(enemy_attacks, 6):
                    moves.append((4, 6))
            # Queen-side (O-O-O): e1 -> c1
            if self.castling_rights & 0b0100 and not self._get_bit(occupied, 1) and not self._get_bit(occupied, 2) and not self._get_bit(occupied, 3):
                if not self._get_bit(enemy_attacks, 4) and not self._get_bit(enemy_attacks, 3) and not self._get_bit(enemy_attacks, 2):
                    moves.append((4, 2))
        else:
            # King-side (O-O): e8 -> g8
            if self.castling_rights & 0b0010 and not self._get_bit(occupied, 61) and not self._get_bit(occupied, 62):
                if not self._get_bit(enemy_attacks, 60) and not self._get_bit(enemy_attacks, 61) and not self._get_bit(enemy_attacks, 62):
                    moves.append((60, 62))
            # Queen-side (O-O-O): e8 -> c8
            if self.castling_rights & 0b0001 and not self._get_bit(occupied, 57) and not self._get_bit(occupied, 58) and not self._get_bit(occupied, 59):
                if not self._get_bit(enemy_attacks, 60) and not self._get_bit(enemy_attacks, 59) and not self._get_bit(enemy_attacks, 58):
                    moves.append((60, 58))
        
        return moves
    
    def _get_king_square(self, is_white):
        """Get the square index of the king."""
        if is_white:
            king_bitboard = self.WK
        else:
            king_bitboard = self.BK
        
        king_squares = self._bitboard_to_squares(king_bitboard)
        if king_squares:
            return king_squares[0]
        return None
    
    def _get_pawn_attacks(self, square, is_white):
        """Get bitboard of squares that pawns attack from the given square."""
        row, col = square // 8, square % 8
        attacks = 0
        
        if is_white:
            # White pawns attack diagonally upward (row decreases)
            for dc in [-1, 1]:
                if 0 <= col + dc < 8 and row > 0:
                    attack_square = self._square_to_bit(row - 1, col + dc)
                    attacks |= (1 << attack_square)
        else:
            # Black pawns attack diagonally downward (row increases)
            for dc in [-1, 1]:
                if 0 <= col + dc < 8 and row < 7:
                    attack_square = self._square_to_bit(row + 1, col + dc)
                    attacks |= (1 << attack_square)
        
        return attacks
    
    def _get_all_attacks(self, is_white, occupied=None):
        """Get bitboard of all squares attacked by the given side. Optimized with bitwise operations."""
        if occupied is None:
            occupied = self._get_all_occupied()
        
        attacks = 0
        
        if is_white:
            # White pawn attacks - iterate through pawn bitboard
            pawn_bb = self.WP
            while pawn_bb:
                # Find least significant bit (bit-scan forward)
                pawn_sq = (pawn_bb & -pawn_bb).bit_length() - 1
                attacks |= self._get_pawn_attacks(pawn_sq, True)
                pawn_bb &= pawn_bb - 1  # Clear least significant bit
            
            # White knight attacks - use bitwise operations
            knight_bb = self.WN
            while knight_bb:
                knight_sq = (knight_bb & -knight_bb).bit_length() - 1
                attacks |= self.knight_moves[knight_sq]
                knight_bb &= knight_bb - 1
            
            # White bishop/queen diagonal attacks
            bishop_queen = self.WB | self.WQ
            bishop_bb = bishop_queen
            while bishop_bb:
                bishop_sq = (bishop_bb & -bishop_bb).bit_length() - 1
                attacks |= self._get_bishop_moves(bishop_sq, occupied)
                bishop_bb &= bishop_bb - 1
            
            # White rook/queen horizontal/vertical attacks
            rook_queen = self.WR | self.WQ
            rook_bb = rook_queen
            while rook_bb:
                rook_sq = (rook_bb & -rook_bb).bit_length() - 1
                attacks |= self._get_rook_moves(rook_sq, occupied)
                rook_bb &= rook_bb - 1
            
            # White king attacks
            king_bb = self.WK
            while king_bb:
                king_sq = (king_bb & -king_bb).bit_length() - 1
                attacks |= self.king_moves[king_sq]
                king_bb &= king_bb - 1
        else:
            # Black pawn attacks
            pawn_bb = self.BP
            while pawn_bb:
                pawn_sq = (pawn_bb & -pawn_bb).bit_length() - 1
                attacks |= self._get_pawn_attacks(pawn_sq, False)
                pawn_bb &= pawn_bb - 1
            
            # Black knight attacks
            knight_bb = self.BN
            while knight_bb:
                knight_sq = (knight_bb & -knight_bb).bit_length() - 1
                attacks |= self.knight_moves[knight_sq]
                knight_bb &= knight_bb - 1
            
            # Black bishop/queen diagonal attacks
            bishop_queen = self.BB | self.BQ
            bishop_bb = bishop_queen
            while bishop_bb:
                bishop_sq = (bishop_bb & -bishop_bb).bit_length() - 1
                attacks |= self._get_bishop_moves(bishop_sq, occupied)
                bishop_bb &= bishop_bb - 1
            
            # Black rook/queen horizontal/vertical attacks
            rook_queen = self.BR | self.BQ
            rook_bb = rook_queen
            while rook_bb:
                rook_sq = (rook_bb & -rook_bb).bit_length() - 1
                attacks |= self._get_rook_moves(rook_sq, occupied)
                rook_bb &= rook_bb - 1
            
            # Black king attacks
            king_bb = self.BK
            while king_bb:
                king_sq = (king_bb & -king_bb).bit_length() - 1
                attacks |= self.king_moves[king_sq]
                king_bb &= king_bb - 1
        
        return attacks
    
    def _is_square_attacked(self, square, is_white):
        """Check if a square is attacked by enemy pieces. Optimized version."""
        # Get all squares attacked by enemy (includes pawn attacks)
        occupied = self._get_all_occupied()
        enemy_attacks = self._get_all_attacks(not is_white, occupied)
        
        # Check if the square bit is set in the attack bitboard
        return self._get_bit(enemy_attacks, square) == 1
    
    def is_in_check(self, is_white):
        """Check if the king is in check."""
        king_square = self._get_king_square(is_white)
        if king_square is None:
            return False
        
        # Explicitly check pawn diagonal attacks first (ensures pawn checks are detected)
        # This is important because pawns attack diagonally, not along their movement direction
        enemy_pawns = self.BP if is_white else self.WP
        pawn_bb = enemy_pawns
        while pawn_bb:
            # Get next pawn square
            pawn_sq = (pawn_bb & -pawn_bb).bit_length() - 1
            # Calculate which squares this pawn attacks diagonally
            pawn_attacks = self._get_pawn_attacks(pawn_sq, not is_white)
            # Check if the king's square is attacked by this pawn
            if self._get_bit(pawn_attacks, king_square):
                # King is in check by a pawn
                return True
            # Remove this pawn from bitboard
            pawn_bb &= pawn_bb - 1
        
        # Check all other attacks (knights, bishops, rooks, queens, king)
        return self._is_square_attacked(king_square, is_white)
    
    def _make_move_temp(self, from_square, to_square, is_white):
        """Temporarily make a move and return the state for undoing.
        Returns a tuple of (piece_type_from, piece_type_to, captured_piece) for undo."""
        # Find what piece is moving
        piece_type_from = None
        piece_type_to = None
        captured_piece = None
        
        # Check all piece types to find the moving piece
        piece_types = ['WP', 'WN', 'WB', 'WR', 'WQ', 'WK', 'BP', 'BN', 'BB', 'BR', 'BQ', 'BK']
        for pt in piece_types:
            if self._get_bit(getattr(self, pt), from_square):
                piece_type_from = pt
                break
        
        # Check if there's a captured piece (before moving)
        for pt in piece_types:
            if self._get_bit(getattr(self, pt), to_square):
                captured_piece = pt
                break
        
        # IMPORTANT: Remove captured piece FIRST (before moving our piece)
        # This ensures the occupied board state is correct for attack calculations
        if captured_piece:
            setattr(self, captured_piece, getattr(self, captured_piece) & ~(1 << to_square))
        
        # Move the piece to the destination
        if piece_type_from:
            # Clear from square
            setattr(self, piece_type_from, getattr(self, piece_type_from) & ~(1 << from_square))
            # Set to square
            setattr(self, piece_type_from, getattr(self, piece_type_from) | (1 << to_square))
        
        return (piece_type_from, piece_type_to, captured_piece)
    
    def _unmake_move_temp(self, from_square, to_square, move_state):
        """Undo a temporary move. Must restore in reverse order of _make_move_temp."""
        piece_type_from, piece_type_to, captured_piece = move_state
        
        # Move piece back first (reverse of moving forward)
        if piece_type_from:
            # Clear to square (where piece currently is)
            setattr(self, piece_type_from, getattr(self, piece_type_from) & ~(1 << to_square))
            # Set from square (original position)
            setattr(self, piece_type_from, getattr(self, piece_type_from) | (1 << from_square))
        
        # Restore captured piece last (reverse of removing it first)
        if captured_piece:
            setattr(self, captured_piece, getattr(self, captured_piece) | (1 << to_square))
    
    def is_legal_move(self, from_square, to_square, is_white):
        """Check if a move is legal (doesn't leave the king in check). Optimized version."""
        # Find what piece is moving (to check if it's the king)
        piece_type_from = None
        piece_types = ['WP', 'WN', 'WB', 'WR', 'WQ', 'WK', 'BP', 'BN', 'BB', 'BR', 'BQ', 'BK']
        for pt in piece_types:
            if self._get_bit(getattr(self, pt), from_square):
                piece_type_from = pt
                break
        
        if piece_type_from is None:
            return False
        
        # Check if this is a king move
        is_king_move = (piece_type_from == 'WK' and is_white) or (piece_type_from == 'BK' and not is_white)
        
        # For king moves, check if destination square is attacked BEFORE making the move
        # This ensures we catch attacks from pawns, pieces, and enemy king
        if is_king_move:
            # Explicitly check pawn diagonal attacks first (most common king move error)
            # Pawns attack diagonally, which can be easy to miss
            enemy_pawns = self.BP if is_white else self.WP
            pawn_bb = enemy_pawns
            while pawn_bb:
                # Get next pawn square
                pawn_sq = (pawn_bb & -pawn_bb).bit_length() - 1
                # Calculate which squares this pawn attacks diagonally
                pawn_attacks = self._get_pawn_attacks(pawn_sq, not is_white)
                # Check if the destination square is attacked by this pawn
                if self._get_bit(pawn_attacks, to_square):
                    # King cannot move to square attacked by enemy pawn
                    return False
                # Remove this pawn from bitboard
                pawn_bb &= pawn_bb - 1
            
            # Check if the destination square is currently attacked by enemy pieces
            # This includes all pieces except pawns (already checked above)
            occupied_before = self._get_all_occupied()
            if self._is_square_attacked_fast(to_square, is_white, occupied_before):
                return False
            
            # Also check if moving to a square adjacent to the enemy king (kings can't be adjacent)
            enemy_king = self.BK if is_white else self.WK
            enemy_king_squares = self._bitboard_to_squares(enemy_king)
            if enemy_king_squares:
                enemy_king_sq = enemy_king_squares[0]
                # Check if to_square is in the enemy king's attack range (adjacent squares)
                enemy_king_attacks = self.king_moves[enemy_king_sq]
                if self._get_bit(enemy_king_attacks, to_square):
                    # Kings cannot be adjacent - this move is illegal
                    return False
        
        # Make the move temporarily
        move_state = self._make_move_temp(from_square, to_square, is_white)
        
        # Determine the king's position after the move
        if is_king_move:
            # If the king moved, its new position is to_square
            king_square = to_square
        else:
            # Otherwise, get the king's current position
            king_square = self._get_king_square(is_white)
            if king_square is None:
                self._unmake_move_temp(from_square, to_square, move_state)
                return False
        
        # Recalculate occupied board after move (captured piece removed, piece moved)
        occupied_after = self._get_all_occupied()
        
        # Check if the king's square is attacked by the opponent
        in_check = self._is_square_attacked_fast(king_square, is_white, occupied_after)
        
        # Undo the move
        self._unmake_move_temp(from_square, to_square, move_state)
        
        # Move is legal if it doesn't leave the king in check
        return not in_check
    
    def _is_square_attacked_fast(self, square, is_white, occupied):
        """Fast version that accepts pre-computed occupied bitboard."""
        # Get all squares attacked by enemy
        enemy_attacks = self._get_all_attacks(not is_white, occupied)
        
        # Check if the square bit is set in the attack bitboard
        return self._get_bit(enemy_attacks, square) == 1
    
    def _get_all_occupied(self):
        """Get bitboard of all occupied squares."""
        return (self.WP | self.WN | self.WB | self.WR | self.WQ | self.WK |
                self.BP | self.BN | self.BB | self.BR | self.BQ | self.BK)
    
    def _get_friendly_pieces(self, is_white):
        """Get bitboard of friendly pieces."""
        if is_white:
            return self.WP | self.WN | self.WB | self.WR | self.WQ | self.WK
        else:
            return self.BP | self.BN | self.BB | self.BR | self.BQ | self.BK
    
    def _get_enemy_pieces(self, is_white):
        """Get bitboard of enemy pieces."""
        if is_white:
            return self.BP | self.BN | self.BB | self.BR | self.BQ | self.BK
        else:
            return self.WP | self.WN | self.WB | self.WR | self.WQ | self.WK
    
    def _bitboard_to_squares(self, bitboard):
        """Convert a bitboard to a list of square indices (0-63)."""
        squares = []
        for square in range(64):
            if self._get_bit(bitboard, square):
                squares.append(square)
        return squares
    
    def execute_move(self, from_square, to_square, promotion_piece='Q'):
        """Execute a move. promotion_piece: 'Q', 'R', 'B', 'N' for pawn promotion."""
        piece_type_from = None
        piece_types = ['WP', 'WN', 'WB', 'WR', 'WQ', 'WK', 'BP', 'BN', 'BB', 'BR', 'BQ', 'BK']
        
        for pt in piece_types:
            if self._get_bit(getattr(self, pt), from_square):
                piece_type_from = pt
                break
        
        if not piece_type_from:
            return None
        
        captured_piece = None
        for pt in piece_types:
            if self._get_bit(getattr(self, pt), to_square):
                captured_piece = pt
                break
        
        # Handle en passant capture
        en_passant_capture = None
        if piece_type_from in ['WP', 'BP'] and to_square == self.en_passant_target:
            if piece_type_from == 'WP':
                ep_square = to_square - 8
                if self._get_bit(self.BP, ep_square):
                    self.BP &= ~(1 << ep_square)
                    en_passant_capture = 'BP'
            else:
                ep_square = to_square + 8
                if self._get_bit(self.WP, ep_square):
                    self.WP &= ~(1 << ep_square)
                    en_passant_capture = 'WP'
        
        # Handle castling
        if piece_type_from in ['WK', 'BK'] and abs(from_square - to_square) == 2:
            if to_square > from_square:  # King-side
                rook_from = to_square + 1
                rook_to = to_square - 1
            else:  # Queen-side
                rook_from = to_square - 2
                rook_to = to_square + 1
            rook_type = 'WR' if piece_type_from == 'WK' else 'BR'
            setattr(self, rook_type, getattr(self, rook_type) & ~(1 << rook_from))
            setattr(self, rook_type, getattr(self, rook_type) | (1 << rook_to))
        
        # Handle pawn promotion
        row = to_square // 8
        is_pawn = piece_type_from in ['WP', 'BP']
        is_promotion = (is_pawn and ((piece_type_from == 'WP' and row == 7) or (piece_type_from == 'BP' and row == 0)))
        
        if is_promotion:
            promo_map = {'Q': 'Q', 'R': 'R', 'B': 'B', 'N': 'N'}
            color = 'W' if piece_type_from == 'WP' else 'B'
            new_piece = color + promo_map.get(promotion_piece, 'Q')
            setattr(self, piece_type_from, getattr(self, piece_type_from) & ~(1 << from_square))
            setattr(self, new_piece, getattr(self, new_piece) | (1 << to_square))
        else:
            setattr(self, piece_type_from, getattr(self, piece_type_from) & ~(1 << from_square))
            setattr(self, piece_type_from, getattr(self, piece_type_from) | (1 << to_square))
        
        if captured_piece:
            setattr(self, captured_piece, getattr(self, captured_piece) & ~(1 << to_square))
        
        # Update castling rights
        if piece_type_from == 'WK':
            self.castling_rights &= 0b0011
        elif piece_type_from == 'BK':
            self.castling_rights &= 0b1100
        elif piece_type_from == 'WR':
            if from_square == 0:
                self.castling_rights &= 0b1011
            elif from_square == 7:
                self.castling_rights &= 0b0111
        elif piece_type_from == 'BR':
            if from_square == 56:
                self.castling_rights &= 0b1110
            elif from_square == 63:
                self.castling_rights &= 0b1101
        
        # Update en passant target
        new_en_passant = None
        if piece_type_from in ['WP', 'BP']:
            from_row = from_square // 8
            to_row = to_square // 8
            if piece_type_from == 'WP' and from_row == 1 and to_row == 3:
                new_en_passant = to_square - 8
            elif piece_type_from == 'BP' and from_row == 6 and to_row == 4:
                new_en_passant = to_square + 8
        self.en_passant_target = new_en_passant
        
        return captured_piece or en_passant_capture
    
    def is_checkmate(self, is_white):
        """Check if the side is in checkmate."""
        # Must be in check
        if not self.is_in_check(is_white):
            return False
        
        # Must have no legal moves
        moves = self.get_all_moves(is_white)
        return len(moves) == 0
    
    def is_stalemate(self, is_white):
        """Check if the side is in stalemate."""
        # Must NOT be in check
        if self.is_in_check(is_white):
            return False
        
        # Must have no legal moves
        moves = self.get_all_moves(is_white)
        return len(moves) == 0
    