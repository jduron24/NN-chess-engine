class Piece:
    def __init__(self, piece_type=None):
        self.WP = 0  # white pawns
        self.WN = 0  # white knights
        self.WB = 0
        self.WR = 0
        self.WQ = 0
        self.WK = 0

        self.BP = 0
        self.BN = 0
        self.BB = 0
        self.BR = 0
        self.BQ = 0
        self.BK = 0

        self.side_to_move = 0  # 0 = white, 1 = black
        self.piece_type = piece_type  # Store the piece type directly
        
    def __str__(self):
        # Return 1 if any piece is set, 0 if empty
        return str(sum([
            self.WP, self.WN, self.WB, self.WR, self.WQ, self.WK,
            self.BP, self.BN, self.BB, self.BR, self.BQ, self.BK
        ]))