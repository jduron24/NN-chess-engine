"""
Test case: White pawn checks black king, black king cannot move
Scenario:
- White pawn on e8 (as specified by user)
- Black king on e8 (NOTE: e9 doesn't exist in chess, so interpreting as e8)
- Black king's turn to move
- Black king attempts to move to f8 (should be blocked because pawn attacks f8)

NOTE: Standard chess board is 8x8 (ranks 1-8, files a-h).
If user meant e9/f9, they likely meant rank 8, so:
- White pawn on e7 (attacks d8 and f8 diagonally)
- Black king on e8
- Black king attempts to move to f8

This test covers the case where white pawn on e7 checks black king on e8.
"""

from board import Board
from game import Game

def test_pawn_check_blocking_king_move():
    """Test that black king cannot move when white pawn is checking."""
    
    # Create a new game
    game = Game()
    
    # Clear the board (set all bitboards to 0)
    game.board.WP = 0
    game.board.WN = 0
    game.board.WB = 0
    game.board.WR = 0
    game.board.WQ = 0
    game.board.WK = 0
    game.board.BP = 0
    game.board.BN = 0
    game.board.BB = 0
    game.board.BR = 0
    game.board.BQ = 0
    game.board.BK = 0
    
    # Set up the test position
    # Coordinate system: row 0 = top (rank 8, black back rank), row 7 = bottom (rank 1, white back rank)
    # Column: 0=a, 1=b, 2=c, 3=d, 4=e, 5=f, 6=g, 7=h
    # Notation: rank = 8 - row, so e8 (rank 8) = row 0, e7 (rank 7) = row 1
    
    # White pawn on e7
    # e7 = e-file (col 4), rank 7 → row = 8 - 7 = 1
    pawn_row = 1
    pawn_col = 4  # e-file
    pawn_square = game.board._square_to_bit(pawn_row, pawn_col)
    game.board.WP = game.board._set_bit(game.board.WP, pawn_square)
    
    # Black king on e8
    # e8 = e-file (col 4), rank 8 → row = 8 - 8 = 0
    king_row = 0
    king_col = 4  # e-file
    king_square = game.board._square_to_bit(king_row, king_col)
    game.board.BK = game.board._set_bit(game.board.BK, king_square)
    
    # White king (required, but can be anywhere safe, e.g., e1)
    white_king_row = 7  # e1 = rank 1 → row = 8 - 1 = 7
    white_king_col = 4  # e-file
    white_king_square = game.board._square_to_bit(white_king_row, white_king_col)
    game.board.WK = game.board._set_bit(game.board.WK, white_king_square)
    
    # Set turn to black
    game.side_to_move = False  # False = Black to move
    
    # Display the board
    print("=" * 60)
    print("TEST CASE: White Pawn Checking Black King")
    print("=" * 60)
    print("\nInitial Position:")
    game.board.print_board()
    
    # Helper function to convert square to notation
    def square_to_notation(square):
        row = square // 8
        col = square % 8
        file = chr(97 + col)  # a-h
        rank = 8 - row
        return f"{file}{rank}"
    
    # Convert squares to notation for display
    pawn_notation = square_to_notation(pawn_square)
    king_notation = square_to_notation(king_square)
    
    print(f"\nWhite pawn on: {pawn_notation} (row {pawn_row}, col {pawn_col})")
    print(f"Black king on: {king_notation} (row {king_row}, col {king_col})")
    print(f"Current player: {game.get_current_player()}")
    
    # Check if black king is in check
    is_check = game.board.is_in_check(False)  # False = checking black
    print(f"\nIs black king in check? {is_check}")
    
    # Calculate where white pawn attacks
    pawn_attacks = game.board._get_pawn_attacks(pawn_square, True)  # True = white pawn
    print(f"\nWhite pawn on {pawn_notation} attacks:")
    for i in range(64):
        if game.board._get_bit(pawn_attacks, i):
            attack_notation = square_to_notation(i)
            row = i // 8
            col = i % 8
            print(f"  - {attack_notation} (row {row}, col {col})")
    
    # Get all legal moves for black
    legal_moves = game.get_legal_moves()
    print(f"\nLegal moves for black: {len(legal_moves)}")
    for from_sq, to_sq in legal_moves:
        from_notation = square_to_notation(from_sq)
        to_notation = square_to_notation(to_sq)
        print(f"  - {from_notation} -> {to_notation}")
    
    # Try to move black king from e8 to f8
    # f8: f-file (col 5), rank 8 → row = 8 - 8 = 0
    f8_row = 0
    f8_col = 5  # f-file
    f8_square = game.board._square_to_bit(f8_row, f8_col)
    f8_notation = square_to_notation(f8_square)
    
    print(f"\n" + "=" * 60)
    print(f"ATTEMPTING: Black king moves from {king_notation} to {f8_notation}")
    print("=" * 60)
    
    # Check if f8 is attacked by white pawn
    is_f8_attacked = game.board._get_bit(pawn_attacks, f8_square)
    print(f"Is {f8_notation} attacked by white pawn? {is_f8_attacked}")
    
    # Check if the move is legal
    is_legal = game.board.is_legal_move(king_square, f8_square, False)  # False = black
    print(f"Is move from {king_notation} to {f8_notation} legal? {is_legal}")
    
    # Try to make the move
    success, message = game.make_move(king_square, f8_square)
    print(f"Move result: {message}")
    print(f"Move successful? {success}")
    
    # Expected result
    print(f"\n" + "=" * 60)
    print("EXPECTED RESULT:")
    print("=" * 60)
    print("- Black king should be in check ✓" if is_check else "- Black king should be in check ✗")
    print(f"- f8 should be attacked by white pawn: {is_f8_attacked} {'✓' if is_f8_attacked else '✗'}")
    print(f"- Move should be illegal (king cannot move into check): {not is_legal} {'✓' if not is_legal else '✗'}")
    print(f"- Move attempt should fail: {not success} {'✓' if not success else '✗'}")
    
    print("\n" + "=" * 60)
    print("Test Complete")
    print("=" * 60)

if __name__ == "__main__":
    test_pawn_check_blocking_king_move()
