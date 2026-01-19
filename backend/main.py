from board import Board
from game import Game

def main():
    # Create a new game
    game = Game()
    
    # Display the board
    game.board.print_board()
    
    # Show game status
    print(f"\nStatus: {game.get_status()}")
    print(f"Current player: {game.get_current_player()}")
    
    # Show some legal moves
    moves = game.get_legal_moves()
    print(f"\nLegal moves available: {len(moves)}")
    if moves:
        print("Sample moves (first 5):")
        for i, (from_sq, to_sq) in enumerate(moves[:5]):
            from_notation = game.square_to_notation(from_sq)
            to_notation = game.square_to_notation(to_sq)
            print(f"  {i+1}. {from_notation} -> {to_notation}")
    
    # Example: Make a move using notation
    print("\n" + "="*50)
    print("Example: Making a move (e2 -> e4)")
    print("="*50)
    success, message = game.make_move_notation('e2', 'e4')
    print(f"Move result: {message}")
    
    if success:
        game.board.print_board()
        print(f"\nStatus: {game.get_status()}")
        print(f"Current player: {game.get_current_player()}")

if __name__ == "__main__":
    main()