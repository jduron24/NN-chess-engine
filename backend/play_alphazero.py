from game import Game
from board_encoder import encode_board, decode_move
from mcts import MCTS
from alphazero_net import AlphaZeroNet

def play_against_alphazero(model_path="alphazero_model_final.pkl"):
    """Play against AlphaZero AI."""
    # Load network
    network = AlphaZeroNet()
    try:
        network.load(model_path)
        print(f"Loaded model from {model_path}")
    except:
        print(f"Could not load {model_path}, using random weights")
    
    # Initialize MCTS
    mcts = MCTS(network, num_simulations=200)
    
    game = Game()
    
    print("=" * 60)
    print("Chess vs AlphaZero")
    print("=" * 60)
    print("\nChoose your side:")
    print("1. White (play first)")
    print("2. Black (AI plays first)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    player_is_white = (choice == "1")
    
    print(f"\nYou are playing as {'White' if player_is_white else 'Black'}")
    print("Enter moves in algebraic notation (e.g., 'e2 e4')")
    print("Type 'quit' to exit\n")
    
    game.board.print_board()
    
    while not game.game_over:
        current_player = game.get_current_player()
        is_player_turn = (current_player == 'white') == player_is_white
        
        print(f"\n{'='*60}")
        print(f"Status: {game.get_status()}")
        print(f"{'='*60}")
        
        if is_player_turn:
            # Player's turn
            print(f"\nYour turn ({current_player.capitalize()})")
            moves = game.get_legal_moves()
            print(f"Legal moves available: {len(moves)}")
            
            move_input = input("\nEnter your move (from to, e.g., 'e2 e4'): ").strip().lower()
            
            if move_input == 'quit':
                break
            
            parts = move_input.split()
            if len(parts) != 2:
                print("Invalid format! Use 'from to' (e.g., 'e2 e4')")
                continue
            
            from_notation, to_notation = parts[0], parts[1]
            success, message = game.make_move_notation(from_notation, to_notation)
            
            if success:
                print(f"\n✓ {message}")
                game.board.print_board()
            else:
                print(f"\n✗ {message}")
        
        else:
            # AlphaZero's turn
            print(f"\nAlphaZero's turn ({current_player.capitalize()})")
            print("Thinking...")
            
            # Get MCTS policy
            policy = mcts.search(game.board, game.side_to_move)
            
            # Select best move
            legal_moves = game.get_legal_moves()
            if not legal_moves:
                break
            
            best_move = None
            best_prob = -1
            
            for move in legal_moves:
                from_sq, to_sq = move
                move_index = from_sq * 64 + to_sq
                if move_index < len(policy) and policy[move_index] > best_prob:
                    best_prob = policy[move_index]
                    best_move = move
            
            if best_move:
                from_sq, to_sq = best_move
                from_notation = game.square_to_notation(from_sq)
                to_notation = game.square_to_notation(to_sq)
                
                print(f"AlphaZero plays: {from_notation} -> {to_notation}")
                
                success, message = game.make_move(from_sq, to_sq)
                
                if success:
                    print(f"✓ {message}")
                    game.board.print_board()
                else:
                    print(f"✗ Error: {message}")
                    break
    
    if game.game_over:
        print("\n" + "="*60)
        print("GAME OVER")
        print("="*60)
        if game.winner:
            if (game.winner == 'white') == player_is_white:
                print("🎉 Congratulations! You won!")
            else:
                print("😔 AlphaZero won!")
        else:
            print("🤝 The game ended in a draw!")

if __name__ == "__main__":
    play_against_alphazero()