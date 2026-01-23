import sys
import os
from typing import Dict, Optional

# Add project root and backend to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
backend_path = os.path.join(project_root, 'backend')
sys.path.insert(0, project_root)
sys.path.insert(0, backend_path)

from backend.game import Game
from backend.mcts import MCTS
from backend.alphazero_net import AlphaZeroNet

class GameManager:
    """Manages active chess games."""
    
    def __init__(self, model_path: Optional[str] = None):
        self.games: Dict[str, Game] = {}
        self.network = None
        self.mcts = None
        
        # Set default model path
        if model_path is None:
            chess_data_dir = "/Volumes/CHESSDATA"
            model_path = os.path.join(chess_data_dir, "alphazero_model.pkl")
        
        # Load trained model
        if os.path.exists(model_path):
            try:
                self.network = AlphaZeroNet()
                self.network.load(model_path)
                self.mcts = MCTS(self.network, num_simulations=200)
                print(f"✓ Loaded model from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load model: {e}")
                print("Using random network weights")
                self.network = AlphaZeroNet()
                self.mcts = MCTS(self.network, num_simulations=200)
        else:
            print(f"Warning: Model not found at {model_path}")
            print("Using random network weights")
            self.network = AlphaZeroNet()
            self.mcts = MCTS(self.network, num_simulations=200)
    
    def create_game(self, game_id: str = "default") -> Game:
        """Create a new game."""
        game = Game()
        self.games[game_id] = game
        return game
    
    def get_game(self, game_id: str = "default") -> Game:
        """Get an existing game or create a new one."""
        if game_id not in self.games:
            return self.create_game(game_id)
        return self.games[game_id]
    
    def delete_game(self, game_id: str = "default"):
        """Delete a game."""
        if game_id in self.games:
            del self.games[game_id]
    
    def get_ai_move(self, game_id: str = "default"):
        """Get AI's move using MCTS."""
        if self.mcts is None:
            raise RuntimeError("MCTS not initialized")
        
        game = self.get_game(game_id)
        
        if game.game_over:
            return None
        
        # Get MCTS policy
        policy = self.mcts.search(game.board, game.side_to_move)
        
        # Select best move
        legal_moves = game.get_legal_moves()
        if not legal_moves:
            return None
        
        best_move = None
        best_prob = -1
        
        for move in legal_moves:
            from_sq, to_sq = move
            move_index = from_sq * 64 + to_sq
            if move_index < len(policy) and policy[move_index] > best_prob:
                best_prob = policy[move_index]
                best_move = move
        
        return best_move
    
    def get_board_state(self, game_id: str = "default") -> list:
        """Get board state as list of squares with pieces."""
        game = self.get_game(game_id)
        board = game.board
        squares = []
        
        piece_types = ['WP', 'WN', 'WB', 'WR', 'WQ', 'WK',
                      'BP', 'BN', 'BB', 'BR', 'BQ', 'BK']
        
        # Initialize all squares as empty
        for square in range(64):
            squares.append({"square": square, "piece": None})
        
        # Fill in pieces
        for piece_type in piece_types:
            bitboard = getattr(board, piece_type)
            for square in range(64):
                if board._get_bit(bitboard, square):
                    squares[square]["piece"] = piece_type
        
        return squares
