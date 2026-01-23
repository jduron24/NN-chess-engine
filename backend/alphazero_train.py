import numpy as np
import random
import pickle
import os
from game import Game
from board_encoder import encode_board, moves_to_policy_vector
from mcts import MCTS
from alphazero_net import AlphaZeroNet

class AlphaZeroTrainer:
    """AlphaZero self-play training."""
    
    def __init__(self, network, num_simulations=100, temperature=1.0):
        """
        Initialize trainer.
        
        Args:
            network: Neural network
            num_simulations: MCTS simulations per move
            temperature: Temperature for move selection (1.0 = exploration, 0.0 = exploitation)
        """
        self.network = network
        self.mcts = MCTS(network, num_simulations=num_simulations)
        self.temperature = temperature
        self.training_data = []
    
    def self_play_game(self):
        """Play one self-play game and return training data."""
        game = Game()
        game_data = []
        
        move_count = 0
        while not game.game_over and move_count < 500:  # Max game length
            # Get MCTS policy
            policy = self.mcts.search(game.board, game.side_to_move)
            
            # Select move with temperature
            legal_moves = game.get_legal_moves()
            if not legal_moves:
                break
            
            # Create move probabilities for legal moves only
            move_probs = {}
            total_prob = 0.0
            
            for move in legal_moves:
                from_sq, to_sq = move
                move_index = from_sq * 64 + to_sq
                if move_index < len(policy) and policy[move_index] > 0:
                    prob = policy[move_index] ** (1.0 / self.temperature)
                    move_probs[move] = prob
                    total_prob += prob
            
            # Normalize or use uniform distribution if all probabilities are zero
            if total_prob > 1e-10:
                for move in move_probs:
                    move_probs[move] /= total_prob
            else:
                # Fall back to uniform distribution
                uniform_prob = 1.0 / len(legal_moves)
                for move in legal_moves:
                    move_probs[move] = uniform_prob
                total_prob = 1.0
            
            # Ensure we have probabilities for all legal moves
            if len(move_probs) != len(legal_moves):
                # Some moves weren't in policy - add them with uniform probability
                uniform_prob = 1.0 / len(legal_moves)
                for move in legal_moves:
                    if move not in move_probs:
                        move_probs[move] = uniform_prob
                # Renormalize
                total_prob = sum(move_probs.values())
                if total_prob > 0:
                    for move in move_probs:
                        move_probs[move] /= total_prob
            
            # Sample move
            moves = list(move_probs.keys())
            probs = [move_probs[move] for move in moves]
            
            # Final safety check - ensure probabilities sum to 1
            probs_sum = sum(probs)
            if probs_sum > 1e-10:
                probs = [p / probs_sum for p in probs]
            else:
                # Last resort: uniform distribution
                probs = [1.0 / len(moves)] * len(moves)
            
            selected_move = np.random.choice(len(moves), p=probs)
            from_sq, to_sq = moves[selected_move]
            
            # Store position and policy
            features = encode_board(game.board, game.side_to_move)
            game_data.append((features, policy))
            
            # Make move
            game.make_move(from_sq, to_sq)
            move_count += 1
        
        # Determine outcome
        if game.winner == 'white':
            outcome = 1.0
        elif game.winner == 'black':
            outcome = -1.0
        else:
            outcome = 0.0
        
        # Create training examples with outcomes
        training_examples = []
        for i, (features, policy) in enumerate(game_data):
            # Outcome from perspective of player who made the move
            # Alternate perspective each move
            value = outcome if i % 2 == 0 else -outcome
            training_examples.append((features, policy, value))
        
        return training_examples
    
    def train(self, num_games=100, epochs_per_batch=10, batch_size=32):
        """Train the network through self-play."""
        print("=" * 60)
        print("AlphaZero Self-Play Training")
        print("=" * 60)
        
        for iteration in range(num_games):
            print(f"\nIteration {iteration + 1}/{num_games}")
            
            # Self-play
            print("  Playing self-play game...")
            game_data = self.self_play_game()
            self.training_data.extend(game_data)
            
            # Keep only recent data (replay buffer)
            if len(self.training_data) > 10000:
                self.training_data = self.training_data[-10000:]
            
            # Train on batch
            if len(self.training_data) >= batch_size:
                print(f"  Training on {len(self.training_data)} positions...")
                self._train_batch(epochs_per_batch, batch_size)
            
            # Save periodically
            if (iteration + 1) % 10 == 0:
                self.network.save(f"alphazero_model_iter_{iteration + 1}.pkl")
                self.save_training_data(f"training_data_iter_{iteration + 1}.pkl")
                print(f"  Model and training data saved")
    
    def _train_batch(self, epochs, batch_size):
        """Train on a batch of data."""
        for epoch in range(epochs):
            # Shuffle data
            random.shuffle(self.training_data)
            
            total_policy_loss = 0
            total_value_loss = 0
            num_batches = 0
            
            # Process in batches
            for i in range(0, len(self.training_data), batch_size):
                batch = self.training_data[i:i + batch_size]
                
                # Prepare batch
                X = np.vstack([ex[0] for ex in batch])
                y_policy = np.array([ex[1] for ex in batch])
                y_value = np.array([[ex[2]] for ex in batch])
                
                # Normalize policies to ensure they sum to 1 (fix any numerical issues)
                policy_sums = np.sum(y_policy, axis=1, keepdims=True)
                policy_sums = np.where(policy_sums > 1e-10, policy_sums, 1.0)
                y_policy = y_policy / policy_sums
                
                # Replace any NaN or Inf with zeros and renormalize
                y_policy = np.nan_to_num(y_policy, nan=0.0, posinf=0.0, neginf=0.0)
                policy_sums = np.sum(y_policy, axis=1, keepdims=True)
                policy_sums = np.where(policy_sums > 1e-10, policy_sums, 1.0)
                y_policy = y_policy / policy_sums
                
                # Clip value to valid range
                y_value = np.clip(y_value, -1.0, 1.0)
                y_value = np.nan_to_num(y_value, nan=0.0, posinf=1.0, neginf=-1.0)
                
                # Train step
                policy_loss, value_loss = self.network.train_step(X, y_policy, y_value)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                num_batches += 1
            
            if num_batches > 0:
                avg_policy_loss = total_policy_loss / num_batches
                avg_value_loss = total_value_loss / num_batches
                print(f"    Epoch {epoch + 1}: Policy Loss: {avg_policy_loss:.6f}, Value Loss: {avg_value_loss:.6f}")
    
    def save_training_data(self, filepath):
        """Save training data to disk."""
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(self.training_data, f)
            print(f"  Training data saved: {len(self.training_data)} positions -> {filepath}")
        except Exception as e:
            print(f"  Error saving training data: {e}")
    
    def load_training_data(self, filepath):
        """Load training data from disk."""
        try:
            with open(filepath, 'rb') as f:
                self.training_data = pickle.load(f)
            print(f"  Training data loaded: {len(self.training_data)} positions from {filepath}")
        except Exception as e:
            print(f"  Error loading training data: {e}")
    
    def train_one_game(self, train_network=True, epochs_per_game=1, batch_size=32, 
                       model_path="alphazero_model.pkl", data_path="training_data.pkl"):
        """
        Play one self-play game, save training data, and optionally train the network.
        
        Args:
            train_network: If True, train the network after adding game data
            epochs_per_game: Number of training epochs to run
            batch_size: Batch size for training
            model_path: Path to save/load model
            data_path: Path to save/load training data
        
        Returns:
            Number of positions collected from this game
        """
        print("\n" + "=" * 60)
        print("Playing one self-play game...")
        print("=" * 60)
        
        # Play one game
        game_examples = self.self_play_game()
        print(f"Game finished: {len(game_examples)} positions collected")
        
        # Add to training data
        self.training_data.extend(game_examples)
        print(f"Total training positions: {len(self.training_data)}")
        
        # Save training data after each game
        self.save_training_data(data_path)
        
        # Train network if requested and we have enough data
        if train_network and len(self.training_data) >= batch_size:
            print(f"\nTraining network on {len(self.training_data)} positions...")
            self._train_batch(epochs=epochs_per_game, batch_size=batch_size)
            
            # Save model after training
            self.network.save(model_path)
            print(f"✓ Model saved to {model_path}")
        elif train_network:
            print(f"\nNot enough data to train yet (need {batch_size}, have {len(self.training_data)})")
        
        return len(game_examples)

def main():
    """Main training function - trains one game at a time."""
    # Use /Volumes/CHESSDATA/ for model and training data
    chess_data_dir = "/Volumes/CHESSDATA"
    model_path = os.path.join(chess_data_dir, "alphazero_model.pkl")
    data_path = os.path.join(chess_data_dir, "training_data.pkl")
    
    # Initialize network
    network = AlphaZeroNet(
        input_size=774,
        hidden_sizes=[256, 256, 128],
        learning_rate=0.001
    )
    
    # Load existing model if available
    if os.path.exists(model_path):
        try:
            network.load(model_path)
            print(f"✓ Loaded existing model from {model_path}")
        except Exception as e:
            print(f"Could not load model: {e}, starting with fresh model")
    
    # Initialize trainer
    trainer = AlphaZeroTrainer(
        network,
        num_simulations=50,  # Start small, increase as it improves
        temperature=1.0
    )
    
    # Load existing training data if available
    if os.path.exists(data_path):
        trainer.load_training_data(data_path)
    
    print(f"\nStarting training session")
    print(f"Model will be saved to: {model_path}")
    print(f"Training data will be saved to: {data_path}")
    print(f"Current training positions: {len(trainer.training_data)}")
    
    # Train one game at a time
    game_count = 0
    while True:
        game_count += 1
        
        # Train one game (saves data automatically)
        trainer.train_one_game(
            train_network=True,
            epochs_per_game=1,
            batch_size=32,
            model_path=model_path,
            data_path=data_path
        )
        
        print(f"\n✓ Game {game_count} complete!")
        print(f"  Total positions: {len(trainer.training_data)}")
        print(f"  Model: {model_path}")
        print(f"  Data: {data_path}")
        
        # Ask if user wants to continue
        try:
            response = input("\nContinue training? (y/n, or press Enter to continue): ").strip().lower()
            if response == 'n':
                break
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")
            break
        except EOFError:
            # If running non-interactively, just continue
            print("\nContinuing training...")
    
    print("\n" + "=" * 60)
    print("Training session complete!")
    print("=" * 60)
    print(f"Total games played: {game_count}")
    print(f"Total positions collected: {len(trainer.training_data)}")
    print(f"Model saved to: {model_path}")
    print(f"Training data saved to: {data_path}")

if __name__ == "__main__":
    main()