"""
Continuous training script - plays games until interrupted (Ctrl+C).
Saves progress after each game for safety.
"""

import os
import signal
import sys
from alphazero_net import AlphaZeroNet
from alphazero_train import AlphaZeroTrainer

# Global flag for graceful shutdown
interrupt_flag = False

def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global interrupt_flag
    print("\n\n⚠️  Interrupt signal received. Finishing current game and saving...")
    interrupt_flag = True

def main():
    """Main training function - trains continuously until interrupted."""
    global interrupt_flag
    
    # Use CHESSDATA directory for model and training data
    chess_data_dir = "/home/jonathanduron/NN-chess-engine/backend/CHESSDATA"
    model_path = os.path.join(chess_data_dir, "alphazero_model.pkl")
    data_path = os.path.join(chess_data_dir, "training_data.pkl")
    
    # Register signal handler for graceful exit
    signal.signal(signal.SIGINT, signal_handler)
    
    print("=" * 70)
    print("🎮 AlphaZero Continuous Training")
    print("=" * 70)
    print("\nThis script will train the chess engine continuously.")
    print("Press Ctrl+C to stop and save progress.")
    print("\n" + "-" * 70)
    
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
            print(f"⚠️  Could not load model: {e}, starting with fresh model")
    else:
        print("ℹ️  No existing model found, starting with random weights")
    
    # Initialize trainer
    trainer = AlphaZeroTrainer(
        network,
        num_simulations=50,  # Start small, increase as it improves
        temperature=1.0
    )
    
    # Load existing training data if available
    if os.path.exists(data_path):
        trainer.load_training_data(data_path)
        print(f"✓ Loaded existing training data: {len(trainer.training_data)} positions")
    
    print("\n" + "-" * 70)
    print(f"📊 Training Configuration:")
    print(f"   Model path: {model_path}")
    print(f"   Data path: {data_path}")
    print(f"   MCTS simulations: {trainer.mcts.num_simulations}")
    print(f"   Current positions: {len(trainer.training_data)}")
    print(f"   Save after each game: ✓")
    print("-" * 70)
    print("\n🚀 Starting continuous training...\n")
    
    game_count = 0
    start_positions = len(trainer.training_data)
    
    try:
        while not interrupt_flag:
            game_count += 1
            
            print(f"\n{'='*70}")
            print(f"🎮 Game #{game_count}")
            print(f"{'='*70}")
            
            # Train one game (saves data automatically)
            positions_collected = trainer.train_one_game(
                train_network=True,
                epochs_per_game=1,
                batch_size=32,
                model_path=model_path,
                data_path=data_path
            )
            
            # Calculate progress
            total_positions = len(trainer.training_data)
            new_positions = total_positions - start_positions
            
            print(f"\n✅ Game #{game_count} complete!")
            print(f"   Positions from this game: {positions_collected}")
            print(f"   Total positions collected: {total_positions}")
            print(f"   Positions collected this session: {new_positions}")
            print(f"   Average positions per game: {total_positions / game_count:.1f}")
            
            # Check for interrupt between games
            if interrupt_flag:
                break
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure final save
        print("\n" + "=" * 70)
        print("💾 Saving final state...")
        print("=" * 70)
        
        trainer.save_training_data(data_path)
        trainer.network.save(model_path)
        
        print(f"\n📊 Training Session Summary:")
        print(f"   Games played: {game_count}")
        print(f"   Total positions: {len(trainer.training_data)}")
        print(f"   Positions collected this session: {len(trainer.training_data) - start_positions}")
        print(f"   Model saved to: {model_path}")
        print(f"   Training data saved to: {data_path}")
        print("\n✓ Training session complete!\n")

if __name__ == "__main__":
    main()
