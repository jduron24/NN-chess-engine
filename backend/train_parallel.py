"""
Parallel training script - runs multiple training processes simultaneously.
Each process plays games independently and periodically merges data.
"""

import os
import sys
import time
import signal
import multiprocessing
import pickle
try:
    import fcntl  # For file locking on Linux/macOS
    HAS_FCNTL = True
except ImportError:
    HAS_FCNTL = False  # Windows doesn't have fcntl
from alphazero_net import AlphaZeroNet
from alphazero_train import AlphaZeroTrainer

# Global flag for graceful shutdown
interrupt_flag = False

def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully."""
    global interrupt_flag
    print("\n\n⚠️  Interrupt signal received. Finishing current games and saving...")
    interrupt_flag = True

def worker_process(worker_id, num_simulations, chess_data_dir, games_per_save=5):
    """
    Worker process that plays games independently.
    
    Args:
        worker_id: Unique ID for this worker
        num_simulations: MCTS simulations per move
        chess_data_dir: Directory for model and data
        games_per_save: Number of games to play before saving
    """
    model_path = os.path.join(chess_data_dir, "alphazero_model.pkl")
    data_path = os.path.join(chess_data_dir, "training_data.pkl")
    worker_data_path = os.path.join(chess_data_dir, f"training_data_worker_{worker_id}.pkl")
    
    print(f"[Worker {worker_id}] Starting...")
    
    # Initialize network
    network = AlphaZeroNet(
        input_size=774,
        hidden_sizes=[256, 256, 128],
        learning_rate=0.001
    )
    
    # Load existing model if available (with file lock)
    if os.path.exists(model_path):
        try:
            if HAS_FCNTL:
                with open(model_path, 'rb') as f:
                    # Try to acquire lock (non-blocking)
                    try:
                        fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)  # Shared lock for reading
                        network.load(model_path)
                        fcntl.flock(f, fcntl.LOCK_UN)
                        print(f"[Worker {worker_id}] ✓ Loaded model from {model_path}")
                    except BlockingIOError:
                        # If locked, wait a bit and try again
                        time.sleep(0.5)
                        network.load(model_path)
                        print(f"[Worker {worker_id}] ✓ Loaded model (after wait)")
            else:
                # No file locking available, just load
                network.load(model_path)
                print(f"[Worker {worker_id}] ✓ Loaded model from {model_path}")
        except Exception as e:
            print(f"[Worker {worker_id}] ⚠️  Could not load model: {e}, using random weights")
    else:
        print(f"[Worker {worker_id}] ℹ️  No existing model found, starting with random weights")
    
    # Initialize trainer
    trainer = AlphaZeroTrainer(
        network,
        num_simulations=num_simulations,
        temperature=1.0
    )
    
    # Load worker-specific data if available
    if os.path.exists(worker_data_path):
        try:
            trainer.load_training_data(worker_data_path)
            print(f"[Worker {worker_id}] ✓ Loaded {len(trainer.training_data)} positions from worker data")
        except Exception as e:
            print(f"[Worker {worker_id}] Could not load worker data: {e}")
    
    game_count = 0
    local_data = []
    
    try:
        while not interrupt_flag:
            game_count += 1
            
            print(f"[Worker {worker_id}] 🎮 Game #{game_count}")
            
            # Play one game (don't train during self-play for speed)
            positions_collected = trainer.train_one_game(
                train_network=False,  # Don't train during self-play
                epochs_per_game=1,
                batch_size=32,
                model_path=model_path,
                data_path=worker_data_path  # Save to worker-specific file
            )
            
            local_data.extend(trainer.training_data[-positions_collected:])
            
            print(f"[Worker {worker_id}] ✅ Game #{game_count} complete! ({positions_collected} positions)")
            
            # Periodically merge data to main file
            if game_count % games_per_save == 0:
                merge_training_data(chess_data_dir, worker_id, local_data)
                local_data = []  # Clear local data after merging
                
                # Reload model periodically to get updates from other workers
                if os.path.exists(model_path):
                    try:
                        if HAS_FCNTL:
                            with open(model_path, 'rb') as f:
                                try:
                                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                                    network.load(model_path)
                                    fcntl.flock(f, fcntl.LOCK_UN)
                                    print(f"[Worker {worker_id}] 🔄 Reloaded updated model")
                                except BlockingIOError:
                                    pass  # Skip if locked
                        else:
                            network.load(model_path)
                            print(f"[Worker {worker_id}] 🔄 Reloaded updated model")
                    except Exception as e:
                        pass  # Skip if error
                
    except KeyboardInterrupt:
        print(f"[Worker {worker_id}] ⚠️  Interrupted")
    except Exception as e:
        print(f"[Worker {worker_id}] ❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Save any remaining local data
        if local_data:
            merge_training_data(chess_data_dir, worker_id, local_data)
        
        # Save worker-specific data
        trainer.save_training_data(worker_data_path)
        print(f"[Worker {worker_id}] 💾 Saved worker data to {worker_data_path}")

def merge_training_data(chess_data_dir, worker_id, new_data):
    """
    Merge training data from worker into main training data file.
    Uses file locking to prevent conflicts.
    """
    main_data_path = os.path.join(chess_data_dir, "training_data.pkl")
    
    if not new_data:
        return
    
    try:
        # Load existing data
        existing_data = []
        if os.path.exists(main_data_path):
            try:
                if HAS_FCNTL:
                    with open(main_data_path, 'rb') as f:
                        try:
                            fcntl.flock(f, fcntl.LOCK_EX)  # Exclusive lock for writing
                            existing_data = pickle.load(f)
                            fcntl.flock(f, fcntl.LOCK_UN)
                        except BlockingIOError:
                            # If locked, wait and retry
                            time.sleep(0.5)
                            with open(main_data_path, 'rb') as f2:
                                fcntl.flock(f2, fcntl.LOCK_EX)
                                existing_data = pickle.load(f2)
                                fcntl.flock(f2, fcntl.LOCK_UN)
                else:
                    with open(main_data_path, 'rb') as f:
                        existing_data = pickle.load(f)
            except Exception as e:
                print(f"[Worker {worker_id}] ⚠️  Error loading existing data: {e}, starting fresh")
                existing_data = []
        
        # Merge new data
        existing_data.extend(new_data)
        
        # Save merged data
        if HAS_FCNTL:
            with open(main_data_path, 'wb') as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                pickle.dump(existing_data, f)
                fcntl.flock(f, fcntl.LOCK_UN)
        else:
            with open(main_data_path, 'wb') as f:
                pickle.dump(existing_data, f)
        
        print(f"[Worker {worker_id}] 📊 Merged {len(new_data)} positions (total: {len(existing_data)})")
        
    except Exception as e:
        print(f"[Worker {worker_id}] ❌ Error merging data: {e}")

def train_network_periodically(chess_data_dir, interval_games=10):
    """
    Separate process that periodically trains the network on accumulated data.
    """
    model_path = os.path.join(chess_data_dir, "alphazero_model.pkl")
    data_path = os.path.join(chess_data_dir, "training_data.pkl")
    
    print("[Trainer] Starting periodic training process...")
    
    network = AlphaZeroNet(
        input_size=774,
        hidden_sizes=[256, 256, 128],
        learning_rate=0.001
    )
    
    last_game_count = 0
    
    try:
        while not interrupt_flag:
            time.sleep(30)  # Check every 30 seconds
            
            # Check if we have enough new data
            if os.path.exists(data_path):
                try:
                    if HAS_FCNTL:
                        with open(data_path, 'rb') as f:
                            try:
                                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                                training_data = pickle.load(f)
                                fcntl.flock(f, fcntl.LOCK_UN)
                            except BlockingIOError:
                                continue  # Skip if locked
                    else:
                        with open(data_path, 'rb') as f:
                            training_data = pickle.load(f)
                    
                    if len(training_data) > last_game_count + interval_games * 50:  # ~50 positions per game
                        print(f"[Trainer] Training on {len(training_data)} positions...")
                        
                        # Load model
                        if os.path.exists(model_path):
                            if HAS_FCNTL:
                                with open(model_path, 'rb') as mf:
                                    try:
                                        fcntl.flock(mf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                        network.load(model_path)
                                        fcntl.flock(mf, fcntl.LOCK_UN)
                                    except BlockingIOError:
                                        continue
                            else:
                                network.load(model_path)
                        
                        # Create trainer and train
                        trainer = AlphaZeroTrainer(network, num_simulations=50, temperature=1.0)
                        trainer.training_data = training_data
                        
                        if len(training_data) >= 32:
                            trainer._train_batch(epochs=1, batch_size=32)
                            
                            # Save model
                            if HAS_FCNTL:
                                with open(model_path, 'wb') as mf:
                                    fcntl.flock(mf, fcntl.LOCK_EX)
                                    network.save(model_path)
                                    fcntl.flock(mf, fcntl.LOCK_UN)
                            else:
                                network.save(model_path)
                            
                            print(f"[Trainer] ✓ Model updated and saved")
                        
                        last_game_count = len(training_data)
                except Exception as e:
                    pass  # Skip if error
                    
    except KeyboardInterrupt:
        print("[Trainer] ⚠️  Interrupted")
    except Exception as e:
        print(f"[Trainer] ❌ Error: {e}")

def main():
    """Main function - spawns multiple worker processes."""
    global interrupt_flag
    
    # Configuration
    chess_data_dir = "/home/jonathanduron/NN-chess-engine/backend/CHESSDATA"
    num_workers = multiprocessing.cpu_count()  # Use all CPU cores
    num_simulations = 50  # MCTS simulations per move
    games_per_save = 5  # Merge data every N games
    
    # Create directory if it doesn't exist
    os.makedirs(chess_data_dir, exist_ok=True)
    
    # Register signal handler
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("=" * 70)
    print("🎮 AlphaZero Parallel Training")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"   Workers: {num_workers}")
    print(f"   MCTS simulations: {num_simulations}")
    print(f"   Data directory: {chess_data_dir}")
    print(f"   Games per save: {games_per_save}")
    print("\nPress Ctrl+C to stop all workers and save progress.")
    print("-" * 70)
    
    # Spawn worker processes
    processes = []
    
    try:
        # Start worker processes
        for worker_id in range(num_workers):
            p = multiprocessing.Process(
                target=worker_process,
                args=(worker_id, num_simulations, chess_data_dir, games_per_save)
            )
            p.start()
            processes.append(p)
            print(f"✓ Started worker {worker_id} (PID: {p.pid})")
            time.sleep(0.5)  # Stagger starts slightly
        
        # Start training process (optional - can be disabled for faster data collection)
        # trainer_process = multiprocessing.Process(
        #     target=train_network_periodically,
        #     args=(chess_data_dir,)
        # )
        # trainer_process.start()
        # processes.append(trainer_process)
        
        print(f"\n🚀 All {num_workers} workers running!")
        print("   Each worker will play games independently.")
        print("   Training data will be merged periodically.\n")
        
        # Wait for all processes
        for p in processes:
            p.join()
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupt received, stopping all workers...")
        interrupt_flag = True
        
        # Wait for processes to finish
        for p in processes:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join()
        
    finally:
        print("\n" + "=" * 70)
        print("💾 Final Summary")
        print("=" * 70)
        
        model_path = os.path.join(chess_data_dir, "alphazero_model.pkl")
        data_path = os.path.join(chess_data_dir, "training_data.pkl")
        
        # Merge all worker data files
        print("\nMerging all worker data files...")
        all_data = []
        
        if os.path.exists(data_path):
            try:
                with open(data_path, 'rb') as f:
                    all_data = pickle.load(f)
            except Exception as e:
                print(f"⚠️  Error loading main data: {e}")
        
        # Load worker-specific files
        for worker_id in range(num_workers):
            worker_data_path = os.path.join(chess_data_dir, f"training_data_worker_{worker_id}.pkl")
            if os.path.exists(worker_data_path):
                try:
                    with open(worker_data_path, 'rb') as f:
                        worker_data = pickle.load(f)
                        all_data.extend(worker_data)
                        print(f"  ✓ Merged {len(worker_data)} positions from worker {worker_id}")
                except Exception as e:
                    print(f"  ⚠️  Error loading worker {worker_id} data: {e}")
        
        # Save final merged data
        if all_data:
            try:
                with open(data_path, 'wb') as f:
                    pickle.dump(all_data, f)
                print(f"\n✓ Final training data saved: {len(all_data)} positions")
            except Exception as e:
                print(f"\n❌ Error saving final data: {e}")
        
        print(f"\n📊 Training Session Complete!")
        print(f"   Model: {model_path}")
        print(f"   Data: {data_path}")
        print(f"   Total positions: {len(all_data)}")

if __name__ == "__main__":
    # Required for multiprocessing on some systems
    multiprocessing.set_start_method('spawn', force=True)
    main()
