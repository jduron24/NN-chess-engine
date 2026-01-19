# Chess AlphaZero Engine

A chess engine implementing the AlphaZero algorithm with a web-based user interface. Play chess against an AI that learns through self-play using Monte Carlo Tree Search (MCTS) and a neural network.

## 🎯 Features

- **AlphaZero Algorithm**: Self-play training using MCTS and neural networks
- **Web Interface**: Interactive chess board with drag-and-drop functionality
- **REST API**: FastAPI backend with comprehensive endpoints
- **Pure Python/NumPy**: No external ML frameworks required
- **Real-time Game**: Play against the AI with automatic move generation
- **Training Tools**: Scripts to train the AI one game or multiple games at a time

## 🛠️ Technologies

- **Backend**: Python 3, NumPy, FastAPI, Uvicorn
- **Frontend**: HTML5, CSS3, JavaScript, Chessboard.js, jQuery
- **AI**: Custom AlphaZero implementation with MCTS
- **Data**: Pickle for model serialization

## 📋 Prerequisites

- Python 3.7 or higher
- pip (Python package manager)
- Web browser (for playing)

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/jduron24/NN-chess-engine.git
cd NN-chess-engine
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the API Server

```bash
python run_api.py
```

The server will start at `http://localhost:8000`

### 4. Play Chess

Open your browser and navigate to:
```
http://localhost:8000/play
```

You play as White, and the AI plays as Black!

## 📚 Project Structure

```
chess/
├── api/                    # FastAPI backend
│   ├── main.py            # API endpoints
│   ├── game_manager.py    # Game state management
│   └── models.py          # Pydantic models
├── backend/               # Chess engine
│   ├── board.py          # Chess board logic
│   ├── game.py           # Game state management
│   ├── mcts.py           # Monte Carlo Tree Search
│   ├── alphazero_net.py  # Neural network
│   ├── alphazero_train.py # Training script
│   └── test_pawn_check.py # Test cases
├── frontend/             # Web interface
│   ├── index.html        # Main HTML
│   ├── app.js            # Frontend logic
│   └── styles.css        # Styling
├── requirements.txt      # Python dependencies
├── run_api.py           # Server launcher
└── README.md            # This file
```

## 🎓 Training the AI

### Training One Game at a Time

```bash
cd backend
python alphazero_train.py
```

This will:
- Load existing model if available
- Play one self-play game
- Save training data and updated model
- Prompt you to continue or exit

### Training Multiple Games

A training script for multiple games can be created using the training module:

```python
from backend.alphazero_train import AlphaZeroTrainer
from backend.alphazero_net import AlphaZeroNet

# Create trainer and run games
trainer = AlphaZeroTrainer(network, num_simulations=50)
for i in range(num_games):
    trainer.train_one_game(
        train_network=True,
        epochs_per_game=1,
        batch_size=32,
        model_path="alphazero_model.pkl",
        data_path="training_data.pkl"
    )
```

### Training Data

- Models are saved to: `backend/alphazero_model.pkl`
- Training data is saved to: `backend/training_data.pkl`
- These files are automatically excluded from git (see `.gitignore`)

## 🎮 Playing the Game

### Via Web Interface

1. Start the API server: `python run_api.py`
2. Open `http://localhost:8000/play` in your browser
3. Click and drag pieces to make moves
4. The AI will automatically move after your turn (if auto-move is enabled)

### Via API

See [API_README.md](API_README.md) for detailed API documentation.

**Example: Make a move**
```bash
curl -X POST "http://localhost:8000/api/move?game_id=default" \
  -H "Content-Type: application/json" \
  -d '{"from_notation": "e2", "to_notation": "e4"}'
```

## 📖 API Endpoints

### Game Management
- `POST /api/new-game` - Start a new game
- `GET /api/board` - Get current board state
- `GET /api/game-status` - Get game status
- `GET /api/legal-moves` - Get all legal moves

### Making Moves
- `POST /api/move` - Make a player move
- `POST /api/ai-move` - Get and execute AI's move

### Documentation
- `GET /docs` - Interactive API documentation (Swagger UI)
- `GET /redoc` - Alternative API documentation

For detailed API documentation, see [API_README.md](API_README.md).

## 🧪 Testing

Run the test suite:

```bash
cd backend
python test_pawn_check.py
```

This tests critical chess logic like pawn attacks and king move validation.

## 🔧 Configuration

### AI Difficulty

Adjust MCTS simulations in `api/game_manager.py`:

```python
self.mcts = MCTS(self.network, num_simulations=200)  # Increase for stronger play
```

### API Port

Change the port in `run_api.py`:

```python
uvicorn.run(app, host="0.0.0.0", port=8000)
```

## 🐛 Troubleshooting

**Problem**: Frontend shows "Failed to fetch"
- **Solution**: Make sure the API server is running on port 8000

**Problem**: AI doesn't move
- **Solution**: Check that "Auto-play AI moves" is enabled in the frontend settings

**Problem**: Model file not found
- **Solution**: The AI will use random weights if no trained model is available. Train the model first for better play.

**Problem**: Large file size error (training data)
- **Solution**: Training data files are excluded from git. They're stored locally only.

## 📝 How It Works

### AlphaZero Algorithm

1. **Self-Play**: The AI plays games against itself
2. **MCTS**: Uses Monte Carlo Tree Search to explore move possibilities
3. **Neural Network**: Evaluates positions and suggests moves
4. **Training**: Learns from game outcomes to improve over time

### Neural Network Architecture

- **Input**: 774 features (12 bitboards × 64 squares + 6 metadata bits)
- **Shared Layers**: Fully connected ReLU layers
- **Policy Head**: Outputs move probabilities
- **Value Head**: Outputs position evaluation (-1 to 1)

### Training Process

1. Play games using current policy
2. Collect (position, policy, outcome) tuples
3. Train neural network on collected data
4. Repeat to improve over time

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- Based on the AlphaZero algorithm by DeepMind
- Uses [Chessboard.js](https://chessboardjs.com/) for board visualization
- Built with FastAPI for the API backend

## 📚 Additional Documentation

- [QUICK_START.md](QUICK_START.md) - Quick start guide
- [API_README.md](API_README.md) - Detailed API documentation
- [frontend/README.md](frontend/README.md) - Frontend documentation

## 🎯 Future Improvements

- [ ] Implement chess opening books
- [ ] Add time controls for games
- [ ] Improve MCTS with better exploration
- [ ] Add evaluation metrics during training
- [ ] Support for different AI difficulty levels
- [ ] Multiplayer support

---

**Enjoy playing chess against your AlphaZero AI!** 🎉
