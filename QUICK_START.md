# Quick Start Guide - Chess AlphaZero

## 🚀 Getting Started

### Step 1: Install Dependencies

```bash
cd /Users/jonathanduron/Desktop/gitRepos/chess
pip install -r requirements.txt
```

### Step 2: Start the API Server

```bash
python run_api.py
```

The server will start at: `http://localhost:8000`

### Step 3: Open the Frontend

**Option A: Via API Server (Recommended)**
- Open your browser and go to: **http://localhost:8000/play**

**Option B: Direct HTML File**
- Open `frontend/index.html` directly in your browser

## 📋 What You'll See

1. **Chess Board** - Interactive board with drag-and-drop pieces
2. **Game Info Panel** - Current status, turn, move count
3. **Move History** - List of all moves made
4. **Controls** - New game button and settings

## 🎮 How to Play

1. **You play as White** (moves first)
2. **AI plays as Black** (moves automatically after your turn)
3. Click and drag pieces to make moves
4. Invalid moves will snap back
5. Click "New Game" to start over

## 🔧 API Endpoints

While the server is running, you can also access:
- **API Documentation**: http://localhost:8000/docs
- **API Root**: http://localhost:8000/
- **Health Check**: http://localhost:8000/health

## 🎯 Features

- ✅ Drag-and-drop chess pieces
- ✅ Automatic AI moves
- ✅ Legal move highlighting
- ✅ Move history tracking
- ✅ Game status display
- ✅ Responsive design (works on mobile)
- ✅ Real-time board updates

## 🐛 Troubleshooting

**Problem**: Frontend shows "Failed to fetch"
- **Solution**: Make sure the API server is running on port 8000

**Problem**: AI doesn't move
- **Solution**: Check that "Auto-play AI moves" is enabled in settings

**Problem**: Pieces don't move
- **Solution**: Make sure you're making legal moves (they'll snap back if illegal)

## 📝 Notes

- The frontend uses chessboard.js for the board visualization
- The API automatically loads your trained model from `backend/alphazero_model.pkl`
- If no model is found, the AI will use random weights (very weak play)
- CORS is enabled for development (change in production)

## 🎨 Customization

To change the API URL, edit `frontend/app.js`:
```javascript
const API_BASE_URL = 'http://localhost:8000';
```

To change AI difficulty, edit `api/game_manager.py`:
```python
self.mcts = MCTS(self.network, num_simulations=200)  # Increase for stronger play
```

Enjoy playing chess against your AlphaZero AI! 🎉
