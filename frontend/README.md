# Chess Frontend

Modern, efficient chess frontend for playing against the AlphaZero AI.

## Features

- 🎨 Beautiful, responsive UI with gradient background
- ♟️ Interactive chessboard with drag-and-drop
- 🤖 Automatic AI move execution
- 📊 Real-time game status and move history
- ✨ Legal move highlighting
- 📱 Mobile-responsive design

## Usage

1. Make sure the API server is running:
```bash
python run_api.py
```

2. Open the frontend in your browser:
   - Via API server: http://localhost:8000/play
   - Or open `frontend/index.html` directly in your browser

## How to Play

1. **New Game**: Click "New Game" to start
2. **Make Moves**: Click and drag pieces to move them
3. **AI Moves**: AI automatically plays after your move (if auto-play is enabled)
4. **Settings**: 
   - Toggle auto-play for AI moves
   - Enable/disable legal move highlighting

## Files

- `index.html` - Main HTML structure
- `app.js` - Game logic and API integration
- `styles.css` - Styling and responsive design

## API Integration

The frontend connects to the FastAPI backend at `http://localhost:8000` and uses:
- `POST /api/new-game` - Start new game
- `POST /api/move` - Make player move
- `POST /api/ai-move` - Get AI move
- `GET /api/board` - Get board state
- `GET /api/game-status` - Get game status

## Customization

You can modify the API URL in `app.js`:
```javascript
const API_BASE_URL = 'http://localhost:8000';
```

## Browser Compatibility

Works in all modern browsers that support:
- ES6 JavaScript
- Fetch API
- CSS Grid and Flexbox
