# Chess AlphaZero API

Backend API for playing chess against the AlphaZero AI.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure you have a trained model at `backend/alphazero_model.pkl` (optional - will use random weights if not found)

## Running the Server

```bash
python run_api.py
```

Or using uvicorn directly:
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: `http://localhost:8000`

Interactive API documentation: `http://localhost:8000/docs`

## API Endpoints

### Game Management

- `POST /api/new-game?game_id=default` - Start a new game
- `DELETE /api/game?game_id=default` - Delete a game
- `GET /api/game-status?game_id=default` - Get game status
- `GET /api/board?game_id=default` - Get board state with all pieces
- `GET /api/legal-moves?game_id=default` - Get all legal moves

### Making Moves

- `POST /api/move?game_id=default` - Make a player move
  ```json
  {
    "from_square": 52,  // or use "from_notation": "e2"
    "to_square": 36     // or use "to_notation": "e4"
  }
  ```

- `POST /api/ai-move?game_id=default` - Get and execute AI's move

### Utility

- `GET /api/convert-notation?square=36` - Convert square index to notation
- `GET /api/convert-notation?notation=e4` - Convert notation to square index

## Example Frontend Integration

```javascript
// Start a new game
const response = await fetch('http://localhost:8000/api/new-game?game_id=default');

// Get board state
const boardResponse = await fetch('http://localhost:8000/api/board?game_id=default');
const board = await boardResponse.json();

// Make a move (using notation)
const moveResponse = await fetch('http://localhost:8000/api/move?game_id=default', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    from_notation: 'e2',
    to_notation: 'e4'
  })
});

// Get AI move
const aiMoveResponse = await fetch('http://localhost:8000/api/ai-move?game_id=default', {
  method: 'POST'
});
const aiMove = await aiMoveResponse.json();
```

## Board State Format

The board state returns squares 0-63, where:
- Square 0 = a8 (top-left, black's perspective)
- Square 7 = h8
- Square 56 = a1 (bottom-left, white's perspective)
- Square 63 = h1

Piece codes:
- `WP`, `WN`, `WB`, `WR`, `WQ`, `WK` - White pieces
- `BP`, `BN`, `BB`, `BR`, `BQ`, `BK` - Black pieces
- `null` - Empty square

## Notes

- The API supports multiple concurrent games using `game_id` parameter
- AI always plays as Black by default
- CORS is enabled for all origins (change in production)
