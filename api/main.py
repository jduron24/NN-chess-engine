from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import Optional
import sys
import os

# Add api directory to path for imports
api_path = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(api_path)
sys.path.insert(0, api_path)

from api.game_manager import GameManager
from api.models import (
    MoveRequest, MoveResponse, AIMoveResponse, 
    GameStatus, BoardState, BoardSquare
)

# Initialize FastAPI app
app = FastAPI(
    title="Chess AlphaZero API",
    description="API for playing chess against AlphaZero AI",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files from frontend directory
frontend_path = os.path.join(project_root, 'frontend')
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")
    
    @app.get("/play")
    async def play():
        """Serve the chess game frontend."""
        index_path = os.path.join(frontend_path, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return {"message": "Frontend not found"}

# Initialize game manager
game_manager = GameManager()

# ==================== Health & Info ====================

@app.get("/")
async def root():
    return {
        "message": "Chess AlphaZero API",
        "status": "running",
        "endpoints": {
            "new_game": "POST /api/new-game",
            "make_move": "POST /api/move",
            "ai_move": "POST /api/ai-move",
            "game_status": "GET /api/game-status",
            "board_state": "GET /api/board",
            "legal_moves": "GET /api/legal-moves"
        }
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}

# ==================== Game Management ====================

@app.post("/api/new-game")
async def new_game(game_id: str = Query("default", description="Game ID")):
    """Start a new chess game."""
    game = game_manager.create_game(game_id)
    
    return {
        "game_id": game_id,
        "current_player": game.get_current_player(),
        "status": "new game started",
        "message": "Game created successfully"
    }

@app.delete("/api/game")
async def delete_game(game_id: str = Query("default", description="Game ID")):
    """Delete a game."""
    game_manager.delete_game(game_id)
    return {"message": f"Game {game_id} deleted"}

# ==================== Board State ====================

@app.get("/api/board", response_model=BoardState)
async def get_board(game_id: str = Query("default", description="Game ID")):
    """Get current board state."""
    game = game_manager.get_game(game_id)
    squares_data = game_manager.get_board_state(game_id)
    
    # Get legal moves for current player
    legal_moves = game.get_legal_moves()
    legal_moves_list = [{"from": from_sq, "to": to_sq} for from_sq, to_sq in legal_moves]
    
    squares = [BoardSquare(**sq) for sq in squares_data]
    
    return BoardState(
        squares=squares,
        current_player=game.get_current_player(),
        game_over=game.game_over,
        winner=game.winner,
        legal_moves=legal_moves_list
    )

@app.get("/api/game-status", response_model=GameStatus)
async def get_game_status(game_id: str = Query("default", description="Game ID")):
    """Get current game status."""
    game = game_manager.get_game(game_id)
    
    return GameStatus(
        current_player=game.get_current_player(),
        game_over=game.game_over,
        winner=game.winner,
        status=game.get_status()
    )

@app.get("/api/legal-moves")
async def get_legal_moves(game_id: str = Query("default", description="Game ID")):
    """Get all legal moves for the current player."""
    game = game_manager.get_game(game_id)
    
    if game.game_over:
        return {"legal_moves": [], "message": "Game is over"}
    
    legal_moves = game.get_legal_moves()
    moves_list = []
    
    for from_sq, to_sq in legal_moves:
        from_notation = game.square_to_notation(from_sq)
        to_notation = game.square_to_notation(to_sq)
        moves_list.append({
            "from_square": from_sq,
            "to_square": to_sq,
            "from_notation": from_notation,
            "to_notation": to_notation
        })
    
    return {
        "legal_moves": moves_list,
        "count": len(moves_list),
        "current_player": game.get_current_player()
    }

# ==================== Moves ====================

@app.post("/api/move", response_model=MoveResponse)
async def make_move(
    move: MoveRequest,
    game_id: str = Query("default", description="Game ID")
):
    """
    Make a player move.
    Can accept either square indices (0-63) or chess notation (e.g., "e2", "e4").
    """
    game = game_manager.get_game(game_id)
    
    if game.game_over:
        raise HTTPException(status_code=400, detail="Game is over")
    
    # Handle notation-based moves (preferred)
    if move.from_notation and move.to_notation:
        success, message = game.make_move_notation(move.from_notation, move.to_notation)
    # Handle square-based moves
    elif move.from_square is not None and move.to_square is not None:
        if move.from_square < 0 or move.from_square > 63 or move.to_square < 0 or move.to_square > 63:
            raise HTTPException(status_code=400, detail="Invalid square indices (must be 0-63)")
        success, message = game.make_move(move.from_square, move.to_square)
    else:
        raise HTTPException(
            status_code=400, 
            detail="Must provide either (from_notation, to_notation) or (from_square, to_square)"
        )
    
    if not success:
        raise HTTPException(status_code=400, detail=message)
    
    return MoveResponse(
        success=success,
        message=message,
        game_over=game.game_over,
        winner=game.winner,
        current_player=game.get_current_player()
    )

@app.post("/api/ai-move", response_model=AIMoveResponse)
async def get_ai_move(game_id: str = Query("default", description="Game ID")):
    """Get and execute AI's move using MCTS."""
    game = game_manager.get_game(game_id)
    
    if game.game_over:
        raise HTTPException(status_code=400, detail="Game is over")
    
    if game.get_current_player() != "black":  # Assuming AI plays black
        raise HTTPException(
            status_code=400, 
            detail=f"It's not the AI's turn. Current player: {game.get_current_player()}"
        )
    
    try:
        best_move = game_manager.get_ai_move(game_id)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    if not best_move:
        raise HTTPException(status_code=400, detail="No legal moves available")
    
    from_sq, to_sq = best_move
    from_notation = game.square_to_notation(from_sq)
    to_notation = game.square_to_notation(to_sq)
    
    # Make the AI move
    success, message = game.make_move(from_sq, to_sq)
    
    if not success:
        raise HTTPException(status_code=400, detail=f"Failed to execute AI move: {message}")
    
    return AIMoveResponse(
        from_square=from_sq,
        to_square=to_sq,
        from_notation=from_notation,
        to_notation=to_notation,
        game_over=game.game_over,
        winner=game.winner,
        message=message
    )

# ==================== Utility ====================

@app.get("/api/convert-notation")
async def convert_notation(
    square: Optional[int] = Query(None, description="Square index (0-63)"),
    notation: Optional[str] = Query(None, description="Chess notation (e.g., 'e4')")
):
    """Convert between square index and chess notation."""
    game = game_manager.get_game("temp")
    
    if square is not None:
        notation_result = game.square_to_notation(square)
        return {"square": square, "notation": notation_result}
    elif notation is not None:
        square_result = game.notation_to_square(notation)
        if square_result is None:
            raise HTTPException(status_code=400, detail="Invalid notation")
        return {"notation": notation, "square": square_result}
    else:
        raise HTTPException(status_code=400, detail="Provide either 'square' or 'notation' parameter")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
