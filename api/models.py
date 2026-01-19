from pydantic import BaseModel
from typing import Optional, List

class MoveRequest(BaseModel):
    # Accept either square indices OR notation
    from_square: Optional[int] = None  # 0-63
    to_square: Optional[int] = None    # 0-63
    from_notation: Optional[str] = None  # e.g., "e2"
    to_notation: Optional[str] = None    # e.g., "e4"

class MoveResponse(BaseModel):
    success: bool
    message: str
    game_over: bool
    winner: Optional[str] = None
    current_player: str

class AIMoveResponse(BaseModel):
    from_square: int
    to_square: int
    from_notation: str
    to_notation: str
    game_over: bool
    winner: Optional[str] = None
    message: str

class GameStatus(BaseModel):
    current_player: str
    game_over: bool
    winner: Optional[str] = None
    status: str

class BoardSquare(BaseModel):
    square: int  # 0-63
    piece: Optional[str] = None  # e.g., "WP", "BK", None for empty

class BoardState(BaseModel):
    squares: List[BoardSquare]
    current_player: str
    game_over: bool
    winner: Optional[str] = None
    legal_moves: List[dict]  # List of {"from": int, "to": int}
