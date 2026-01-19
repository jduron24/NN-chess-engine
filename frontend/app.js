// Configuration
const API_BASE_URL = 'http://localhost:8000';
const GAME_ID = 'default';

// Game state
let gameState = {
    position: 'start',
    moveHistory: [],
    currentPlayer: 'white',
    gameOver: false,
    legalMoves: [],
    selectedSquare: null
};

// Initialize Chessboard.js
let board = Chessboard('board', {
    position: 'start',
    orientation: 'white',  // White always on bottom (standard chess view)
    draggable: true,
    dropOffBoard: 'snapback',
    pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png',
    onDrop: onDrop,
    onDragStart: onDragStart,
    onSnapEnd: onSnapEnd
});

// API Helper Functions
async function apiRequest(endpoint, options = {}) {
    try {
        const response = await fetch(`${API_BASE_URL}${endpoint}`, {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || `HTTP error! status: ${response.status}`);
        }
        
        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        showError(error.message);
        throw error;
    }
}

// Game Functions
async function startNewGame() {
    try {
        resetGameState();
        await apiRequest(`/api/new-game?game_id=${GAME_ID}`, { method: 'POST' });
        await updateBoard();
        updateUI();
        showSuccess('New game started!');
    } catch (error) {
        showError('Failed to start new game');
    }
}

async function updateBoard() {
    try {
        const boardData = await apiRequest(`/api/board?game_id=${GAME_ID}`);
        const status = await apiRequest(`/api/game-status?game_id=${GAME_ID}`);
        
        gameState.currentPlayer = status.current_player;
        gameState.gameOver = status.game_over;
        gameState.legalMoves = boardData.legal_moves;
        
        // Convert board state to FEN-like position for chessboard.js
        const position = convertBoardToPosition(boardData.squares);
        gameState.position = position;
        board.position(position);
        
        updateUI();
        
        // Highlight legal moves if enabled
        if (document.getElementById('showLegalMoves').checked) {
            highlightLegalMoves();
        }
    } catch (error) {
        console.error('Failed to update board:', error);
    }
}

function convertBoardToPosition(squares) {
    // Convert our board representation to chessboard.js format
    // Backend: row 0 = top (rank 8), row 7 = bottom (rank 1)
    // We need to flip vertically so white appears on bottom for display
    // This only affects the UI display, not the actual game logic
    
    const position = {};
    const pieceMap = {
        'WP': 'wP', 'WN': 'wN', 'WB': 'wB', 'WR': 'wR', 'WQ': 'wQ', 'WK': 'wK',
        'BP': 'bP', 'BN': 'bN', 'BB': 'bB', 'BR': 'bR', 'BQ': 'bQ', 'BK': 'bK'
    };
    
    const squareToNotation = (square) => {
        const row = Math.floor(square / 8);
        const col = square % 8;
        const file = String.fromCharCode(97 + col); // a-h
        // Convert backend square index to display notation
        // Backend: row 0 = rank 8 (top), row 7 = rank 1 (bottom)
        // Display: rank 8 = top, rank 1 = bottom (but flipped for white-on-bottom view)
        // So: backend row 0 → display rank 8 (top), backend row 7 → display rank 1 (bottom)
        const rank = 8 - row; // Backend row 0 → display rank 8, backend row 7 → display rank 1
        return file + rank;
    };
    
    squares.forEach(sq => {
        if (sq.piece) {
            const notation = squareToNotation(sq.square);
            position[notation] = pieceMap[sq.piece];
        }
    });
    
    return position;
}

function squareToIndex(notation) {
    // Convert chess notation to backend square index
    // Input: chess notation (e.g., 'e8') from UI (display notation)
    // Output: backend square index (0-63)
    // Display: rank 8 = top, rank 1 = bottom
    // Backend: row 0 = rank 8 (top), row 7 = rank 1 (bottom)
    const file = notation.charCodeAt(0) - 97; // a=0, h=7
    const displayRank = parseInt(notation[1]); // 1-8 (from UI)
    // Convert display rank to backend row: display rank 8 → backend row 0, display rank 1 → backend row 7
    const backendRow = 8 - displayRank; // Inverse of convertBoardToPosition
    return backendRow * 8 + file;
}

function indexToSquare(index) {
    // Convert backend square index to chess notation for display
    // Input: backend square index (0-63)
    // Output: chess notation (e.g., 'e8') for UI (display notation)
    // Backend: row 0 = rank 8 (top), row 7 = rank 1 (bottom)
    // Display: rank 8 = top, rank 1 = bottom
    const row = Math.floor(index / 8);
    const col = index % 8;
    const file = String.fromCharCode(97 + col);
    // Convert backend row to display rank: backend row 0 → display rank 8, backend row 7 → display rank 1
    const displayRank = 8 - row; // Inverse of squareToIndex
    return file + displayRank;
}

function backendIndexToNotation(index) {
    // Convert backend square index to backend notation (for API communication)
    // Input: backend square index (0-63)
    // Output: chess notation using backend's conversion (rank = 8 - row)
    // This matches the backend's square_to_notation function
    const row = Math.floor(index / 8);
    const col = index % 8;
    const file = String.fromCharCode(97 + col); // a-h
    const rank = 8 - row; // Backend's notation conversion: rank = 8 - row
    return file + rank;
}

function backendNotationToIndex(notation) {
    // Convert backend notation to backend square index (from API responses)
    // Input: chess notation from backend (using backend's notation format)
    // Output: backend square index (0-63)
    // This matches the backend's notation_to_square function
    const file = notation.charCodeAt(0) - 97; // a=0, h=7
    const rank = parseInt(notation[1]); // 1-8 (backend notation)
    const row = 8 - rank; // Backend's conversion: row = 8 - rank
    return row * 8 + file;
}

// Move Functions
async function makeMove(fromSquare, toSquare) {
    try {
        // Convert backend indices to backend notation (NOT display notation!)
        // The backend expects its own notation format (rank = 8 - row)
        const fromNotation = backendIndexToNotation(fromSquare);
        const toNotation = backendIndexToNotation(toSquare);
        
        const result = await apiRequest(`/api/move?game_id=${GAME_ID}`, {
            method: 'POST',
            body: JSON.stringify({
                from_notation: fromNotation,
                to_notation: toNotation
            })
        });
        
        if (result.success) {
            await updateBoard();
            // Use display notation for the history (what the user sees)
            addMoveToHistory(indexToSquare(fromSquare), indexToSquare(toSquare));
            
            // Auto-play AI move if enabled and it's AI's turn
            if (result.game_over) {
                showGameOver(result.winner);
            } else if (document.getElementById('autoMoveCheck').checked && 
                       gameState.currentPlayer === 'black') {
                await makeAIMove();
            }
        } else {
            showError(result.message);
        }
    } catch (error) {
        showError('Invalid move: ' + error.message);
    }
}

async function makeAIMove() {
    if (gameState.gameOver || gameState.currentPlayer !== 'black') {
        return;
    }
    
    showLoading(true);
    
    try {
        const result = await apiRequest(`/api/ai-move?game_id=${GAME_ID}`, {
            method: 'POST'
        });
        
        await updateBoard();
        // API returns backend notation, convert it to display notation for history
        const fromIndex = backendNotationToIndex(result.from_notation);
        const toIndex = backendNotationToIndex(result.to_notation);
        addMoveToHistory(indexToSquare(fromIndex), indexToSquare(toIndex), true);
        
        if (result.game_over) {
            showGameOver(result.winner);
        }
    } catch (error) {
        showError('AI move failed: ' + error.message);
    } finally {
        showLoading(false);
    }
}

// Chessboard.js Event Handlers
function onDragStart(source, piece) {
    // Only allow dragging if it's player's turn
    const isWhitePiece = piece.startsWith('w');
    if (gameState.gameOver || 
        (gameState.currentPlayer === 'black' && isWhitePiece) ||
        (gameState.currentPlayer === 'white' && !isWhitePiece)) {
        return false;
    }
    
    gameState.selectedSquare = squareToIndex(source);
    return true;
}

async function onDrop(source, target) {
    const fromSquare = squareToIndex(source);
    const toSquare = squareToIndex(target);
    
    // Check if move is legal
    const isLegal = gameState.legalMoves.some(move => 
        move.from === fromSquare && move.to === toSquare
    );
    
    if (!isLegal) {
        return 'snapback';
    }
    
    // Make the move
    await makeMove(fromSquare, toSquare);
    
    // Return true to keep the piece in place (API will update board)
    return true;
}

function onSnapEnd() {
    // Board will be updated via updateBoard()
}

// UI Update Functions
function updateUI() {
    // Update status
    const statusText = gameState.gameOver 
        ? `Game Over - ${gameState.winner ? gameState.winner + ' wins!' : 'Draw'}`
        : `${gameState.currentPlayer.charAt(0).toUpperCase() + gameState.currentPlayer.slice(1)} to move`;
    
    document.getElementById('gameStatus').textContent = statusText;
    document.getElementById('statusText').textContent = statusText;
    document.getElementById('turnText').textContent = gameState.currentPlayer.charAt(0).toUpperCase() + gameState.currentPlayer.slice(1);
    document.getElementById('moveCount').textContent = gameState.moveHistory.length;
    
    // Update player indicators
    const whiteIndicator = document.getElementById('whiteIndicator');
    const blackIndicator = document.getElementById('blackIndicator');
    
    whiteIndicator.classList.toggle('active', 
        !gameState.gameOver && gameState.currentPlayer === 'white');
    blackIndicator.classList.toggle('active', 
        !gameState.gameOver && gameState.currentPlayer === 'black');
}

function addMoveToHistory(fromNotation, toNotation, isAI = false) {
    const moveNumber = Math.floor(gameState.moveHistory.length / 2) + 1;
    const moveEntry = {
        number: moveNumber,
        from: fromNotation,
        to: toNotation,
        isAI: isAI
    };
    
    gameState.moveHistory.push(moveEntry);
    
    const historyDiv = document.getElementById('moveHistory');
    const emptyMsg = historyDiv.querySelector('.empty');
    if (emptyMsg) {
        emptyMsg.remove();
    }
    
    const moveDiv = document.createElement('div');
    moveDiv.className = 'move';
    const label = isAI ? 'AI' : 'You';
    moveDiv.innerHTML = `
        <span>${moveNumber}. ${isAI ? '' : fromNotation + '→' + toNotation}</span>
        <span style="color: ${isAI ? '#dc3545' : '#007bff'}">${label}</span>
    `;
    
    historyDiv.appendChild(moveDiv);
    historyDiv.scrollTop = historyDiv.scrollHeight;
}

function highlightLegalMoves() {
    // Remove previous highlights
    document.querySelectorAll('.legal-move-highlight').forEach(el => {
        el.classList.remove('legal-move-highlight');
    });
    
    if (gameState.selectedSquare !== null) {
        const legalFromSquare = gameState.legalMoves
            .filter(move => move.from === gameState.selectedSquare)
            .map(move => indexToSquare(move.to));
        
        legalFromSquare.forEach(square => {
            const squareElement = document.querySelector(`[data-square="${square}"]`);
            if (squareElement) {
                squareElement.classList.add('legal-move-highlight');
            }
        });
    }
}

function resetGameState() {
    gameState = {
        position: 'start',
        moveHistory: [],
        currentPlayer: 'white',
        gameOver: false,
        legalMoves: [],
        selectedSquare: null
    };
    
    document.getElementById('moveHistory').innerHTML = '<p class="empty">No moves yet</p>';
}

function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    overlay.classList.toggle('active', show);
}

function showError(message) {
    alert('Error: ' + message);
    console.error(message);
}

function showSuccess(message) {
    console.log(message);
    // You could add a toast notification here
}

function showGameOver(winner) {
    let message;
    if (winner === 'white') {
        message = 'Congratulations! You won!';
    } else if (winner === 'black') {
        message = 'AlphaZero won! Better luck next time.';
    } else {
        message = 'The game ended in a draw!';
    }
    
    setTimeout(() => {
        alert(message);
    }, 500);
}

// Event Listeners
document.getElementById('newGameBtn').addEventListener('click', startNewGame);

document.getElementById('autoMoveCheck').addEventListener('change', (e) => {
    if (e.target.checked && gameState.currentPlayer === 'black' && !gameState.gameOver) {
        makeAIMove();
    }
});

document.getElementById('showLegalMoves').addEventListener('change', () => {
    if (!document.getElementById('showLegalMoves').checked) {
        document.querySelectorAll('.legal-move-highlight').forEach(el => {
            el.classList.remove('legal-move-highlight');
        });
    } else {
        highlightLegalMoves();
    }
});

// Initialize game on load
window.addEventListener('load', () => {
    startNewGame();
});

// Periodically update board (in case of external changes)
setInterval(() => {
    if (!document.getElementById('loadingOverlay').classList.contains('active')) {
        updateBoard();
    }
}, 2000);
