import numpy as np
import math
from board import Board
from board_encoder import encode_board, moves_to_policy_vector, decode_move

class MCTSNode:
    """Node in the Monte Carlo Tree Search."""
    
    def __init__(self, board, is_white, parent=None, move=None):
        self.board = board
        self.is_white = is_white
        self.parent = parent
        self.move = move  # Move that led to this position
        
        self.children = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = 0.0  # Prior probability from neural network
    
    def is_expanded(self):
        """Check if node has been expanded."""
        return len(self.children) > 0
    
    def value(self):
        """Average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def ucb_score(self, c_puct=1.0):
        """Upper Confidence Bound score for selection."""
        if self.visit_count == 0:
            return float('inf')
        
        exploitation = self.value()
        exploration = c_puct * self.prior * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        return exploitation + exploration

class MCTS:
    """Monte Carlo Tree Search for AlphaZero."""
    
    def __init__(self, network, num_simulations=800, c_puct=1.0):
        """
        Initialize MCTS.
        
        Args:
            network: Neural network for evaluation
            num_simulations: Number of MCTS simulations per move
            c_puct: Exploration constant
        """
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
    
    def search(self, board, is_white):
        """
        Perform MCTS search and return move probabilities.
        Returns policy vector over all possible moves.
        """
        root = MCTSNode(board, is_white)
        
        # Get neural network prediction for root
        features = encode_board(board, is_white)
        policy_probs, value = self.network.predict(features)
        policy_probs = policy_probs[0]  # Remove batch dimension
        
        # Get legal moves
        legal_moves = board.get_all_moves(is_white)
        
        # Set priors for legal moves only
        for move in legal_moves:
            from_sq, to_sq = move
            move_index = from_sq * 64 + to_sq
            if move_index < len(policy_probs):
                root.children[move] = MCTSNode(None, not is_white, root, move)
                root.children[move].prior = policy_probs[move_index]
        
        # Normalize priors
        total_prior = sum(child.prior for child in root.children.values())
        if total_prior > 0:
            for child in root.children.values():
                child.prior /= total_prior
        
        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(root, board, is_white)
        
        # Extract visit counts as policy
        policy = np.zeros(4096)
        total_visits = sum(child.visit_count for child in root.children.values())
        
        if total_visits > 0:
            for move, child in root.children.items():
                from_sq, to_sq = move
                move_index = from_sq * 64 + to_sq
                if move_index < len(policy):
                    policy[move_index] = child.visit_count / total_visits
        
        return policy
    
    def _simulate(self, root, board, is_white):
        """Run a single MCTS simulation."""
        node = root
        path = []
        
        # Selection: traverse to leaf
        # Continue while node is expanded and board exists and game is not terminal
        while node.is_expanded():
            # If board is None, we need to reconstruct it to check terminal states
            if node.board is not None:
                if node.board.is_checkmate(node.is_white) or node.board.is_stalemate(node.is_white):
                    break
            
            # Choose child with highest UCB score
            best_score = float('-inf')
            best_move = None
            best_child = None
            
            for move, child in node.children.items():
                score = child.ucb_score(self.c_puct)
                if score > best_score:
                    best_score = score
                    best_move = move
                    best_child = child
            
            if best_child is None:
                break
            
            path.append((node, best_move))
            node = best_child
        
        # Get or reconstruct current board state
        if node.board is None:
            current_board = self._reconstruct_board(board, is_white, path)
            node.board = current_board  # Store it for future use
        else:
            current_board = node.board
        
        # Expansion and evaluation
        # Check if we need to expand (node is not expanded and game is not terminal)
        if not node.is_expanded() and not current_board.is_checkmate(node.is_white) and not current_board.is_stalemate(node.is_white):
            # Get legal moves
            legal_moves = current_board.get_all_moves(node.is_white)
            
            if legal_moves:
                # Get neural network prediction
                features = encode_board(current_board, node.is_white)
                policy_probs, value = self.network.predict(features)
                policy_probs = policy_probs[0]
                
                # Expand children
                for move in legal_moves:
                    from_sq, to_sq = move
                    move_index = from_sq * 64 + to_sq
                    if move_index < len(policy_probs):
                        child_board = self._copy_board(current_board)
                        child_board.execute_move(from_sq, to_sq)
                        child = MCTSNode(child_board, not node.is_white, node, move)
                        child.prior = policy_probs[move_index]
                        node.children[move] = child
                
                # Normalize priors
                total_prior = sum(child.prior for child in node.children.values())
                if total_prior > 0:
                    for child in node.children.values():
                        child.prior /= total_prior
            else:
                # No legal moves - terminal state
                value = np.array([[-1.0]])
        elif current_board.is_checkmate(node.is_white) or current_board.is_stalemate(node.is_white):
            # Terminal state
            value = np.array([[-1.0]])
        else:
            # Node already expanded, get value from network
            features = encode_board(current_board, node.is_white)
            _, value = self.network.predict(features)
        
        # Backpropagation
        value = value[0, 0] if isinstance(value, np.ndarray) else value
        # Update root first
        root.visit_count += 1
        root.value_sum += value
        # Then update nodes in path (with alternating perspective)
        path_value = -value
        for node, _ in reversed(path):
            node.visit_count += 1
            node.value_sum += path_value
            path_value = -path_value  # Alternate perspective
    
    def _reconstruct_board(self, original_board, original_is_white, path):
        """Reconstruct board state from path."""
        board = self._copy_board(original_board)
        is_white = original_is_white
        
        for node, move in path:
            from_sq, to_sq = move
            board.execute_move(from_sq, to_sq)
            is_white = not is_white
        
        return board
    
    def _copy_board(self, board):
        """Create a deep copy of the board."""
        new_board = Board()
        new_board.WP = board.WP
        new_board.WN = board.WN
        new_board.WB = board.WB
        new_board.WR = board.WR
        new_board.WQ = board.WQ
        new_board.WK = board.WK
        new_board.BP = board.BP
        new_board.BN = board.BN
        new_board.BB = board.BB
        new_board.BR = board.BR
        new_board.BQ = board.BQ
        new_board.BK = board.BK
        new_board.castling_rights = board.castling_rights
        new_board.en_passant_target = board.en_passant_target
        return new_board