import numpy as np
import pickle

class AlphaZeroNet:
    """
    Neural network for AlphaZero-style chess engine.
    Dual heads: policy (move probabilities) and value (position evaluation).
    Pure NumPy implementation.
    """
    
    def __init__(self, input_size=774, hidden_sizes=[256, 256, 128], 
                 output_size=1, learning_rate=0.001):
        """
        Initialize the network.
        
        Args:
            input_size: Size of input features (12*64 + 6 = 774)
            hidden_sizes: List of hidden layer sizes
            output_size: Size of value output (1)
            learning_rate: Learning rate for training
        """
        self.learning_rate = learning_rate
        self.layers = []
        self.activations = []
        
        # Build network architecture
        sizes = [input_size] + hidden_sizes
        
        # Shared layers
        for i in range(len(sizes) - 1):
            # Xavier initialization
            w = np.random.randn(sizes[i], sizes[i+1]) * np.sqrt(2.0 / sizes[i])
            b = np.zeros((1, sizes[i+1]))
            self.layers.append({'W': w, 'b': b})
        
        # Policy head (move probabilities)
        policy_size = 4096  # Max possible moves (64*64)
        w_policy = np.random.randn(sizes[-1], policy_size) * np.sqrt(2.0 / sizes[-1])
        b_policy = np.zeros((1, policy_size))
        self.policy_head = {'W': w_policy, 'b': b_policy}
        
        # Value head (position evaluation)
        w_value = np.random.randn(sizes[-1], output_size) * np.sqrt(2.0 / sizes[-1])
        b_value = np.zeros((1, output_size))
        self.value_head = {'W': w_value, 'b': b_value}
    
    def relu(self, x):
        """ReLU activation function."""
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        """Derivative of ReLU."""
        return (x > 0).astype(float)
    
    def tanh(self, x):
        """Tanh activation function."""
        return np.tanh(x)
    
    def tanh_derivative(self, x):
        """Derivative of tanh."""
        return 1 - np.tanh(x) ** 2
    
    def softmax(self, x):
        """Softmax function for policy output with numerical stability."""
        # Clip logits to prevent overflow (typical range: -10 to 10)
        x = np.clip(x, -10, 10)
        # Subtract max for numerical stability
        x_shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x_shifted)
        # Add small epsilon to prevent division by zero
        sum_exp = np.sum(exp_x, axis=1, keepdims=True) + 1e-10
        return exp_x / sum_exp
    
    def forward(self, X):
        """
        Forward pass through the network.
        Returns (policy_logits, value)
        """
        self.activations = [X]
        current = X
        
        # Shared layers
        for layer in self.layers:
            z = np.dot(current, layer['W']) + layer['b']
            current = self.relu(z)
            self.activations.append(current)
        
        # Policy head
        policy_logits = np.dot(current, self.policy_head['W']) + self.policy_head['b']
        
        # Value head
        value = np.dot(current, self.value_head['W']) + self.value_head['b']
        value = self.tanh(value)  # Value between -1 and 1
        
        return policy_logits, value
    
    def predict(self, X):
        """Make prediction (forward pass)."""
        policy_logits, value = self.forward(X)
        policy_probs = self.softmax(policy_logits)
        return policy_probs, value
    
    def backward(self, X, y_policy, y_value, policy_probs, value):
        """
        Backward pass (backpropagation).
        
        Args:
            X: Input features
            y_policy: Target policy (one-hot or probabilities)
            y_value: Target value (-1 to 1)
            policy_probs: Predicted policy probabilities
            value: Predicted value
        """
        batch_size = X.shape[0]
        
        # Ensure y_policy is properly normalized and contains no NaN
        y_policy = np.array(y_policy, dtype=np.float32)
        if np.any(np.isnan(y_policy)) or np.any(np.isinf(y_policy)):
            # Replace NaN/Inf with zeros and renormalize
            y_policy = np.nan_to_num(y_policy, nan=0.0, posinf=0.0, neginf=0.0)
        # Normalize y_policy to ensure it sums to 1
        y_policy_sum = np.sum(y_policy, axis=1, keepdims=True)
        y_policy_sum = np.where(y_policy_sum > 1e-10, y_policy_sum, 1.0)
        y_policy = y_policy / y_policy_sum
        
        # Ensure policy_probs has no NaN
        policy_probs = np.nan_to_num(policy_probs, nan=1e-10, posinf=1.0, neginf=1e-10)
        # Clip probabilities to valid range
        policy_probs = np.clip(policy_probs, 1e-10, 1.0)
        # Renormalize policy_probs
        policy_probs_sum = np.sum(policy_probs, axis=1, keepdims=True)
        policy_probs_sum = np.where(policy_probs_sum > 1e-10, policy_probs_sum, 1.0)
        policy_probs = policy_probs / policy_probs_sum
        
        # Value loss (MSE)
        value_error = value - y_value
        # Check for NaN in value calculations
        if np.any(np.isnan(value_error)):
            value_error = np.nan_to_num(value_error, nan=0.0)
        value_loss = np.mean(value_error ** 2)
        if np.isnan(value_loss) or np.isinf(value_loss):
            value_loss = 0.0
        value_gradient = 2 * value_error / batch_size
        
        # Policy loss (cross-entropy) - more numerically stable
        # Only compute loss where y_policy > 0 (sparse target)
        log_probs = np.log(policy_probs + 1e-10)
        # Check for NaN in log
        if np.any(np.isnan(log_probs)) or np.any(np.isinf(log_probs)):
            log_probs = np.nan_to_num(log_probs, nan=-10.0, posinf=-10.0, neginf=-10.0)
        
        # Compute cross-entropy only for non-zero targets (sparse)
        policy_loss = -np.mean(np.sum(y_policy * log_probs, axis=1))
        if np.isnan(policy_loss) or np.isinf(policy_loss):
            # Fallback to simple difference if cross-entropy fails
            policy_loss = np.mean(np.sum(np.abs(policy_probs - y_policy), axis=1))
        
        policy_gradient = (policy_probs - y_policy) / batch_size
        
        # Backprop through value head
        shared_output = self.activations[-1]
        value_delta = np.dot(value_gradient, self.value_head['W'].T) * self.tanh_derivative(
            np.dot(shared_output, self.value_head['W']) + self.value_head['b']
        )
        
        # Backprop through policy head
        policy_delta = np.dot(policy_gradient, self.policy_head['W'].T)
        
        # Combine deltas
        delta = value_delta + policy_delta
        
        # Update value head
        self.value_head['W'] -= self.learning_rate * np.dot(shared_output.T, value_gradient)
        self.value_head['b'] -= self.learning_rate * np.sum(value_gradient, axis=0, keepdims=True)
        
        # Update policy head
        self.policy_head['W'] -= self.learning_rate * np.dot(shared_output.T, policy_gradient)
        self.policy_head['b'] -= self.learning_rate * np.sum(policy_gradient, axis=0, keepdims=True)
        
        # Backprop through shared layers
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            prev_activation = self.activations[i]
            
            # ReLU derivative
            delta = delta * self.relu_derivative(
                np.dot(prev_activation, layer['W']) + layer['b']
            )
            
            # Update weights
            layer['W'] -= self.learning_rate * np.dot(prev_activation.T, delta)
            layer['b'] -= self.learning_rate * np.sum(delta, axis=0, keepdims=True)
            
            # Propagate error backward
            if i > 0:
                delta = np.dot(delta, layer['W'].T)
        
        return policy_loss, value_loss
    
    def train_step(self, X, y_policy, y_value):
        """Single training step with validation."""
        # Check inputs for NaN
        if np.any(np.isnan(X)) or np.any(np.isinf(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        policy_probs, value = self.forward(X)
        
        # Validate outputs
        if np.any(np.isnan(policy_probs)) or np.any(np.isinf(policy_probs)):
            # If network output is invalid, skip this batch
            print("Warning: Invalid network output detected, skipping batch")
            return 0.0, 0.0
        
        policy_loss, value_loss = self.backward(X, y_policy, y_value, policy_probs, value)
        
        # Final validation of losses
        if np.isnan(policy_loss) or np.isinf(policy_loss):
            policy_loss = 0.0
        if np.isnan(value_loss) or np.isinf(value_loss):
            value_loss = 0.0
        
        return policy_loss, value_loss
    
    def save(self, filepath):
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'layers': self.layers,
                'policy_head': self.policy_head,
                'value_head': self.value_head,
                'learning_rate': self.learning_rate
            }, f)
    
    def load(self, filepath):
        """Load model from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.layers = data['layers']
            self.policy_head = data['policy_head']
            self.value_head = data['value_head']
            self.learning_rate = data['learning_rate']