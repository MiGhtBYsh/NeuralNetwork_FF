"""
Optimization algorithms for neural network training.

Implements Stochastic Gradient Descent (SGD) with momentum.
Momentum helps accelerate convergence and smooth out optimization.
"""

import numpy as np
from typing import List, Tuple


class SGDMomentum:
    """
    Stochastic Gradient Descent with Momentum optimizer.
    
    Standard SGD update:
        θ_new = θ_old - learning_rate × gradient
    
    With momentum:
        velocity = beta × velocity + (1 - beta) × gradient
        θ_new = θ_old - learning_rate × velocity
    
    Momentum helps:
    - Accelerate convergence in relevant directions
    - Dampen oscillations
    - Escape shallow local minima
    
    Attributes
    ----------
    learning_rate : float
        Step size for parameter updates
    momentum : float
        Momentum coefficient (0 to 1)
    velocities : dict
        Velocity terms for each parameter
    """
    
    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9):
        """
        Initialize SGD with momentum optimizer.
        
        Parameters
        ----------
        learning_rate : float
            Learning rate (step size), typical range: 0.001 to 0.1
        momentum : float
            Momentum coefficient, typical values: 0.9 or 0.95
            Set to 0 for standard SGD without momentum
        """
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocities = {}  # Will store velocity for each parameter
        self.step_count = 0
    
    def update(
        self, 
        params: List[Tuple[np.ndarray, np.ndarray]], 
        gradients: List[Tuple[np.ndarray, np.ndarray]]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Update parameters using computed gradients.
        
        Parameters
        ----------
        params : List[Tuple[np.ndarray, np.ndarray]]
            List of (W, b) tuples for each layer
        gradients : List[Tuple[np.ndarray, np.ndarray]]
            List of (dW, db) tuples for each layer
            
        Returns
        -------
        List[Tuple[np.ndarray, np.ndarray]]
            Updated parameters
        """
        updated_params = []
        
        for layer_idx, ((W, b), (dW, db)) in enumerate(zip(params, gradients)):
            # Initialize velocities on first update
            if layer_idx not in self.velocities:
                self.velocities[layer_idx] = {
                    'W': np.zeros_like(W),
                    'b': np.zeros_like(b)
                }
            
            # Update velocity for weights
            # v = beta * v_old + (1 - beta) * gradient
            self.velocities[layer_idx]['W'] = (
                self.momentum * self.velocities[layer_idx]['W'] + 
                (1 - self.momentum) * dW
            )
            
            # Update velocity for biases
            self.velocities[layer_idx]['b'] = (
                self.momentum * self.velocities[layer_idx]['b'] + 
                (1 - self.momentum) * db
            )
            
            # Update parameters: θ = θ - learning_rate * velocity
            W_new = W - self.learning_rate * self.velocities[layer_idx]['W']
            b_new = b - self.learning_rate * self.velocities[layer_idx]['b']
            
            updated_params.append((W_new, b_new))
        
        self.step_count += 1
        return updated_params
    
    def reset(self):
        """
        Reset optimizer state (velocities).
        
        Useful when starting a new training run.
        """
        self.velocities = {}
        self.step_count = 0
    
    def get_config(self) -> dict:
        """
        Get optimizer configuration.
        
        Returns
        -------
        dict
            Configuration parameters
        """
        return {
            'learning_rate': self.learning_rate,
            'momentum': self.momentum,
            'step_count': self.step_count
        }


class SGD:
    """
    Standard Stochastic Gradient Descent (without momentum).
    
    Simple update rule:
        θ_new = θ_old - learning_rate × gradient
    
    This is a simplified version for comparison.
    """
    
    def __init__(self, learning_rate: float = 0.01):
        """
        Initialize standard SGD optimizer.
        
        Parameters
        ----------
        learning_rate : float
            Learning rate (step size)
        """
        self.learning_rate = learning_rate
        self.step_count = 0
    
    def update(
        self, 
        params: List[Tuple[np.ndarray, np.ndarray]], 
        gradients: List[Tuple[np.ndarray, np.ndarray]]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Update parameters using computed gradients.
        
        Parameters
        ----------
        params : List[Tuple[np.ndarray, np.ndarray]]
            List of (W, b) tuples for each layer
        gradients : List[Tuple[np.ndarray, np.ndarray]]
            List of (dW, db) tuples for each layer
            
        Returns
        -------
        List[Tuple[np.ndarray, np.ndarray]]
            Updated parameters
        """
        updated_params = []
        
        for (W, b), (dW, db) in zip(params, gradients):
            # Simple gradient descent update
            W_new = W - self.learning_rate * dW
            b_new = b - self.learning_rate * db
            updated_params.append((W_new, b_new))
        
        self.step_count += 1
        return updated_params
    
    def reset(self):
        """Reset optimizer state."""
        self.step_count = 0
    
    def get_config(self) -> dict:
        """Get optimizer configuration."""
        return {
            'learning_rate': self.learning_rate,
            'step_count': self.step_count
        }


if __name__ == "__main__":
    """
    Test optimizer with simple parameter updates.
    """
    # Set UTF-8 encoding for Windows console
    import sys
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("🧪 Testing Optimizers\n")
    
    # Create dummy parameters (2 layers)
    params = [
        (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[0.1], [0.2]])),  # Layer 1
        (np.array([[5.0, 6.0]]), np.array([[0.3]]))  # Layer 2
    ]
    
    # Create dummy gradients
    gradients = [
        (np.array([[0.1, 0.1], [0.1, 0.1]]), np.array([[0.05], [0.05]])),
        (np.array([[0.2, 0.2]]), np.array([[0.1]]))
    ]
    
    print("Initial parameters:")
    for i, (W, b) in enumerate(params):
        print(f"  Layer {i+1}: W shape {W.shape}, b shape {b.shape}")
        print(f"    W[0,0] = {W.flatten()[0]:.4f}")
    print()
    
    # Test SGD without momentum
    print("Test 1: Standard SGD (no momentum)")
    sgd = SGD(learning_rate=0.1)
    updated = sgd.update(params, gradients)
    
    print(f"  After 1 update:")
    print(f"    Layer 1, W[0,0]: {params[0][0].flatten()[0]:.4f} → {updated[0][0].flatten()[0]:.4f}")
    print(f"    Change: {updated[0][0].flatten()[0] - params[0][0].flatten()[0]:.4f}")
    print()
    
    # Test SGD with momentum
    print("Test 2: SGD with momentum")
    sgd_momentum = SGDMomentum(learning_rate=0.1, momentum=0.9)
    
    # First update
    updated1 = sgd_momentum.update(params, gradients)
    print(f"  After 1st update:")
    print(f"    W[0,0]: {params[0][0].flatten()[0]:.4f} → {updated1[0][0].flatten()[0]:.4f}")
    
    # Second update (momentum should accumulate)
    updated2 = sgd_momentum.update(updated1, gradients)
    print(f"  After 2nd update:")
    print(f"    W[0,0]: {updated1[0][0].flatten()[0]:.4f} → {updated2[0][0].flatten()[0]:.4f}")
    print(f"    (Should move further due to momentum)\n")
    
    # Test reset
    print("Test 3: Optimizer reset")
    config_before = sgd_momentum.get_config()
    print(f"  Before reset: {config_before}")
    
    sgd_momentum.reset()
    config_after = sgd_momentum.get_config()
    print(f"  After reset: {config_after}")
    print()
    
    print("✅ Optimizer tests complete!")