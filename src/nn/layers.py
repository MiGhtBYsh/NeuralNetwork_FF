"""
Neural network layer implementations.

Implements a Dense (fully connected) layer with:
- Forward pass: z = W·x + b, a = activation(z)
- Backward pass: compute gradients for W, b, and input
- Weight initialization
- Gradient storage for optimization

All operations are vectorized for batch processing.
"""

import numpy as np
from typing import Optional

# Handle both module and script imports
try:
    from .activations import Activation
except ImportError:
    from activations import Activation


class DenseLayer:
    """
    Fully connected (dense) neural network layer.
    
    Performs: output = activation(W @ input + b)
    
    Attributes
    ----------
    input_size : int
        Number of input features
    output_size : int
        Number of output neurons
    activation : Activation
        Activation function to apply
    W : np.ndarray
        Weight matrix (output_size, input_size)
    b : np.ndarray
        Bias vector (output_size, 1)
    """
    
    def __init__(
        self, 
        input_size: int, 
        output_size: int,
        activation: str = 'tanh',
        seed: Optional[int] = None
    ):
        """
        Initialize dense layer with random weights.
        
        Uses Xavier/Glorot initialization for weights:
        W ~ Uniform(-sqrt(6/(n_in + n_out)), sqrt(6/(n_in + n_out)))
        
        Parameters
        ----------
        input_size : int
            Number of input features
        output_size : int
            Number of neurons in this layer
        activation : str
            Activation function name ('tanh', 'sigmoid', 'relu')
        seed : int, optional
            Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.input_size = input_size
        self.output_size = output_size
        self.activation = Activation(activation)
        
        # Xavier/Glorot initialization
        limit = np.sqrt(6 / (input_size + output_size))
        self.W = np.random.uniform(-limit, limit, (output_size, input_size))
        self.b = np.zeros((output_size, 1))
        
        # Cache for backward pass
        self.x = None  # Input
        self.z = None  # Pre-activation (W·x + b)
        self.a = None  # Post-activation
        
        # Gradients (computed during backward pass)
        self.dW = None
        self.db = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through the layer.
        
        Computation:
        1. z = W @ x + b  (linear transformation)
        2. a = activation(z)  (non-linearity)
        
        Parameters
        ----------
        x : np.ndarray
            Input array, shape (input_size, batch_size) or (input_size,)
            
        Returns
        -------
        np.ndarray
            Activated output, shape (output_size, batch_size) or (output_size,)
        """
        # Handle both single samples and batches
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        
        # Cache input for backward pass
        self.x = x
        
        # Linear transformation: z = W·x + b
        self.z = self.W @ x + self.b
        
        # Apply activation: a = f(z)
        self.a = self.activation(self.z)
        
        return self.a
    
    def backward(self, da: np.ndarray) -> np.ndarray:
        """
        Backward pass through the layer (backpropagation).
        
        Computes gradients with respect to:
        - Weights (dW)
        - Biases (db)
        - Input (dx) - to pass to previous layer
        
        Uses chain rule:
        dL/dW = dL/da · da/dz · dz/dW = dL/da · f'(z) · x^T
        dL/db = dL/da · da/dz · dz/db = dL/da · f'(z)
        dL/dx = dL/da · da/dz · dz/dx = W^T · (dL/da · f'(z))
        
        Parameters
        ----------
        da : np.ndarray
            Gradient of loss w.r.t. layer output, shape (output_size, batch_size)
            
        Returns
        -------
        np.ndarray
            Gradient of loss w.r.t. layer input, shape (input_size, batch_size)
        """
        # Get batch size
        batch_size = da.shape[1] if da.ndim > 1 else 1
        
        # Compute gradient of activation function
        # dz = da · f'(z)
        if self.z is None or self.x is None:
            raise ValueError("Must call forward() before backward()")
        
        dz = da * self.activation.derivative(self.z)
        
        # Gradient w.r.t. weights: dW = dz @ x^T / batch_size
        self.dW = (dz @ self.x.T) / batch_size
        
        # Gradient w.r.t. bias: db = mean(dz) across batch
        self.db = np.mean(dz, axis=1, keepdims=True)
        
        # Gradient w.r.t. input (to pass to previous layer): dx = W^T @ dz
        dx = self.W.T @ dz
        
        return dx
    
    def get_gradients(self):
        """
        Get computed gradients.
        
        Returns
        -------
        tuple
            (dW, db) - gradients for weights and biases
        """
        if self.dW is None or self.db is None:
            raise ValueError("Gradients not computed. Call backward() first.")
        return self.dW, self.db
    
    def get_params(self):
        """
        Get current parameters.
        
        Returns
        -------
        tuple
            (W, b) - current weights and biases
        """
        return self.W, self.b
    
    def set_params(self, W: np.ndarray, b: np.ndarray):
        """
        Set layer parameters (used by optimizer).
        
        Parameters
        ----------
        W : np.ndarray
            New weight matrix
        b : np.ndarray
            New bias vector
        """
        self.W = W
        self.b = b
    
    def __repr__(self):
        """String representation of layer."""
        return (f"DenseLayer(in={self.input_size}, out={self.output_size}, "
                f"activation={self.activation.name})")


if __name__ == "__main__":
    """
    Test dense layer with forward and backward passes.
    """
    # Set UTF-8 encoding for Windows console
    import sys
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("🧪 Testing Dense Layer\n")
    
    # Create a small layer
    layer = DenseLayer(input_size=3, output_size=2, activation='tanh', seed=42)
    print(f"Created: {layer}")
    print(f"  Weights shape: {layer.W.shape}")
    print(f"  Bias shape: {layer.b.shape}\n")
    
    # Test forward pass (single sample)
    print("Test 1: Forward pass (single sample)")
    x_single = np.array([1.0, 2.0, 3.0])
    a_single = layer.forward(x_single)
    print(f"  Input shape: {x_single.shape}")
    print(f"  Output shape: {a_single.shape}")
    print(f"  Output values: {a_single.flatten()}\n")
    
    # Test forward pass (batch)
    print("Test 2: Forward pass (batch of 4)")
    x_batch = np.random.randn(3, 4)  # 3 features, 4 samples
    a_batch = layer.forward(x_batch)
    print(f"  Input shape: {x_batch.shape}")
    print(f"  Output shape: {a_batch.shape}\n")
    
    # Test backward pass
    print("Test 3: Backward pass")
    da = np.ones_like(a_batch)  # Dummy gradient
    dx = layer.backward(da)
    print(f"  Gradient w.r.t. output shape: {da.shape}")
    print(f"  Gradient w.r.t. input shape: {dx.shape}")
    
    dW, db = layer.get_gradients()
    print(f"  Gradient w.r.t. weights shape: {dW.shape}")
    print(f"  Gradient w.r.t. bias shape: {db.shape}\n")
    
    # Test gradient computation (numerical check)
    print("Test 4: Gradient check (numerical approximation)")
    epsilon = 1e-7
    
    # Forward pass
    x_test = np.random.randn(3, 1)
    a = layer.forward(x_test)
    loss = np.sum(a ** 2)  # Simple loss
    
    # Backward pass
    da = 2 * a  # Gradient of loss
    dx = layer.backward(da)
    dW_analytic, _ = layer.get_gradients()
    
    # Numerical gradient for first weight
    W_original = layer.W[0, 0]
    
    # Perturb weight slightly up
    layer.W[0, 0] = W_original + epsilon
    a_plus = layer.forward(x_test)
    loss_plus = np.sum(a_plus ** 2)
    
    # Perturb weight slightly down
    layer.W[0, 0] = W_original - epsilon
    a_minus = layer.forward(x_test)
    loss_minus = np.sum(a_minus ** 2)
    
    # Numerical gradient
    dW_numerical = (loss_plus - loss_minus) / (2 * epsilon)
    
    # Restore original weight
    layer.W[0, 0] = W_original
    
    print(f"  Analytic gradient (backprop): {dW_analytic[0, 0]:.8f}")
    print(f"  Numerical gradient (finite diff): {dW_numerical:.8f}")
    print(f"  Difference: {abs(dW_analytic[0, 0] - dW_numerical):.2e}")
    
    if abs(dW_analytic[0, 0] - dW_numerical) < 1e-5:
        print(f"  ✅ Gradients match! Backprop is correct.\n")
    else:
        print(f"  ❌ Gradients don't match. Check implementation.\n")
    
    print("✅ Dense layer tests complete!")