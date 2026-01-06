"""
Activation functions and their derivatives for neural networks.

Implements:
- Tanh: for hidden layers (output range: -1 to 1)
- Sigmoid: for binary classification output (output range: 0 to 1)
- ReLU: alternative activation (not used in our model, but included for completeness)

All functions are vectorized for efficient NumPy computation.
"""

import numpy as np


def tanh(z: np.ndarray) -> np.ndarray:
    """
    Hyperbolic tangent activation function.
    
    Formula: tanh(z) = (e^z - e^-z) / (e^z + e^-z)
    
    Properties:
    - Output range: (-1, 1)
    - Zero-centered (helps with gradient flow)
    - Smooth gradient
    
    Parameters
    ----------
    z : np.ndarray
        Input array (pre-activation)
        
    Returns
    -------
    np.ndarray
        Activated output
    """
    return np.tanh(z)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """
    Derivative of tanh function.
    
    Formula: tanh'(z) = 1 - tanh(z)^2
    
    This is used during backpropagation to compute gradients.
    
    Parameters
    ----------
    z : np.ndarray
        Input array (pre-activation)
        
    Returns
    -------
    np.ndarray
        Derivative at each point
    """
    t = np.tanh(z)
    return 1 - t ** 2


def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid activation function.
    
    Formula: σ(z) = 1 / (1 + e^-z)
    
    Properties:
    - Output range: (0, 1)
    - Interpretable as probability
    - Used for binary classification output
    
    Parameters
    ----------
    z : np.ndarray
        Input array (pre-activation)
        
    Returns
    -------
    np.ndarray
        Activated output (probability-like)
    """
    # Clip to avoid overflow in exp
    z_clipped = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z_clipped))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """
    Derivative of sigmoid function.
    
    Formula: σ'(z) = σ(z) * (1 - σ(z))
    
    Parameters
    ----------
    z : np.ndarray
        Input array (pre-activation)
        
    Returns
    -------
    np.ndarray
        Derivative at each point
    """
    s = sigmoid(z)
    return s * (1 - s)


def relu(z: np.ndarray) -> np.ndarray:
    """
    Rectified Linear Unit (ReLU) activation.
    
    Formula: ReLU(z) = max(0, z)
    
    Properties:
    - Output range: [0, ∞)
    - Computationally efficient
    - Helps with vanishing gradient problem
    - Not used in our model but included for reference
    
    Parameters
    ----------
    z : np.ndarray
        Input array
        
    Returns
    -------
    np.ndarray
        Activated output
    """
    return np.maximum(0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """
    Derivative of ReLU function.
    
    Formula: ReLU'(z) = 1 if z > 0, else 0
    
    Parameters
    ----------
    z : np.ndarray
        Input array
        
    Returns
    -------
    np.ndarray
        Derivative (0 or 1) at each point
    """
    return (z > 0).astype(float)


class Activation:
    """
    Activation function wrapper class.
    
    Provides a unified interface for activation functions and their derivatives.
    Useful for building modular neural networks.
    
    Attributes
    ----------
    name : str
        Name of activation function
    forward : callable
        Forward pass function
    backward : callable
        Gradient computation function
    """
    
    def __init__(self, name: str):
        """
        Initialize activation function.
        
        Parameters
        ----------
        name : str
            Activation function name: 'tanh', 'sigmoid', or 'relu'
        """
        self.name = name
        
        if name == 'tanh':
            self.forward = tanh
            self.backward = tanh_derivative
        elif name == 'sigmoid':
            self.forward = sigmoid
            self.backward = sigmoid_derivative
        elif name == 'relu':
            self.forward = relu
            self.backward = relu_derivative
        else:
            raise ValueError(f"Unknown activation: {name}")
    
    def __call__(self, z: np.ndarray) -> np.ndarray:
        """
        Apply activation function.
        
        Parameters
        ----------
        z : np.ndarray
            Input array
            
        Returns
        -------
        np.ndarray
            Activated output
        """
        return self.forward(z)
    
    def derivative(self, z: np.ndarray) -> np.ndarray:
        """
        Compute derivative of activation function.
        
        Parameters
        ----------
        z : np.ndarray
            Input array
            
        Returns
        -------
        np.ndarray
            Derivative at each point
        """
        return self.backward(z)


if __name__ == "__main__":
    """
    Test activation functions.
    """
    # Set UTF-8 encoding for Windows console
    import sys
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("🧪 Testing Activation Functions\n")
    
    # Test inputs
    z = np.array([-2, -1, 0, 1, 2])
    
    print(f"Input: {z}\n")
    
    # Test tanh
    print("Tanh:")
    print(f"  Output:     {tanh(z)}")
    print(f"  Derivative: {tanh_derivative(z)}\n")
    
    # Test sigmoid
    print("Sigmoid:")
    print(f"  Output:     {sigmoid(z)}")
    print(f"  Derivative: {sigmoid_derivative(z)}\n")
    
    # Test ReLU
    print("ReLU:")
    print(f"  Output:     {relu(z)}")
    print(f"  Derivative: {relu_derivative(z)}\n")
    
    # Test Activation class
    print("Testing Activation class wrapper:")
    for name in ['tanh', 'sigmoid', 'relu']:
        act = Activation(name)
        output = act(z)
        deriv = act.derivative(z)
        print(f"  {name}: output shape {output.shape}, derivative shape {deriv.shape}")
    
    print("\n✅ All activation functions working!")