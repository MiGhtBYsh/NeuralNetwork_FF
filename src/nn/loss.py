"""
Loss functions for neural network training.

Implements binary cross-entropy loss for binary classification tasks.
Includes both forward (loss computation) and backward (gradient) passes.
"""

import numpy as np


class BinaryCrossEntropy:
    """
    Binary cross-entropy loss function.
    
    Used for binary classification problems where output is a probability.
    
    Formula:
        L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
    
    where:
        y = true label (0 or 1)
        ŷ = predicted probability (0 to 1)
    
    Properties:
    - Penalizes confident wrong predictions heavily
    - Well-suited for probabilistic outputs (sigmoid)
    - Convex loss function
    """
    
    def __init__(self, epsilon: float = 1e-15):
        """
        Initialize loss function.
        
        Parameters
        ----------
        epsilon : float
            Small constant to avoid log(0) (default: 1e-15)
        """
        self.epsilon = epsilon
        self.y_true = None
        self.y_pred = None
    
    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute binary cross-entropy loss.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels, shape (n_samples,) or (1, n_samples)
            Values should be 0 or 1
        y_pred : np.ndarray
            Predicted probabilities, shape (n_samples,) or (1, n_samples)
            Values should be in range [0, 1]
            
        Returns
        -------
        float
            Average loss across all samples
        """
        # Reshape if needed
        if y_true.ndim == 2:
            y_true = y_true.flatten()
        if y_pred.ndim == 2:
            y_pred = y_pred.flatten()
        
        # Cache for backward pass
        self.y_true = y_true
        self.y_pred = y_pred
        
        # Clip predictions to avoid log(0)
        y_pred_clipped = np.clip(y_pred, self.epsilon, 1 - self.epsilon)
        
        # Binary cross-entropy formula
        loss = -np.mean(
            y_true * np.log(y_pred_clipped) + 
            (1 - y_true) * np.log(1 - y_pred_clipped)
        )
        
        return float(loss)
    
    def backward(self) -> np.ndarray:
        """
        Compute gradient of loss w.r.t. predictions.
        
        Formula:
            dL/dŷ = -(y/ŷ) + (1-y)/(1-ŷ)
        
        Simplified:
            dL/dŷ = (ŷ - y) / [ŷ(1-ŷ)]
        
        For numerical stability, we use:
            dL/dŷ ≈ ŷ - y  (when used with sigmoid output)
        
        Returns
        -------
        np.ndarray
            Gradient w.r.t. predictions, same shape as y_pred
        """
        if self.y_true is None or self.y_pred is None:
            raise ValueError("Must call forward() before backward()")
        
        # Clip to avoid division by zero
        y_pred_clipped = np.clip(self.y_pred, self.epsilon, 1 - self.epsilon)
        
        # Gradient: dL/dŷ = -(y/ŷ) + (1-y)/(1-ŷ)
        gradient = -(self.y_true / y_pred_clipped) + \
                   (1 - self.y_true) / (1 - y_pred_clipped)
        
        # Average across batch
        gradient = gradient / len(self.y_true)
        
        return gradient
    
    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute loss (shorthand for forward).
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted probabilities
            
        Returns
        -------
        float
            Loss value
        """
        return self.forward(y_true, y_pred)


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute classification accuracy.
    
    Converts probabilities to binary predictions and compares with true labels.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels (0 or 1)
    y_pred : np.ndarray
        Predicted probabilities (0 to 1)
    threshold : float
        Decision threshold (default: 0.5)
        
    Returns
    -------
    float
        Accuracy as fraction (0 to 1)
    """
    # Reshape if needed
    if y_true.ndim == 2:
        y_true = y_true.flatten()
    if y_pred.ndim == 2:
        y_pred = y_pred.flatten()
    
    # Convert probabilities to binary predictions
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # Compute accuracy
    accuracy = np.mean(y_pred_binary == y_true)
    
    return accuracy


if __name__ == "__main__":
    """
    Test binary cross-entropy loss.
    """
    # Set UTF-8 encoding for Windows console
    import sys
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("🧪 Testing Binary Cross-Entropy Loss\n")
    
    # Create loss function
    loss_fn = BinaryCrossEntropy()
    
    # Test case 1: Perfect predictions
    print("Test 1: Perfect predictions")
    y_true = np.array([1, 0, 1, 0, 1])
    y_pred = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    
    loss = loss_fn(y_true, y_pred)
    gradient = loss_fn.backward()
    acc = compute_accuracy(y_true, y_pred)
    
    print(f"  True labels: {y_true}")
    print(f"  Predictions: {y_pred}")
    print(f"  Loss: {loss:.6f} (should be ~0)")
    print(f"  Accuracy: {acc:.2%}\n")
    
    # Test case 2: Reasonable predictions
    print("Test 2: Reasonable predictions")
    y_true = np.array([1, 0, 1, 0, 1])
    y_pred = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
    
    loss = loss_fn(y_true, y_pred)
    gradient = loss_fn.backward()
    acc = compute_accuracy(y_true, y_pred)
    
    print(f"  True labels: {y_true}")
    print(f"  Predictions: {y_pred}")
    print(f"  Loss: {loss:.6f}")
    print(f"  Accuracy: {acc:.2%}")
    print(f"  Gradient shape: {gradient.shape}\n")
    
    # Test case 3: Bad predictions
    print("Test 3: Bad predictions")
    y_true = np.array([1, 0, 1, 0, 1])
    y_pred = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
    
    loss = loss_fn(y_true, y_pred)
    gradient = loss_fn.backward()
    acc = compute_accuracy(y_true, y_pred)
    
    print(f"  True labels: {y_true}")
    print(f"  Predictions: {y_pred}")
    print(f"  Loss: {loss:.6f} (should be high)")
    print(f"  Accuracy: {acc:.2%} (should be low)\n")
    
    # Test case 4: Gradient check
    print("Test 4: Numerical gradient check")
    epsilon = 1e-7
    
    y_true = np.array([1, 0, 1])
    y_pred = np.array([0.7, 0.3, 0.8])
    
    # Analytic gradient
    loss = loss_fn(y_true, y_pred)
    grad_analytic = loss_fn.backward()
    
    # Numerical gradient for first prediction
    y_pred_plus = y_pred.copy()
    y_pred_plus[0] += epsilon
    loss_plus = loss_fn(y_true, y_pred_plus)
    
    y_pred_minus = y_pred.copy()
    y_pred_minus[0] -= epsilon
    loss_minus = loss_fn(y_true, y_pred_minus)
    
    grad_numerical = (loss_plus - loss_minus) / (2 * epsilon)
    
    print(f"  Analytic gradient[0]: {grad_analytic[0]:.8f}")
    print(f"  Numerical gradient[0]: {grad_numerical:.8f}")
    print(f"  Difference: {abs(grad_analytic[0] - grad_numerical):.2e}")
    
    if abs(grad_analytic[0] - grad_numerical) < 1e-5:
        print(f"  ✅ Gradients match!\n")
    else:
        print(f"  ❌ Gradients don't match.\n")
    
    print("✅ Binary cross-entropy loss tests complete!")