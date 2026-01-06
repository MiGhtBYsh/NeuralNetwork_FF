"""
Complete neural network model implementation.

Orchestrates layers, loss, and optimizer into a trainable model.
Supports training, prediction, and model persistence.
"""

import numpy as np
from typing import List, Tuple, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Handle both module and script imports
try:
    from .layers import DenseLayer
    from .loss import BinaryCrossEntropy, compute_accuracy
    from .optimizer import SGDMomentum
except ImportError:
    from layers import DenseLayer
    from loss import BinaryCrossEntropy, compute_accuracy
    from optimizer import SGDMomentum


class NeuralNetwork:
    """
    Multi-layer neural network for binary classification.
    
    Architecture is defined by a list of layer configurations.
    Supports training with mini-batch gradient descent.
    
    Attributes
    ----------
    layers : List[DenseLayer]
        Stack of dense layers
    loss_fn : BinaryCrossEntropy
        Loss function
    optimizer : SGDMomentum
        Optimization algorithm
    history : dict
        Training history (loss, accuracy per epoch)
    """
    
    def __init__(
        self,
        layer_sizes: List[int],
        activations: List[str],
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        seed: Optional[int] = None
    ):
        """
        Initialize neural network.
        
        Parameters
        ----------
        layer_sizes : List[int]
            Size of each layer, e.g., [7, 16, 8, 1] for:
            - Input: 7 features
            - Hidden 1: 16 neurons
            - Hidden 2: 8 neurons
            - Output: 1 neuron
        activations : List[str]
            Activation for each layer (except input), e.g., ['tanh', 'tanh', 'sigmoid']
        learning_rate : float
            Learning rate for optimizer
        momentum : float
            Momentum coefficient for optimizer
        seed : int, optional
            Random seed for reproducibility
        """
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError(
                f"Need {len(layer_sizes)-1} activations for {len(layer_sizes)} layers"
            )
        
        # Build layers
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            layer = DenseLayer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i+1],
                activation=activations[i],
                seed=seed
            )
            self.layers.append(layer)
        
        # Initialize loss and optimizer
        self.loss_fn = BinaryCrossEntropy()
        self.optimizer = SGDMomentum(learning_rate=learning_rate, momentum=momentum)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass through all layers.
        
        Parameters
        ----------
        X : np.ndarray
            Input data, shape (n_features, n_samples)
            
        Returns
        -------
        np.ndarray
            Network output (predictions), shape (1, n_samples)
        """
        # Pass input through each layer sequentially
        activation = X
        for layer in self.layers:
            activation = layer.forward(activation)
        
        return activation
    
    def backward(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Backward pass through all layers (backpropagation).
        
        Computes gradients for all parameters by applying chain rule
        through the entire network in reverse order.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted probabilities
        """
        # Compute loss gradient
        dL_da = self.loss_fn.backward()
        
        # Reshape gradient to match layer output
        if dL_da.ndim == 1:
            dL_da = dL_da.reshape(1, -1)
        
        # Backpropagate through layers in reverse order
        for layer in reversed(self.layers):
            dL_da = layer.backward(dL_da)
    
    def _get_params(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Get all layer parameters."""
        return [layer.get_params() for layer in self.layers]
    
    def _get_gradients(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Get all layer gradients."""
        return [layer.get_gradients() for layer in self.layers]
    
    def _set_params(self, params: List[Tuple[np.ndarray, np.ndarray]]):
        """Set all layer parameters."""
        for layer, (W, b) in zip(self.layers, params):
            layer.set_params(W, b)
    
    def train_step(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Perform one training step (forward + backward + update).
        
        Parameters
        ----------
        X : np.ndarray
            Input features, shape (n_features, n_samples)
        y : np.ndarray
            True labels, shape (n_samples,)
            
        Returns
        -------
        Tuple[float, float]
            (loss, accuracy) for this batch
        """
        # Reshape inputs if needed
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Forward pass
        y_pred = self.forward(X)
        
        # Compute loss
        loss = self.loss_fn(y, y_pred)
        
        # Compute accuracy
        acc = compute_accuracy(y, y_pred)
        
        # Backward pass
        self.backward(y, y_pred)
        
        # Get current parameters and gradients
        params = self._get_params()
        gradients = self._get_gradients()
        
        # Update parameters
        updated_params = self.optimizer.update(params, gradients)
        self._set_params(updated_params)
        
        return loss, acc
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: bool = True
    ):
        """
        Train the neural network.
        
        Parameters
        ----------
        X_train : np.ndarray
            Training features, shape (n_samples, n_features)
        y_train : np.ndarray
            Training labels, shape (n_samples,)
        X_val : np.ndarray, optional
            Validation features
        y_val : np.ndarray, optional
            Validation labels
        epochs : int
            Number of training epochs
        batch_size : int
            Mini-batch size for training
        verbose : bool
            Whether to print training progress
        """
        n_samples = X_train.shape[0]
        
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            # Mini-batch training
            epoch_losses = []
            epoch_accs = []
            
            for i in range(0, n_samples, batch_size):
                # Get batch
                X_batch = X_shuffled[i:i+batch_size].T  # Transpose to (n_features, batch_size)
                y_batch = y_shuffled[i:i+batch_size]
                
                # Train on batch
                loss, acc = self.train_step(X_batch, y_batch)
                epoch_losses.append(loss)
                epoch_accs.append(acc)
            
            # Average metrics over epoch
            avg_loss = np.mean(epoch_losses)
            avg_acc = np.mean(epoch_accs)
            
            self.history['train_loss'].append(avg_loss)
            self.history['train_acc'].append(avg_acc)
            
            # Validation metrics
            if X_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(X_val, y_val)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
            
            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f} - acc: {avg_acc:.4f}"
                if X_val is not None:
                    msg += f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
                print(msg)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Parameters
        ----------
        X : np.ndarray
            Input features, shape (n_samples, n_features)
            
        Returns
        -------
        np.ndarray
            Predicted probabilities, shape (n_samples,)
        """
        # Transpose to (n_features, n_samples)
        if X.ndim == 1:
            X = X.reshape(1, -1).T
        else:
            X = X.T
        
        # Forward pass
        y_pred = self.forward(X)
        
        # Flatten and return
        return y_pred.flatten()
    
    def predict_classes(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary classes (0 or 1).
        
        Parameters
        ----------
        X : np.ndarray
            Input features
        threshold : float
            Decision threshold (default: 0.5)
            
        Returns
        -------
        np.ndarray
            Predicted classes (0 or 1)
        """
        probs = self.predict(X)
        return (probs >= threshold).astype(int)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate model on data.
        
        Parameters
        ----------
        X : np.ndarray
            Input features
        y : np.ndarray
            True labels
            
        Returns
        -------
        Tuple[float, float]
            (loss, accuracy)
        """
        y_pred = self.predict(X)
        loss = self.loss_fn(y, y_pred)
        acc = compute_accuracy(y, y_pred)
        return loss, acc
    
    def get_architecture(self) -> str:
        """
        Get string representation of network architecture.
        
        Returns
        -------
        str
            Architecture description
        """
        arch = "Neural Network Architecture:\n"
        arch += "=" * 50 + "\n"
        for i, layer in enumerate(self.layers):
            arch += f"Layer {i+1}: {layer}\n"
        arch += "=" * 50
        return arch
    
    def __repr__(self):
        """String representation."""
        layer_sizes = [self.layers[0].input_size] + [l.output_size for l in self.layers]
        return f"NeuralNetwork({layer_sizes})"


if __name__ == "__main__":
    """
    Test neural network with synthetic data.
    """
    # Set UTF-8 encoding for Windows console
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("🧪 Testing Neural Network\n")
    
    # Generate synthetic data for binary classification
    np.random.seed(42)
    n_samples = 1000
    n_features = 7
    
    # Create linearly separable data
    X = np.random.randn(n_samples, n_features)
    weights = np.random.randn(n_features, 1)
    y = (X @ weights + np.random.randn(n_samples, 1) * 0.5 > 0).astype(int).flatten()
    
    print(f"Generated synthetic data:")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Class distribution: {np.sum(y)} positive, {len(y) - np.sum(y)} negative\n")
    
    # Split data
    split_idx = 800
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Create model
    model = NeuralNetwork(
        layer_sizes=[7, 16, 8, 1],
        activations=['tanh', 'tanh', 'sigmoid'],
        learning_rate=0.01,
        momentum=0.9,
        seed=42
    )
    
    print(model.get_architecture())
    print()
    
    # Train model
    print("Training model...\n")
    model.fit(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=50,
        batch_size=32,
        verbose=True
    )
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final Evaluation:")
    train_loss, train_acc = model.evaluate(X_train, y_train)
    test_loss, test_acc = model.evaluate(X_test, y_test)
    
    print(f"  Training   - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2%}")
    print(f"  Test       - Loss: {test_loss:.4f}, Accuracy: {test_acc:.2%}")
    
    # Test prediction
    print("\nTesting predictions on 5 samples:")
    sample_X = X_test[:5]
    sample_y = y_test[:5]
    
    probs = model.predict(sample_X)
    preds = model.predict_classes(sample_X)
    
    for i in range(5):
        print(f"  Sample {i+1}: True={sample_y[i]}, Pred={preds[i]}, Prob={probs[i]:.3f}")
    
    print("\n✅ Neural network tests complete!")