"""
Volatility regime classification for curriculum learning.

Splits data into low/medium/high volatility regimes based on 20-day realized volatility.
Ensures no data leakage by computing thresholds only on training data.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional


class RegimeClassifier:
    """
    Classifies market data into volatility regimes.
    
    Regimes are defined by percentiles of 20-day rolling volatility:
    - Low: bottom 30%
    - Medium: middle 40%
    - High: top 30%
    
    Attributes
    ----------
    low_threshold : float
        Volatility value at 30th percentile
    high_threshold : float
        Volatility value at 70th percentile
    fitted : bool
        Whether thresholds have been computed
    """
    
    def __init__(self, low_percentile: float = 30, high_percentile: float = 70):
        """
        Initialize regime classifier.
        
        Parameters
        ----------
        low_percentile : float
            Percentile threshold for low volatility (default: 30)
        high_percentile : float
            Percentile threshold for high volatility (default: 70)
        """
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.low_threshold = None
        self.high_threshold = None
        self.fitted = False
    
    def fit(self, volatility: np.ndarray) -> 'RegimeClassifier':
        """
        Compute volatility thresholds from training data.
        
        CRITICAL: Only call this on training data to avoid leakage.
        
        Parameters
        ----------
        volatility : np.ndarray
            Array of volatility values from training set
            
        Returns
        -------
        self : RegimeClassifier
            Fitted classifier
        """
        # Remove NaN values
        volatility_clean = volatility[~np.isnan(volatility)]
        
        if len(volatility_clean) == 0:
            raise ValueError("Cannot fit on empty or all-NaN volatility data")
        
        # Compute percentile thresholds
        self.low_threshold = float(np.percentile(volatility_clean, self.low_percentile))
        self.high_threshold = float(np.percentile(volatility_clean, self.high_percentile))
        
        # Validate thresholds
        if self.low_threshold > self.high_threshold:
            raise ValueError(
                f"Invalid thresholds: low ({self.low_threshold}) > high ({self.high_threshold}). "
                f"Check percentile values: low={self.low_percentile}, high={self.high_percentile}"
            )
        
        self.fitted = True
        
        return self
    
    def predict(self, volatility: np.ndarray) -> np.ndarray:
        """
        Classify observations into regimes using fitted thresholds.
        
        Parameters
        ----------
        volatility : np.ndarray
            Array of volatility values
            
        Returns
        -------
        np.ndarray
            Array of regime labels: 0 (low), 1 (medium), 2 (high)
        """
        if not self.fitted:
            raise ValueError("Must call fit() before predict()")
        
        # Convert to numpy array if needed
        volatility = np.asarray(volatility)
        
        # Initialize with medium regime (1)
        regimes = np.ones(len(volatility), dtype=int)
        
        # Assign low regime (0): volatility <= low_threshold
        regimes[volatility <= self.low_threshold] = 0
        
        # Assign high regime (2): volatility >= high_threshold
        # Note: if low_threshold == high_threshold, values at threshold go to high
        regimes[volatility >= self.high_threshold] = 2
        
        return regimes
    
    def fit_predict(self, volatility: np.ndarray) -> np.ndarray:
        """
        Fit and predict in one step (for training data only).
        
        Parameters
        ----------
        volatility : np.ndarray
            Array of volatility values
            
        Returns
        -------
        np.ndarray
            Array of regime labels
        """
        self.fit(volatility)
        return self.predict(volatility)
    
    def get_thresholds(self) -> Dict[str, float]:
        """
        Get the fitted volatility thresholds.
        
        Returns
        -------
        dict
            Dictionary with 'low' and 'high' threshold values
        """
        if not self.fitted:
            raise ValueError("Must call fit() first")
        
        # Type checker: thresholds are guaranteed to be float after fit()
        assert self.low_threshold is not None
        assert self.high_threshold is not None
        
        return {
            'low': float(self.low_threshold),
            'high': float(self.high_threshold)
        }


def add_regime_labels(
    df: pd.DataFrame,
    classifier: Optional[RegimeClassifier] = None,
    volatility_col: str = 'volatility_20d',
    fit_on_train: bool = True
) -> Tuple[pd.DataFrame, RegimeClassifier]:
    """
    Add regime labels to dataframe.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with volatility column
    classifier : RegimeClassifier, optional
        Pre-fitted classifier (for test data). If None, fits a new one.
    volatility_col : str
        Name of volatility column to use (default: 'volatility_20d')
    fit_on_train : bool
        Whether this is training data (fit new classifier)
        
    Returns
    -------
    Tuple[pd.DataFrame, RegimeClassifier]
        - DataFrame with 'regime' column added
        - Fitted classifier
    """
    df = df.copy()
    
    if volatility_col not in df.columns:
        raise ValueError(f"Volatility column '{volatility_col}' not found")
    
    # Convert to numpy array
    volatility = np.asarray(df[volatility_col].values)
    
    # Fit new classifier or use existing
    if classifier is None or fit_on_train:
        classifier = RegimeClassifier()
        classifier.fit(volatility)
    
    # Predict regimes
    df['regime'] = classifier.predict(volatility)
    
    return df, classifier


def get_regime_statistics(df: pd.DataFrame, volatility_col: str = 'volatility_20d') -> pd.DataFrame:
    """
    Compute statistics for each regime.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'regime' and 'target' columns
    volatility_col : str
        Name of volatility column (default: 'volatility_20d')
        
    Returns
    -------
    pd.DataFrame
        Statistics by regime
    """
    # Validate required columns
    required_cols = ['regime', 'target', volatility_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    regime_names = {0: 'Low', 1: 'Medium', 2: 'High'}
    
    stats = []
    for regime_id in [0, 1, 2]:
        regime_data = df[df['regime'] == regime_id]
        
        if len(regime_data) == 0:
            continue
        
        stats.append({
            'Regime': regime_names[regime_id],
            'Count': len(regime_data),
            'Percentage': 100 * len(regime_data) / len(df),
            'Avg_Volatility': regime_data[volatility_col].mean(),
            'Up_Days': int(regime_data['target'].sum()),
            'Up_Percentage': 100 * regime_data['target'].mean()
        })
    
    return pd.DataFrame(stats)


def split_by_regime(
    df: pd.DataFrame,
    feature_cols: list
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    Split data into separate datasets by regime.
    
    Useful for curriculum learning where we train on one regime at a time.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with features, target, and regime labels
    feature_cols : list
        List of feature column names
        
    Returns
    -------
    dict
        Dictionary mapping regime_id -> (X, y) tuples
        Keys: 0 (low), 1 (medium), 2 (high)
    """
    regime_data = {}
    
    for regime_id in [0, 1, 2]:
        regime_df = df[df['regime'] == regime_id]
        
        if len(regime_df) > 0:
            X = np.asarray(regime_df[feature_cols].values)  # type: ignore[attr-defined]
            y = np.asarray(regime_df['target'].values)  # type: ignore[attr-defined]
            regime_data[regime_id] = (X, y)
    
    return regime_data


def create_curriculum_sequence(
    df: pd.DataFrame,
    feature_cols: list,
    order: str = 'easy_to_hard'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create training sequence ordered by regime difficulty.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with regime labels
    feature_cols : list
        List of feature column names
    order : str
        Training order:
        - 'easy_to_hard': low -> medium -> high (curriculum)
        - 'hard_to_easy': high -> medium -> low (reverse)
        - 'random': shuffled (baseline)
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        - X: ordered feature matrix
        - y: ordered target vector
    """
    if order == 'easy_to_hard':
        # Low volatility first (easiest)
        regime_order = [0, 1, 2]
    elif order == 'hard_to_easy':
        # High volatility first (hardest)
        regime_order = [2, 1, 0]
    elif order == 'random':
        # Return shuffled data
        indices = np.random.permutation(len(df))
        X = np.asarray(df[feature_cols].values[indices])  # type: ignore[attr-defined]
        y = np.asarray(df['target'].values[indices])  # type: ignore[attr-defined]
        return X, y
    else:
        raise ValueError(f"Unknown order: {order}")
    
    # Concatenate regimes in specified order
    X_list = []
    y_list = []
    
    for regime_id in regime_order:
        regime_df = df[df['regime'] == regime_id]
        if len(regime_df) > 0:
            X_list.append(np.asarray(regime_df[feature_cols].values))  # type: ignore[attr-defined]
            y_list.append(np.asarray(regime_df['target'].values))  # type: ignore[attr-defined]
    
    if len(X_list) == 0:
        raise ValueError("No data found for any regime")
    
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    
    return X, y


if __name__ == "__main__":
    """
    Test regime classification.
    """
    # Set UTF-8 encoding for Windows console
    import sys
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    from features import engineer_features, get_features_and_target
    
    # Load and process data
    df = pd.read_csv('data/raw/sp500.csv', index_col='Date', parse_dates=True)
    df, feature_cols = engineer_features(df, normalize=True)
    
    print(f"\n🎯 Testing regime classification...")
    print(f"   Total samples: {len(df)}")
    
    # Add regime labels
    df, classifier = add_regime_labels(df, fit_on_train=True)
    
    # Get thresholds
    thresholds = classifier.get_thresholds()
    print(f"\n   Volatility thresholds:")
    print(f"   Low/Medium boundary: {thresholds['low']:.6f}")
    print(f"   Medium/High boundary: {thresholds['high']:.6f}")
    
    # Get regime statistics
    stats = get_regime_statistics(df)
    print(f"\n   Regime distribution:")
    print(stats.to_string(index=False))
    
    # Test curriculum sequences
    print(f"\n   Testing curriculum orders...")
    
    for order in ['easy_to_hard', 'hard_to_easy', 'random']:
        X, y = create_curriculum_sequence(df, feature_cols, order=order)
        print(f"   {order:15s}: X shape {X.shape}, up days: {100*y.mean():.1f}%")
    
    print(f"\n✅ Regime classification working!")