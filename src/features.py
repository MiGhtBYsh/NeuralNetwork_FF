"""
Feature engineering for financial time series.

Implements 7 causal features with proper normalization and no look-ahead bias.
All features are computed using only past information.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log returns at multiple horizons.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data with 'Close' column
        
    Returns
    -------
    pd.DataFrame
        Original data with return columns added
    """
    df = df.copy()
    
    # Log returns (more stable than simple returns)
    df['return_1d'] = np.log(df['Close'] / df['Close'].shift(1))
    df['return_5d'] = np.log(df['Close'] / df['Close'].shift(5))
    df['return_20d'] = np.log(df['Close'] / df['Close'].shift(20))
    
    return df


def compute_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling volatility at multiple horizons.
    
    Volatility = standard deviation of returns over a window.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with return columns
        
    Returns
    -------
    pd.DataFrame
        Data with volatility columns added
    """
    df = df.copy()
    
    # Rolling standard deviation of 1-day returns
    df['volatility_5d'] = df['return_1d'].rolling(window=5).std()
    df['volatility_20d'] = df['return_1d'].rolling(window=20).std()
    
    return df


def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute volume-based features.
    
    Volume ratio = current volume / 20-day average volume
    High ratio indicates increased market participation.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Volume' column
        
    Returns
    -------
    pd.DataFrame
        Data with volume features added
    """
    df = df.copy()
    
    # Volume moving average
    volume_ma_20 = df['Volume'].rolling(window=20).mean()
    
    # Volume ratio (normalized)
    # Handle division by zero (when average volume is 0, set ratio to 1)
    df['volume_ratio'] = np.where(
        volume_ma_20 > 0,
        df['Volume'] / volume_ma_20,
        1.0  # If average volume is 0, set ratio to 1 (neutral)
    )
    
    return df


def compute_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Compute Relative Strength Index (RSI).
    
    RSI = 100 - (100 / (1 + RS))
    where RS = average gain / average loss over period
    
    RSI ranges from 0 to 100:
    - Above 70: overbought
    - Below 30: oversold
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Close' column
    period : int
        Lookback period for RSI calculation (default: 14)
        
    Returns
    -------
    pd.DataFrame
        Data with RSI column added
    """
    df = df.copy()
    
    # Calculate price changes
    delta = df['Close'].diff()
    
    # Separate gains and losses
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    
    # Calculate average gain and loss using simple moving average
    # Note: Standard RSI uses EMA, but SMA is simpler and also works well
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    
    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Handle edge case where avg_loss = 0
    df['rsi'] = df['rsi'].fillna(100)
    
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target variable: next-day return direction.
    
    Target = 1 if next day's return > 0, else 0
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'Close' column
        
    Returns
    -------
    pd.DataFrame
        Data with 'target' column added
    """
    df = df.copy()
    
    # Next day's return
    next_return = df['Close'].shift(-1) / df['Close'] - 1
    
    # Binary target: 1 if up, 0 if down/flat
    df['target'] = (next_return > 0).astype(int)
    
    return df


def normalize_features(
    df: pd.DataFrame,
    feature_cols: list,
    window: int = 60,
    train_only: bool = False
) -> pd.DataFrame:
    """
    Normalize features using rolling z-score.
    
    z = (x - rolling_mean) / rolling_std
    
    CRITICAL: Uses only past data (causal normalization).
    Each point is normalized using statistics from the *previous* window only.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with raw features
    feature_cols : list
        List of column names to normalize
    window : int
        Rolling window size for computing mean/std (default: 60 days)
    train_only : bool
        If True, use only training data statistics (for test set)
        
    Returns
    -------
    pd.DataFrame
        Data with normalized features
    """
    df = df.copy()
    
    for col in feature_cols:
        # Rolling mean and std (uses past data only)
        # Shift by 1 to ensure truly causal: normalize point i using stats from points < i
        rolling_mean = df[col].rolling(window=window, min_periods=window).mean().shift(1)  # type: ignore[attr-defined]
        rolling_std = df[col].rolling(window=window, min_periods=window).std().shift(1)  # type: ignore[attr-defined]
        
        # Z-score normalization
        # Handle division by zero (when std = 0, feature is constant, so normalized value = 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            df[f'{col}_norm'] = np.where(
                rolling_std > 0,
                (df[col] - rolling_mean) / rolling_std,
                0  # If std = 0, feature is constant, set normalized value to 0
            )
        
        # Handle edge cases (first few rows, NaN from insufficient data)
        # Fill NaN with 0 (occurs in first window+1 rows)
        df[f'{col}_norm'] = df[f'{col}_norm'].fillna(0)
    
    return df


def engineer_features(
    df: pd.DataFrame,
    normalize: bool = True,
    normalization_window: int = 60
) -> Tuple[pd.DataFrame, list]:
    """
    Complete feature engineering pipeline.
    
    Steps:
    1. Compute returns (1d, 5d, 20d)
    2. Compute volatility (5d, 20d)
    3. Compute volume ratio
    4. Compute RSI
    5. Create target variable
    6. Normalize features (optional)
    7. Drop rows with NaN
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data
    normalize : bool
        Whether to apply z-score normalization
    normalization_window : int
        Window size for rolling normalization
        
    Returns
    -------
    Tuple[pd.DataFrame, list]
        - Processed dataframe
        - List of feature column names (normalized if applicable)
    """
    print("🔧 Engineering features...")
    
    # Step 1: Returns
    df = compute_returns(df)
    
    # Step 2: Volatility
    df = compute_volatility(df)
    
    # Step 3: Volume
    df = compute_volume_features(df)
    
    # Step 4: RSI
    df = compute_rsi(df, period=14)
    
    # Step 5: Target
    df = create_target(df)
    
    # Define feature columns
    feature_cols = [
        'return_1d',
        'return_5d', 
        'return_20d',
        'volatility_5d',
        'volatility_20d',
        'volume_ratio',
        'rsi'
    ]
    
    # Step 6: Normalize
    if normalize:
        df = normalize_features(df, feature_cols, window=normalization_window)
        # Use normalized versions
        final_feature_cols = [f'{col}_norm' for col in feature_cols]
    else:
        final_feature_cols = feature_cols
    
    # Step 7: Drop rows with NaN (from rolling windows and target creation)
    initial_rows = len(df)
    df = df.dropna(subset=final_feature_cols + ['target'])
    final_rows = len(df)
    
    print(f"   ✅ Created {len(final_feature_cols)} features")
    print(f"   ✅ Dropped {initial_rows - final_rows} rows (NaN from rolling windows)")
    print(f"   ✅ Final dataset: {final_rows} rows")
    
    return df, final_feature_cols


def get_features_and_target(
    df: pd.DataFrame,
    feature_cols: list
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix (X) and target vector (y) as numpy arrays.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed dataframe with features and target
    feature_cols : list
        List of feature column names
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        - X: feature matrix (n_samples, n_features)
        - y: target vector (n_samples,)
    """
    X = df[feature_cols].values
    y = df['target'].values
    
    # Ensure numpy arrays (not pandas Series/DataFrame)
    X = np.asarray(X)
    y = np.asarray(y)
    
    return X, y


if __name__ == "__main__":
    """
    Test the feature engineering pipeline.
    """
    # Set UTF-8 encoding for Windows console
    import sys
    import io
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    # Load data
    df = pd.read_csv('data/raw/sp500.csv', index_col='Date', parse_dates=True)
    
    print(f"\n📊 Raw data shape: {df.shape}")
    # Convert index to DatetimeIndex for date access
    date_index = pd.DatetimeIndex(df.index)
    print(f"   Date range: {date_index[0].date()} to {date_index[-1].date()}")  # type: ignore[attr-defined]
    
    # Engineer features
    df_processed, feature_cols = engineer_features(df, normalize=True)
    
    print(f"\n📈 Feature engineering complete!")
    print(f"\n   Features created:")
    for i, col in enumerate(feature_cols, 1):
        print(f"   {i}. {col}")
    
    # Extract X and y
    X, y = get_features_and_target(df_processed, feature_cols)
    
    print(f"\n   Feature matrix X: {X.shape}")
    print(f"   Target vector y: {y.shape}")
    print(f"   Target distribution: {np.sum(y)} up days ({100*np.mean(y):.1f}%), {len(y) - np.sum(y)} down days")
    
    # Show sample
    print(f"\n   Sample (first 3 rows):")
    print(df_processed[feature_cols + ['target']].head(3))