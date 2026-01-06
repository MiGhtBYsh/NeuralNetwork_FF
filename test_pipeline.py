"""
Day 1 Integration Test: Complete Data Pipeline

Tests the full pipeline from raw data to training-ready datasets:
1. Data download
2. Feature engineering
3. Regime classification
4. Train/test split simulation
5. Curriculum sequence creation

Run this to verify everything works before moving to Day 2.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import io

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add src to path
sys.path.insert(0, 'src')

from features import engineer_features, get_features_and_target  # type: ignore[import]
from regimes import (  # type: ignore[import]
    RegimeClassifier, 
    add_regime_labels, 
    get_regime_statistics,
    create_curriculum_sequence
)


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def test_data_loading():
    """Test 1: Data loading."""
    print_section("TEST 1: Data Loading")
    
    data_path = Path('data/raw/sp500.csv')
    
    if not data_path.exists():
        print("❌ FAILED: sp500.csv not found")
        print("   Run: python data/download_data.py")
        return None
    
    df = pd.read_csv(data_path, index_col='Date', parse_dates=True)
    
    print(f"✅ Data loaded successfully")
    print(f"   Shape: {df.shape}")
    # Convert index to DatetimeIndex for date access
    date_index = pd.DatetimeIndex(df.index)
    print(f"   Date range: {date_index[0].date()} to {date_index[-1].date()}")  # type: ignore[attr-defined]
    print(f"   Columns: {list(df.columns)}")
    
    return df


def test_feature_engineering(df):
    """Test 2: Feature engineering."""
    print_section("TEST 2: Feature Engineering")
    
    try:
        df_processed, feature_cols = engineer_features(df, normalize=True)
        
        print(f"✅ Feature engineering successful")
        print(f"   Features created: {len(feature_cols)}")
        print(f"   Final samples: {len(df_processed)}")
        print(f"\n   Feature list:")
        for i, col in enumerate(feature_cols, 1):
            print(f"     {i}. {col}")
        
        # Check for NaN
        nan_count = df_processed[feature_cols].isnull().sum().sum()
        if nan_count > 0:
            print(f"\n   ⚠️  Warning: {nan_count} NaN values in features")
        else:
            print(f"\n   ✅ No NaN values in features")
        
        return df_processed, feature_cols
    
    except Exception as e:
        print(f"❌ FAILED: {str(e)}")
        return None, None


def test_regime_classification(df, feature_cols):
    """Test 3: Regime classification."""
    print_section("TEST 3: Regime Classification")
    
    try:
        # Add regime labels
        df, classifier = add_regime_labels(df, fit_on_train=True)
        
        print(f"✅ Regime classification successful")
        
        # Get thresholds
        thresholds = classifier.get_thresholds()
        print(f"\n   Volatility thresholds:")
        print(f"     Low/Medium:  {thresholds['low']:.6f}")
        print(f"     Medium/High: {thresholds['high']:.6f}")
        
        # Get statistics
        stats = get_regime_statistics(df)
        print(f"\n   Regime distribution:")
        print(stats.to_string(index=False))
        
        return df, classifier
    
    except Exception as e:
        print(f"❌ FAILED: {str(e)}")
        return None, None


def test_train_test_split(df, feature_cols):
    """Test 4: Train/test split (walk-forward style)."""
    print_section("TEST 4: Train/Test Split Simulation")
    
    try:
        # Simulate a walk-forward split
        # Train: 2015-2019, Test: 2020
        # Convert index to DatetimeIndex for year access
        date_index = pd.DatetimeIndex(df.index)
        train_df = df[date_index.year < 2020]  # type: ignore[attr-defined]
        test_df = df[date_index.year == 2020]  # type: ignore[attr-defined]
        
        print(f"✅ Data split successful")
        print(f"\n   Training set:")
        print(f"     Years: 2015-2019")
        print(f"     Samples: {len(train_df)}")
        # Convert index to DatetimeIndex for date access
        train_date_index = pd.DatetimeIndex(train_df.index)
        print(f"     Date range: {train_date_index[0].date()} to {train_date_index[-1].date()}")  # type: ignore[attr-defined]
        
        print(f"\n   Test set:")
        print(f"     Year: 2020")
        print(f"     Samples: {len(test_df)}")
        test_date_index = pd.DatetimeIndex(test_df.index)
        print(f"     Date range: {test_date_index[0].date()} to {test_date_index[-1].date()}")  # type: ignore[attr-defined]
        
        # Verify no leakage
        if train_df.index[-1] < test_df.index[0]:
            print(f"\n   ✅ No temporal leakage (train ends before test starts)")
        else:
            print(f"\n   ⚠️  Warning: Potential temporal overlap")
        
        return train_df, test_df
    
    except Exception as e:
        print(f"❌ FAILED: {str(e)}")
        return None, None


def test_regime_in_splits(train_df, test_df, feature_cols):
    """Test 5: Regime classification on train/test."""
    print_section("TEST 5: Regime Classification on Train/Test")
    
    try:
        # Fit on train
        train_df, train_classifier = add_regime_labels(
            train_df, 
            classifier=None, 
            fit_on_train=True
        )
        
        # Apply to test (using train thresholds)
        test_df, _ = add_regime_labels(
            test_df, 
            classifier=train_classifier, 
            fit_on_train=False
        )
        
        print(f"✅ Regime labels applied to both splits")
        
        # Train regimes
        train_stats = get_regime_statistics(train_df)
        print(f"\n   Training set regimes:")
        print(train_stats.to_string(index=False))
        
        # Test regimes
        test_stats = get_regime_statistics(test_df)
        print(f"\n   Test set regimes:")
        print(test_stats.to_string(index=False))
        
        return train_df, test_df
    
    except Exception as e:
        print(f"❌ FAILED: {str(e)}")
        return None, None


def test_curriculum_sequences(df, feature_cols):
    """Test 6: Curriculum learning sequences."""
    print_section("TEST 6: Curriculum Learning Sequences")
    
    try:
        sequences = {}
        
        for order in ['easy_to_hard', 'hard_to_easy', 'random']:
            X, y = create_curriculum_sequence(df, feature_cols, order=order)
            sequences[order] = (X, y)
            
            print(f"✅ {order:15s}: X {X.shape}, y {y.shape}, up: {100*y.mean():.1f}%")
        
        # Verify sequences have same total size
        sizes = [len(y) for _, y in sequences.values()]
        if len(set(sizes)) == 1:
            print(f"\n   ✅ All sequences have same size ({sizes[0]} samples)")
        else:
            print(f"\n   ⚠️  Warning: Sequence sizes differ: {sizes}")
        
        return sequences
    
    except Exception as e:
        print(f"❌ FAILED: {str(e)}")
        return None


def test_data_quality(df, feature_cols):
    """Test 7: Data quality checks."""
    print_section("TEST 7: Data Quality Checks")
    
    checks_passed = True
    
    # Check 1: No NaN in features
    X, y = get_features_and_target(df, feature_cols)
    if np.isnan(X).any():
        print(f"❌ NaN values found in feature matrix")
        checks_passed = False
    else:
        print(f"✅ No NaN in features")
    
    # Check 2: No NaN in target
    if np.isnan(y).any():
        print(f"❌ NaN values found in target vector")
        checks_passed = False
    else:
        print(f"✅ No NaN in target")
    
    # Check 3: Target is binary
    unique_targets = np.unique(y)
    if set(unique_targets) == {0, 1}:
        print(f"✅ Target is binary (0 and 1)")
    else:
        print(f"❌ Target values are not binary: {unique_targets}")
        checks_passed = False
    
    # Check 4: Reasonable feature ranges (after normalization)
    feature_means = X.mean(axis=0)
    feature_stds = X.std(axis=0)
    
    if np.all(np.abs(feature_means) < 1.0):
        print(f"✅ Feature means are reasonable (all < 1.0)")
    else:
        print(f"⚠️  Some feature means are large: max={np.abs(feature_means).max():.2f}")
    
    if np.all(feature_stds > 0.1):
        print(f"✅ Features have variance (all std > 0.1)")
    else:
        print(f"⚠️  Some features have low variance")
    
    # Check 5: Class balance
    up_pct = 100 * y.mean()
    if 45 < up_pct < 55:
        print(f"✅ Classes reasonably balanced ({up_pct:.1f}% up days)")
    else:
        print(f"⚠️  Class imbalance: {up_pct:.1f}% up days")
    
    return checks_passed


def run_full_pipeline():
    """Run all tests in sequence."""
    print(f"\n{'#'*70}")
    print(f"#  DAY 1 INTEGRATION TEST: DATA PIPELINE")
    print(f"#  Testing: Download → Features → Regimes → Splits")
    print(f"{'#'*70}")
    
    # Test 1: Load data
    df = test_data_loading()
    if df is None:
        return False
    
    # Test 2: Feature engineering
    df_processed, feature_cols = test_feature_engineering(df)
    if df_processed is None:
        return False
    
    # Test 3: Regime classification
    df_processed, classifier = test_regime_classification(df_processed, feature_cols)
    if df_processed is None:
        return False
    
    # Test 4: Train/test split
    train_df, test_df = test_train_test_split(df_processed, feature_cols)
    if train_df is None or test_df is None:
        return False
    
    # Test 5: Regimes in splits
    train_df, test_df = test_regime_in_splits(train_df, test_df, feature_cols)
    if train_df is None or test_df is None:
        return False
    
    # Test 6: Curriculum sequences
    sequences = test_curriculum_sequences(train_df, feature_cols)
    if sequences is None:
        return False
    
    # Test 7: Data quality
    quality_ok = test_data_quality(df_processed, feature_cols)
    
    # Final summary
    print_section("FINAL SUMMARY")
    
    print(f"✅ All pipeline components working")
    print(f"\n   Dataset summary:")
    print(f"     Total samples: {len(df_processed)}")
    print(f"     Features: {len(feature_cols) if feature_cols else 0}")
    # Convert index to DatetimeIndex for date access
    final_date_index = pd.DatetimeIndex(df_processed.index)
    print(f"     Date range: {final_date_index[0].date()} to {final_date_index[-1].date()}")  # type: ignore[attr-defined]
    print(f"     Regimes: 3 (Low/Medium/High volatility)")
    print(f"     Curriculum orders: 3 (easy→hard, hard→easy, random)")

    print(f"\n{'='*70}\n")
    
    return quality_ok


if __name__ == "__main__":
    success = run_full_pipeline()
    
    if success:
        print("🎉Data pipeline validated!")
        sys.exit(0)
    else:
        print("❌ Some tests failed. Review output above.")
        sys.exit(1)