"""
Download S&P 500 historical data from Yahoo Finance.

This script fetches daily OHLCV data for the S&P 500 index (^GSPC)
from 2015 to present and saves it as a CSV file.

Usage:
    python data/download_data.py
"""

import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional


def download_sp500(
    start_date: str = "2015-01-01",
    end_date: Optional[str] = None,
    save_path: str = "data/raw/sp500.csv"
) -> pd.DataFrame:
    """
    Download S&P 500 index data from Yahoo Finance.
    
    Parameters
    ----------
    start_date : str
        Start date in 'YYYY-MM-DD' format
    end_date : str, optional
        End date in 'YYYY-MM-DD' format. If None, uses today.
    save_path : str
        Path to save the CSV file
        
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Open, High, Low, Close, Volume, Adj Close
    """
    
    # Use today's date if end_date not specified
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')
    
    print(f"📥 Downloading S&P 500 data...")
    print(f"   Ticker: ^GSPC")
    print(f"   Range: {start_date} to {end_date}")
    
    # Download data with error handling
    try:
        ticker = yf.Ticker("^GSPC")
        df = ticker.history(start=start_date, end=end_date)
    except Exception as e:
        raise ConnectionError(
            f"❌ Failed to download data: {str(e)}\n"
            "   Check your internet connection and try again."
        ) from e
    
    # Validate download
    if df.empty:
        raise ValueError(
            "❌ No data downloaded. "
            "This might be due to:\n"
            "   - No internet connection\n"
            "   - Invalid date range\n"
            "   - Yahoo Finance API issue"
        )
    
    # Remove timezone info (causes issues later)
    # Ensure index is DatetimeIndex and remove timezone
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is not None:  # type: ignore[attr-defined]
        df.index = df.index.tz_localize(None)  # type: ignore[attr-defined]
    
    # Sort by date (ascending)
    df = df.sort_index()
    
    # Create directory if it doesn't exist
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    df.to_csv(save_path)
    
    print(f"✅ Downloaded {len(df)} trading days")
    # Convert index to date for display
    date_index = pd.DatetimeIndex(df.index)
    start_date_display = date_index[0].date()  # type: ignore[attr-defined]
    end_date_display = date_index[-1].date()  # type: ignore[attr-defined]
    print(f"   Date range: {start_date_display} to {end_date_display}")
    print(f"   Saved to: {save_path}")
    print(f"\n📊 Preview:")
    print(df.head())
    
    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Run basic validation checks on downloaded data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Downloaded market data
    """
    
    print(f"\n🔍 Data Validation:")
    
    # Check for missing values
    missing = df.isnull().sum()
    if missing.any():
        print(f"   ⚠️  Missing values found:")
        print(missing[missing > 0])
    else:
        print(f"   ✅ No missing values")
    
    # Check for duplicate dates
    duplicates = df.index.duplicated().sum()
    if duplicates > 0:
        print(f"   ⚠️  {duplicates} duplicate dates found")
    else:
        print(f"   ✅ No duplicate dates")
    
    # Check date continuity (should have ~252 trading days per year)
    # Extract years from the index
    date_index = pd.DatetimeIndex(df.index)
    years = date_index.year.unique()  # type: ignore[attr-defined]
    for year in years:
        year_mask = date_index.year == year  # type: ignore[attr-defined]
        year_data = df[year_mask]
        print(f"   📅 {year}: {len(year_data)} trading days")


if __name__ == "__main__":
    # Download and save data
    df = download_sp500()
    
    # Validate
    validate_data(df)
    
    print("\n🎉 Data download complete!")