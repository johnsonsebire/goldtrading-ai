"""
Data Loader Module
Loads and preprocesses XAU/USD historical data from CSV files
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Load and preprocess historical XAUUSD data from CSV files"""
    
    def __init__(self, data_dir: str = "../dataset"):
        """
        Initialize data loader
        
        Args:
            data_dir: Path to directory containing CSV files
        """
        self.data_dir = Path(data_dir)
        self.timeframes = {
            '1m': 'XAU_1m_data.csv',
            '5m': 'XAU_5m_data.csv',
            '15m': 'XAU_15m_data.csv',
            '30m': 'XAU_30m_data.csv',
            '1h': 'XAU_1h_data.csv',
            '4h': 'XAU_4h_data.csv',
            '1d': 'XAU_1d_data.csv',
            '1w': 'XAU_1w_data.csv',
            '1M': 'XAU_1Month_data.csv'
        }
        
    def load_timeframe(self, timeframe: str, start_date: Optional[str] = None, 
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Load data for specific timeframe
        
        Args:
            timeframe: Timeframe code (e.g., '15m', '1h', '1d')
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            DataFrame with OHLCV data
        """
        if timeframe not in self.timeframes:
            raise ValueError(f"Invalid timeframe. Choose from: {list(self.timeframes.keys())}")
        
        file_path = self.data_dir / self.timeframes[timeframe]
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        print(f"Loading {timeframe} data from {file_path}...")
        
        # Read CSV with semicolon delimiter
        df = pd.read_csv(file_path, sep=';', parse_dates=['Date'])
        
        # Rename columns for consistency
        df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y.%m.%d %H:%M')
        
        # Set timestamp as index
        df.set_index('timestamp', inplace=True)
        
        # Sort by timestamp
        df.sort_index(inplace=True)
        
        # Filter by date range if specified
        if start_date:
            df = df[df.index >= start_date]
        if end_date:
            df = df[df.index <= end_date]
        
        # Basic data validation
        df = self._validate_data(df)
        
        print(f"Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")
        
        return df
    
    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean data
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Cleaned DataFrame
        """
        # Remove rows with missing values
        df = df.dropna()
        
        # Validate OHLC relationships
        valid_ohlc = (
            (df['high'] >= df['low']) &
            (df['high'] >= df['open']) &
            (df['high'] >= df['close']) &
            (df['low'] <= df['open']) &
            (df['low'] <= df['close'])
        )
        
        invalid_count = (~valid_ohlc).sum()
        if invalid_count > 0:
            print(f"Warning: Removed {invalid_count} bars with invalid OHLC relationships")
            df = df[valid_ohlc]
        
        # Remove duplicate timestamps
        duplicates = df.index.duplicated()
        if duplicates.any():
            print(f"Warning: Removed {duplicates.sum()} duplicate timestamps")
            df = df[~duplicates]
        
        return df
    
    def load_multiple_timeframes(self, timeframes: List[str], 
                                 start_date: Optional[str] = None,
                                 end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Load multiple timeframes at once
        
        Args:
            timeframes: List of timeframe codes
            start_date: Start date filter (YYYY-MM-DD)
            end_date: End date filter (YYYY-MM-DD)
            
        Returns:
            Dictionary mapping timeframes to DataFrames
        """
        data = {}
        
        for tf in timeframes:
            try:
                data[tf] = self.load_timeframe(tf, start_date, end_date)
            except Exception as e:
                print(f"Error loading {tf}: {e}")
        
        return data
    
    def get_data_info(self, timeframe: str) -> Dict:
        """
        Get information about available data
        
        Args:
            timeframe: Timeframe code
            
        Returns:
            Dictionary with data statistics
        """
        df = self.load_timeframe(timeframe)
        
        info = {
            'timeframe': timeframe,
            'total_bars': len(df),
            'start_date': df.index[0],
            'end_date': df.index[-1],
            'duration_days': (df.index[-1] - df.index[0]).days,
            'price_range': {
                'min': df['low'].min(),
                'max': df['high'].max(),
                'mean': df['close'].mean()
            },
            'volume_stats': {
                'min': df['volume'].min(),
                'max': df['volume'].max(),
                'mean': df['volume'].mean()
            }
        }
        
        return info
    
    def train_test_split(self, df: pd.DataFrame, train_ratio: float = 0.8,
                        validation_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets (temporal split)
        
        Args:
            df: DataFrame with OHLCV data
            train_ratio: Proportion for training (default 0.8)
            validation_ratio: Proportion for validation (default 0.1)
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        n = len(df)
        train_size = int(n * train_ratio)
        val_size = int(n * validation_ratio)
        
        train_df = df.iloc[:train_size].copy()
        val_df = df.iloc[train_size:train_size + val_size].copy()
        test_df = df.iloc[train_size + val_size:].copy()
        
        print(f"Data split:")
        print(f"  Train: {len(train_df)} bars ({df.index[0]} to {train_df.index[-1]})")
        print(f"  Val:   {len(val_df)} bars ({val_df.index[0]} to {val_df.index[-1]})")
        print(f"  Test:  {len(test_df)} bars ({test_df.index[0]} to {df.index[-1]})")
        
        return train_df, val_df, test_df


def main():
    """Example usage"""
    loader = DataLoader()
    
    # Load 15-minute data
    df = loader.load_timeframe('15m', start_date='2020-01-01')
    print(f"\nDataFrame shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nLast few rows:")
    print(df.tail())
    
    # Get data info
    info = loader.get_data_info('1h')
    print(f"\n1H Data Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Train/test split
    train, val, test = loader.train_test_split(df)


if __name__ == "__main__":
    main()
