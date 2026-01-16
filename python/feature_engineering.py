"""
Feature Engineering Module
Generates technical indicators and features for ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Generate technical indicators and ML features"""
    
    def __init__(self):
        """Initialize feature engineer"""
        pass
    
    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all technical indicators and features
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added features
        """
        df = df.copy()
        
        print("Generating features...")
        
        # Price-based features
        df = self._add_price_features(df)
        
        # Moving averages
        df = self._add_moving_averages(df)
        
        # Momentum indicators
        df = self._add_momentum_indicators(df)
        
        # Volatility indicators
        df = self._add_volatility_indicators(df)
        
        # Volume indicators
        df = self._add_volume_indicators(df)
        
        # Time-based features
        df = self._add_time_features(df)
        
        # Price patterns
        df = self._add_price_patterns(df)
        
        # Advanced features for profitability
        df = self._add_market_regime(df)
        df = self._add_momentum_quality(df)
        df = self._add_trend_strength(df)
        
        # Drop NaN values created by indicators
        initial_rows = len(df)
        df = df.dropna()
        dropped_rows = initial_rows - len(df)
        
        if dropped_rows > 0:
            print(f"Dropped {dropped_rows} rows with NaN values (warmup period)")
        
        print(f"Total features generated: {len(df.columns) - 5}")  # Excluding OHLCV
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic price-based features"""
        # Price changes
        df['price_change'] = df['close'] - df['open']
        df['price_change_pct'] = (df['close'] - df['open']) / df['open'] * 100
        
        # High-low range
        df['hl_range'] = df['high'] - df['low']
        df['hl_range_pct'] = (df['high'] - df['low']) / df['low'] * 100
        
        # Body and wicks
        df['body'] = abs(df['close'] - df['open'])
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # Returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        return df
    
    def _add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add moving average indicators"""
        # Simple Moving Averages
        for period in [8, 21, 50, 200]:
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
        
        # Exponential Moving Averages
        for period in [8, 21, 50]:
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        # EMA crossovers
        df['ema_8_21_diff'] = df['ema_8'] - df['ema_21']
        df['ema_8_50_diff'] = df['ema_8'] - df['ema_50']
        
        # Price relative to MAs
        df['price_above_sma_50'] = (df['close'] > df['sma_50']).astype(int)
        df['price_above_ema_21'] = (df['close'] > df['ema_21']).astype(int)
        
        return df
    
    def _add_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum-based indicators"""
        # RSI
        for period in [14, 21]:
            df[f'rsi_{period}'] = self._calculate_rsi(df['close'], period)
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Momentum
        for period in [10, 20]:
            df[f'momentum_{period}'] = df['close'] - df['close'].shift(period)
        
        # Rate of Change
        for period in [10, 20]:
            df[f'roc_{period}'] = (df['close'] - df['close'].shift(period)) / df['close'].shift(period) * 100
        
        # Stochastic Oscillator
        df['stoch_k'] = self._calculate_stochastic(df, 14)
        df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()
        
        return df
    
    def _add_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility-based indicators"""
        # ATR (Average True Range)
        for period in [14, 21]:
            df[f'atr_{period}'] = self._calculate_atr(df, period)
        
        # Bollinger Bands
        period = 20
        std_dev = 2
        df['bb_middle'] = df['close'].rolling(window=period).mean()
        df['bb_std'] = df['close'].rolling(window=period).std()
        df['bb_upper'] = df['bb_middle'] + (df['bb_std'] * std_dev)
        df['bb_lower'] = df['bb_middle'] - (df['bb_std'] * std_dev)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Historical Volatility
        for period in [10, 20]:
            df[f'volatility_{period}'] = df['returns'].rolling(window=period).std() * np.sqrt(period)
        
        return df
    
    def _add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based indicators"""
        # Volume moving averages
        for period in [10, 20]:
            df[f'volume_sma_{period}'] = df['volume'].rolling(window=period).mean()
        
        # Volume ratio
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        
        # On-Balance Volume
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        
        # Volume-weighted average price (approximation)
        df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).cumsum() / df['volume'].cumsum()
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        # Hour of day (cyclical encoding)
        df['hour'] = df.index.hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Day of week (cyclical encoding)
        df['day_of_week'] = df.index.dayofweek
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Day of month
        df['day_of_month'] = df.index.day
        
        # Trading session indicators
        df['is_london_session'] = ((df['hour'] >= 8) & (df['hour'] < 16)).astype(int)
        df['is_ny_session'] = ((df['hour'] >= 13) & (df['hour'] < 21)).astype(int)
        df['is_overlap_session'] = ((df['hour'] >= 13) & (df['hour'] < 16)).astype(int)
        
        return df
    
    def _add_price_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add candlestick pattern features"""
        # Doji
        body_size = abs(df['close'] - df['open'])
        range_size = df['high'] - df['low']
        df['is_doji'] = (body_size < (range_size * 0.1)).astype(int)
        
        # Hammer/Shooting Star
        df['is_hammer'] = (
            (df['lower_wick'] > body_size * 2) & 
            (df['upper_wick'] < body_size * 0.3)
        ).astype(int)
        
        df['is_shooting_star'] = (
            (df['upper_wick'] > body_size * 2) & 
            (df['lower_wick'] < body_size * 0.3)
        ).astype(int)
        
        # Bullish/Bearish candles
        df['is_bullish'] = (df['close'] > df['open']).astype(int)
        df['is_bearish'] = (df['close'] < df['open']).astype(int)
        
        # Consecutive candles
        df['consecutive_bullish'] = df['is_bullish'].groupby(
            (df['is_bullish'] != df['is_bullish'].shift()).cumsum()
        ).cumsum()
        
        df['consecutive_bearish'] = df['is_bearish'].groupby(
            (df['is_bearish'] != df['is_bearish'].shift()).cumsum()
        ).cumsum()
        
        return df
    
    def _add_market_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market regime detection features"""
        # ADX for trend strength
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0
        
        tr = self._calculate_atr(df, 14) * 14  # Total TR
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr)
        minus_di = 100 * (minus_dm.rolling(14).mean() / tr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        df['adx'] = dx.rolling(14).mean()
        
        # Market regime classification
        df['is_trending'] = (df['adx'] > 25).astype(int)
        df['is_strong_trend'] = (df['adx'] > 40).astype(int)
        df['is_ranging'] = (df['adx'] < 20).astype(int)
        
        # Trend direction
        df['trend_up'] = (df['ema_21'] > df['ema_50']).astype(int)
        df['trend_down'] = (df['ema_21'] < df['ema_50']).astype(int)
        
        # Volatility regime (relative to recent history)
        df['volatility_percentile'] = df['atr_14'].rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100
        )
        df['high_volatility'] = (df['volatility_percentile'] > 75).astype(int)
        df['low_volatility'] = (df['volatility_percentile'] < 25).astype(int)
        
        return df
    
    def _add_momentum_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum quality indicators"""
        # RSI momentum
        df['rsi_momentum'] = df['rsi_14'].diff(5)
        df['rsi_oversold_quality'] = ((df['rsi_14'] < 30) & (df['rsi_momentum'] > 0)).astype(int)
        df['rsi_overbought_quality'] = ((df['rsi_14'] > 70) & (df['rsi_momentum'] < 0)).astype(int)
        
        # MACD quality
        df['macd_acceleration'] = df['macd_hist'].diff()
        df['macd_bullish_quality'] = ((df['macd'] > df['macd_signal']) & (df['macd_acceleration'] > 0)).astype(int)
        df['macd_bearish_quality'] = ((df['macd'] < df['macd_signal']) & (df['macd_acceleration'] < 0)).astype(int)
        
        # Price momentum consistency
        df['momentum_5'] = df['close'].pct_change(5)
        df['momentum_10'] = df['close'].pct_change(10)
        df['momentum_20'] = df['close'].pct_change(20)
        df['momentum_aligned'] = (
            (np.sign(df['momentum_5']) == np.sign(df['momentum_10'])) &
            (np.sign(df['momentum_10']) == np.sign(df['momentum_20']))
        ).astype(int)
        
        # Volume-price confirmation
        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_above_avg'] = (df['volume'] > df['volume_ma'] * 1.5).astype(int)
        df['price_volume_confirm'] = (
            ((df['close'] > df['open']) & df['volume_above_avg']) |
            ((df['close'] < df['open']) & df['volume_above_avg'])
        ).astype(int)
        
        return df
    
    def _add_trend_strength(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend strength and quality features"""
        # EMA alignment (all EMAs in order)
        df['ema_alignment_bull'] = (
            (df['ema_8'] > df['ema_21']) & (df['ema_21'] > df['ema_50'])
        ).astype(int)
        df['ema_alignment_bear'] = (
            (df['ema_8'] < df['ema_21']) & (df['ema_21'] < df['ema_50'])
        ).astype(int)
        
        # Price distance from moving averages
        df['distance_from_ema21'] = (df['close'] - df['ema_21']) / df['ema_21'] * 100
        df['distance_from_ema50'] = (df['close'] - df['ema_50']) / df['ema_50'] * 100
        
        # Higher highs / Lower lows
        df['higher_high'] = (df['high'] > df['high'].shift(1)).astype(int)
        df['lower_low'] = (df['low'] < df['low'].shift(1)).astype(int)
        df['hh_count_10'] = df['higher_high'].rolling(10).sum()
        df['ll_count_10'] = df['lower_low'].rolling(10).sum()
        
        # Trend consistency score
        df['trend_consistency'] = (df['hh_count_10'] - df['ll_count_10']) / 10
        
        return df
    
    @staticmethod
    def _calculate_rsi(series: pd.Series, period: int) -> pd.Series:
        """Calculate RSI indicator"""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def _calculate_stochastic(df: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Stochastic Oscillator"""
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()
        stoch_k = 100 * (df['close'] - low_min) / (high_max - low_min)
        return stoch_k
    
    @staticmethod
    def _calculate_atr(df: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Average True Range"""
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        return atr
    
    def create_labels(self, df: pd.DataFrame, lookahead_bars: int = 5,
                     profit_threshold: float = 0.1) -> pd.DataFrame:
        """
        Create trading labels for supervised learning
        
        Args:
            df: DataFrame with features
            lookahead_bars: Number of bars to look ahead
            profit_threshold: Minimum profit percentage for positive label
            
        Returns:
            DataFrame with labels added
        """
        df = df.copy()
        
        # Future price movement
        df['future_high'] = df['high'].shift(-lookahead_bars).rolling(window=lookahead_bars).max()
        df['future_low'] = df['low'].shift(-lookahead_bars).rolling(window=lookahead_bars).min()
        
        # Calculate potential profit for long and short
        df['long_profit_pct'] = (df['future_high'] - df['close']) / df['close'] * 100
        df['short_profit_pct'] = (df['close'] - df['future_low']) / df['close'] * 100
        
        # Create labels: 0 = Short, 1 = Hold, 2 = Long (for XGBoost compatibility)
        df['label'] = 1  # Default to Hold
        df.loc[df['long_profit_pct'] > profit_threshold, 'label'] = 2  # Long
        df.loc[df['short_profit_pct'] > profit_threshold, 'label'] = 0  # Short
        
        # If both long and short are profitable, choose the more profitable one
        both_profitable = (df['long_profit_pct'] > profit_threshold) & (df['short_profit_pct'] > profit_threshold)
        df.loc[both_profitable & (df['long_profit_pct'] > df['short_profit_pct']), 'label'] = 2
        df.loc[both_profitable & (df['short_profit_pct'] > df['long_profit_pct']), 'label'] = 0
        
        # Calculate confidence score (0-100)
        df['confidence'] = 0.0
        df.loc[df['label'] == 2, 'confidence'] = df['long_profit_pct']
        df.loc[df['label'] == 0, 'confidence'] = df['short_profit_pct']
        df['confidence'] = df['confidence'].clip(0, 100)
        
        # Drop future-looking columns and rows with NaN labels
        df = df.drop(['future_high', 'future_low', 'long_profit_pct', 'short_profit_pct'], axis=1)
        df = df.dropna(subset=['label'])
        
        label_counts = df['label'].value_counts()
        print(f"\nLabel distribution:")
        print(f"  Short (0):  {label_counts.get(0, 0)} ({label_counts.get(0, 0)/len(df)*100:.1f}%)")
        print(f"  Hold (1):   {label_counts.get(1, 0)} ({label_counts.get(1, 0)/len(df)*100:.1f}%)")
        print(f"  Long (2):   {label_counts.get(2, 0)} ({label_counts.get(2, 0)/len(df)*100:.1f}%)")
        
        return df


def main():
    """Example usage"""
    from data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    df = loader.load_timeframe('15m', start_date='2023-01-01')
    
    # Generate features
    engineer = FeatureEngineer()
    df_features = engineer.add_all_features(df)
    
    print(f"\nFeature columns: {list(df_features.columns)}")
    print(f"\nDataFrame shape: {df_features.shape}")
    print(f"\nSample data:")
    print(df_features.tail())
    
    # Create labels
    df_labeled = engineer.create_labels(df_features)
    print(f"\nLabeled data shape: {df_labeled.shape}")


if __name__ == "__main__":
    main()
