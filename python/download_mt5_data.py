"""
Download XAU/USD data from MT5 and test strategy on first 2 weeks of January 2026
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import pytz

def download_mt5_data(symbol='XAUUSD', timeframe=mt5.TIMEFRAME_M15, start_date=None, end_date=None):
    """
    Download data from MT5
    
    Args:
        symbol: Trading symbol (default: XAUUSD)
        timeframe: MT5 timeframe constant (default: M15)
        start_date: Start date as datetime
        end_date: End date as datetime
    
    Returns:
        pandas DataFrame with OHLCV data
    """
    # Initialize MT5
    if not mt5.initialize():
        print(f"❌ Failed to initialize MT5: {mt5.last_error()}")
        return None
    
    print(f"✓ MT5 initialized successfully")
    print(f"✓ MT5 version: {mt5.version()}")
    
    # Set timezone to UTC
    timezone = pytz.timezone("Etc/UTC")
    
    # Convert dates to UTC
    if start_date is None:
        start_date = datetime(2026, 1, 1)
    if end_date is None:
        end_date = datetime.now()
    
    start_date = timezone.localize(start_date)
    end_date = timezone.localize(end_date)
    
    print(f"\n📥 Downloading {symbol} data...")
    print(f"   Timeframe: 15 minutes")
    print(f"   From: {start_date}")
    print(f"   To: {end_date}")
    
    # Get data from MT5
    rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
    
    # Shutdown MT5
    mt5.shutdown()
    
    if rates is None or len(rates) == 0:
        print(f"❌ Failed to get data: {mt5.last_error()}")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    
    # Rename columns to match our format
    df.rename(columns={
        'open': 'open',
        'high': 'high',
        'low': 'low',
        'close': 'close',
        'tick_volume': 'volume'
    }, inplace=True)
    
    # Keep only OHLCV columns
    df = df[['open', 'high', 'low', 'close', 'volume']]
    
    print(f"✓ Downloaded {len(df):,} bars")
    print(f"✓ Date range: {df.index[0]} to {df.index[-1]}")
    
    return df

if __name__ == "__main__":
    print("="*80)
    print("MT5 DATA DOWNLOAD - JANUARY 2026")
    print("="*80)
    
    # Download first 2 weeks of January 2026
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 1, 16)
    
    df = download_mt5_data(
        symbol='XAUUSD',
        timeframe=mt5.TIMEFRAME_M15,
        start_date=start_date,
        end_date=end_date
    )
    
    if df is not None:
        # Save to CSV
        output_file = '../dataset/XAU_15m_jan2026.csv'
        df.to_csv(output_file, sep=';')
        print(f"\n✓ Data saved to {output_file}")
        
        # Display sample
        print(f"\n📊 Sample data (first 5 rows):")
        print(df.head())
        print(f"\n📊 Sample data (last 5 rows):")
        print(df.tail())
        
        # Stats
        trading_days = len(set(df.index.date))
        print(f"\n📈 Statistics:")
        print(f"   Total bars: {len(df):,}")
        print(f"   Trading days: {trading_days}")
        print(f"   Bars per day: {len(df) / trading_days:.1f}")
    else:
        print("\n❌ Failed to download data from MT5")
        print("\n⚠️  Make sure:")
        print("   1. MT5 terminal is running")
        print("   2. You are logged into your account")
        print("   3. XAUUSD symbol is available in Market Watch")
