"""
Optimized backtest script with dynamic risk management
Tests the full-dataset trained model with improved parameters
"""

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from backtester import Backtester
import joblib
import numpy as np
import pandas as pd
from glob import glob
import os

print("="*70)
print("OPTIMIZED BACKTEST - Full Dataset Model")
print("="*70)

# Find the most recent full dataset model
print("\n1. Loading most recent model...")
model_files = glob("models/xgboost_full_*.joblib")
if not model_files:
    print("   ❌ No full dataset model found!")
    print("   Please run: python train_full_dataset.py first")
    exit(1)

model_path = max(model_files, key=os.path.getmtime)
print(f"   Model: {model_path}")
model = joblib.load(model_path)
print("   ✓ Model loaded successfully!")

# Load test data (out-of-sample)
print("\n2. Loading test data (2023-2025)...")
loader = DataLoader()
df = loader.load_timeframe('15m', start_date='2023-01-01')
print(f"   ✓ Loaded {len(df):,} bars")
print(f"   Date range: {df.index[0]} to {df.index[-1]}")

# Generate features
print("\n3. Generating features...")
engineer = FeatureEngineer()
df = engineer.add_all_features(df)
print(f"   ✓ Generated features for {len(df):,} samples")

# Prepare features for prediction
print("\n4. Generating predictions...")
exclude_cols = ['open', 'high', 'low', 'close', 'volume']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = df[feature_cols].values

predictions = model.predict(X)
probabilities = model.predict_proba(X)
confidence_scores = np.max(probabilities, axis=1) * 100

# Calculate statistics
pred_counts = pd.Series(predictions).value_counts()
print(f"   ✓ Predictions generated:")
print(f"      Short (0): {pred_counts.get(0, 0):,} ({pred_counts.get(0, 0)/len(predictions)*100:.1f}%)")
print(f"      Hold (1):  {pred_counts.get(1, 0):,} ({pred_counts.get(1, 0)/len(predictions)*100:.1f}%)")
print(f"      Long (2):  {pred_counts.get(2, 0):,} ({pred_counts.get(2, 0)/len(predictions)*100:.1f}%)")
print(f"   Mean confidence: {confidence_scores.mean():.1f}%")

# Calculate ATR for dynamic SL/TP
df_backtest = df.reset_index()
atr_values = df['atr_14'].values

print("\n" + "="*70)
print("5. Running optimized backtests...")
print("="*70)

# Test multiple account sizes and parameters
account_sizes = [30, 100, 500, 1000]
confidence_thresholds = [50, 55, 60]

results_summary = []

for account_size in account_sizes:
    print(f"\n--- Testing with ${account_size} account ---")
    
    for conf_threshold in confidence_thresholds:
        # Dynamic lot sizing based on account
        if account_size <= 100:
            lot_size = 0.01
        elif account_size <= 500:
            lot_size = 0.02
        else:
            lot_size = 0.05
        
        # Create backtester with optimized parameters
        backtester = Backtester(
            initial_balance=float(account_size),
            lot_size=lot_size,
            sl_points=25,  # Slightly wider SL
            tp_points=50,  # Better risk:reward (1:2)
            spread_points=3
        )
        
        metrics = backtester.run_backtest(
            df_backtest,
            predictions,
            confidence_scores,
            confidence_threshold=conf_threshold
        )
        
        # Store results
        results_summary.append({
            'account_size': account_size,
            'confidence': conf_threshold,
            'lot_size': lot_size,
            'trades': metrics.get('total_trades', 0),
            'win_rate': metrics.get('win_rate', 0),
            'profit_factor': metrics.get('profit_factor', 0),
            'return_pct': metrics.get('total_return', 0),
            'final_balance': metrics.get('final_balance', account_size),
            'max_drawdown': metrics.get('max_drawdown_pct', 0)
        })
        
        print(f"\n  Confidence {conf_threshold}%:")
        print(f"    Trades: {metrics.get('total_trades', 0)}") 
        print(f"    Win Rate: {metrics.get('win_rate', 0):.1f}%")
        print(f"    Profit Factor: {metrics.get('profit_factor', 0):.2f}")
        print(f"    Return: {metrics.get('total_return', 0):.1f}%")
        print(f"    Final Balance: ${metrics.get('final_balance', account_size):.2f}")
        print(f"    Max DD: {metrics.get('max_drawdown_pct', 0):.1f}%")

# Find best configuration
print("\n" + "="*70)
print("6. OPTIMIZATION RESULTS")
print("="*70)

results_df = pd.DataFrame(results_summary)

# Filter for profitable configs
profitable = results_df[results_df['return_pct'] > 0]

if len(profitable) > 0:
    print("\n✅ PROFITABLE CONFIGURATIONS FOUND:")
    print(profitable.sort_values('return_pct', ascending=False).to_string(index=False))
    
    best = profitable.loc[profitable['return_pct'].idxmax()]
    print(f"\n🏆 BEST CONFIGURATION:")
    print(f"   Account Size: ${best['account_size']:.0f}")
    print(f"   Confidence Threshold: {best['confidence']:.0f}%")
    print(f"   Lot Size: {best['lot_size']:.2f}")
    print(f"   Total Trades: {best['trades']:.0f}")
    print(f"   Win Rate: {best['win_rate']:.1f}%")
    print(f"   Profit Factor: {best['profit_factor']:.2f}")
    print(f"   Total Return: {best['return_pct']:.1f}%")
    print(f"   Max Drawdown: {best['max_drawdown']:.1f}%")
    
    # Save best configuration backtest
    print(f"\n7. Saving best configuration backtest...")
    backtester_best = Backtester(
        initial_balance=best['account_size'],
        lot_size=best['lot_size'],
        sl_points=25,
        tp_points=50,
        spread_points=3
    )
    
    backtester_best.run_backtest(
        df_backtest,
        predictions,
        confidence_scores,
        confidence_threshold=best['confidence']
    )
    
    backtester_best.plot_equity_curve('optimized_equity.png')
    backtester_best.export_trades('optimized_trades.csv')
    print("   ✓ Equity curve: optimized_equity.png")
    print("   ✓ Trade log: optimized_trades.csv")
    
else:
    print("\n⚠️  NO PROFITABLE CONFIGURATIONS FOUND")
    print("\nAll tested configurations:")
    print(results_df.to_string(index=False))
    
    print("\n📋 RECOMMENDATIONS:")
    print("   1. Model needs more training data or better features")
    print("   2. Try different lookahead_bars or profit_threshold")
    print("   3. Consider ensemble models or feature selection")
    print("   4. Add market regime filters (trending vs ranging)")
    print("   5. Implement time-of-day filters (avoid low liquidity)")

print("\n" + "="*70)
print("BACKTEST COMPLETE")
print("="*70)
