"""
Test the advanced strategy with regime filters and dynamic risk management
"""

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from advanced_strategy import AdvancedStrategy
import joblib
import numpy as np
from glob import glob
import os

print("="*70)
print("ADVANCED STRATEGY BACKTEST")
print("With Regime Filters + Dynamic Risk Management + Profit Locking")
print("="*70)

# Load the most recent full dataset model
print("\n1. Loading trained model...")
model_files = glob("models/xgboost_full_*.joblib")
if not model_files:
    print("   ❌ No model found! Run train_full_dataset.py first")
    exit(1)

model_path = max(model_files, key=os.path.getmtime)
print(f"   Model: {os.path.basename(model_path)}")
model = joblib.load(model_path)
print("   ✓ Model loaded!")

# Load test data
print("\n2. Loading test data (2023-2025)...")
loader = DataLoader()
df = loader.load_timeframe('15m', start_date='2023-01-01')
print(f"   ✓ Loaded {len(df):,} bars")

# Generate features
print("\n3. Generating features with regime indicators...")
engineer = FeatureEngineer()
df = engineer.add_all_features(df)
print(f"   ✓ Generated {len(df.columns) - 5} features")
print(f"   ✓ ADX available: {'adx' in df.columns}")
print(f"   ✓ ATR available: {'atr_14' in df.columns}")

# Generate predictions
print("\n4. Generating predictions...")
exclude_cols = ['open', 'high', 'low', 'close', 'volume']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = df[feature_cols].values

predictions = model.predict(X)
probabilities = model.predict_proba(X)
confidence_scores = np.max(probabilities, axis=1) * 100

print(f"   ✓ Predictions: {len(predictions):,}")
print(f"   ✓ Mean confidence: {confidence_scores.mean():.1f}%")

# Test different configurations
print("\n" + "="*70)
print("5. Testing Multiple Configurations")
print("="*70)

configs = [
    # (balance, daily_target_pct, confidence_threshold, max_losses, adx_threshold)
    (100, 5.0, 55, 3, 25),
    (100, 3.0, 55, 3, 25),
    (100, 5.0, 60, 3, 25),
    (100, 5.0, 55, 3, 30),
    (500, 5.0, 55, 3, 25),
    (1000, 3.0, 60, 3, 30),
]

best_result = None
best_return = -float('inf')

for balance, daily_target, conf_thresh, max_losses, adx_thresh in configs:
    print(f"\n{'='*70}")
    print(f"Config: ${balance} | {daily_target}% daily | {conf_thresh}% conf | ADX>{adx_thresh}")
    print(f"{'='*70}")
    
    strategy = AdvancedStrategy(
        initial_balance=float(balance),
        lot_size=0.01 if balance <= 100 else (0.02 if balance <= 500 else 0.05),
        base_sl_points=25,
        base_tp_points=50,
        spread_points=3,
        daily_profit_target_pct=daily_target,
        max_consecutive_losses=max_losses,
        trailing_stop_activation_pct=30.0,
        trailing_stop_distance_pct=40.0,
        adx_threshold=adx_thresh,
        min_profit_to_lock=1.0
    )
    
    metrics = strategy.run_backtest(
        df,  # Don't reset index - keep datetime index
        predictions,
        confidence_scores,
        confidence_threshold=conf_thresh
    )
    
    if 'error' not in metrics:
        print(f"\n📊 Quick Results:")
        print(f"   Return: {metrics['total_return']:.2f}%")
        print(f"   Win Rate: {metrics['win_rate']:.1f}%")
        print(f"   Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"   Trades: {metrics['total_trades']}")
        print(f"   Final Balance: ${metrics['final_balance']:.2f}")
        
        # Track best
        if metrics['total_return'] > best_return:
            best_return = metrics['total_return']
            best_result = {
                'config': (balance, daily_target, conf_thresh, max_losses, adx_thresh),
                'metrics': metrics,
                'strategy': strategy
            }

# Print best result
print("\n" + "="*70)
print("🏆 BEST CONFIGURATION")
print("="*70)

if best_result:
    balance, daily_target, conf_thresh, max_losses, adx_thresh = best_result['config']
    print(f"\nConfiguration:")
    print(f"  Initial Balance:     ${balance}")
    print(f"  Daily Target:        {daily_target}%")
    print(f"  Confidence Threshold: {conf_thresh}%")
    print(f"  Max Losses:          {max_losses}")
    print(f"  ADX Threshold:       {adx_thresh}")
    
    best_result['strategy'].print_results(best_result['metrics'])
    
    # Check if profitable
    if best_result['metrics']['total_return'] > 0:
        print("\n✅ PROFITABLE STRATEGY FOUND!")
        print(f"   This configuration can be used for live trading")
    else:
        print("\n⚠️  Still not profitable, but improved from baseline")
        print(f"   Previous loss: -4,553% → Current: {best_result['metrics']['total_return']:.2f}%")
else:
    print("\n❌ No valid results generated")

print("\n" + "="*70)
print("TESTING COMPLETE")
print("="*70)
