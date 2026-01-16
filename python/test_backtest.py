"""
Quick backtest script to validate trained model
"""

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from backtester import Backtester
import joblib
import numpy as np

print("="*60)
print("Quick Backtest Test")
print("="*60)

# Load the trained model
model_path = "models/xgboost_test_20260116_182322.joblib"
print(f"\n1. Loading model: {model_path}")
model = joblib.load(model_path)
print("   Model loaded successfully!")

# Load test data (recent data not used in training)
print("\n2. Loading test data (Aug-Dec 2025)...")
loader = DataLoader()
df = loader.load_timeframe('15m', start_date='2025-08-01', end_date='2025-12-31')
print(f"   Loaded {len(df)} bars")

# Generate features
print("\n3. Generating features...")
engineer = FeatureEngineer()
df = engineer.add_all_features(df)
print(f"   Total samples: {len(df)}")

# Prepare features for prediction
print("\n4. Generating predictions...")
exclude_cols = ['open', 'high', 'low', 'close', 'volume']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = df[feature_cols].values

predictions = model.predict(X)
probabilities = model.predict_proba(X)
confidence_scores = np.max(probabilities, axis=1) * 100

print(f"   Generated {len(predictions)} predictions")
print(f"   Mean confidence: {confidence_scores.mean():.1f}%")

# Run backtest
print("\n5. Running backtest...")
backtester = Backtester(
    initial_balance=1000.0,
    lot_size=0.01,
    sl_points=20,
    tp_points=40,
    spread_points=3
)

# Reset index for backtesting
df_backtest = df.reset_index()

metrics = backtester.run_backtest(
    df_backtest,
    predictions,
    confidence_scores,
    confidence_threshold=60  # Only trade when >60% confident
)

# Print results
print("\n6. Results:")
backtester.print_results(metrics)

# Save outputs
print("\n7. Saving outputs...")
backtester.plot_equity_curve('quick_backtest_equity.png')
backtester.export_trades('quick_backtest_trades.csv')

print("\n" + "="*60)
print("Backtest Complete!")
print("="*60)
print(f"\nKey Metrics:")
print(f"  Win Rate: {metrics['win_rate']:.1f}%")
print(f"  Profit Factor: {metrics['profit_factor']:.2f}")
print(f"  Total Return: {metrics['total_return']:.2f}%")
print(f"  Max Drawdown: {metrics['max_drawdown_pct']:.2f}%")
print(f"\nFiles Created:")
print(f"  - quick_backtest_equity.png")
print(f"  - quick_backtest_trades.csv")
