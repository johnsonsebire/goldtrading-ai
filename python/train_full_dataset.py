"""
Full dataset training script with optimized parameters
Trains on entire 21.5 years of XAU/USD data with improved strategy
"""

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from ml_trainer import MLTrainer
import pandas as pd
from datetime import datetime

print("="*70)
print("FULL DATASET TRAINING - XAU/USD ML Strategy")
print("="*70)

# Configuration
TIMEFRAME = '15m'
LOOKAHEAD_BARS = 20  # Increased from 10 - more time to reach profit
PROFIT_THRESHOLD = 0.08  # Reduced from 0.15 - more realistic (8 pips on 15m)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

print(f"\nConfiguration:")
print(f"  Timeframe: {TIMEFRAME}")
print(f"  Lookahead: {LOOKAHEAD_BARS} bars (~5 hours on 15m)")
print(f"  Profit Target: {PROFIT_THRESHOLD}% (~8 pips)")
print(f"  Data Split: {TRAIN_RATIO*100:.0f}% train, {VAL_RATIO*100:.0f}% val, {(1-TRAIN_RATIO-VAL_RATIO)*100:.0f}% test")

# Load full dataset
print("\n" + "="*70)
print("1. Loading FULL dataset (2004-2025)...")
print("="*70)
loader = DataLoader()
df = loader.load_timeframe(TIMEFRAME)  # No date filter = full dataset
print(f"   ✓ Loaded {len(df):,} bars spanning {(df.index[-1] - df.index[0]).days} days")
print(f"   ✓ Date range: {df.index[0]} to {df.index[-1]}")

# Generate features
print("\n" + "="*70)
print("2. Generating technical features...")
print("="*70)
engineer = FeatureEngineer()
df = engineer.add_all_features(df)
feature_count = len(df.columns) - 5  # Exclude OHLCV
print(f"   ✓ Generated {feature_count} technical indicators")
print(f"   ✓ Features include: RSI, EMA, MACD, Bollinger, ATR, Volume, Price Action")

# Create labels with optimized parameters
print("\n" + "="*70)
print("3. Creating trading labels...")
print("="*70)
print(f"   Looking ahead {LOOKAHEAD_BARS} bars for {PROFIT_THRESHOLD}% profit...")
df = engineer.create_labels(df, lookahead_bars=LOOKAHEAD_BARS, profit_threshold=PROFIT_THRESHOLD)
print(f"   ✓ Total labeled samples: {len(df):,}")

# Split data temporally (time-series split)
print("\n" + "="*70)
print("4. Splitting dataset temporally...")
print("="*70)
train_df, val_df, test_df = loader.train_test_split(df, train_ratio=TRAIN_RATIO, validation_ratio=VAL_RATIO)
print(f"   ✓ Train: {len(train_df):,} samples ({train_df.index[0]} to {train_df.index[-1]})")
print(f"   ✓ Val:   {len(val_df):,} samples ({val_df.index[0]} to {val_df.index[-1]})")
print(f"   ✓ Test:  {len(test_df):,} samples ({test_df.index[0]} to {test_df.index[-1]})")

# Prepare features and labels
print("\n" + "="*70)
print("5. Preparing features and labels...")
print("="*70)
trainer = MLTrainer()
X_train, y_train, feature_names = trainer.prepare_features_labels(train_df)
X_val, y_val, _ = trainer.prepare_features_labels(val_df)
X_test, y_test, _ = trainer.prepare_features_labels(test_df)

print(f"   ✓ Feature matrix shape: {X_train.shape}")
print(f"   ✓ Feature names: {len(feature_names)}")
print(f"   ✓ Label distribution in training set:")
for label, name in [(0, 'Short'), (1, 'Hold'), (2, 'Long')]:
    count = (y_train == label).sum()
    print(f"      {name}: {count:,} ({count/len(y_train)*100:.1f}%)")

# Train XGBoost model
print("\n" + "="*70)
print("6. Training XGBoost model...")
print("="*70)
print("   This may take several minutes on large dataset...")
start_time = datetime.now()

model = trainer.train_xgboost(X_train, y_train, X_val, y_val, feature_names)

elapsed = (datetime.now() - start_time).total_seconds()
print(f"   ✓ Training completed in {elapsed:.1f} seconds")

# Evaluate on test set
print("\n" + "="*70)
print("7. Evaluating on test set...")
print("="*70)
metrics = trainer.evaluate_on_test(model, X_test, y_test, "XGBoost_Full")

# Save model with metadata
print("\n" + "="*70)
print("8. Saving model and metadata...")
print("="*70)
metadata = {
    **metrics,
    'training_config': {
        'timeframe': TIMEFRAME,
        'lookahead_bars': LOOKAHEAD_BARS,
        'profit_threshold': PROFIT_THRESHOLD,
        'total_bars': len(df),
        'date_range': f"{df.index[0]} to {df.index[-1]}",
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'feature_count': len(feature_names)
    }
}

model_name = f"xgboost_full_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
trainer.save_model(model, model_name, metadata=metadata)
print(f"   ✓ Model saved as: {model_name}.joblib")

# Final summary
print("\n" + "="*70)
print("TRAINING COMPLETE - MODEL SUMMARY")
print("="*70)
print(f"\n📊 Model Performance:")
print(f"   Accuracy: {metrics['accuracy']:.2%}")
print(f"   Mean Confidence: {metrics['mean_confidence']:.1f}%")
if 'precision_long' in metrics:
    print(f"   Precision (Long): {metrics['precision_long']:.2%}")
    print(f"   Recall (Long): {metrics['recall_long']:.2%}")
    print(f"   Precision (Short): {metrics['precision_short']:.2%}")
    print(f"   Recall (Short): {metrics['recall_short']:.2%}")

print(f"\n📈 Trading Signals Distribution:")
print(f"   Total Signals: {metrics['total_signals']:,}")
print(f"   Long Signals: {metrics['long_signals']:,} ({metrics['long_signals']/metrics['total_signals']*100:.1f}%)")
print(f"   Short Signals: {metrics['short_signals']:,} ({metrics['short_signals']/metrics['total_signals']*100:.1f}%)")
print(f"   Hold Signals: {metrics['hold_signals']:,} ({metrics['hold_signals']/metrics['total_signals']*100:.1f}%)")

print(f"\n💡 Top 10 Most Important Features:")
if 'top_features' in metrics:
    for i, (feat, score) in enumerate(metrics['top_features'][:10], 1):
        print(f"   {i:2d}. {feat:30s} {score:.3f}")

print(f"\n✅ Next Steps:")
print(f"   1. Run backtest: python backtest_optimized.py")
print(f"   2. Model location: models/{model_name}.joblib")
print(f"   3. Recommended confidence threshold: 55-60%")

print("\n" + "="*70)
