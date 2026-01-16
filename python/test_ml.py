"""
Quick test script to verify ML training pipeline
"""

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from ml_trainer import MLTrainer

print("="*60)
print("Quick ML Training Test")
print("="*60)

# Load smaller dataset for quick test
print("\n1. Loading data (2024-2025)...")
loader = DataLoader()
df = loader.load_timeframe('15m', start_date='2024-01-01')
print(f"   Loaded {len(df)} bars")

# Generate features
print("\n2. Generating features...")
engineer = FeatureEngineer()
df = engineer.add_all_features(df)
print(f"   Generated {len(df.columns) - 5} features")

# Create labels
print("\n3. Creating labels...")
df = engineer.create_labels(df, lookahead_bars=10, profit_threshold=0.15)
print(f"   Total samples: {len(df)}")

# Split data
print("\n4. Splitting data...")
train_df, val_df, test_df = loader.train_test_split(df, train_ratio=0.7, validation_ratio=0.15)

# Train model
print("\n5. Training XGBoost model...")
trainer = MLTrainer()
X_train, y_train, feature_names = trainer.prepare_features_labels(train_df)
X_val, y_val, _ = trainer.prepare_features_labels(val_df)
X_test, y_test, _ = trainer.prepare_features_labels(test_df)

model = trainer.train_xgboost(X_train, y_train, X_val, y_val, feature_names)

# Evaluate
print("\n6. Evaluating on test set...")
metrics = trainer.evaluate_on_test(model, X_test, y_test, "XGBoost")

# Save model
print("\n7. Saving model...")
trainer.save_model(model, "xgboost_test", metadata=metrics)

print("\n" + "="*60)
print("Test Complete!")
print("="*60)
print(f"\nModel Performance:")
print(f"  Accuracy: {metrics['accuracy']:.2%}")
print(f"  Mean Confidence: {metrics['mean_confidence']:.1f}%")
print(f"  Trading Signals: {metrics['total_signals']}")
print(f"    - Long: {metrics['long_signals']}")
print(f"    - Short: {metrics['short_signals']}")
