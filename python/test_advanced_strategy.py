"""
Test the advanced strategy with regime filters and dynamic risk management
Optimized for 20 trading days with 1.5% daily target
"""

from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from advanced_strategy import AdvancedStrategy
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
import os
from datetime import datetime

print("="*70)
print("ADVANCED STRATEGY BACKTEST - 90 TRADING DAYS")
print("2.0% Daily Target | Multiple Account Sizes | Compounding + News Filter")
print("="*70)

# Create results directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = f"results/backtest_{timestamp}"
os.makedirs(results_dir, exist_ok=True)
print(f"\nResults will be saved to: {results_dir}")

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

# Load test data - 90 trading days
print("\n2. Loading test data (90 trading days)...")
loader = DataLoader()
df_full = loader.load_timeframe('15m', start_date='2023-01-01', end_date='2023-05-31')

# Get 90 trading days (approximately 8640 bars on 15m = 96 bars/day * 90 days)
# Take first 9000 bars to ensure we have 90 complete trading days
df = df_full.head(9000)
print(f"   ✓ Loaded {len(df):,} bars")
print(f"   ✓ Date range: {df.index[0]} to {df.index[-1]}")
trading_days = df.index.date
unique_days = len(set(trading_days))
print(f"   ✓ Trading days: {unique_days}")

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

# Test different account sizes - all with 1.5% daily target
print("\n" + "="*70)
print("5. Testing Multiple Account Sizes (1.5% Daily Target)")
print("="*70)

account_sizes = [30, 50, 100, 500, 1000]
results = []
best_result = None
best_return = -float('inf')

for balance in account_sizes:
    print(f"\n{'='*70}")
    print(f"Testing: ${balance} Account | 1.5% Daily Target")
    print(f"{'='*70}")
    
    # Determine lot size based on account
    if balance <= 100:
        lot_size = 0.01
    elif balance <= 500:
        lot_size = 0.02
    else:
        lot_size = 0.05
    
    strategy = AdvancedStrategy(
        initial_balance=float(balance),
        lot_size=lot_size,
        base_sl_points=25,
        base_tp_points=50,
        spread_points=3,
        daily_profit_target_pct=2.0,  # Increased to 2%
        max_consecutive_losses=3,
        trailing_stop_activation_pct=30.0,
        trailing_stop_distance_pct=40.0,
        adx_threshold=25.0,
        min_profit_to_lock=1.0,
        enable_news_filter=True  # Enable news filter
    )
    
    metrics = strategy.run_backtest(
        df,
        predictions,
        confidence_scores,
        confidence_threshold=55
    )
    
    if 'error' not in metrics:
        print(f"\n📊 Results:")
        print(f"   Final Balance:  ${metrics['final_balance']:.2f}")
        print(f"   Net Profit:     ${metrics['net_profit']:.2f}")
        print(f"   Return:         {metrics['total_return']:.2f}%")
        print(f"   Win Rate:       {metrics['win_rate']:.1f}%")
        print(f"   Profit Factor:  {metrics['profit_factor']:.2f}")
        print(f"   Trades:         {metrics['total_trades']}")
        print(f"   Max Drawdown:   {metrics['max_drawdown_pct']:.2f}%")
        
        # Export trades to CSV
        if strategy.trades:
            trades_df = pd.DataFrame(strategy.trades)
            csv_filename = f"{results_dir}/trades_${balance}.csv"
            trades_df.to_csv(csv_filename, index=False)
            print(f"   ✓ Trades exported to {csv_filename}")
        
        # Plot and save equity curve
        if strategy.equity_curve:
            plt.figure(figsize=(12, 6))
            plt.plot(strategy.equity_curve, linewidth=1.5, color='#2196F3')
            plt.axhline(y=balance, color='gray', linestyle='--', alpha=0.5, label='Initial Balance')
            plt.title(f'Equity Curve - ${balance} Account (2% Daily Target + News Filter)', fontsize=14, fontweight='bold')
            plt.xlabel('Bar Number', fontsize=11)
            plt.ylabel('Balance ($)', fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # Add metrics text box
            textstr = f'Final: ${metrics["final_balance"]:.2f}\nReturn: {metrics["total_return"]:.1f}%\nWin Rate: {metrics["win_rate"]:.1f}%\nTrades: {metrics["total_trades"]}'
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
                    verticalalignment='top', bbox=props)
            
            plot_filename = f"{results_dir}/equity_${balance}.png"
            plt.tight_layout()
            plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"   ✓ Equity curve saved to {plot_filename}")
        
        # Store result
        results.append({
            'balance': balance,
            'final': metrics['final_balance'],
            'profit': metrics['net_profit'],
            'return_pct': metrics['total_return'],
            'win_rate': metrics['win_rate'],
            'pf': metrics['profit_factor'],
            'trades': metrics['total_trades'],
            'dd': metrics['max_drawdown_pct']
        })
        
        # Track best
        if metrics['total_return'] > best_return:
            best_return = metrics['total_return']
            best_result = {
                'balance': balance,
                'metrics': metrics,
                'strategy': strategy
            }
    else:
        print(f"\n⚠️  {metrics['error']}")
        results.append({
            'balance': balance,
            'final': balance,
            'profit': 0,
            'return_pct': 0,
            'win_rate': 0,
            'pf': 0,
            'trades': 0,
            'dd': 0
        })

# Print summary table
print("\n" + "="*70)
print("📊 SUMMARY - 90 TRADING DAYS (2.0% Daily Target + Compounding + News Filter)")
print("="*70)

print(f"\n{'Account':<10} {'Final':<12} {'Profit':<12} {'Return':<10} {'Win Rate':<10} {'PF':<6} {'Trades':<8} {'Max DD':<8}")
print("-" * 80)
for r in results:
    print(f"${r['balance']:<9.0f} ${r['final']:<11.2f} ${r['profit']:<11.2f} {r['return_pct']:<9.2f}% {r['win_rate']:<9.1f}% {r['pf']:<5.2f}  {r['trades']:<7} {r['dd']:<7.2f}%")

# Print detailed best result
print("\n" + "="*70)
print("🏆 BEST PERFORMING ACCOUNT")
print("="*70)

if best_result:
    print(f"\nAccount Size: ${best_result['balance']}")
    best_result['strategy'].print_results(best_result['metrics'])
    
    # Check if profitable
    if best_result['metrics']['total_return'] > 0:
        print("\n✅ PROFITABLE STRATEGY!")
        print(f"   Over 90 trading days with 2.0% daily target + compounding + news filter")
        
        # Calculate daily average
        avg_daily_return = best_result['metrics']['total_return'] / unique_days
        print(f"   Average daily return: {avg_daily_return:.2f}%")
        
        # Calculate if we met the compounding target
        expected_compound = ((1 + 0.02) ** unique_days - 1) * 100  # 2.0% daily compounded
        print(f"   Expected if 2.0% daily compound: {expected_compound:.2f}%")
        
        if best_result['metrics']['total_return'] >= expected_compound * 0.8:
            print(f"   ✅ Strong performance relative to target!")
        else:
            print(f"   ⚠️  Below compounded target, but still profitable")
    else:
        print("\n⚠️  Not profitable over 90 days")
else:
    print("\n❌ No valid results generated")

print("\n" + "="*70)
print("TESTING COMPLETE")
print("="*70)

# Export summary to CSV
summary_df = pd.DataFrame(results)
summary_filename = f"{results_dir}/summary.csv"
summary_df.to_csv(summary_filename, index=False)
print(f"\n✓ Summary exported to {summary_filename}")
print(f"✓ All results saved in: {results_dir}")

