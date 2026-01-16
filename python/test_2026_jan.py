"""
Test the advanced strategy on the first 2 weeks of January 2026
Final validation before live trading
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

print("="*80)
print("JANUARY 2026 BACKTEST - FIRST 2 WEEKS")
print("Final Validation Before Live Trading")
print("2.0% Daily Target | Compounding + News Filter")
print("="*80)

# Create results directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = f"results/jan_2026_{timestamp}"
os.makedirs(results_dir, exist_ok=True)
print(f"\nResults will be saved to: {results_dir}")

# Load the trained model
print("\n1. Loading trained model...")
model_files = glob("models/xgboost_full_*.joblib")
if not model_files:
    print("   ❌ No model found! Run train_full_dataset.py first")
    exit(1)

model_path = max(model_files, key=os.path.getmtime)
print(f"   Model: {os.path.basename(model_path)}")
model = joblib.load(model_path)
print("   ✓ Model loaded!")

# Load data for first 2 weeks of January 2026
print("\n2. Loading test data (Jan 1-15, 2026)...")
print("   Attempting to load from MT5 downloaded data...")

# Try to load MT5 data first
mt5_data_file = '../dataset/XAU_15m_jan2026.csv'
if os.path.exists(mt5_data_file):
    print(f"   ✓ Found MT5 data file: {mt5_data_file}")
    df_full = pd.read_csv(mt5_data_file, sep=';', parse_dates=['time'])
    df_full.set_index('time', inplace=True)
else:
    print(f"   ❌ MT5 data file not found: {mt5_data_file}")
    print("\n   Please run: python download_mt5_data.py first")
    exit(1)

print(f"   ✓ Loaded {len(df_full):,} bars")
print(f"   ✓ Date range: {df_full.index[0]} to {df_full.index[-1]}")
trading_days = df_full.index.date
unique_days = len(set(trading_days))
print(f"   ✓ Trading days: {unique_days}")

# Generate features
print("\n3. Generating features...")
engineer = FeatureEngineer()
df = engineer.add_all_features(df_full)
print(f"   ✓ Generated {len(df.columns) - 5} features")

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

# Test all account sizes
print("\n" + "="*80)
print("5. Testing Multiple Account Sizes")
print("="*80)

account_sizes = [30, 50, 100, 500, 1000]
results = []

for balance in account_sizes:
    print(f"\n{'='*80}")
    print(f"Testing: ${balance} Account | January 2026")
    print(f"{'='*80}")
    
    # Determine lot size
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
        daily_profit_target_pct=2.0,
        max_consecutive_losses=3,
        trailing_stop_activation_pct=30.0,
        trailing_stop_distance_pct=40.0,
        adx_threshold=25.0,
        min_profit_to_lock=1.0,
        enable_news_filter=True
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
            plt.title(f'Equity Curve - ${balance} Account (Jan 2026)', fontsize=14, fontweight='bold')
            plt.xlabel('Bar Number', fontsize=11)
            plt.ylabel('Balance ($)', fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.legend()
            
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
print("\n" + "="*80)
print("📊 SUMMARY - JANUARY 2026 (First 2 Weeks)")
print("="*80)

print(f"\n{'Account':<10} {'Final':<12} {'Profit':<12} {'Return':<10} {'Win Rate':<10} {'PF':<6} {'Trades':<8} {'Max DD':<8}")
print("-" * 80)
for r in results:
    print(f"${r['balance']:<9.0f} ${r['final']:<11.2f} ${r['profit']:<11.2f} {r['return_pct']:<9.2f}% {r['win_rate']:<9.1f}% {r['pf']:<5.2f}  {r['trades']:<7} {r['dd']:<7.2f}%")

# Export summary to CSV
summary_df = pd.DataFrame(results)
summary_filename = f"{results_dir}/summary_jan2026.csv"
summary_df.to_csv(summary_filename, index=False)
print(f"\n✓ Summary exported to {summary_filename}")

# Calculate overall performance
profitable_accounts = sum(1 for r in results if r['return_pct'] > 0)
avg_return = np.mean([r['return_pct'] for r in results])
avg_win_rate = np.mean([r['win_rate'] for r in results if r['win_rate'] > 0])

print("\n" + "="*80)
print("🎯 VALIDATION RESULTS")
print("="*80)
print(f"\n✅ Profitable Accounts: {profitable_accounts}/{len(account_sizes)}")
print(f"📈 Average Return: {avg_return:.2f}%")
print(f"🎲 Average Win Rate: {avg_win_rate:.1f}%")
print(f"📅 Trading Period: {unique_days} days")

# Expected return with 2% daily compounding
expected_return = ((1.02 ** unique_days) - 1) * 100
print(f"🎯 Expected (2% compound): {expected_return:.2f}%")

if profitable_accounts == len(account_sizes):
    print("\n" + "="*80)
    print("✅ ALL ACCOUNTS PROFITABLE - READY FOR LIVE TRADING!")
    print("="*80)
    print("\n📋 Next Steps:")
    print("   1. Review equity curves and trade logs")
    print("   2. Verify risk management parameters")
    print("   3. Set up MT5 integration")
    print("   4. Start with smallest account size ($30-$50)")
    print("   5. Monitor first week closely")
    print("\n💡 Recommended Live Trading Setup:")
    print("   - Start with $50-$100 account")
    print("   - Keep 2% daily target")
    print("   - Enable news filter")
    print("   - Monitor drawdowns closely")
    print("   - Scale up after 1 week of consistent profit")
else:
    print("\n⚠️  Some accounts not profitable - review results before live trading")

print(f"\n📁 All results saved in: {results_dir}")
print("\n" + "="*80)
print("TESTING COMPLETE")
print("="*80)
