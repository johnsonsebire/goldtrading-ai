"""
Test the advanced strategy across multiple years
90-day periods in 2023, 2024, and 2025 with 2% daily target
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
print("MULTI-YEAR BACKTEST - 90 DAYS PER YEAR")
print("Testing: 2023 | 2024 | 2025")
print("2.0% Daily Target | Compounding + News Filter")
print("="*80)

# Create results directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = f"results/multi_year_{timestamp}"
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

# Define test periods
test_periods = [
    {'year': 2023, 'start': '2023-01-01', 'end': '2023-05-31', 'label': '2023 Q1-Q2'},
    {'year': 2024, 'start': '2024-01-01', 'end': '2024-05-31', 'label': '2024 Q1-Q2'},
    {'year': 2025, 'start': '2025-01-01', 'end': '2025-05-31', 'label': '2025 Q1-Q2'},
]

# Account sizes to test
account_sizes = [30, 50, 100, 500, 1000]

# Store all results
all_period_results = []

# Test each period
for period_idx, period in enumerate(test_periods, 1):
    print("\n" + "="*80)
    print(f"TESTING PERIOD {period_idx}/3: {period['label']}")
    print("="*80)
    
    # Create subfolder for this period
    period_dir = f"{results_dir}/{period['year']}"
    os.makedirs(period_dir, exist_ok=True)
    
    # Load data for this period
    print(f"\n2. Loading test data ({period['label']})...")
    loader = DataLoader()
    df_full = loader.load_timeframe('15m', start_date=period['start'], end_date=period['end'])
    
    # Get first 9000 bars (approximately 90 trading days)
    df = df_full.head(9000)
    print(f"   ✓ Loaded {len(df):,} bars")
    print(f"   ✓ Date range: {df.index[0]} to {df.index[-1]}")
    trading_days = df.index.date
    unique_days = len(set(trading_days))
    print(f"   ✓ Trading days: {unique_days}")
    
    # Generate features
    print(f"\n3. Generating features...")
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    print(f"   ✓ Generated {len(df.columns) - 5} features")
    
    # Generate predictions
    print(f"\n4. Generating predictions...")
    exclude_cols = ['open', 'high', 'low', 'close', 'volume']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].values
    
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    confidence_scores = np.max(probabilities, axis=1) * 100
    
    print(f"   ✓ Predictions: {len(predictions):,}")
    print(f"   ✓ Mean confidence: {confidence_scores.mean():.1f}%")
    
    # Test all account sizes for this period
    print(f"\n5. Testing account sizes for {period['year']}...")
    period_results = []
    
    for balance in account_sizes:
        print(f"\n{'='*80}")
        print(f"Testing: ${balance} Account | {period['year']}")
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
                csv_filename = f"{period_dir}/trades_${balance}.csv"
                trades_df.to_csv(csv_filename, index=False)
                print(f"   ✓ Trades exported to {csv_filename}")
            
            # Plot and save equity curve
            if strategy.equity_curve:
                plt.figure(figsize=(12, 6))
                plt.plot(strategy.equity_curve, linewidth=1.5, color='#2196F3')
                plt.axhline(y=balance, color='gray', linestyle='--', alpha=0.5, label='Initial Balance')
                plt.title(f'Equity Curve - ${balance} Account ({period["year"]})', fontsize=14, fontweight='bold')
                plt.xlabel('Bar Number', fontsize=11)
                plt.ylabel('Balance ($)', fontsize=11)
                plt.grid(True, alpha=0.3)
                plt.legend()
                
                textstr = f'Final: ${metrics["final_balance"]:.2f}\nReturn: {metrics["total_return"]:.1f}%\nWin Rate: {metrics["win_rate"]:.1f}%\nTrades: {metrics["total_trades"]}'
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
                plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
                        verticalalignment='top', bbox=props)
                
                plot_filename = f"{period_dir}/equity_${balance}.png"
                plt.tight_layout()
                plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"   ✓ Equity curve saved to {plot_filename}")
            
            # Store result
            period_results.append({
                'year': period['year'],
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
            period_results.append({
                'year': period['year'],
                'balance': balance,
                'final': balance,
                'profit': 0,
                'return_pct': 0,
                'win_rate': 0,
                'pf': 0,
                'trades': 0,
                'dd': 0
            })
    
    # Save period summary
    period_df = pd.DataFrame(period_results)
    period_summary_file = f"{period_dir}/summary_{period['year']}.csv"
    period_df.to_csv(period_summary_file, index=False)
    print(f"\n✓ Period summary saved to {period_summary_file}")
    
    # Add to overall results
    all_period_results.extend(period_results)
    
    # Print period summary
    print(f"\n{'='*80}")
    print(f"📊 SUMMARY - {period['label']}")
    print(f"{'='*80}")
    print(f"\n{'Account':<10} {'Final':<12} {'Profit':<12} {'Return':<10} {'Win Rate':<10} {'PF':<6} {'Trades':<8} {'Max DD':<8}")
    print("-" * 80)
    for r in period_results:
        print(f"${r['balance']:<9.0f} ${r['final']:<11.2f} ${r['profit']:<11.2f} {r['return_pct']:<9.2f}% {r['win_rate']:<9.1f}% {r['pf']:<5.2f}  {r['trades']:<7} {r['dd']:<7.2f}%")

# Create comprehensive comparison
print("\n" + "="*80)
print("🏆 MULTI-YEAR COMPARISON - ALL PERIODS")
print("="*80)

# Create comparison DataFrame
all_results_df = pd.DataFrame(all_period_results)

# Create comparison by account size
print("\n📊 PERFORMANCE BY ACCOUNT SIZE (Across All Years)")
print("="*80)
for balance in account_sizes:
    balance_data = all_results_df[all_results_df['balance'] == balance]
    print(f"\n${balance} Account:")
    print(f"  {'Year':<8} {'Final':<12} {'Profit':<12} {'Return':<10} {'Win Rate':<10} {'Trades':<8}")
    print("  " + "-" * 70)
    for _, row in balance_data.iterrows():
        print(f"  {row['year']:<8} ${row['final']:<11.2f} ${row['profit']:<11.2f} {row['return_pct']:<9.2f}% {row['win_rate']:<9.1f}% {row['trades']:<7.0f}")
    
    # Calculate averages
    avg_return = balance_data['return_pct'].mean()
    avg_win_rate = balance_data['win_rate'].mean()
    avg_trades = balance_data['trades'].mean()
    avg_pf = balance_data['pf'].mean()
    
    print(f"  {'AVERAGE':<8} {'':<12} {'':<12} {avg_return:<9.2f}% {avg_win_rate:<9.1f}% {avg_trades:<7.1f}")
    print(f"  Avg Profit Factor: {avg_pf:.2f}")

# Export comprehensive CSV
comprehensive_csv = f"{results_dir}/comprehensive_comparison.csv"
all_results_df.to_csv(comprehensive_csv, index=False)
print(f"\n✓ Comprehensive comparison saved to {comprehensive_csv}")

# Create year-over-year comparison chart for each account
print("\n6. Creating year-over-year comparison charts...")
for balance in account_sizes:
    balance_data = all_results_df[all_results_df['balance'] == balance]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'${balance} Account - Year-over-Year Comparison', fontsize=16, fontweight='bold')
    
    # Returns comparison
    axes[0, 0].bar(balance_data['year'], balance_data['return_pct'], color=['#2196F3', '#4CAF50', '#FF9800'])
    axes[0, 0].set_title('Total Return (%)')
    axes[0, 0].set_ylabel('Return %')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Win rate comparison
    axes[0, 1].bar(balance_data['year'], balance_data['win_rate'], color=['#2196F3', '#4CAF50', '#FF9800'])
    axes[0, 1].set_title('Win Rate (%)')
    axes[0, 1].set_ylabel('Win Rate %')
    axes[0, 1].axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Break-even')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Profit factor comparison
    axes[1, 0].bar(balance_data['year'], balance_data['pf'], color=['#2196F3', '#4CAF50', '#FF9800'])
    axes[1, 0].set_title('Profit Factor')
    axes[1, 0].set_ylabel('Profit Factor')
    axes[1, 0].axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='Break-even')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Number of trades
    axes[1, 1].bar(balance_data['year'], balance_data['trades'], color=['#2196F3', '#4CAF50', '#FF9800'])
    axes[1, 1].set_title('Total Trades')
    axes[1, 1].set_ylabel('Number of Trades')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    comparison_chart = f"{results_dir}/comparison_${balance}.png"
    plt.savefig(comparison_chart, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Comparison chart saved: {comparison_chart}")

print("\n" + "="*80)
print("✅ MULTI-YEAR TESTING COMPLETE")
print("="*80)
print(f"\n📁 All results saved in: {results_dir}")
print(f"   - Individual year folders: {results_dir}/2023, 2024, 2025")
print(f"   - Comprehensive comparison: {comprehensive_csv}")
print(f"   - Year-over-year charts: {results_dir}/comparison_$*.png")
