"""
Backtesting Framework
Backtest ML trading strategies on historical data
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class Backtester:
    """Backtest trading strategies on historical data"""
    
    def __init__(self, initial_balance: float = 100.0, lot_size: float = 0.01,
                 sl_points: float = 20, tp_points: float = 40,
                 spread_points: float = 3, point_value: float = 0.01):
        """
        Initialize backtester
        
        Args:
            initial_balance: Starting account balance
            lot_size: Position size in lots
            sl_points: Stop loss in points
            tp_points: Take profit in points
            spread_points: Average spread in points
            point_value: Value of 1 point for XAU/USD (typically $0.01 per 0.01 lot)
        """
        self.initial_balance = initial_balance
        self.lot_size = lot_size
        self.sl_points = sl_points
        self.tp_points = tp_points
        self.spread_points = spread_points
        self.point_value = point_value
        
        # Results tracking
        self.trades = []
        self.equity_curve = []
        self.balance = initial_balance
        
    def calculate_trade_result(self, entry_price: float, exit_price: float,
                              trade_type: str, exit_reason: str) -> Dict:
        """
        Calculate trade profit/loss
        
        Args:
            entry_price: Entry price
            exit_price: Exit price
            trade_type: 'BUY' or 'SELL'
            exit_reason: 'TP', 'SL', or 'MARKET'
            
        Returns:
            Dictionary with trade result
        """
        # Calculate price difference in points
        if trade_type == 'BUY':
            price_diff = (exit_price - entry_price) / self.point_value
        else:  # SELL
            price_diff = (entry_price - exit_price) / self.point_value
        
        # Subtract spread cost
        price_diff -= self.spread_points
        
        # Calculate P&L
        pnl = price_diff * self.point_value * self.lot_size * 100  # 100 oz per lot
        
        # Update balance
        self.balance += pnl
        
        return {
            'entry_price': entry_price,
            'exit_price': exit_price,
            'type': trade_type,
            'exit_reason': exit_reason,
            'pnl': pnl,
            'balance': self.balance,
            'return_pct': (pnl / self.initial_balance) * 100
        }
    
    def simulate_trade(self, df: pd.DataFrame, entry_idx: int, 
                      trade_type: str, sl: float, tp: float) -> Tuple[int, float, str]:
        """
        Simulate trade execution and find exit
        
        Args:
            df: Price data
            entry_idx: Entry bar index
            trade_type: 'BUY' or 'SELL'
            sl: Stop loss price
            tp: Take profit price
            
        Returns:
            Tuple of (exit_idx, exit_price, exit_reason)
        """
        max_bars = 100  # Maximum bars to hold position
        
        for i in range(entry_idx + 1, min(entry_idx + max_bars, len(df))):
            bar = df.iloc[i]
            
            if trade_type == 'BUY':
                # Check if SL hit
                if bar['low'] <= sl:
                    return i, sl, 'SL'
                # Check if TP hit
                if bar['high'] >= tp:
                    return i, tp, 'TP'
            else:  # SELL
                # Check if SL hit
                if bar['high'] >= sl:
                    return i, sl, 'SL'
                # Check if TP hit
                if bar['low'] <= tp:
                    return i, tp, 'TP'
        
        # Max holding period reached, exit at market
        exit_bar = df.iloc[min(entry_idx + max_bars - 1, len(df) - 1)]
        exit_price = exit_bar['close']
        
        return min(entry_idx + max_bars - 1, len(df) - 1), exit_price, 'MARKET'
    
    def run_backtest(self, df: pd.DataFrame, predictions: np.ndarray,
                    confidence_scores: np.ndarray, confidence_threshold: float = 70) -> Dict:
        """
        Run backtest on historical data
        
        Args:
            df: DataFrame with OHLCV data
            predictions: Array of predictions (-1, 0, 1)
            confidence_scores: Array of confidence scores (0-100)
            confidence_threshold: Minimum confidence to execute trade
            
        Returns:
            Dictionary with backtest results
        """
        self.trades = []
        self.equity_curve = [self.initial_balance]
        self.balance = self.initial_balance
        
        print(f"Running backtest on {len(df)} bars...")
        print(f"Initial balance: ${self.initial_balance:.2f}")
        print(f"Confidence threshold: {confidence_threshold}%")
        
        i = 0
        while i < len(df) - 1:
            # Skip if no signal or low confidence (1=Hold)
            if predictions[i] == 1 or confidence_scores[i] < confidence_threshold:
                self.equity_curve.append(self.balance)
                i += 1
                continue
            
            # Get entry details
            entry_bar = df.iloc[i]
            trade_type = 'BUY' if predictions[i] == 2 else 'SELL'  # 2=Long, 0=Short
            
            # Calculate SL and TP
            if trade_type == 'BUY':
                entry_price = entry_bar['close']
                sl = entry_price - (self.sl_points * self.point_value)
                tp = entry_price + (self.tp_points * self.point_value)
            else:
                entry_price = entry_bar['close']
                sl = entry_price + (self.sl_points * self.point_value)
                tp = entry_price - (self.tp_points * self.point_value)
            
            # Simulate trade
            exit_idx, exit_price, exit_reason = self.simulate_trade(
                df, i, trade_type, sl, tp
            )
            
            # Calculate result
            result = self.calculate_trade_result(
                entry_price, exit_price, trade_type, exit_reason
            )
            
            # Add trade details
            result.update({
                'entry_time': df.index[i],
                'exit_time': df.index[exit_idx],
                'confidence': confidence_scores[i],
                'bars_held': exit_idx - i
            })
            
            self.trades.append(result)
            
            # Update equity curve for each bar during the trade
            for j in range(i, exit_idx + 1):
                self.equity_curve.append(self.balance)
            
            # Move to next potential entry
            i = exit_idx + 1
        
        # Calculate performance metrics
        metrics = self.calculate_metrics()
        
        return metrics
    
    def calculate_metrics(self) -> Dict:
        """Calculate performance metrics"""
        if len(self.trades) == 0:
            return {'error': 'No trades executed'}
        
        trades_df = pd.DataFrame(self.trades)
        
        # Basic statistics
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = len(trades_df[trades_df['pnl'] < 0])
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        
        # Profit statistics
        total_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning_trades > 0 else 0
        total_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if losing_trades > 0 else 0
        net_profit = trades_df['pnl'].sum()
        
        avg_win = total_profit / winning_trades if winning_trades > 0 else 0
        avg_loss = total_loss / losing_trades if losing_trades > 0 else 0
        
        # Risk metrics
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        # Drawdown
        equity_series = pd.Series(self.equity_curve)
        running_max = equity_series.expanding().max()
        drawdown = equity_series - running_max
        max_drawdown = drawdown.min()
        max_drawdown_pct = (max_drawdown / self.initial_balance) * 100
        
        # Returns
        total_return = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        # Sharpe ratio (simplified)
        if len(trades_df) > 1:
            returns = trades_df['return_pct'].values
            sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
        else:
            sharpe_ratio = 0
        
        # Exit reasons
        exit_reasons = trades_df['exit_reason'].value_counts().to_dict()
        
        metrics = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_profit': total_profit,
            'total_loss': total_loss,
            'net_profit': net_profit,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'total_return': total_return,
            'final_balance': self.balance,
            'sharpe_ratio': sharpe_ratio,
            'exit_reasons': exit_reasons,
            'avg_bars_held': trades_df['bars_held'].mean(),
            'avg_confidence': trades_df['confidence'].mean()
        }
        
        return metrics
    
    def print_results(self, metrics: Dict):
        """Print backtest results"""
        print("\n" + "="*60)
        print("BACKTEST RESULTS")
        print("="*60)
        
        print(f"\nAccount Performance:")
        print(f"  Initial Balance:   ${self.initial_balance:.2f}")
        print(f"  Final Balance:     ${metrics['final_balance']:.2f}")
        print(f"  Net Profit:        ${metrics['net_profit']:.2f}")
        print(f"  Total Return:      {metrics['total_return']:.2f}%")
        
        print(f"\nTrade Statistics:")
        print(f"  Total Trades:      {metrics['total_trades']}")
        print(f"  Winning Trades:    {metrics['winning_trades']}")
        print(f"  Losing Trades:     {metrics['losing_trades']}")
        print(f"  Win Rate:          {metrics['win_rate']:.2f}%")
        
        print(f"\nProfit Analysis:")
        print(f"  Total Profit:      ${metrics['total_profit']:.2f}")
        print(f"  Total Loss:        ${metrics['total_loss']:.2f}")
        print(f"  Average Win:       ${metrics['avg_win']:.2f}")
        print(f"  Average Loss:      ${metrics['avg_loss']:.2f}")
        print(f"  Profit Factor:     {metrics['profit_factor']:.2f}")
        
        print(f"\nRisk Metrics:")
        print(f"  Max Drawdown:      ${metrics['max_drawdown']:.2f} ({metrics['max_drawdown_pct']:.2f}%)")
        print(f"  Sharpe Ratio:      {metrics['sharpe_ratio']:.2f}")
        
        print(f"\nTrading Behavior:")
        print(f"  Avg Bars Held:     {metrics['avg_bars_held']:.1f}")
        print(f"  Avg Confidence:    {metrics['avg_confidence']:.1f}%")
        
        print(f"\nExit Reasons:")
        for reason, count in metrics['exit_reasons'].items():
            print(f"  {reason}: {count} ({count/metrics['total_trades']*100:.1f}%)")
        
        print("="*60)
    
    def plot_equity_curve(self, save_path: Optional[str] = None):
        """Plot equity curve"""
        plt.figure(figsize=(12, 6))
        plt.plot(self.equity_curve, linewidth=2)
        plt.axhline(y=self.initial_balance, color='gray', linestyle='--', label='Initial Balance')
        plt.title('Equity Curve', fontsize=14, fontweight='bold')
        plt.xlabel('Bar Number')
        plt.ylabel('Balance ($)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"Equity curve saved to: {save_path}")
        else:
            plt.show()
    
    def export_trades(self, file_path: str):
        """Export trade log to CSV"""
        trades_df = pd.DataFrame(self.trades)
        trades_df.to_csv(file_path, index=False)
        print(f"Trade log exported to: {file_path}")


def main():
    """Example backtest"""
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    from ml_trainer import MLTrainer
    
    print("Loading and preparing data...")
    
    # Load data
    loader = DataLoader()
    df = loader.load_timeframe('15m', start_date='2024-01-01', end_date='2025-12-31')
    
    # Generate features and labels
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    df = engineer.create_labels(df, lookahead_bars=10, profit_threshold=0.15)
    
    # Train/test split
    train_df, val_df, test_df = loader.train_test_split(df, train_ratio=0.7, validation_ratio=0.15)
    
    # Train model (or load existing)
    trainer = MLTrainer()
    X_train, y_train, feature_names = trainer.prepare_features_labels(train_df)
    X_val, y_val, _ = trainer.prepare_features_labels(val_df)
    X_test, y_test, _ = trainer.prepare_features_labels(test_df)
    
    print("\nTraining model...")
    model = trainer.train_xgboost(X_train, y_train, X_val, y_val, feature_names)
    
    # Get predictions on test set
    print("\nGenerating predictions...")
    predictions, confidence_scores = trainer.get_prediction_with_confidence(model, X_test)
    
    # Run backtest
    print("\nRunning backtest...")
    backtester = Backtester(
        initial_balance=30.0,
        lot_size=0.01,
        sl_points=20,
        tp_points=40,
        spread_points=3
    )
    
    # Reset test_df index to integer for backtesting
    test_df_backtest = test_df.reset_index()
    
    metrics = backtester.run_backtest(
        test_df_backtest,
        predictions,
        confidence_scores,
        confidence_threshold=70
    )
    
    # Print results
    backtester.print_results(metrics)
    
    # Plot equity curve
    backtester.plot_equity_curve('backtest_equity_curve.png')
    
    # Export trades
    backtester.export_trades('backtest_trades.csv')


if __name__ == "__main__":
    main()
