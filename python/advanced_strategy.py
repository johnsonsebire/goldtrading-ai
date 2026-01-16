"""
Advanced Trading Strategy with Regime Filters and Dynamic Risk Management
Implements intelligent profit taking, breakeven stops, and market regime awareness
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class AdvancedStrategy:
    """Enhanced trading strategy with regime filters and dynamic risk management"""
    
    def __init__(
        self,
        initial_balance: float = 100.0,
        lot_size: float = 0.01,
        base_sl_points: int = 25,
        base_tp_points: int = 50,
        spread_points: int = 3,
        daily_profit_target_pct: float = 5.0,  # 5% daily target
        max_consecutive_losses: int = 3,
        trailing_stop_activation_pct: float = 30.0,  # Activate trailing at 30% of TP
        trailing_stop_distance_pct: float = 40.0,  # Trail at 40% of max profit
        adx_threshold: float = 25.0,  # Minimum ADX for trending market
        min_profit_to_lock: float = 1.0,  # Lock profits starting from $1
        enable_news_filter: bool = True  # Avoid trading during major news events
    ):
        """
        Initialize advanced strategy
        
        Args:
            initial_balance: Starting account balance
            lot_size: Position size per trade
            base_sl_points: Base stop loss in points
            base_tp_points: Base take profit in points
            spread_points: Spread in points
            daily_profit_target_pct: Daily profit target (1-10%)
            max_consecutive_losses: Max losses before pausing
            trailing_stop_activation_pct: When to activate trailing stop
            trailing_stop_distance_pct: Trailing stop distance
            adx_threshold: Minimum ADX for trade entry
            min_profit_to_lock: Minimum profit to start locking in
        """
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.lot_size = lot_size
        self.base_sl_points = base_sl_points
        self.base_tp_points = base_tp_points
        self.spread_points = spread_points
        self.point_value = 0.01  # XAU/USD point value
        
        # Risk management
        self.daily_profit_target_pct = daily_profit_target_pct
        self.daily_profit_target = initial_balance * (daily_profit_target_pct / 100)
        self.max_consecutive_losses = max_consecutive_losses
        self.consecutive_losses = 0
        self.trading_paused = False
        
        # Trailing stop parameters
        self.trailing_stop_activation_pct = trailing_stop_activation_pct
        self.trailing_stop_distance_pct = trailing_stop_distance_pct
        
        # Regime filter
        self.adx_threshold = adx_threshold
        self.min_profit_to_lock = min_profit_to_lock
        
        # News filter
        self.enable_news_filter = enable_news_filter
        
        # Trade tracking
        self.trades: List[Dict] = []
        self.equity_curve: List[float] = [initial_balance]
        self.daily_profit = 0.0
        self.current_day = None
        
    def reset_daily_stats(self, current_date):
        """Reset daily profit tracking and recalculate daily target based on current balance"""
        if self.current_day != current_date:
            self.current_day = current_date
            self.daily_profit = 0.0
            
            # Recalculate daily profit target based on CURRENT balance (compounding)
            self.daily_profit_target = self.balance * (self.daily_profit_target_pct / 100)
            
            # Re-enable trading if we were paused and it's a new day
            if self.trading_paused:
                print(f"  New day - resuming trading after pause (Balance: ${self.balance:.2f}, Target: ${self.daily_profit_target:.2f})")
                self.trading_paused = False
                self.consecutive_losses = 0
    
    def check_regime(self, bar: pd.Series) -> Tuple[bool, str]:
        """
        Check if market regime is suitable for trading
        
        Returns:
            (can_trade, reason)
        """
        # Check if ADX exists
        if 'adx' not in bar or pd.isna(bar['adx']):
            return False, "ADX not available"
        
        adx = bar['adx']
        
        # Check if trending
        if adx < self.adx_threshold:
            return False, f"Ranging market (ADX={adx:.1f} < {self.adx_threshold})"
        
        # Check trend direction alignment
        if 'is_trending' in bar and bar['is_trending'] == 0:
            return False, "Non-trending market"
        
        return True, f"Trending market (ADX={adx:.1f})"
    
    def is_news_time(self, timestamp: pd.Timestamp) -> Tuple[bool, str]:
        """
        Check if current time is during major news events
        Major XAU/USD news events:
        - US Economic data: 8:30 AM EST (13:30 UTC) - NFP, CPI, PPI, Retail Sales
        - FOMC meetings: 2:00 PM EST (19:00 UTC)
        - First Friday of month (NFP)
        
        Returns:
            (is_news_time, reason)
        """
        if not self.enable_news_filter:
            return False, "News filter disabled"
        
        hour = timestamp.hour
        minute = timestamp.minute
        day_of_week = timestamp.dayofweek
        
        # Avoid trading 30 minutes before and after major news times
        # 8:30 AM EST = 13:30 UTC (major US economic data releases)
        if hour == 13 and minute >= 0 and minute < 60:
            return True, "US economic data release time (13:30 UTC)"
        if hour == 14 and minute < 30:
            return True, "Post-news volatility period"
        
        # 2:00 PM EST = 19:00 UTC (FOMC announcements)
        if hour == 19 and minute < 60:
            return True, "FOMC announcement time (19:00 UTC)"
        if hour == 20 and minute < 30:
            return True, "Post-FOMC volatility"
        
        # First Friday of month (NFP - Non-Farm Payrolls)
        # Check if it's Friday (4) and first week of month
        if day_of_week == 4 and timestamp.day <= 7:
            if (hour == 13 and minute >= 0) or (hour == 14 and minute < 30):
                return True, "NFP release day (first Friday)"
        
        # London open high volatility (8:00-9:00 UTC)
        if hour == 8:
            return True, "London open volatility (8:00 UTC)"
        
        return False, "No news events"
    
    def check_can_trade_with_time(self, bar: pd.Series, timestamp: pd.Timestamp) -> Tuple[bool, str]:
        """
        Comprehensive check including news filter
        
        Returns:
            (can_trade, reason)
        """
        # Check news time first (most restrictive)
        is_news, news_msg = self.is_news_time(timestamp)
        if is_news:
            return False, news_msg
        
        # Then check other conditions
        return self.check_can_trade(bar)
    
    def check_can_trade(self, bar: pd.Series) -> Tuple[bool, str]:
        # NY open high volatility (13:00-14:00 UTC, but already covered above)
        
        return False, "Clear to trade"
    
    def check_can_trade(self, bar: pd.Series) -> Tuple[bool, str]:
        """
        Comprehensive check if we can enter a trade
        
        Returns:
            (can_trade, reason)
        """
        # Check if trading is paused due to consecutive losses
        if self.trading_paused:
            return False, f"Trading paused ({self.consecutive_losses} consecutive losses)"
        
        # Check daily profit target
        if self.daily_profit >= self.daily_profit_target:
            return False, f"Daily target reached (${self.daily_profit:.2f}/{self.daily_profit_target:.2f})"
        
        # Check market regime
        regime_ok, regime_msg = self.check_regime(bar)
        if not regime_ok:
            return False, regime_msg
        
        # Check balance
        if self.balance <= 0:
            return False, "Insufficient balance"
        
        return True, "All checks passed"
    
    def calculate_dynamic_stops(
        self, 
        entry_price: float, 
        trade_type: str,
        atr: float
    ) -> Tuple[float, float]:
        """
        Calculate dynamic SL/TP based on ATR
        
        Args:
            entry_price: Entry price
            trade_type: 'BUY' or 'SELL'
            atr: Current ATR value
            
        Returns:
            (sl_price, tp_price)
        """
        # Use ATR-based stops if available, otherwise use base points
        if not pd.isna(atr) and atr > 0:
            sl_distance = atr * 1.5  # 1.5x ATR for SL
            tp_distance = atr * 3.0  # 3x ATR for TP (1:2 RR)
        else:
            sl_distance = self.base_sl_points * self.point_value
            tp_distance = self.base_tp_points * self.point_value
        
        if trade_type == 'BUY':
            sl = entry_price - sl_distance - (self.spread_points * self.point_value)
            tp = entry_price + tp_distance
        else:  # SELL
            sl = entry_price + sl_distance + (self.spread_points * self.point_value)
            tp = entry_price - tp_distance
        
        return sl, tp
    
    def manage_trade(
        self,
        df: pd.DataFrame,
        entry_idx: int,
        entry_price: float,
        original_sl: float,
        original_tp: float,
        trade_type: str
    ) -> Tuple[int, float, str, float]:
        """
        Manage trade with dynamic stops, breakeven, and trailing
        
        Returns:
            (exit_idx, exit_price, exit_reason, max_profit_reached)
        """
        current_sl = original_sl
        max_profit = 0.0
        breakeven_moved = False
        trailing_active = False
        
        tp_distance = abs(original_tp - entry_price)
        
        for i in range(entry_idx + 1, len(df)):
            bar = df.iloc[i]
            current_price = bar['close']
            
            # Calculate current profit
            if trade_type == 'BUY':
                current_profit = (current_price - entry_price) * self.lot_size * 100
                profit_pct = ((current_price - entry_price) / entry_price) * 100
            else:
                current_profit = (entry_price - current_price) * self.lot_size * 100
                profit_pct = ((entry_price - current_price) / entry_price) * 100
            
            # Track max profit
            if current_profit > max_profit:
                max_profit = current_profit
            
            # Move to breakeven when 50% to TP
            if not breakeven_moved and abs(current_price - entry_price) >= tp_distance * 0.5:
                if trade_type == 'BUY':
                    current_sl = entry_price + (self.spread_points * self.point_value)
                else:
                    current_sl = entry_price - (self.spread_points * self.point_value)
                breakeven_moved = True
            
            # Activate trailing stop when profit exceeds threshold
            if not trailing_active and current_profit >= self.min_profit_to_lock:
                profit_distance = abs(current_price - entry_price)
                if profit_distance >= tp_distance * (self.trailing_stop_activation_pct / 100):
                    trailing_active = True
            
            # Update trailing stop
            if trailing_active:
                trail_distance = max_profit * (self.trailing_stop_distance_pct / 100)
                if trade_type == 'BUY':
                    new_sl = current_price - (trail_distance / (self.lot_size * 100))
                    current_sl = max(current_sl, new_sl)
                else:
                    new_sl = current_price + (trail_distance / (self.lot_size * 100))
                    current_sl = min(current_sl, new_sl)
            
            # Check for TP hit
            if trade_type == 'BUY':
                if bar['high'] >= original_tp:
                    return i, original_tp, 'TP', max_profit
            else:
                if bar['low'] <= original_tp:
                    return i, original_tp, 'TP', max_profit
            
            # Check for SL hit
            if trade_type == 'BUY':
                if bar['low'] <= current_sl:
                    reason = 'BE' if breakeven_moved and current_sl >= entry_price else 'SL'
                    if trailing_active:
                        reason = 'TRAIL'
                    return i, current_sl, reason, max_profit
            else:
                if bar['high'] >= current_sl:
                    reason = 'BE' if breakeven_moved and current_sl <= entry_price else 'SL'
                    if trailing_active:
                        reason = 'TRAIL'
                    return i, current_sl, reason, max_profit
            
            # Lock in profits if we've reached a good level
            if current_profit >= self.min_profit_to_lock * 5:  # Lock at 5x minimum
                # Check if we should close with partial profit
                if abs(current_price - entry_price) >= tp_distance * 0.7:  # 70% to TP
                    return i, current_price, 'PARTIAL', max_profit
        
        # Timeout - close at last price
        return len(df) - 1, df.iloc[-1]['close'], 'TIMEOUT', max_profit
    
    def calculate_trade_result(
        self,
        entry_price: float,
        exit_price: float,
        trade_type: str,
        exit_reason: str
    ) -> Dict:
        """Calculate trade profit/loss and update balance"""
        # Calculate PnL
        if trade_type == 'BUY':
            price_diff = exit_price - entry_price
        else:
            price_diff = entry_price - exit_price
        
        # Account for spread on entry
        price_diff -= (self.spread_points * self.point_value)
        
        # Calculate profit (lot_size * price_diff * 100 for XAU/USD)
        pnl = self.lot_size * price_diff * 100
        
        # Update balance
        self.balance += pnl
        
        # Track daily profit
        self.daily_profit += pnl
        
        # Update consecutive losses
        if pnl < 0 and exit_reason == 'SL':
            self.consecutive_losses += 1
            if self.consecutive_losses >= self.max_consecutive_losses:
                self.trading_paused = True
        elif pnl > 0:
            self.consecutive_losses = 0
        
        return {
            'entry_price': entry_price,
            'exit_price': exit_price,
            'trade_type': trade_type,
            'pnl': pnl,
            'return_pct': (pnl / self.initial_balance) * 100,
            'exit_reason': exit_reason,
            'balance_after': self.balance
        }
    
    def run_backtest(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        confidence_scores: np.ndarray,
        confidence_threshold: float = 55
    ) -> Dict:
        """
        Run backtest with advanced strategy
        
        Args:
            df: DataFrame with OHLCV and features
            predictions: Model predictions (0=Short, 1=Hold, 2=Long)
            confidence_scores: Confidence scores (0-100)
            confidence_threshold: Minimum confidence to trade
            
        print(f"News filter: {'Enabled' if self.enable_news_filter else 'Disabled'}")
        Returns:
            Dictionary with performance metrics
        """
        self.trades = []
        self.equity_curve = [self.initial_balance]
        self.balance = self.initial_balance
        self.daily_profit = 0.0
        self.current_day = None
        self.consecutive_losses = 0
        self.trading_paused = False
        
        print(f"Running advanced backtest on {len(df)} bars...")
        print(f"Initial balance: ${self.initial_balance:.2f}")
        print(f"Daily profit target: {self.daily_profit_target_pct}% (${self.daily_profit_target:.2f} initially, compounds daily)")
        print(f"Regime filter: ADX > {self.adx_threshold}")
        
        i = 0
        trades_taken = 0
        trades_skipped_regime = 0
        trades_skipped_target = 0
        trades_skipped_paused = 0
        trades_skipped_news = 0
        
        while i < len(df) - 1:
            bar = df.iloc[i]
            
            # Get current date and timestamp
            if isinstance(df.index[i], pd.Timestamp):
                current_timestamp = df.index[i]
                current_date = current_timestamp.date()
            elif 'time' in df.columns:
                current_timestamp = df.iloc[i]['time']
                current_date = current_timestamp.date()
            else:
                current_timestamp = pd.Timestamp.now()
                current_date = None
            
            # Reset daily stats
            self.reset_daily_stats(current_date)
            
            # Skip if Hold signal or low confidence
            if predictions[i] == 1 or confidence_scores[i] < confidence_threshold:
                self.equity_curve.append(self.balance)
                i += 1
                continue
            
            # Check if we can trade (including news filter)
            can_trade, reason = self.check_can_trade_with_time(bar, current_timestamp)
            if not can_trade:
                if 'Ranging' in reason or 'trending' in reason:
                    trades_skipped_regime += 1
                elif 'news' in reason.lower() or 'volatility' in reason.lower() or 'NFP' in reason or 'FOMC' in reason or 'London' in reason:
                    trades_skipped_news += 1
                elif 'target reached' in reason:
                    trades_skipped_target += 1
                elif 'paused' in reason:
                    trades_skipped_paused += 1
                
                self.equity_curve.append(self.balance)
                i += 1
                continue
            
            # Determine trade type
            trade_type = 'BUY' if predictions[i] == 2 else 'SELL'
            entry_price = bar['close']
            
            # Get ATR for dynamic stops
            atr = bar.get('atr_14', None)
            
            # Calculate stops
            sl, tp = self.calculate_dynamic_stops(entry_price, trade_type, atr)
            
            # Manage trade with advanced logic
            exit_idx, exit_price, exit_reason, max_profit = self.manage_trade(
                df, i, entry_price, sl, tp, trade_type
            )
            
            # Calculate result
            result = self.calculate_trade_result(
                entry_price, exit_price, trade_type, exit_reason
            )
            
            # Add metadata
            result.update({
                'entry_time': df.iloc[i]['time'] if 'time' in df.columns else df.index[i],
                'exit_time': df.iloc[exit_idx]['time'] if 'time' in df.columns else df.index[exit_idx],
                'confidence': confidence_scores[i],
                'bars_held': exit_idx - i,
                'max_profit': max_profit,
                'daily_profit_at_entry': self.daily_profit - result['pnl']
            })
            
            self.trades.append(result)
            trades_taken += 1
            
            # Update equity curve
            for j in range(i, exit_idx + 1):
                self.equity_curve.append(self.balance)
            
            # Move to next potential entry
            i = exit_idx + 1
        
        print(f"\nTrade Filtering Stats:")
        print(f"  Trades taken: {trades_taken}")
        print(f"  Skipped (regime): {trades_skipped_regime}")
        print(f"  Skipped (daily target): {trades_skipped_target}")
        print(f"  Skipped (paused): {trades_skipped_paused}")
        print(f"  Skipped (news events): {trades_skipped_news}")
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        return metrics
    
    def calculate_metrics(self) -> Dict:
        """Calculate comprehensive performance metrics"""
        if len(self.trades) == 0:
            return {'error': 'No trades executed'}
        
        trades_df = pd.DataFrame(self.trades)
        
        # Basic stats
        total_trades = len(trades_df)
        winning = trades_df[trades_df['pnl'] > 0]
        losing = trades_df[trades_df['pnl'] < 0]
        breakeven = trades_df[trades_df['pnl'] == 0]
        
        win_rate = (len(winning) / total_trades) * 100 if total_trades > 0 else 0
        
        # Profit stats
        total_profit = winning['pnl'].sum() if len(winning) > 0 else 0
        total_loss = abs(losing['pnl'].sum()) if len(losing) > 0 else 0
        net_profit = trades_df['pnl'].sum()
        
        avg_win = winning['pnl'].mean() if len(winning) > 0 else 0
        avg_loss = losing['pnl'].mean() if len(losing) > 0 else 0
        
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        # Exit reason breakdown
        exit_reasons = trades_df['exit_reason'].value_counts().to_dict()
        
        # Drawdown
        equity_series = pd.Series(self.equity_curve)
        running_max = equity_series.expanding().max()
        drawdown = equity_series - running_max
        max_dd = drawdown.min()
        max_dd_pct = (max_dd / self.initial_balance) * 100
        
        # Returns
        total_return = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        return {
            'total_trades': total_trades,
            'winning_trades': len(winning),
            'losing_trades': len(losing),
            'breakeven_trades': len(breakeven),
            'win_rate': win_rate,
            'total_profit': total_profit,
            'total_loss': total_loss,
            'net_profit': net_profit,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd_pct,
            'total_return': total_return,
            'final_balance': self.balance,
            'exit_reasons': exit_reasons,
            'avg_bars_held': trades_df['bars_held'].mean(),
            'avg_confidence': trades_df['confidence'].mean(),
            'max_consecutive_losses': self.consecutive_losses
        }
    
    def print_results(self, metrics: Dict):
        """Print formatted backtest results"""
        if 'error' in metrics:
            print(f"\n⚠️  {metrics['error']}")
            return
        
        print("\n" + "="*70)
        print("ADVANCED STRATEGY BACKTEST RESULTS")
        print("="*70)
        
        print(f"\n💰 Account Performance:")
        print(f"  Initial Balance:    ${self.initial_balance:.2f}")
        print(f"  Final Balance:      ${metrics['final_balance']:.2f}")
        print(f"  Net Profit:         ${metrics['net_profit']:.2f}")
        print(f"  Total Return:       {metrics['total_return']:.2f}%")
        print(f"  Max Drawdown:       ${metrics['max_drawdown']:.2f} ({metrics['max_drawdown_pct']:.2f}%)")
        
        print(f"\n📊 Trade Statistics:")
        print(f"  Total Trades:       {metrics['total_trades']}")
        print(f"  Winning Trades:     {metrics['winning_trades']}")
        print(f"  Losing Trades:      {metrics['losing_trades']}")
        print(f"  Breakeven Trades:   {metrics['breakeven_trades']}")
        print(f"  Win Rate:           {metrics['win_rate']:.2f}%")
        
        print(f"\n💵 Profit Analysis:")
        print(f"  Gross Profit:       ${metrics['total_profit']:.2f}")
        print(f"  Gross Loss:         ${metrics['total_loss']:.2f}")
        print(f"  Profit Factor:      {metrics['profit_factor']:.2f}")
        print(f"  Average Win:        ${metrics['avg_win']:.2f}")
        print(f"  Average Loss:       ${metrics['avg_loss']:.2f}")
        
        print(f"\n🎯 Exit Reasons:")
        for reason, count in metrics['exit_reasons'].items():
            pct = (count / metrics['total_trades']) * 100
            print(f"  {reason:12s}: {count:5d} ({pct:5.1f}%)")
        
        print(f"\n⏱️  Trade Duration:")
        print(f"  Avg Bars Held:      {metrics['avg_bars_held']:.1f}")
        print(f"  Avg Confidence:     {metrics['avg_confidence']:.1f}%")


def main():
    """Example usage"""
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    import joblib
    
    # Load model
    model = joblib.load("models/xgboost_full_20260116_191741_20260116_191741.joblib")
    
    # Load data
    loader = DataLoader()
    df = loader.load_timeframe('15m', start_date='2023-01-01')
    
    # Generate features
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    
    # Predictions
    exclude_cols = ['open', 'high', 'low', 'close', 'volume']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].values
    
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    confidence = np.max(probabilities, axis=1) * 100
    
    # Run advanced strategy
    strategy = AdvancedStrategy(
        initial_balance=100.0,
        daily_profit_target_pct=5.0,
        max_consecutive_losses=3,
        adx_threshold=25.0
    )
    
    metrics = strategy.run_backtest(
        df.reset_index(),
        predictions,
        confidence,
        confidence_threshold=55
    )
    
    strategy.print_results(metrics)


if __name__ == "__main__":
    main()
