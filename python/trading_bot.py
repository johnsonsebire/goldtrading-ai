"""
Automated Trading Bot
Main trading loop that integrates all components
"""

import time
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pathlib import Path
import json
import logging
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

from mt5_bridge import MT5Bridge
from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from ai_signal_generator import AISignalGenerator


class TradingBot:
    """Automated trading bot with AI integration"""
    
    def __init__(self, model_path: str, config_path: str = "config.json"):
        """
        Initialize trading bot
        
        Args:
            model_path: Path to trained ML model
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize components
        self.mt5 = MT5Bridge(
            symbol=self.config['symbol'],
            magic_number=self.config['magic_number']
        )
        self.engineer = FeatureEngineer()
        self.signal_generator = AISignalGenerator(model_path)
        
        # Setup LLM if configured
        if self.config.get('use_llm', False):
            llm_config = self.config.get('llm', {})
            provider = llm_config.get('provider', 'claude')
            api_key = llm_config.get('api_key')
            
            if api_key:
                if provider == 'claude':
                    self.signal_generator.setup_claude(api_key)
                elif provider == 'openai':
                    self.signal_generator.setup_openai(api_key)
                elif provider == 'gemini':
                    self.signal_generator.setup_gemini(api_key)
        
        # Trading state
        self.is_running = False
        self.daily_profit = 0.0
        self.daily_loss = 0.0
        self.trades_today = 0
        self.last_trade_time = None
        
        # Setup logging
        self._setup_logging()
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from JSON file"""
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        else:
            # Default configuration
            return {
                'symbol': 'XAUUSD',
                'magic_number': 20260117,
                'timeframe': 'M15',
                'lot_size': 0.01,
                'sl_points': 20,
                'tp_points': 40,
                'max_spread': 30,
                'confidence_threshold': 70,
                'daily_profit_target': 3.0,
                'daily_loss_limit': 2.0,
                'max_trades_per_day': 10,
                'min_trade_interval_minutes': 15,
                'use_llm': False,
                'llm': {
                    'provider': 'claude',
                    'api_key': None,
                    'call_interval_hours': 1
                },
                'trading_hours': {
                    'enabled': True,
                    'start_hour': 8,
                    'end_hour': 20
                }
            }
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_dir = Path('logs')
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"trading_bot_{datetime.now().strftime('%Y%m%d')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
    
    def connect(self) -> bool:
        """Connect to MT5"""
        return self.mt5.connect()
    
    def disconnect(self):
        """Disconnect from MT5"""
        self.mt5.disconnect()
    
    def check_trading_conditions(self) -> Tuple[bool, str]:
        """
        Check if trading conditions are met
        
        Returns:
            Tuple of (can_trade, reason)
        """
        # Check daily profit target
        if self.daily_profit >= self.config['daily_profit_target']:
            return False, f"Daily profit target reached: ${self.daily_profit:.2f}"
        
        # Check daily loss limit
        if self.daily_loss >= self.config['daily_loss_limit']:
            return False, f"Daily loss limit reached: ${self.daily_loss:.2f}"
        
        # Check max trades per day
        if self.trades_today >= self.config['max_trades_per_day']:
            return False, f"Max trades per day reached: {self.trades_today}"
        
        # Check minimum trade interval
        if self.last_trade_time:
            minutes_since_last = (datetime.now() - self.last_trade_time).total_seconds() / 60
            if minutes_since_last < self.config['min_trade_interval_minutes']:
                return False, f"Too soon since last trade ({minutes_since_last:.1f} min)"
        
        # Check trading hours
        if self.config['trading_hours']['enabled']:
            current_hour = datetime.now().hour
            start = self.config['trading_hours']['start_hour']
            end = self.config['trading_hours']['end_hour']
            
            if not (start <= current_hour < end):
                return False, f"Outside trading hours ({start}-{end})"
        
        # Check spread
        price_info = self.mt5.get_current_price()
        if price_info.get('spread', 999) > self.config['max_spread']:
            return False, f"Spread too high: {price_info['spread']:.1f} points"
        
        # Check for existing positions
        positions = self.mt5.get_open_positions()
        if len(positions) > 0:
            return False, f"Already have {len(positions)} open position(s)"
        
        return True, "OK"
    
    def update_daily_stats(self):
        """Update daily profit/loss statistics"""
        account = self.mt5.get_account_info()
        
        # Simple approach: track account profit
        # In production, you'd want more sophisticated tracking
        current_profit = account.get('profit', 0.0)
        
        if current_profit > 0:
            self.daily_profit = current_profit
        else:
            self.daily_loss = abs(current_profit)
    
    def execute_trade(self, signal: Dict) -> bool:
        """
        Execute trade based on signal
        
        Args:
            signal: Trading signal dictionary
            
        Returns:
            True if trade executed successfully
        """
        if signal['action'] == 'HOLD' or signal['recommendation'] == 'NO_TRADE':
            return False
        
        # Get current price
        price_info = self.mt5.get_current_price()
        
        # Calculate SL and TP
        point = 0.01  # XAU/USD point size
        
        if signal['action'] == 'BUY':
            sl = price_info['ask'] - (self.config['sl_points'] * point)
            tp = price_info['ask'] + (self.config['tp_points'] * point)
        else:  # SELL
            sl = price_info['bid'] + (self.config['sl_points'] * point)
            tp = price_info['bid'] - (self.config['tp_points'] * point)
        
        # Send order
        result = self.mt5.send_market_order(
            order_type=signal['action'],
            volume=self.config['lot_size'],
            sl=sl,
            tp=tp,
            comment=f"AI_{signal['final_confidence']:.0f}%"
        )
        
        if result['success']:
            self.logger.info(f"Trade executed: {signal['action']} @ {result['price']}, "
                           f"SL: {sl:.2f}, TP: {tp:.2f}, Confidence: {signal['final_confidence']:.1f}%")
            self.last_trade_time = datetime.now()
            self.trades_today += 1
            return True
        else:
            self.logger.error(f"Trade failed: {result.get('error')}")
            return False
    
    def trading_loop(self):
        """Main trading loop"""
        self.logger.info("Starting trading bot...")
        self.is_running = True
        
        bars_count = 500  # Number of bars for feature calculation
        check_interval = 60  # Check every 60 seconds
        
        while self.is_running:
            try:
                # Update daily stats
                self.update_daily_stats()
                
                # Check trading conditions
                can_trade, reason = self.check_trading_conditions()
                
                if not can_trade:
                    self.logger.debug(f"Cannot trade: {reason}")
                    time.sleep(check_interval)
                    continue
                
                # Get recent data from MT5
                df = self.mt5.get_historical_data(
                    timeframe=self.config['timeframe'],
                    bars=bars_count
                )
                
                if df.empty:
                    self.logger.warning("Failed to get historical data")
                    time.sleep(check_interval)
                    continue
                
                # Generate features
                df = self.engineer.add_all_features(df)
                
                if len(df) < 100:  # Need enough data after indicators
                    self.logger.warning("Not enough data after feature engineering")
                    time.sleep(check_interval)
                    continue
                
                # Get latest features
                latest_features = df.iloc[-1].drop(['open', 'high', 'low', 'close', 'volume']).values
                
                # Generate signal
                signal = self.signal_generator.generate_combined_signal(
                    df=df,
                    features=latest_features,
                    use_llm=self.config['use_llm'],
                    llm_provider=self.config['llm']['provider']
                )
                
                self.logger.info(f"Signal: {signal['action']}, "
                               f"ML: {signal['ml_confidence']:.1f}%, "
                               f"Final: {signal['final_confidence']:.1f}%, "
                               f"Rec: {signal['recommendation']}")
                
                # Execute trade if signal is strong enough
                if signal['final_confidence'] >= self.config['confidence_threshold']:
                    self.execute_trade(signal)
                
                # Wait before next check
                time.sleep(check_interval)
                
            except KeyboardInterrupt:
                self.logger.info("Stopping trading bot (keyboard interrupt)...")
                self.is_running = False
                break
                
            except Exception as e:
                self.logger.error(f"Error in trading loop: {e}", exc_info=True)
                time.sleep(check_interval)
        
        self.logger.info("Trading bot stopped")
    
    def start(self):
        """Start the trading bot"""
        if not self.connect():
            self.logger.error("Failed to connect to MT5")
            return
        
        try:
            self.trading_loop()
        finally:
            self.disconnect()


def main():
    """Run the trading bot"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python trading_bot.py <model_path> [config_path]")
        print("Example: python trading_bot.py models/xgboost_20260116_120000.joblib")
        return
    
    model_path = sys.argv[1]
    config_path = sys.argv[2] if len(sys.argv) > 2 else "config.json"
    
    if not Path(model_path).exists():
        print(f"Model file not found: {model_path}")
        return
    
    bot = TradingBot(model_path, config_path)
    bot.start()


if __name__ == "__main__":
    main()
