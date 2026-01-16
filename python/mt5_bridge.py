"""
MT5 Integration Module
Bridge between Python ML models and MetaTrader 5
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, List
import json
from pathlib import Path
import time
import warnings
warnings.filterwarnings('ignore')


class MT5Bridge:
    """Interface between Python and MetaTrader 5"""
    
    def __init__(self, symbol: str = "XAUUSD", magic_number: int = 20260117):
        """
        Initialize MT5 connection
        
        Args:
            symbol: Trading symbol
            magic_number: Magic number for position identification
        """
        self.symbol = symbol
        self.magic_number = magic_number
        self.connected = False
        
    def connect(self, login: Optional[int] = None, password: Optional[str] = None,
                server: Optional[str] = None) -> bool:
        """
        Connect to MT5 terminal
        
        Args:
            login: Account login (optional if already logged in)
            password: Account password (optional)
            server: Broker server (optional)
            
        Returns:
            True if connected successfully
        """
        if not mt5.initialize():
            print(f"MT5 initialization failed, error: {mt5.last_error()}")
            return False
        
        if login and password and server:
            if not mt5.login(login, password, server):
                print(f"MT5 login failed, error: {mt5.last_error()}")
                mt5.shutdown()
                return False
        
        self.connected = True
        
        # Get account info
        account_info = mt5.account_info()
        if account_info:
            print(f"Connected to MT5")
            print(f"  Account: {account_info.login}")
            print(f"  Server: {account_info.server}")
            print(f"  Balance: ${account_info.balance:.2f}")
            print(f"  Equity: ${account_info.equity:.2f}")
            print(f"  Leverage: 1:{account_info.leverage}")
        
        # Check symbol
        symbol_info = mt5.symbol_info(self.symbol)
        if symbol_info is None:
            print(f"Symbol {self.symbol} not found")
            return False
        
        if not symbol_info.visible:
            if not mt5.symbol_select(self.symbol, True):
                print(f"Failed to select {self.symbol}")
                return False
        
        print(f"Symbol {self.symbol} is ready for trading")
        
        return True
    
    def disconnect(self):
        """Disconnect from MT5"""
        if self.connected:
            mt5.shutdown()
            self.connected = False
            print("Disconnected from MT5")
    
    def get_historical_data(self, timeframe: str = 'M15', bars: int = 1000) -> pd.DataFrame:
        """
        Get historical OHLCV data from MT5
        
        Args:
            timeframe: MT5 timeframe (M1, M5, M15, M30, H1, H4, D1)
            bars: Number of bars to retrieve
            
        Returns:
            DataFrame with OHLCV data
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        # Map timeframe strings to MT5 constants
        timeframe_map = {
            'M1': mt5.TIMEFRAME_M1,
            'M5': mt5.TIMEFRAME_M5,
            'M15': mt5.TIMEFRAME_M15,
            'M30': mt5.TIMEFRAME_M30,
            'H1': mt5.TIMEFRAME_H1,
            'H4': mt5.TIMEFRAME_H4,
            'D1': mt5.TIMEFRAME_D1
        }
        
        mt5_timeframe = timeframe_map.get(timeframe, mt5.TIMEFRAME_M15)
        
        # Get rates
        rates = mt5.copy_rates_from_pos(self.symbol, mt5_timeframe, 0, bars)
        
        if rates is None or len(rates) == 0:
            print(f"Failed to get rates, error: {mt5.last_error()}")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.rename(columns={'time': 'timestamp', 'tick_volume': 'volume'})
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        df = df.set_index('timestamp')
        
        return df
    
    def get_current_price(self) -> Dict[str, float]:
        """
        Get current bid/ask prices
        
        Returns:
            Dictionary with bid, ask, spread
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        tick = mt5.symbol_info_tick(self.symbol)
        
        if tick is None:
            return {}
        
        point = mt5.symbol_info(self.symbol).point
        spread = (tick.ask - tick.bid) / point
        
        return {
            'bid': tick.bid,
            'ask': tick.ask,
            'spread': spread,
            'time': datetime.fromtimestamp(tick.time)
        }
    
    def send_market_order(self, order_type: str, volume: float, 
                         sl: Optional[float] = None, tp: Optional[float] = None,
                         comment: str = "Python ML") -> Dict:
        """
        Send market order
        
        Args:
            order_type: 'BUY' or 'SELL'
            volume: Lot size
            sl: Stop loss price (optional)
            tp: Take profit price (optional)
            comment: Order comment
            
        Returns:
            Dictionary with order result
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        # Get symbol info
        symbol_info = mt5.symbol_info(self.symbol)
        if symbol_info is None:
            return {'success': False, 'error': 'Symbol not found'}
        
        # Get current price
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            return {'success': False, 'error': 'Failed to get tick'}
        
        # Prepare order
        if order_type.upper() == 'BUY':
            trade_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
        else:
            trade_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        
        # Normalize volume
        volume_min = symbol_info.volume_min
        volume_max = symbol_info.volume_max
        volume_step = symbol_info.volume_step
        
        volume = max(volume, volume_min)
        volume = min(volume, volume_max)
        volume = round(volume / volume_step) * volume_step
        
        # Build request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": volume,
            "type": trade_type,
            "price": price,
            "deviation": 10,
            "magic": self.magic_number,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }
        
        if sl is not None:
            request["sl"] = sl
        if tp is not None:
            request["tp"] = tp
        
        # Send order
        result = mt5.order_send(request)
        
        if result is None:
            return {'success': False, 'error': 'Order send failed'}
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return {
                'success': False,
                'error': f"Order failed: {result.retcode}",
                'comment': result.comment
            }
        
        return {
            'success': True,
            'ticket': result.order,
            'volume': result.volume,
            'price': result.price,
            'type': order_type
        }
    
    def get_open_positions(self) -> List[Dict]:
        """
        Get all open positions for this symbol and magic number
        
        Returns:
            List of position dictionaries
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        positions = mt5.positions_get(symbol=self.symbol)
        
        if positions is None:
            return []
        
        position_list = []
        for pos in positions:
            if pos.magic == self.magic_number:
                position_list.append({
                    'ticket': pos.ticket,
                    'type': 'BUY' if pos.type == mt5.ORDER_TYPE_BUY else 'SELL',
                    'volume': pos.volume,
                    'open_price': pos.price_open,
                    'current_price': pos.price_current,
                    'sl': pos.sl,
                    'tp': pos.tp,
                    'profit': pos.profit,
                    'open_time': datetime.fromtimestamp(pos.time)
                })
        
        return position_list
    
    def close_position(self, ticket: int) -> Dict:
        """
        Close a position by ticket
        
        Args:
            ticket: Position ticket
            
        Returns:
            Dictionary with result
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        # Get position
        position = mt5.positions_get(ticket=ticket)
        if position is None or len(position) == 0:
            return {'success': False, 'error': 'Position not found'}
        
        position = position[0]
        
        # Determine close type
        if position.type == mt5.ORDER_TYPE_BUY:
            trade_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(self.symbol).bid
        else:
            trade_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(self.symbol).ask
        
        # Build close request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": trade_type,
            "position": ticket,
            "price": price,
            "deviation": 10,
            "magic": self.magic_number,
            "comment": "Python close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }
        
        result = mt5.order_send(request)
        
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            return {'success': False, 'error': 'Failed to close position'}
        
        return {'success': True, 'ticket': ticket, 'profit': position.profit}
    
    def modify_position(self, ticket: int, sl: Optional[float] = None, 
                       tp: Optional[float] = None) -> Dict:
        """
        Modify position SL/TP
        
        Args:
            ticket: Position ticket
            sl: New stop loss (optional)
            tp: New take profit (optional)
            
        Returns:
            Dictionary with result
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": self.symbol,
            "position": ticket,
        }
        
        if sl is not None:
            request["sl"] = sl
        if tp is not None:
            request["tp"] = tp
        
        result = mt5.order_send(request)
        
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            return {'success': False, 'error': 'Failed to modify position'}
        
        return {'success': True, 'ticket': ticket}
    
    def get_account_info(self) -> Dict:
        """
        Get account information
        
        Returns:
            Dictionary with account details
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5")
        
        account_info = mt5.account_info()
        
        if account_info is None:
            return {}
        
        return {
            'balance': account_info.balance,
            'equity': account_info.equity,
            'profit': account_info.profit,
            'margin': account_info.margin,
            'margin_free': account_info.margin_free,
            'margin_level': account_info.margin_level if account_info.margin > 0 else 0,
            'leverage': account_info.leverage
        }


def main():
    """Example usage"""
    bridge = MT5Bridge()
    
    # Connect to MT5
    if not bridge.connect():
        print("Failed to connect to MT5")
        return
    
    try:
        # Get account info
        account = bridge.get_account_info()
        print(f"\nAccount Info:")
        for key, value in account.items():
            print(f"  {key}: {value}")
        
        # Get current price
        price = bridge.get_current_price()
        print(f"\nCurrent Price:")
        print(f"  Bid: {price['bid']}")
        print(f"  Ask: {price['ask']}")
        print(f"  Spread: {price['spread']:.1f} points")
        
        # Get historical data
        df = bridge.get_historical_data('M15', bars=100)
        print(f"\nHistorical Data:")
        print(df.tail())
        
        # Get open positions
        positions = bridge.get_open_positions()
        print(f"\nOpen Positions: {len(positions)}")
        for pos in positions:
            print(f"  {pos['type']} {pos['volume']} lots @ {pos['open_price']}, Profit: ${pos['profit']:.2f}")
    
    finally:
        # Disconnect
        bridge.disconnect()


if __name__ == "__main__":
    main()
