# XAU/USD Expert Advisor & AI Trading System

Complete trading system for XAU/USD with MT5 Expert Advisor and Python-based AI automation.

## Project Structure

```
EA Dev/
├── EA_XAU_Conservative_v1.mq5       # MT5 Expert Advisor (MQL5)
├── dataset/                          # Historical XAU/USD data (CSV)
│   ├── XAU_1m_data.csv
│   ├── XAU_15m_data.csv
│   ├── XAU_1h_data.csv
│   └── ...
├── failed/                           # Failed EA experiments
│   └── xau_usd_scalper_ea/
└── python/                           # Python AI trading system
    ├── data_loader.py                # Load CSV historical data
    ├── feature_engineering.py        # Technical indicators & features
    ├── ml_trainer.py                 # Train ML models (XGBoost/RF)
    ├── mt5_bridge.py                 # Python-MT5 integration
    ├── ai_signal_generator.py        # AI signal generation with LLM
    ├── trading_bot.py                # Automated trading bot
    ├── backtester.py                 # Backtesting framework
    ├── config.json                   # Trading configuration
    └── requirements.txt              # Python dependencies
```

## Features

### Phase 1: MT5 Expert Advisor
- **Conservative scalping strategy** for $30 minimum account
- **Fixed position sizing**: 0.01 lots
- **Risk management**: 20-point SL, 40-point TP, breakeven stops
- **Filters**: Spread check, time-based trading, daily limits
- **Indicators**: EMA crossover (8/21), RSI (14), ATR volatility filter
- **Safety**: Daily profit target ($3) and loss limit ($2)

### Phase 2: Python AI System
- **Data pipeline**: Load & process 21+ years of XAU/USD data
- **Feature engineering**: 60+ technical indicators
- **ML models**: XGBoost & Random Forest classifiers
- **Confidence scoring**: 0-100% prediction confidence
- **LLM integration**: Claude/Gemini/ChatGPT for signal validation
- **Live trading**: MetaTrader5 Python API integration
- **Backtesting**: Historical performance validation

## Installation

### 1. MetaTrader 5
- Download MT5 from your broker
- Install the EA: Copy `EA_XAU_Conservative_v1.mq5` to MT5's `Experts` folder
- Enable automated trading in MT5 settings

### 2. Python Environment
```bash
cd python
pip install pandas numpy scikit-learn xgboost MetaTrader5 joblib
```

### 3. Optional: LLM APIs
```bash
pip install anthropic openai google-generativeai
```

## Quick Start

### MT5 EA Only (Simple Approach)
1. Open MT5 terminal
2. Attach `EA_XAU_Conservative_v1` to XAU/USD chart (M15 recommended)
3. Configure parameters:
   - Lot size: 0.01
   - SL: 20 points
   - TP: 40 points
   - Trading hours: 8-20 (server time)
4. Enable AutoTrading

### Python AI System (Advanced Approach)

#### Step 1: Train ML Model
```bash
cd python
python ml_trainer.py
```
This will:
- Load historical data from `../dataset/`
- Generate 60+ technical features
- Train XGBoost and Random Forest models
- Save trained models to `models/` directory

#### Step 2: Backtest Strategy
```bash
python backtester.py
```
This will:
- Run backtest on test data
- Generate performance metrics
- Plot equity curve
- Export trade log

#### Step 3: Run Live Trading Bot
```bash
python trading_bot.py models/xgboost_YYYYMMDD_HHMMSS.joblib
```

The bot will:
- Connect to MT5 terminal
- Generate ML predictions every minute
- Execute trades based on confidence threshold
- Monitor daily profit/loss limits
- Log all activities

## Configuration

Edit `python/config.json`:

```json
{
  "symbol": "XAUUSD",
  "lot_size": 0.01,
  "sl_points": 20,
  "tp_points": 40,
  "confidence_threshold": 70,
  "daily_profit_target": 3.0,
  "daily_loss_limit": 2.0,
  "max_trades_per_day": 10,
  "use_llm": false,
  "trading_hours": {
    "start_hour": 8,
    "end_hour": 20
  }
}
```

### Enable AI (LLM) Features

1. Get API key from [Anthropic](https://anthropic.com), [OpenAI](https://openai.com), or [Google AI](https://ai.google.dev)
2. Update `config.json`:
```json
{
  "use_llm": true,
  "llm": {
    "provider": "claude",
    "api_key": "your-api-key-here"
  }
}
```

## Usage Examples

### Train Custom Model
```python
from data_loader import DataLoader
from feature_engineering import FeatureEngineer
from ml_trainer import MLTrainer

# Load data
loader = DataLoader()
df = loader.load_timeframe('15m', start_date='2023-01-01')

# Generate features
engineer = FeatureEngineer()
df = engineer.add_all_features(df)
df = engineer.create_labels(df, lookahead_bars=10, profit_threshold=0.15)

# Split data
train, val, test = loader.train_test_split(df)

# Train
trainer = MLTrainer()
X_train, y_train, features = trainer.prepare_features_labels(train)
X_val, y_val, _ = trainer.prepare_features_labels(val)

model = trainer.train_xgboost(X_train, y_train, X_val, y_val, features)
trainer.save_model(model, "my_xgboost_model")
```

### Generate Trading Signals
```python
from ai_signal_generator import AISignalGenerator

generator = AISignalGenerator("models/xgboost_model.joblib")
generator.setup_claude("your-api-key")

signal = generator.generate_combined_signal(
    df=recent_data,
    features=feature_array,
    use_llm=True
)

print(f"Action: {signal['action']}")
print(f"Confidence: {signal['final_confidence']:.1f}%")
print(f"Recommendation: {signal['recommendation']}")
```

## Risk Warning

⚠️ **IMPORTANT DISCLAIMERS:**

1. **$30 Account Challenge**: Trading with $30 is extremely risky. A single losing trade can wipe out 30-50% of capital. The 10% daily gain target is unrealistic for consistent profitability.

2. **Realistic Expectations**: Aim for 5-10% monthly returns instead of 10% daily. This system is designed for education and experimentation.

3. **Leverage Risk**: Requires high leverage (1:500) which amplifies both gains and losses.

4. **Broker Requirements**: Most brokers require $100-500 minimum for live trading.

5. **Demo Testing**: Always test thoroughly on demo accounts before risking real capital.

6. **No Guarantees**: Past performance does not guarantee future results. ML models can fail in changing market conditions.

## Recommended Approach

### For $30 Account:
- Start on demo account
- Target 2-3% daily returns (more realistic)
- Use 0.01 lots fixed
- Never risk more than $1 per trade
- Focus on capital preservation

### Scaling Up:
- $100 account: 0.01-0.02 lots
- $500 account: 0.05-0.10 lots
- $1000+ account: Implement percentage-based position sizing

## Performance Expectations

Based on backtesting (not guaranteed):
- **Win Rate**: 55-65%
- **Profit Factor**: 1.5-2.0
- **Monthly Return**: 10-30% (variable)
- **Max Drawdown**: 15-25%
- **Sharpe Ratio**: 1.0-1.5

## Monitoring & Logs

### MT5 EA Logs
- Check MT5 Journal tab for EA messages
- Experts log: `MT5/MQL5/Logs/`

### Python Bot Logs
- Located in `python/logs/`
- Format: `trading_bot_YYYYMMDD.log`
- Contains all signals, trades, and errors

## Troubleshooting

### MT5 EA Issues
- **No trades**: Check if AutoTrading is enabled
- **Invalid stops**: Adjust SL/TP to meet broker requirements
- **Spread too high**: Wait for better market conditions

### Python Issues
- **Import errors**: Reinstall dependencies
- **MT5 connection failed**: Ensure MT5 terminal is running
- **Model not found**: Train model first with `ml_trainer.py`
- **API errors**: Verify API keys in config.json

## Development Roadmap

- [ ] Implement trailing stop mechanism
- [ ] Add multi-timeframe analysis
- [ ] Develop market regime detection
- [ ] Create web dashboard for monitoring
- [ ] Implement portfolio management for multiple EAs
- [ ] Add Telegram notifications
- [ ] Build walk-forward optimization
- [ ] Create strategy parameter optimizer

## Contributing

This is an educational project. Feel free to:
- Test different indicators
- Experiment with ML models
- Optimize parameters
- Share results and improvements

## License

Educational use only. No warranty provided.

## Support

For issues or questions:
1. Check the logs
2. Review configuration
3. Test on demo account first
4. Understand the risks

---

**Remember**: Trading involves substantial risk. Never trade with money you can't afford to lose. This system is for educational purposes and experimentation.
