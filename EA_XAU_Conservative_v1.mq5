//+------------------------------------------------------------------+
//|                                      EA_XAU_Conservative_v1.mq5   |
//|                                  Conservative XAU/USD Scalper EA |
//|                         Designed for $30 minimum account balance |
//+------------------------------------------------------------------+
#property copyright "EA Dev Project"
#property version   "1.00"
#property strict

//--- Input Parameters
input group "=== Trading Hours ==="
input int      InpStartHour = 8;              // Start Hour (Server Time)
input int      InpEndHour = 20;               // End Hour (Server Time)
input bool     InpTradeMonday = true;         // Trade on Monday
input bool     InpTradeTuesday = true;        // Trade on Tuesday
input bool     InpTradeWednesday = true;      // Trade on Wednesday
input bool     InpTradeThursday = true;       // Trade on Thursday
input bool     InpTradeFriday = true;         // Trade on Friday

input group "=== Risk Management ==="
input double   InpFixedLots = 0.01;           // Fixed Lot Size
input double   InpStopLossPoints = 20;        // Stop Loss (Points)
input double   InpTakeProfitPoints = 40;      // Take Profit (Points)
input double   InpBreakevenPoints = 15;       // Breakeven Trigger (Points)
input double   InpBreakevenOffset = 2;        // Breakeven Offset (Points)
input double   InpMaxSpread = 30;             // Max Spread (Points)
input double   InpDailyProfitTarget = 3.0;    // Daily Profit Target ($)
input double   InpDailyLossLimit = 2.0;       // Daily Loss Limit ($)

input group "=== Strategy Parameters ==="
input int      InpRSIPeriod = 14;             // RSI Period
input double   InpRSIOversold = 30;           // RSI Oversold Level
input double   InpRSIOverbought = 70;         // RSI Overbought Level
input int      InpEMAFast = 8;                // Fast EMA Period
input int      InpEMASlow = 21;               // Slow EMA Period
input int      InpATRPeriod = 14;             // ATR Period
input double   InpATRMultiplier = 1.5;        // ATR Volatility Filter

input group "=== EA Settings ==="
input int      InpMagicNumber = 20260116;     // Magic Number
input string   InpTradeComment = "XAU_Cons";  // Trade Comment
input int      InpSlippage = 10;              // Max Slippage (Points)

//--- Global Variables
int handleRSI, handleEMAFast, handleEMASlow, handleATR;
double dailyProfit = 0.0;
double dailyLoss = 0.0;
int currentDay = 0;
datetime lastBarTime = 0;

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   //--- Validate inputs
   if(InpFixedLots < 0.01)
   {
      Print("Error: Lot size must be at least 0.01");
      return INIT_PARAMETERS_INCORRECT;
   }
   
   if(InpStopLossPoints < 10 || InpStopLossPoints > 100)
   {
      Print("Error: Stop Loss must be between 10-100 points for $30 account");
      return INIT_PARAMETERS_INCORRECT;
   }
   
   //--- Create indicator handles
   handleRSI = iRSI(_Symbol, PERIOD_CURRENT, InpRSIPeriod, PRICE_CLOSE);
   handleEMAFast = iMA(_Symbol, PERIOD_CURRENT, InpEMAFast, 0, MODE_EMA, PRICE_CLOSE);
   handleEMASlow = iMA(_Symbol, PERIOD_CURRENT, InpEMASlow, 0, MODE_EMA, PRICE_CLOSE);
   handleATR = iATR(_Symbol, PERIOD_CURRENT, InpATRPeriod);
   
   //--- Validate handles
   if(handleRSI == INVALID_HANDLE || handleEMAFast == INVALID_HANDLE || 
      handleEMASlow == INVALID_HANDLE || handleATR == INVALID_HANDLE)
   {
      Print("Error: Failed to create indicator handles");
      return INIT_FAILED;
   }
   
   Print("EA_XAU_Conservative_v1 initialized successfully");
   Print("Account Balance: $", AccountInfoDouble(ACCOUNT_BALANCE));
   Print("Fixed Lot Size: ", InpFixedLots);
   Print("Stop Loss: ", InpStopLossPoints, " points");
   Print("Take Profit: ", InpTakeProfitPoints, " points");
   
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   //--- Release indicator handles
   if(handleRSI != INVALID_HANDLE) IndicatorRelease(handleRSI);
   if(handleEMAFast != INVALID_HANDLE) IndicatorRelease(handleEMAFast);
   if(handleEMASlow != INVALID_HANDLE) IndicatorRelease(handleEMASlow);
   if(handleATR != INVALID_HANDLE) IndicatorRelease(handleATR);
   
   Print("EA_XAU_Conservative_v1 deinitialized. Reason: ", reason);
}

//+------------------------------------------------------------------+
//| Expert tick function                                              |
//+------------------------------------------------------------------+
void OnTick()
{
   //--- Check for new bar
   datetime currentBarTime = iTime(_Symbol, PERIOD_CURRENT, 0);
   if(currentBarTime == lastBarTime)
      return;
   lastBarTime = currentBarTime;
   
   //--- Update daily statistics
   UpdateDailyStats();
   
   //--- Check daily profit/loss limits
   if(dailyProfit >= InpDailyProfitTarget)
   {
      Print("Daily profit target reached: $", dailyProfit);
      return;
   }
   
   if(dailyLoss >= InpDailyLossLimit)
   {
      Print("Daily loss limit reached: $", dailyLoss);
      return;
   }
   
   //--- Check trading hours and days
   if(!IsTradingAllowed())
      return;
   
   //--- Check spread
   if(!IsSpreadAcceptable())
      return;
   
   //--- Manage existing positions
   ManagePositions();
   
   //--- Check if we can open new position
   if(CountOpenPositions() > 0)
      return;
   
   //--- Get indicator values
   double rsi[], emaFast[], emaSlow[], atr[];
   ArraySetAsSeries(rsi, true);
   ArraySetAsSeries(emaFast, true);
   ArraySetAsSeries(emaSlow, true);
   ArraySetAsSeries(atr, true);
   
   if(CopyBuffer(handleRSI, 0, 0, 3, rsi) < 3) return;
   if(CopyBuffer(handleEMAFast, 0, 0, 3, emaFast) < 3) return;
   if(CopyBuffer(handleEMASlow, 0, 0, 3, emaSlow) < 3) return;
   if(CopyBuffer(handleATR, 0, 0, 2, atr) < 2) return;
   
   //--- Check volatility filter (avoid trading in extreme volatility)
   double currentATR = atr[0];
   double avgATR = (atr[0] + atr[1]) / 2.0;
   
   if(currentATR > avgATR * InpATRMultiplier)
   {
      Print("High volatility detected - skipping trade");
      return;
   }
   
   //--- Trading signals
   bool buySignal = false;
   bool sellSignal = false;
   
   //--- Buy signal: EMA crossover + RSI oversold
   if(emaFast[1] > emaSlow[1] && emaFast[2] <= emaSlow[2])  // EMA bullish cross
   {
      if(rsi[0] < InpRSIOverbought)  // RSI filter
      {
         buySignal = true;
      }
   }
   
   //--- Sell signal: EMA crossover + RSI overbought
   if(emaFast[1] < emaSlow[1] && emaFast[2] >= emaSlow[2])  // EMA bearish cross
   {
      if(rsi[0] > InpRSIOversold)  // RSI filter
      {
         sellSignal = true;
      }
   }
   
   //--- Execute trades
   if(buySignal)
   {
      OpenPosition(ORDER_TYPE_BUY);
   }
   else if(sellSignal)
   {
      OpenPosition(ORDER_TYPE_SELL);
   }
}

//+------------------------------------------------------------------+
//| Check if trading is allowed based on time and day                |
//+------------------------------------------------------------------+
bool IsTradingAllowed()
{
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);
   
   //--- Check day of week
   bool dayAllowed = false;
   switch(dt.day_of_week)
   {
      case 1: dayAllowed = InpTradeMonday; break;
      case 2: dayAllowed = InpTradeTuesday; break;
      case 3: dayAllowed = InpTradeWednesday; break;
      case 4: dayAllowed = InpTradeThursday; break;
      case 5: dayAllowed = InpTradeFriday; break;
      default: dayAllowed = false;
   }
   
   if(!dayAllowed)
      return false;
   
   //--- Check hour
   int currentHour = dt.hour;
   
   if(InpStartHour <= InpEndHour)
   {
      // Normal hours (e.g., 8-20)
      if(currentHour < InpStartHour || currentHour >= InpEndHour)
         return false;
   }
   else
   {
      // Overnight hours (e.g., 22-6)
      if(currentHour < InpStartHour && currentHour >= InpEndHour)
         return false;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Check if spread is acceptable                                     |
//+------------------------------------------------------------------+
bool IsSpreadAcceptable()
{
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   
   if(point == 0)
      return false;
   
   double spreadPoints = (ask - bid) / point;
   
   if(spreadPoints > InpMaxSpread)
   {
      Print("Spread too high: ", spreadPoints, " points");
      return false;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Count open positions for this EA                                 |
//+------------------------------------------------------------------+
int CountOpenPositions()
{
   int count = 0;
   
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      
      if(PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagicNumber)
      {
         count++;
      }
   }
   
   return count;
}

//+------------------------------------------------------------------+
//| Open a new position                                               |
//+------------------------------------------------------------------+
void OpenPosition(ENUM_ORDER_TYPE orderType)
{
   double price, sl, tp;
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   
   //--- Calculate price, SL, TP
   if(orderType == ORDER_TYPE_BUY)
   {
      price = ask;
      sl = NormalizeDouble(price - InpStopLossPoints * point, digits);
      tp = NormalizeDouble(price + InpTakeProfitPoints * point, digits);
   }
   else  // SELL
   {
      price = bid;
      sl = NormalizeDouble(price + InpStopLossPoints * point, digits);
      tp = NormalizeDouble(price - InpTakeProfitPoints * point, digits);
   }
   
   //--- Validate lot size
   double lotSize = InpFixedLots;
   double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   
   lotSize = MathMax(lotSize, minLot);
   lotSize = MathMin(lotSize, maxLot);
   lotSize = NormalizeDouble(lotSize, 2);
   
   //--- Prepare trade request
   MqlTradeRequest request = {};
   MqlTradeResult result = {};
   
   request.action = TRADE_ACTION_DEAL;
   request.symbol = _Symbol;
   request.volume = lotSize;
   request.type = orderType;
   request.price = price;
   request.sl = sl;
   request.tp = tp;
   request.deviation = InpSlippage;
   request.magic = InpMagicNumber;
   request.comment = InpTradeComment;
   request.type_filling = ORDER_FILLING_FOK;
   
   //--- Send order
   if(!OrderSend(request, result))
   {
      Print("OrderSend error: ", GetLastError());
      Print("Result code: ", result.retcode, " - ", result.comment);
      return;
   }
   
   if(result.retcode == TRADE_RETCODE_DONE || result.retcode == TRADE_RETCODE_PLACED)
   {
      Print("Position opened: ", orderType == ORDER_TYPE_BUY ? "BUY" : "SELL",
            " | Lot: ", lotSize, " | Price: ", price, " | SL: ", sl, " | TP: ", tp);
   }
   else
   {
      Print("Order failed: ", result.retcode, " - ", result.comment);
   }
}

//+------------------------------------------------------------------+
//| Manage existing positions (breakeven, trailing stop)             |
//+------------------------------------------------------------------+
void ManagePositions()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      
      if(PositionGetString(POSITION_SYMBOL) != _Symbol ||
         PositionGetInteger(POSITION_MAGIC) != InpMagicNumber)
         continue;
      
      //--- Get position details
      double positionOpenPrice = PositionGetDouble(POSITION_PRICE_OPEN);
      double positionSL = PositionGetDouble(POSITION_SL);
      double positionTP = PositionGetDouble(POSITION_TP);
      ENUM_POSITION_TYPE positionType = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
      
      double currentPrice;
      double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
      int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
      
      if(positionType == POSITION_TYPE_BUY)
      {
         currentPrice = SymbolInfoDouble(_Symbol, SYMBOL_BID);
         double profitPoints = (currentPrice - positionOpenPrice) / point;
         
         //--- Move to breakeven
         if(profitPoints >= InpBreakevenPoints && positionSL < positionOpenPrice)
         {
            double newSL = NormalizeDouble(positionOpenPrice + InpBreakevenOffset * point, digits);
            ModifyPosition(ticket, newSL, positionTP);
            Print("Position moved to breakeven: ", ticket);
         }
      }
      else  // SELL
      {
         currentPrice = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
         double profitPoints = (positionOpenPrice - currentPrice) / point;
         
         //--- Move to breakeven
         if(profitPoints >= InpBreakevenPoints && positionSL > positionOpenPrice)
         {
            double newSL = NormalizeDouble(positionOpenPrice - InpBreakevenOffset * point, digits);
            ModifyPosition(ticket, newSL, positionTP);
            Print("Position moved to breakeven: ", ticket);
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Modify position SL/TP                                             |
//+------------------------------------------------------------------+
bool ModifyPosition(ulong ticket, double sl, double tp)
{
   MqlTradeRequest request = {};
   MqlTradeResult result = {};
   
   request.action = TRADE_ACTION_SLTP;
   request.position = ticket;
   request.sl = sl;
   request.tp = tp;
   
   if(!OrderSend(request, result))
   {
      Print("Position modify error: ", GetLastError());
      return false;
   }
   
   if(result.retcode != TRADE_RETCODE_DONE)
   {
      Print("Position modify failed: ", result.retcode, " - ", result.comment);
      return false;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Update daily profit/loss statistics                               |
//+------------------------------------------------------------------+
void UpdateDailyStats()
{
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);
   
   //--- Reset on new day
   if(dt.day != currentDay)
   {
      currentDay = dt.day;
      dailyProfit = 0.0;
      dailyLoss = 0.0;
      Print("New trading day started: ", dt.year, ".", dt.mon, ".", dt.day);
   }
   
   //--- Calculate today's profit/loss
   double todayProfit = 0.0;
   double todayLoss = 0.0;
   
   if(HistorySelect(iTime(_Symbol, PERIOD_D1, 0), TimeCurrent()))
   {
      for(int i = 0; i < HistoryDealsTotal(); i++)
      {
         ulong ticket = HistoryDealGetTicket(i);
         if(ticket <= 0) continue;
         
         if(HistoryDealGetString(ticket, DEAL_SYMBOL) == _Symbol &&
            HistoryDealGetInteger(ticket, DEAL_MAGIC) == InpMagicNumber)
         {
            double profit = HistoryDealGetDouble(ticket, DEAL_PROFIT);
            
            if(profit > 0)
               todayProfit += profit;
            else if(profit < 0)
               todayLoss += MathAbs(profit);
         }
      }
   }
   
   dailyProfit = todayProfit;
   dailyLoss = todayLoss;
}

//+------------------------------------------------------------------+
