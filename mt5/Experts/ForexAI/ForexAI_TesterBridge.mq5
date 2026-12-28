// Deterministic MT5 Strategy Tester bridge proof of concept.
// Research/testing EA only. It has no Python socket, no model loading and no
// live-trading deployment purpose. Run only inside Strategy Tester.
#property strict
#property version   "1.11"
#property description "Forex-AI deterministic tester telemetry bridge"

#include <Trade/Trade.mqh>

input string InpRunId = "manual-run";
input string InpExpectedSymbol = "EURUSD@";
input double InpLots = 0.01;
input ulong InpMagic = 62026001;
input string InpExpectedServer = "WMMarkets-Demo";
input string InpExpectedCurrency = "USD";
input long InpExpectedLeverage = 100;
input double InpExpectedDeposit = 10000.0;
input bool InpRequireDemo = true;

CTrade trade;
int g_log = INVALID_HANDLE;
int g_deals_log = INVALID_HANDLE;
datetime g_last_bar = 0;
long g_step = 0;
long g_deals_count = 0;
long g_first_tick_time = 0;
long g_last_tick_time = 0;
double g_previous_equity = 0.0;
double g_initial_balance = 0.0;
string g_log_name = "";

int OnInit()
{
   if(!MQLInfoInteger(MQL_TESTER))
   {
      Print("ForexAI bridge is tester-only; refusing to run outside Strategy Tester.");
      return INIT_FAILED;
   }
   if(StringLen(InpRunId) < 1 || StringLen(InpRunId) > 80 ||
      StringFind(InpRunId, "..") >= 0 || StringFind(InpRunId, "/") >= 0 ||
      StringFind(InpRunId, "\\") >= 0)
   {
      Print("ForexAI: invalid InpRunId");
      return INIT_PARAMETERS_INCORRECT;
   }
   if(InpLots <= 0.0 || InpMagic == 0 || InpExpectedLeverage <= 0 || StringLen(InpExpectedSymbol) == 0 ||
      InpExpectedDeposit <= 0.0 || StringLen(InpExpectedServer) == 0)
      return INIT_PARAMETERS_INCORRECT;

   if(_Symbol != InpExpectedSymbol)
   {
      PrintFormat("ForexAI: exact symbol mismatch; expected=%s actual=%s", InpExpectedSymbol, _Symbol);
      return INIT_FAILED;
   }
   double volume_min = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double volume_max = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double volume_step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(volume_min <= 0.0 || volume_max < volume_min || volume_step <= 0.0 ||
      InpLots < volume_min - 1e-10 || InpLots > volume_max + 1e-10)
   {
      PrintFormat("ForexAI: requested lots %.8f outside symbol limits [%.8f, %.8f]",
                  InpLots, volume_min, volume_max);
      return INIT_PARAMETERS_INCORRECT;
   }
   double volume_steps = (InpLots - volume_min) / volume_step;
   if(MathAbs(volume_steps - MathRound(volume_steps)) > 1e-8)
   {
      PrintFormat("ForexAI: requested lots %.8f do not align with volume step %.8f from min %.8f",
                  InpLots, volume_step, volume_min);
      return INIT_PARAMETERS_INCORRECT;
   }

   string actual_server = AccountInfoString(ACCOUNT_SERVER);
   string actual_currency = AccountInfoString(ACCOUNT_CURRENCY);
   long actual_leverage = AccountInfoInteger(ACCOUNT_LEVERAGE);
   long actual_trade_mode = AccountInfoInteger(ACCOUNT_TRADE_MODE);
   double actual_balance = AccountInfoDouble(ACCOUNT_BALANCE);
   if(actual_server != InpExpectedServer)
   {
      PrintFormat("ForexAI: server mismatch; expected=%s actual=%s", InpExpectedServer, actual_server);
      return INIT_FAILED;
   }
   if(actual_currency != InpExpectedCurrency || actual_leverage != InpExpectedLeverage)
   {
      PrintFormat("ForexAI: currency/leverage mismatch; currency=%s leverage=%I64d",
                  actual_currency, actual_leverage);
      return INIT_FAILED;
   }
   if(InpRequireDemo && actual_trade_mode != ACCOUNT_TRADE_MODE_DEMO)
   {
      Print("ForexAI: refusing non-demo account in tester bridge.");
      return INIT_FAILED;
   }
   if(MathAbs(actual_balance - InpExpectedDeposit) > 0.01)
   {
      PrintFormat("ForexAI: tester deposit mismatch; expected=%.2f actual=%.2f",
                  InpExpectedDeposit, actual_balance);
      return INIT_FAILED;
   }

   FolderCreate("ForexAI");
   g_log_name = "ForexAI\\" + InpRunId + "_transitions.tsv";
   g_log = FileOpen(g_log_name, FILE_WRITE|FILE_CSV|FILE_ANSI, '\t');
   if(g_log == INVALID_HANDLE)
   {
      PrintFormat("ForexAI: cannot open telemetry file %s, error=%d", g_log_name, GetLastError());
      return INIT_FAILED;
   }
   FileWrite(g_log,
      "schema_version","run_id","episode_id","step_id","event_time_unix",
      "bid","ask","bar_open_unix","obs_close_return_1bar","obs_spread_fraction",
      "obs_position_state","obs_equity_return","action","position_type","position_volume",
      "balance","equity","reward_account","trade_retcode","deal_ticket");
   FileFlush(g_log);

   g_deals_log = FileOpen("ForexAI\\" + InpRunId + "_deals.tsv",
                          FILE_WRITE|FILE_CSV|FILE_ANSI, '\t');
   if(g_deals_log == INVALID_HANDLE)
   {
      PrintFormat("ForexAI: cannot open deal ledger, error=%d", GetLastError());
      FileClose(g_log);
      g_log = INVALID_HANDLE;
      return INIT_FAILED;
   }
   FileWrite(g_deals_log,
      "run_id","deal_ticket","order_ticket","position_id","symbol",
      "time_msc","deal_type","deal_entry","deal_reason","magic",
      "volume","price","commission","swap","profit","fee");
   FileFlush(g_deals_log);

   trade.SetExpertMagicNumber(InpMagic);
   trade.SetTypeFillingBySymbol(_Symbol);
   g_initial_balance = AccountInfoDouble(ACCOUNT_BALANCE);
   g_previous_equity = AccountInfoDouble(ACCOUNT_EQUITY);
   if(g_initial_balance <= 0.0)
      return INIT_FAILED;
   PrintFormat("ForexAI: tester bridge started; run_id=%s symbol=%s", InpRunId, _Symbol);
   return INIT_SUCCEEDED;
}

void OnTick()
{
   datetime bar_open = iTime(_Symbol, _Period, 0);
   if(bar_open <= 0 || bar_open == g_last_bar)
      return;
   g_last_bar = bar_open;

   // Both closes are completed bars; no future bar data is accessed.
   double close_1 = iClose(_Symbol, _Period, 1);
   double close_2 = iClose(_Symbol, _Period, 2);
   if(close_1 <= 0.0 || close_2 <= 0.0)
      return;

   MqlTick tick;
   if(!SymbolInfoTick(_Symbol, tick) || tick.bid <= 0.0 || tick.ask < tick.bid)
      return;

   if(g_first_tick_time == 0)
      g_first_tick_time = (long)tick.time;
   g_last_tick_time = (long)tick.time;

   // Causal pre-action observation: completed-bar return, current spread,
   // current position and current equity relative to initial balance.
   double mid = (tick.bid + tick.ask) * 0.5;
   double obs_close_return = close_1 / close_2 - 1.0;
   double obs_spread_fraction = (tick.ask - tick.bid) / mid;
   double equity_before = AccountInfoDouble(ACCOUNT_EQUITY);
   int obs_position_state = 0;
   if(PositionSelect(_Symbol))
   {
      long current_type = PositionGetInteger(POSITION_TYPE);
      if(current_type == POSITION_TYPE_BUY) obs_position_state = 1;
      else if(current_type == POSITION_TYPE_SELL) obs_position_state = -1;
   }
   double obs_equity_return = equity_before / g_initial_balance - 1.0;

   // Baseline policy: target long after a positive last-bar change; otherwise flat.
   // Actions: 0=hold/blocked, 1=target long, 3=target flat.
   int action = (close_1 > close_2 ? 1 : 3);
   int position_type = -1;
   double position_volume = 0.0;
   int retcode = 0;
   ulong deal_ticket = 0;

   bool has_position = PositionSelect(_Symbol);
   bool own_position = has_position &&
      (ulong)PositionGetInteger(POSITION_MAGIC) == InpMagic;

   if(has_position && !own_position)
   {
      action = 0; // Never modify a position not opened by this EA.
   }
   else if(action == 1 && !own_position)
   {
      bool sent = trade.Buy(InpLots, _Symbol, 0.0, 0.0, 0.0, "ForexAI tester baseline");
      retcode = (int)trade.ResultRetcode();
      deal_ticket = trade.ResultDeal();
      if(!sent)
         PrintFormat("ForexAI: Buy failed, retcode=%d", retcode);
   }
   else if(action == 3 && own_position)
   {
      bool sent = trade.PositionClose(_Symbol);
      retcode = (int)trade.ResultRetcode();
      deal_ticket = trade.ResultDeal();
      if(!sent)
         PrintFormat("ForexAI: close failed, retcode=%d", retcode);
   }

   if(PositionSelect(_Symbol) &&
      (ulong)PositionGetInteger(POSITION_MAGIC) == InpMagic)
   {
      position_type = (int)PositionGetInteger(POSITION_TYPE);
      position_volume = PositionGetDouble(POSITION_VOLUME);
   }

   double balance = AccountInfoDouble(ACCOUNT_BALANCE);
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   double reward = equity - g_previous_equity;
   g_previous_equity = equity;

   FileWrite(g_log,
      1, InpRunId, 0, g_step, (long)tick.time,
      DoubleToString(tick.bid, _Digits), DoubleToString(tick.ask, _Digits),
      (long)bar_open, DoubleToString(obs_close_return, 10),
      DoubleToString(obs_spread_fraction, 10), obs_position_state,
      DoubleToString(obs_equity_return, 10), action, position_type,
      DoubleToString(position_volume, 8), DoubleToString(balance, 2),
      DoubleToString(equity, 2), DoubleToString(reward, 8),
      retcode, (long)deal_ticket);
   FileFlush(g_log);
   g_step++;
}

void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest &request,
                        const MqlTradeResult &result)
{
   if(trans.type != TRADE_TRANSACTION_DEAL_ADD || trans.deal == 0)
      return;
   if(g_deals_log == INVALID_HANDLE)
      return;
   if(!HistoryDealSelect(trans.deal))
   {
      PrintFormat("ForexAI: cannot select deal %I64u, error=%d", trans.deal, GetLastError());
      return;
   }

   long magic = HistoryDealGetInteger(trans.deal, DEAL_MAGIC);
   string symbol = HistoryDealGetString(trans.deal, DEAL_SYMBOL);
   if((ulong)magic != InpMagic || symbol != _Symbol)
      return;

   FileWrite(g_deals_log,
      InpRunId,
      (long)trans.deal,
      HistoryDealGetInteger(trans.deal, DEAL_ORDER),
      HistoryDealGetInteger(trans.deal, DEAL_POSITION_ID),
      symbol,
      HistoryDealGetInteger(trans.deal, DEAL_TIME_MSC),
      HistoryDealGetInteger(trans.deal, DEAL_TYPE),
      HistoryDealGetInteger(trans.deal, DEAL_ENTRY),
      HistoryDealGetInteger(trans.deal, DEAL_REASON),
      magic,
      DoubleToString(HistoryDealGetDouble(trans.deal, DEAL_VOLUME), 8),
      DoubleToString(HistoryDealGetDouble(trans.deal, DEAL_PRICE), _Digits),
      DoubleToString(HistoryDealGetDouble(trans.deal, DEAL_COMMISSION), 8),
      DoubleToString(HistoryDealGetDouble(trans.deal, DEAL_SWAP), 8),
      DoubleToString(HistoryDealGetDouble(trans.deal, DEAL_PROFIT), 8),
      DoubleToString(HistoryDealGetDouble(trans.deal, DEAL_FEE), 8));
   FileFlush(g_deals_log);
   g_deals_count++;
}

double OnTester()
{
   double tester_profit = TesterStatistics(STAT_PROFIT);
   double tester_deals = TesterStatistics(STAT_DEALS);
   int marker = FileOpen("ForexAI\\" + InpRunId + "_completion.json",
                         FILE_WRITE|FILE_TXT|FILE_ANSI);
   if(marker == INVALID_HANDLE)
   {
      PrintFormat("ForexAI: cannot write completion marker, error=%d", GetLastError());
   }
   else
   {
      string payload = StringFormat(
         "{\"schema_version\":1,\"status\":\"tester_completed\","
         "\"run_id\":\"%s\",\"symbol\":\"%s\","
         "\"server\":\"%s\",\"currency\":\"%s\",\"leverage\":%I64d,"
         "\"trade_mode\":%I64d,\"initial_deposit\":%.2f,"
         "\"period_seconds\":%d,\"steps\":%I64d,"
         "\"deals_logged\":%I64d,\"tester_deals\":%.0f,\"first_tick_time\":%I64d,"
         "\"last_tick_time\":%I64d,\"tester_profit\":%.10f}",
         InpRunId, _Symbol, AccountInfoString(ACCOUNT_SERVER),
         AccountInfoString(ACCOUNT_CURRENCY), AccountInfoInteger(ACCOUNT_LEVERAGE),
         AccountInfoInteger(ACCOUNT_TRADE_MODE), TesterStatistics(STAT_INITIAL_DEPOSIT),
         PeriodSeconds(_Period), g_step, g_deals_count, tester_deals,
         g_first_tick_time, g_last_tick_time, tester_profit);
      FileWriteString(marker, payload);
      FileFlush(marker);
      FileClose(marker);
   }
   return tester_profit;
}

void OnDeinit(const int reason)
{
   if(g_deals_log != INVALID_HANDLE)
   {
      FileFlush(g_deals_log);
      FileClose(g_deals_log);
      g_deals_log = INVALID_HANDLE;
   }
   if(g_log != INVALID_HANDLE)
   {
      FileFlush(g_log);
      FileClose(g_log);
      g_log = INVALID_HANDLE;
   }
   PrintFormat("ForexAI: tester bridge stopped; run_id=%s steps=%I64d deals=%I64d reason=%d",
               InpRunId, g_step, g_deals_count, reason);
}
