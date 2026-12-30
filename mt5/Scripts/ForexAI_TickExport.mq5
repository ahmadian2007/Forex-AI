//+------------------------------------------------------------------+
//| ForexAI_TickExport.mq5                                           |
//| Read-only historical tick export for Forex-AI research.           |
//+------------------------------------------------------------------+
#property strict
#property script_show_inputs
#property version   "1.00"
#property description "Exports historical MT5 ticks to CSV; does not trade."

input string   InpSymbol       = "EURUSD@";
input datetime InpFromDate     = D'2024.01.01 00:00';
input datetime InpToDate       = D'2024.02.01 00:00'; // exclusive
input string   InpFileName     = "ForexAI_EURUSD_at_ticks.csv";
input int      InpChunkDays    = 1;

void OnStart()
{
   if(InpSymbol == "" || InpFileName == "" || InpChunkDays < 1)
   {
      Print("Forex-AI export: invalid input.");
      return;
   }
   if(InpToDate <= InpFromDate)
   {
      Print("Forex-AI export: end date must be later than start date.");
      return;
   }
   if(!SymbolSelect(InpSymbol, true))
   {
      PrintFormat("Forex-AI export: cannot select exact symbol '%s' (error %d).",
                  InpSymbol, GetLastError());
      return;
   }
   if(FileIsExist(InpFileName))
   {
      PrintFormat("Forex-AI export: refusing to overwrite %s. Choose a new filename.",
                  InpFileName);
      return;
   }

   int file = FileOpen(InpFileName, FILE_WRITE|FILE_CSV|FILE_ANSI, ',');
   if(file == INVALID_HANDLE)
   {
      PrintFormat("Forex-AI export: FileOpen failed (error %d).", GetLastError());
      return;
   }

   FileWrite(file, "time_msc", "bid", "ask", "last", "volume", "volume_real", "flags");
   long total = 0;
   int days_with_data = 0;
   long from_msc = (long)InpFromDate * 1000;
   long end_msc_exclusive = (long)InpToDate * 1000;
   long chunk_msc = (long)InpChunkDays * 86400000;

   while(from_msc < end_msc_exclusive && !IsStopped())
   {
      long to_msc = from_msc + chunk_msc - 1;
      if(to_msc >= end_msc_exclusive)
         to_msc = end_msc_exclusive - 1;

      MqlTick ticks[];
      ResetLastError();
      int copied = CopyTicksRange(InpSymbol, ticks, COPY_TICKS_ALL, from_msc, to_msc);
      if(copied < 0)
      {
         int err = GetLastError();
         FileClose(file);
         PrintFormat("Forex-AI export failed for range %I64d..%I64d (error %d). Partial file: %s",
                     from_msc, to_msc, err, InpFileName);
         return;
      }

      if(copied > 0)
      {
         days_with_data++;
         for(int i = 0; i < copied; i++)
         {
            FileWrite(file,
                      (long)ticks[i].time_msc,
                      DoubleToString(ticks[i].bid, 10),
                      DoubleToString(ticks[i].ask, 10),
                      DoubleToString(ticks[i].last, 10),
                      (long)ticks[i].volume,
                      DoubleToString(ticks[i].volume_real, 8),
                      (long)ticks[i].flags);
         }
         total += copied;
         FileFlush(file);
      }
      from_msc = to_msc + 1;
   }

   FileClose(file);
   PrintFormat("Forex-AI export finished. Symbol=%s; server=%s; ticks=%I64d; nonempty_chunks=%d; file=MQL5/Files/%s",
               InpSymbol, AccountInfoString(ACCOUNT_SERVER), total, days_with_data, InpFileName);
   if(total == 0)
      Print("No ticks were returned. Check symbol spelling, date range, and MT5 history availability.");
}
