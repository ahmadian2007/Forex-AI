#property script_show_inputs
#property version "1.00"
#property description "Non-trading MQL5 runtime parity check for a Forex-AI ONNX policy"

input string InpModelFile = "ForexAI\\policy.onnx";
input string InpVectorsFile = "ForexAI\\parity_vectors.csv";
input int InpObservationDim = 24;
input int InpMaxVectors = 256;

void OnStart()
  {
   if(InpObservationDim <= 0 || InpMaxVectors <= 0)
     {
      Print("ForexAI ONNX parity: invalid input dimensions or vector limit");
      return;
     }

   long session = OnnxCreate(InpModelFile, ONNX_DEFAULT);
   if(session == INVALID_HANDLE)
     {
      PrintFormat("ForexAI ONNX parity: OnnxCreate failed, error=%d", GetLastError());
      return;
     }

   long input_shape[2];
   input_shape[0] = 1;
   input_shape[1] = InpObservationDim;
   long output_shape[1];
   output_shape[0] = 1;
   if(!OnnxSetInputShape(session, 0, input_shape))
     {
      PrintFormat("ForexAI ONNX parity: OnnxSetInputShape failed, error=%d", GetLastError());
      OnnxRelease(session);
      return;
     }
   if(!OnnxSetOutputShape(session, 0, output_shape))
     {
      PrintFormat("ForexAI ONNX parity: OnnxSetOutputShape failed, error=%d", GetLastError());
      OnnxRelease(session);
      return;
     }

   int file = FileOpen(InpVectorsFile, FILE_READ | FILE_CSV | FILE_ANSI, ',');
   if(file == INVALID_HANDLE)
     {
      PrintFormat("ForexAI ONNX parity: cannot open vector CSV, error=%d", GetLastError());
      OnnxRelease(session);
      return;
     }

   // Skip the CSV header: expected_action, observation_0, ...
   for(int column = 0; column < InpObservationDim + 1; column++)
     {
      if(FileIsEnding(file))
        {
         Print("ForexAI ONNX parity: CSV header is incomplete");
         FileClose(file);
         OnnxRelease(session);
         return;
        }
      FileReadString(file);
     }

   matrixf input(1, InpObservationDim);
   long output[1];
   int tested = 0;
   int mismatches = 0;
   while(!FileIsEnding(file) && tested < InpMaxVectors)
     {
      string expected_text = FileReadString(file);
      if(expected_text == "")
         break;
      long expected_action = (long)StringToInteger(expected_text);
      bool complete_row = true;
      for(int column = 0; column < InpObservationDim; column++)
        {
         if(FileIsEnding(file))
           {
            complete_row = false;
            break;
           }
         string feature_text = FileReadString(file);
         input[0][column] = (float)StringToDouble(feature_text);
        }
      if(!complete_row)
        {
         Print("ForexAI ONNX parity: truncated CSV row");
         break;
        }
      if(!OnnxRun(session, ONNX_NO_CONVERSION, input, output))
        {
         PrintFormat("ForexAI ONNX parity: OnnxRun failed at vector %d, error=%d", tested, GetLastError());
         FileClose(file);
         OnnxRelease(session);
         return;
        }
      if(output[0] != expected_action)
        {
         mismatches++;
         PrintFormat("ForexAI ONNX parity mismatch at vector %d: Python=%I64d MT5=%I64d",
                     tested, expected_action, output[0]);
        }
      tested++;
     }

   FileClose(file);
   OnnxRelease(session);
   if(tested == 0)
      Print("ForexAI ONNX parity: no vectors were tested");
   else if(mismatches == 0)
      PrintFormat("ForexAI ONNX PARITY PASSED: %d/%d actions matched exactly", tested, tested);
   else
      PrintFormat("ForexAI ONNX PARITY FAILED: %d mismatches across %d vectors", mismatches, tested);
  }
