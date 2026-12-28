#property script_show_inputs
#property version "1.10"
#property description "Non-trading MQL5 runtime parity check for a frozen Forex-AI ONNX policy"

input string InpRunId = "onnx-parity";
input string InpModelFile = "ForexAI\\policy.onnx";
input string InpVectorsFile = "ForexAI\\parity_vectors.csv";
input string InpExpectedModelSha256 = "";
input string InpExpectedVectorsSha256 = "";
input int InpExpectedVectorCount = 0;
input int InpObservationDim = 0;

string g_actual_model_sha256 = "";
string g_actual_vectors_sha256 = "";

string FileSha256(const string file_name)
  {
   int handle = FileOpen(file_name, FILE_READ | FILE_BIN);
   if(handle == INVALID_HANDLE)
      return "";
   ulong size = FileSize(handle);
   if(size == 0 || size > 2147483647)
     {
      FileClose(handle);
      return "";
     }
   uchar data[];
   if(ArrayResize(data, (int)size) < 0)
     {
      FileClose(handle);
      return "";
     }
   uint read_count = FileReadArray(handle, data, 0, (uint)size);
   FileClose(handle);
   if(read_count != size)
      return "";
   uchar key[];
   uchar digest[];
   int digest_size = CryptEncode(CRYPT_HASH_SHA256, data, key, digest);
   if(digest_size != 32)
      return "";
   string hex = "";
   for(int index = 0; index < digest_size; index++)
      hex += StringFormat("%02X", digest[index]);
   return hex;
  }

void WriteResult(const string status, const int tested, const int mismatches,
                 const string input_name, const string output_name, const string error)
  {
   int file = FileOpen("ForexAI\\parity_result.csv", FILE_WRITE | FILE_CSV | FILE_ANSI, ',');
   if(file == INVALID_HANDLE)
     {
      PrintFormat("ForexAI ONNX parity: cannot write result CSV, error=%d", GetLastError());
      return;
     }
   FileWrite(file, "run_id", "status", "model_file", "expected_model_sha256",
             "actual_model_sha256", "vectors_file", "expected_vectors_sha256",
             "actual_vectors_sha256", "vector_count", "mismatch_count",
             "terminal_build", "input_name", "output_name", "observation_dim", "error");
   FileWrite(file, InpRunId, status, InpModelFile, InpExpectedModelSha256,
             g_actual_model_sha256, InpVectorsFile, InpExpectedVectorsSha256,
             g_actual_vectors_sha256, tested, mismatches,
             (long)TerminalInfoInteger(TERMINAL_BUILD), input_name, output_name,
             InpObservationDim, error);
   FileClose(file);
  }

void OnStart()
  {
   if(InpExpectedVectorCount <= 0 || InpObservationDim <= 0 ||
      StringLen(InpExpectedModelSha256) != 64 || StringLen(InpExpectedVectorsSha256) != 64)
     {
      WriteResult("failed", 0, 0, "", "", "invalid parity inputs or missing SHA-256 values");
      Print("ForexAI ONNX parity: invalid parity inputs");
      return;
     }

   g_actual_model_sha256 = FileSha256(InpModelFile);
   g_actual_vectors_sha256 = FileSha256(InpVectorsFile);
   string expected_model_hash = InpExpectedModelSha256;
   string expected_vectors_hash = InpExpectedVectorsSha256;
   StringToUpper(expected_model_hash);
   StringToUpper(expected_vectors_hash);
   if(g_actual_model_sha256 == "" || g_actual_vectors_sha256 == "" ||
      g_actual_model_sha256 != expected_model_hash ||
      g_actual_vectors_sha256 != expected_vectors_hash)
     {
      WriteResult("failed", 0, 0, "", "", "SHA-256 mismatch or unreadable parity artifact");
      Print("ForexAI ONNX parity: model/vector file SHA-256 verification failed");
      return;
     }

   long session = OnnxCreate(InpModelFile, ONNX_DEFAULT);
   if(session == INVALID_HANDLE)
     {
      int error = GetLastError();
      WriteResult("failed", 0, 0, "", "", StringFormat("OnnxCreate failed: %d", error));
      PrintFormat("ForexAI ONNX parity: OnnxCreate failed, error=%d", error);
      return;
     }

   if(OnnxGetInputCount(session) != 1 || OnnxGetOutputCount(session) != 1)
     {
      WriteResult("failed", 0, 0, "", "", "model must have exactly one input and one output");
      OnnxRelease(session);
      return;
     }

   string input_name = OnnxGetInputName(session, 0);
   string output_name = OnnxGetOutputName(session, 0);
   if(input_name != "observation" || output_name != "action")
     {
      WriteResult("failed", 0, 0, input_name, output_name, "unexpected ONNX tensor names");
      OnnxRelease(session);
      return;
     }

   long input_shape[2];
   input_shape[0] = 1;
   input_shape[1] = InpObservationDim;
   long output_shape[1];
   output_shape[0] = 1;
   if(!OnnxSetInputShape(session, 0, input_shape))
     {
      int error = GetLastError();
      WriteResult("failed", 0, 0, input_name, output_name,
                  StringFormat("OnnxSetInputShape failed: %d", error));
      OnnxRelease(session);
      return;
     }
   if(!OnnxSetOutputShape(session, 0, output_shape))
     {
      int error = GetLastError();
      WriteResult("failed", 0, 0, input_name, output_name,
                  StringFormat("OnnxSetOutputShape failed: %d", error));
      OnnxRelease(session);
      return;
     }

   int file = FileOpen(InpVectorsFile, FILE_READ | FILE_CSV | FILE_ANSI, ',');
   if(file == INVALID_HANDLE)
     {
      int error = GetLastError();
      WriteResult("failed", 0, 0, input_name, output_name,
                  StringFormat("cannot open parity CSV: %d", error));
      OnnxRelease(session);
      return;
     }

   string header = FileReadString(file);
   if(header != "expected_action")
     {
      FileClose(file);
      WriteResult("failed", 0, 0, input_name, output_name, "invalid parity CSV header");
      OnnxRelease(session);
      return;
     }
   for(int column = 0; column < InpObservationDim; column++)
     {
      string expected_header = StringFormat("observation_%d", column);
      if(FileIsEnding(file) || FileReadString(file) != expected_header)
        {
         FileClose(file);
         WriteResult("failed", 0, 0, input_name, output_name, "parity CSV feature header mismatch");
         OnnxRelease(session);
         return;
        }
     }

   matrixf input(1, InpObservationDim);
   long output[1];
   int tested = 0;
   int mismatches = 0;
   string failure = "";
   while(tested < InpExpectedVectorCount)
     {
      if(FileIsEnding(file))
        {
         failure = "parity CSV ended before the expected vector count";
         break;
        }
      string expected_text = FileReadString(file);
      if(expected_text == "")
        {
         failure = "empty expected-action field in parity CSV";
         break;
        }
      long expected_action = (long)StringToInteger(expected_text);
      if(expected_action < 0 || expected_action > 3)
        {
         failure = "expected action is outside the defined discrete action range";
         break;
        }

      bool complete_row = true;
      for(int column = 0; column < InpObservationDim; column++)
        {
         if(FileIsEnding(file))
           {
            complete_row = false;
            break;
           }
         string feature_text = FileReadString(file);
         if(feature_text == "")
           {
            complete_row = false;
            break;
           }
         double value = StringToDouble(feature_text);
         if(!MathIsValidNumber(value))
           {
            complete_row = false;
            break;
           }
         input[0][column] = (float)value;
        }
      if(!complete_row)
        {
         failure = "truncated or invalid feature row in parity CSV";
         break;
        }

      if(!OnnxRun(session, ONNX_NO_CONVERSION | ONNX_USE_CPU_ONLY, input, output))
        {
         failure = StringFormat("OnnxRun failed at vector %d: %d", tested, GetLastError());
         break;
        }
      if(output[0] < 0 || output[0] > 3)
        {
         failure = StringFormat("ONNX returned invalid action %I64d at vector %d", output[0], tested);
         break;
        }
      if(output[0] != expected_action)
        {
         mismatches++;
         PrintFormat("ForexAI ONNX parity mismatch at vector %d: Python=%I64d MT5=%I64d",
                     tested, expected_action, output[0]);
        }
      tested++;
     }

   if(failure == "" && !FileIsEnding(file))
     {
      string extra = FileReadString(file);
      if(extra != "")
         failure = "parity CSV contains more rows than the declared vector count";
     }
   FileClose(file);
   OnnxRelease(session);

   string status = (failure == "" && tested == InpExpectedVectorCount && mismatches == 0)
                   ? "passed" : "failed";
   WriteResult(status, tested, mismatches, input_name, output_name, failure);
   if(status == "passed")
      PrintFormat("ForexAI ONNX PARITY PASSED: %d/%d actions matched exactly", tested, tested);
   else
      PrintFormat("ForexAI ONNX PARITY FAILED: tested=%d expected=%d mismatches=%d error=%s",
                  tested, InpExpectedVectorCount, mismatches, failure);
  }
