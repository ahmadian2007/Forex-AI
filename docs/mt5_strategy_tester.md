# MT5 Strategy Tester as the historical execution engine

## Decision

Use the native MetaTrader 5 Strategy Tester as the preferred historical market/execution simulator where its broker feed and tester settings are suitable. Keep Python as the research coordinator, RL trainer, experiment tracker, and evaluator. Do not spend the early project budget recreating a complete tick-generation, order-execution, spread, commission, swap, and account simulator unless MT5 proves inadequate for a specific research requirement.

The Strategy Tester does not execute Python agents directly. It tests MQL5 programs (normally Expert Advisors). Therefore, Python and the tester require a deliberate bridge. See the official MQL5 testing documentation and the MQL5 discussion confirming that Python scripts are not themselves run by the Strategy Tester:
- https://www.mql5.com/en/docs/runtime/testing
- https://www.mql5.com/en/forum/393357/page38

## Proposed division of responsibilities

### Python / Forex-AI
- Own the experiment configuration, random seeds, dataset/period manifests, training code, policy versioning, evaluation and reports.
- Train DQN/PPO or other selected agents using collected transitions and rewards.
- Export inference policies to a supported portable format (initial candidate: ONNX) with a versioned observation/action schema.
- Launch or request MT5 test jobs, monitor completion, ingest results, validate provenance, and decide whether a new training iteration is allowed.
- Keep chronological train/validation/locked-test partitions outside the optimization loop. The locked test is never used for weight updates or hyperparameter selection.

### MQL5 bridge Expert Advisor
- Be the executable tested by the Strategy Tester.
- Construct exactly the documented policy observation from information available at the simulated decision time.
- Load a frozen, versioned inference model (ONNX is a candidate; verify target terminal build/runtime and supported operators in a proof of concept).
- Execute the selected action using MT5 trading functions inside the tester.
- Enforce action validity and hard safety limits independently of the Python policy.
- Record observation, action, decision timestamp, fill/deal events, reward components, and episode termination data in a versioned, machine-readable format.
- Emit a compact summary from OnTester()/TesterStatistics and, where useful, custom optimization frames.

## Iterative RL training loop

1. Python creates a run manifest: source/terminal/broker identity, symbol, timeframe, tester model, date range, account currency, deposit, leverage, execution delay, costs/settings, policy hash, observation schema, action schema, and random seed.
2. Python trains or selects a frozen policy checkpoint and exports it for MQL5 inference.
3. The orchestrator creates the MT5 tester configuration and starts one or more controlled passes.
4. The EA runs in the Strategy Tester, obtains observations from the simulated market, asks its frozen policy for actions, and executes trades through the tester.
5. The EA records transitions and terminal outcomes. MT5 reports provide account/trade statistics; the EA log provides the detailed RL transition stream that ordinary reports do not contain.
6. Python validates the returned artifacts and their hashes, reconstructs rewards/episodes, checks chronology and schema, then trains the next policy.
7. Repeat on training periods only. Select checkpoints using a separate chronological validation period. Evaluate the final frozen model once on the locked test period.
8. Compare against no-trade, buy-and-hold, simple rule-based and other baseline policies under identical tester settings.

This is batch/iterative RL: the policy is frozen during each tester pass, then updated between passes. It is not assumed that Python updates neural-network weights synchronously on every simulated tick.

## Why not call Python directly for every simulated tick?

The Strategy Tester executes MQL5 EAs in testing agents and may distribute optimization passes across local/remote agents. A Python process, socket, or shared mutable model is not a safe assumption inside that execution sandbox. Per-tick cross-process communication would also add large overhead and make results harder to reproduce. Prefer self-contained inference in the EA and immutable input/output artifacts per pass.

A future proof of concept may compare:
- ONNX inference inside MQL5 (preferred first candidate);
- a simpler exported policy representation for discrete actions;
- file-based batch exchange between independent tester passes.

Do not rely on external network access or shared writable files from distributed tester agents. Begin with one local agent and isolated run directories. Add parallel optimization only after artifact isolation and deterministic result collection are demonstrated.

## MT5 test configuration and outputs

Use a generated, version-controlled template for the terminal's Strategy Tester configuration and EA input file. Configuration should explicitly set:
- EA path and input file;
- symbol and timeframe;
- start/end dates and forward-test settings;
- tick model, preferring real ticks when suitable history is available;
- deposit and account currency;
- leverage and execution delay;
- broker/server identity and relevant symbol settings;
- report output path and unique run ID.

Use the terminal's supported tester automation mechanism for the installed build. Depending on the terminal version and environment, this may be the official tester automation/MCP capability or a generated tester configuration passed to the terminal. Do not assume the standard Python MetaTrader5 package itself exposes Strategy Tester execution controls.

Capture:
- tester report and terminal/build metadata;
- EA build/source hash and policy artifact hash;
- complete input/configuration;
- trades/deals and account statistics;
- detailed transition/episode log;
- tester journal and errors;
- data coverage and test completion status.

Use unique output folders per pass; never allow parallel agents to write the same file. Treat incomplete, failed, or schema-mismatched output as a failed run, not as zero-return performance.

## RL transition and reward contract

The bridge must define a stable schema before model training. At minimum, each transition should contain:
- run_id, episode_id, step_id;
- event/decision timestamp and the source of each observation;
- observation vector and schema version;
- action and action mask/validity;
- fill timestamp, requested action, actual fill/deal information;
- realized and unrealized account equity, costs and financing components;
- reward and its exact calculation/version;
- terminated/truncated flags and termination reason;
- policy artifact hash and EA version.

Do not label event time as quote receive/availability time. Do not expose future tester data to the EA observation. Rewards can be computed only when their economic outcome becomes observable. Include mark-to-market equity consistently; do not train only on closed-trade outcomes if that creates inconsistent delayed reward handling.

## Tester realism: what it does and does not guarantee

MT5 can simulate trades using the selected broker's available historical data and tester configuration, including real-tick testing where history is available. The tester can use configured deposit, leverage, execution delay and broker symbol properties. Its reports and TesterStatistics provide standard performance statistics; OnTester supports custom optimization criteria, and optimization frames can carry compact custom results.

However, Strategy Tester results are not universal ground truth:
- historical data availability, quality, and real-tick coverage vary by broker, symbol and date;
- tester modeling and execution settings affect fills;
- historical spread and liquidity do not guarantee future execution quality;
- slippage, latency, market impact, requotes, partial fills, liquidity gaps and broker-specific live behavior may not be reproduced exactly;
- swap, commission, contract specifications and account-currency conversion must be checked against the selected broker/server and report;
- a broker's tester may use simplified or configured assumptions for some execution conditions.

Record all tester settings and validate important assumptions against demo-forward results. Do not describe a backtest as live-equivalent without evidence.

## Preventing leakage and overfitting

- Only use the EA's current tester-visible state at each simulated decision event.
- Avoid features calculated using a completed bar before its close or a same-close fill that was not actually executable after the decision.
- Fit normalization and feature transforms on training data only.
- Train/update only on training dates.
- Use chronological validation for checkpoint/hyperparameter selection.
- Keep a locked chronological test untouched until the full model-selection process is complete.
- Use walk-forward folds and cost/stress sensitivity; MT5 genetic optimization is not a substitute for out-of-sample validation.
- Never let the agent observe future tester statistics, future equity, future trades, or end-of-run summaries.
- Add mutation tests and EA-level assertions that alter future history while verifying earlier observations remain unchanged.

## Implementation stages

1. **Tester automation proof of concept:** create a minimal MQL5 EA, compile it, launch a single deterministic test on a chosen symbol/period, and reliably collect its report and exit status.
2. **Structured telemetry:** write a versioned transition/trade log plus OnTester summary; round-trip parse it in Python and verify hashes, row counts, timestamps and accounting.
3. **Policy inference:** export a tiny deterministic Python policy to ONNX (or another validated format), load it in MQL5, and prove identical observations produce equivalent actions.
4. **Closed-loop training prototype:** run frozen-policy episodes, ingest transitions, train a small DQN, export the next checkpoint, and repeat on training-only dates.
5. **Validation harness:** chronological validation, locked test, baseline comparison, leakage tests and reproducibility.
6. **Broker-specific realism audit:** compare tester assumptions and outputs with the actual demo account, including symbol specs, costs, financing, fills and account-currency accounting.
7. **Only then** consider demo execution/live integration. Live trading remains separately gated and is not enabled by a successful Strategy Tester run.

## Acceptance criteria for the proof of concept

- A clean Windows machine with a documented MT5 terminal/build can run a test without manual GUI interaction after initial terminal setup, or clearly report which setup step still requires a human.
- A unique run directory contains config, EA/policy hashes, report, journal, transition log and a machine-readable summary.
- Repeating a deterministic test with identical inputs produces identical actions and materially identical outputs within documented MT5 determinism limits.
- Python rejects missing, truncated, duplicate, out-of-order, wrong-run or wrong-schema artifacts.
- A future-data mutation test confirms the EA's earlier observations/actions do not change.
- A test failure never silently becomes a successful training sample.


## Completion and deal-ledger verification

The bridge writes three run-specific artifacts in the tester agent's
MQL5/Files/ForexAI sandbox: a transitions TSV (one row per policy decision), a
deals TSV populated from OnTradeTransaction deal-add events, and a completion
JSON written by OnTester after the history test reaches the tester completion
event.

The deal ledger records deal/order/position identifiers, symbol, millisecond
timestamp, deal type/entry/reason, magic number, volume, price, commission,
swap, profit and fee. Python validates the schema, run/symbol/magic identity,
unique deal tickets and numeric fields, then summarizes account-currency
components. MT5 documents that trade transaction arrival ordering is not
guaranteed, so ingestion deliberately does not require chronological callback
ordering.

The completion verifier requires all of the following: the launched terminal
exited with code zero, the EA OnTester completion marker matches the run ID,
symbol and timeframe and contains a nonzero decision count, and an explicitly
supplied MT5 HTML report exists, parses, and contains readable text. Missing
or ambiguous evidence is an incomplete run, never a training sample. Report
and completion paths are explicit because tester-agent sandbox files and
terminal report files can reside in different locations. Copy the EA files
from the tester agent sandbox before ingestion.

Official MQL5 references:
- OnTester completion event: https://www.mql5.com/en/docs/event_handlers/ontester
- OnTradeTransaction and deal-add events: https://www.mql5.com/en/docs/event_handlers/ontradetransaction
- Deal properties (commission, swap, profit, fee, tickets and timestamps): https://www.mql5.com/en/docs/constants/tradingconstants/dealproperties
- HistoryDealSelect: https://www.mql5.com/en/docs/trading/historydealselect
- Terminal command-line report configuration: https://www.metatrader5.com/en/terminal/help/start_advanced/start

The configured broker symbol is preserved verbatim, including suffixes such as
EURUSD@. The updated EA has not yet been compiled in MetaEditor; the MQL5
callbacks remain subject to target-build compilation and tester validation.


The run is marked artifacts_ingested only after Python has verified the terminal
exit, OnTester marker, HTML report, transition count, and deal count against
MT5 STAT_DEALS. Use scripts/ingest_mt5_tester.py with explicit paths for the
report and the three files copied from the tester-agent sandbox. The completion
marker and HTML report are copied into the immutable run folder and checksummed.


## Broker profile capture and fail-closed tester binding

Before a broker-specific test, capture the logged-in terminal profile with
scripts/capture_mt5_profile.py, passing the exact symbol spelling. The capture
is read-only and excludes account login, client name, and credentials. It
records server, company, account currency/leverage/mode, terminal build, and
symbol contract/tick/volume/execution/swap properties. The run-preparation
script can bind this profile to its manifest and refuses a mismatch in exact
symbol, server, currency, leverage, or demo-account mode.

The EA also checks the configured server, currency, leverage, initial tester
deposit, and demo mode during OnInit, then records actual server/currency/
leverage/trade mode/deposit in the OnTester completion marker. Python verifies
those values before accepting the report. The default expected server is
WMMarkets-Demo; account currency, leverage, contract size, tick values, volume
limits and other symbol conditions must come from the captured profile rather
than assumptions.


The run manifest stores the broker-profile SHA-256 and a copy of the sanitized
profile. Finalization rechecks this checksum so a run cannot be detached from
the broker conditions used to prepare it.


## Broker and terminal launch gate

The MT5 launch helper now fails closed unless the run contains a sanitized
broker profile captured within the previous 24 hours from the connected
terminal, the exact configured symbol/server/currency/leverage match, the
account is identified as demo, and the compiled EA exists in the same terminal
data folder as the supplied Tester profile directory. The compiled `.ex5`
hash and terminal build are recorded in the run manifest. CLI deposit, currency
and leverage are explicit required inputs; they are not inferred from generic
defaults.

Capture a profile on the Windows machine where MT5 is installed:

```powershell
python scripts/capture_mt5_profile.py --symbol "EURUSD@" --output runs/mt5/broker_profile.json
```

Then prepare a tester run using the actual values confirmed by that profile
and a deliberately selected tester deposit:

```powershell
python scripts/prepare_mt5_tester.py --run-id "wf-001" --symbol "EURUSD@" --timeframe M1 --start 2024-01-01 --end 2024-02-01 --deposit [TESTER_DEPOSIT] --currency [ACCOUNT_CURRENCY] --leverage 1:[ACCOUNT_LEVERAGE] --broker-profile runs/mt5/broker_profile.json --output runs/mt5
```

Compile `mt5/Experts/ForexAI/ForexAI_TesterBridge.mq5` in MetaEditor for the
same terminal data folder before launch. The Strategy Tester EA independently
checks the configured server, account currency, leverage, demo mode and
initial tester deposit. A broker profile does not currently discover broker
commission schedules; these must be recorded and reconciled from account
conditions and tester deal/report outputs.


Before launch, the prepared .ini and .set input files are checksum-verified against the run manifest. When a broker profile is supplied, the configured lot size must be within the captured symbol minimum/maximum and align to its volume step; unsupported or missing volume metadata blocks preparation and launch.


The Python preparation gate and the EA's own OnInit gate both enforce the exact expected symbol and the broker's minimum/maximum/step lot grid. The profile must also include positive tick-size and tick-value fields; an incomplete symbol specification blocks the tester run.
