# ============================================================
# SHARED CONFIGURATION — imported by all notebooks
# Change settings here; all notebooks pick them up automatically
# ============================================================

# --- Instrument & Period ---
TICKER         = "RELIANCE.NS"
BENCHMARK      = "^NSEI"          # Nifty 50
START_DATE     = "2021-01-01"
END_DATE       = "2026-06-01"

# --- Execution ---
INITIAL_CAPITAL  = 100_000        # INR
BROKERAGE        = 0.001          # 0.1% per trade (one-way)
SLIPPAGE         = 0.0005         # 0.05% per trade (one-way)
RISK_FREE_RATE   = 0.06           # 6% annualised (India)

# --- Strategy Selection ---
# Options: "MA" | "RSI" | "MACD"
STRATEGY = "MACD"

# --- MA Crossover Parameters ---
MA_SHORT  = 20
MA_LONG   = 50

# --- RSI Mean Reversion Parameters ---
RSI_PERIOD    = 14
RSI_OVERSOLD  = 30
RSI_OVERBOUGHT = 70

# --- MACD Parameters ---
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

# --- Walk-Forward Validation ---
WF_TRAIN_MONTHS = 18
WF_TEST_MONTHS  = 6

# --- Regime Detection (HMM) ---
HMM_STATES     = 3                # Bull / Choppy / Bear
HMM_VOL_WINDOW = 20               # Rolling window for the volatility feature
HMM_ITERATIONS = 1000             # Max EM iterations
RANDOM_SEED    = 42               # Fixes HMM init — EM is stochastic

# --- Monte Carlo ---
MC_SIMULATIONS   = 10_000
MC_RUIN_THRESHOLD = 0.50          # Portfolio drops below 50% of start → ruin

# --- Parameter Optimization ---
OPTUNA_TRIALS = 150

# --- Paths ---
DATA_DIR   = "data"
REPORT_DIR = "report"
