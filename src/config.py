"""Central settings. Change these and re-run main.py."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

TICKER = "RELIANCE.NS"      # NSE stocks end in .NS (e.g. TCS.NS, INFY.NS, ^NSEI for Nifty 50)
START = "2015-01-01"
END = None                   # None = today

TEST_FRACTION = 0.2          # last 20% of dates are the untouched test set
N_SPLITS = 5                 # TimeSeriesSplit folds used for tuning
TRANSACTION_COST = 0.001     # 0.1% per position change in the backtest
RANDOM_STATE = 42
