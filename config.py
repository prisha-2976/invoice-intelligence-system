"""Central configuration for the Invoice Intelligence System."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_CSV = PROCESSED_DIR / "invoices.csv"   # compact table the app reads (small, safe to commit)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DB_PATH = DATA_DIR / "inventory.db"

# Reproducibility / training
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
N_SEARCH_ITER = 12  # RandomizedSearchCV iterations per model

# --- Data-quality checks (rule-based; NOT machine learning) -------------------------------
# An invoice fails a quality check if ANY of these hold:
#   - no purchase-order lines exist for the invoicing vendor + PO number
#   - billed quantity differs from the quantity on the PO lines
#   - billed dollars differ from PO line dollars by more than this fraction
#   - PO-to-receiving delay is longer than this many days
RISK_DOLLAR_TOLERANCE = 0.02
RISK_DELAY_DAYS = 15

# --- Module 02: late-payment risk (machine learning) ----------------------------------------
# An invoice is "slow to pay" if days from invoice to payment exceed this quantile of the
# TRAINING data (so the cut-off is learned from history, never from the test set).
SLOW_PAYMENT_QUANTILE = 0.75
RISK_THRESHOLD = 0.5   # probability above which an invoice is flagged as likely slow
