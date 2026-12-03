"""Feature engineering shared by training and inference (single source of truth)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

# Freight model: only information known when the invoice arrives (no pay date, no label).
FREIGHT_FEATURES = [
    "vendor_number", "invoice_quantity", "invoice_dollars", "total_item_quantity",
    "line_items", "dollars_per_unit", "days_po_to_invoice", "invoice_month", "invoice_dow",
]

# Late-payment model: invoice-time signals only. The target (days to pay) and pay_date are
# never used as inputs.
PAYMENT_FEATURES = [
    "vendor_number", "po_matched", "invoice_quantity", "invoice_dollars", "dollars_per_unit",
    "freight", "freight_to_dollar_ratio", "days_po_to_invoice", "invoice_month", "invoice_dow",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features. Accepts raw DB rows or app/batch inputs.

    Date columns (invoice_date, po_date) are optional; if absent, pre-computed
    ``invoice_month``, ``invoice_dow`` and ``days_po_to_invoice`` are used when present
    and otherwise left missing (the model pipelines impute with the training median).
    """
    df = df.copy()

    if "invoice_date" in df:
        inv = pd.to_datetime(df["invoice_date"], errors="coerce")
        df["invoice_month"] = inv.dt.month
        df["invoice_dow"] = inv.dt.dayofweek
        if "po_date" in df:
            df["days_po_to_invoice"] = (inv - pd.to_datetime(df["po_date"], errors="coerce")).dt.days
        if "pay_date" in df:
            df["days_invoice_to_pay"] = (pd.to_datetime(df["pay_date"], errors="coerce") - inv).dt.days

    # 1 if purchase-order lines were found for this vendor + PO number, else 0.
    if "po_matched" not in df:
        df["po_matched"] = df["total_item_quantity"].notna().astype(int) \
            if "total_item_quantity" in df else 1

    for col in ["invoice_month", "invoice_dow", "days_po_to_invoice", "avg_receiving_delay",
                "days_invoice_to_pay"]:
        if col not in df:
            df[col] = np.nan

    # Fall back to the invoice's own numbers if there is no matching PO data.
    if "total_item_quantity" not in df:
        df["total_item_quantity"] = df["invoice_quantity"]
    if "total_item_dollars" not in df:
        df["total_item_dollars"] = df["invoice_dollars"]
    if "line_items" not in df:
        df["line_items"] = 1
    df["total_item_quantity"] = df["total_item_quantity"].fillna(df["invoice_quantity"])
    df["total_item_dollars"] = df["total_item_dollars"].fillna(df["invoice_dollars"])
    df["line_items"] = df["line_items"].fillna(1)

    qty = df["invoice_quantity"].replace(0, np.nan)
    df["dollars_per_unit"] = df["invoice_dollars"] / qty
    df["qty_diff"] = df["invoice_quantity"] - df["total_item_quantity"]
    df["dollars_diff_pct"] = (df["invoice_dollars"] - df["total_item_dollars"]) / \
        df["total_item_dollars"].replace(0, np.nan)

    if "freight" in df:
        df["freight_to_dollar_ratio"] = df["freight"] / df["invoice_dollars"].replace(0, np.nan)
    else:
        df["freight"] = np.nan
        df["freight_to_dollar_ratio"] = np.nan

    df["vendor_number"] = df["vendor_number"].astype(str)
    return df


def add_quality_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based DATA-QUALITY flag (``quality_flag`` = 1 means the invoice needs a manual check).

    This is deterministic business logic, not a trained model. Thresholds live in config.py.
    """
    df = df.copy()
    no_po_match = df["po_matched"].fillna(1) == 0
    qty_mismatch = df["qty_diff"].fillna(0) != 0
    dollar_mismatch = df["dollars_diff_pct"].abs().fillna(0) > config.RISK_DOLLAR_TOLERANCE
    late_receiving = df["avg_receiving_delay"].fillna(0) > config.RISK_DELAY_DAYS
    df["quality_flag"] = (no_po_match | qty_mismatch | dollar_mismatch | late_receiving).astype(int)
    return df


def add_payment_label(df: pd.DataFrame, slow_days: float) -> pd.DataFrame:
    """``slow_payment`` = 1 if the invoice took longer than ``slow_days`` to be paid."""
    df = df.copy()
    df["slow_payment"] = (df["days_invoice_to_pay"] > slow_days).astype(int)
    return df


def explain_rules(row: pd.Series) -> list[str]:
    """Human-readable reasons an invoice fails the data-quality checks."""
    reasons = []
    if row.get("po_matched", 1) == 0:
        reasons.append("No purchase-order lines found for this vendor and PO number")
    if row.get("qty_diff", 0) and not pd.isna(row["qty_diff"]) and row["qty_diff"] != 0:
        reasons.append(f"Billed quantity differs from PO lines by {int(row['qty_diff']):+d} units")
    pct = row.get("dollars_diff_pct")
    if pct is not None and not pd.isna(pct) and abs(pct) > config.RISK_DOLLAR_TOLERANCE:
        reasons.append(f"Billed dollars differ from PO lines by {pct:+.1%} "
                       f"(tolerance {config.RISK_DOLLAR_TOLERANCE:.0%})")
    delay = row.get("avg_receiving_delay")
    if delay is not None and not pd.isna(delay) and delay > config.RISK_DELAY_DAYS:
        reasons.append(f"Goods took {delay:.0f} days to arrive (limit {config.RISK_DELAY_DAYS})")
    return reasons
