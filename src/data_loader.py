"""SQL access layer: pull and join invoice and purchase-order data from SQLite."""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, inspect

import config

REQUIRED_COLUMNS = {
    "vendor_invoice": {"VendorNumber", "VendorName", "InvoiceDate", "PONumber", "PODate",
                       "PayDate", "Quantity", "Dollars", "Freight"},
    "purchases": {"PONumber", "PODate", "ReceivingDate", "Quantity", "Dollars"},
}

def _invoice_query(vendor_aware: bool) -> str:
    """Aggregate PO lines once, then join to invoices (one row per invoice).

    A PO belongs to one vendor, so when ``purchases`` has VendorNumber we match on
    PONumber AND VendorNumber; summing by PONumber alone can mix lines of different vendors.
    """
    keys = "PONumber, VendorNumber" if vendor_aware else "PONumber"
    on = "v.PONumber = po.PONumber" + (" AND v.VendorNumber = po.VendorNumber" if vendor_aware else "")
    return f"""
WITH po AS (
    SELECT {keys},
           SUM(Quantity)  AS total_item_quantity,
           SUM(Dollars)   AS total_item_dollars,
           COUNT(*)       AS line_items,
           AVG(julianday(ReceivingDate) - julianday(PODate)) AS avg_receiving_delay
    FROM purchases
    GROUP BY {keys}
)
SELECT v.VendorNumber  AS vendor_number,
       v.VendorName    AS vendor_name,
       v.PONumber      AS po_number,
       v.PODate        AS po_date,
       v.InvoiceDate   AS invoice_date,
       v.PayDate       AS pay_date,
       v.Quantity      AS invoice_quantity,
       v.Dollars       AS invoice_dollars,
       v.Freight       AS freight,
       po.total_item_quantity,
       po.total_item_dollars,
       po.line_items,
       po.avg_receiving_delay
FROM vendor_invoice v
LEFT JOIN po ON {on}
"""


def get_engine(db_path: Path | str | None = None):
    path = Path(db_path or config.DB_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Database not found at {path}. Put your inventory.db there, or run "
            "`python -m src.generate_data` to create a demo database.")
    return create_engine(f"sqlite:///{path}")


def validate_schema(engine) -> None:
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    for table, needed in REQUIRED_COLUMNS.items():
        if table not in tables:
            raise ValueError(f"Table '{table}' missing. Found tables: {sorted(tables)}")
        have = {c["name"] for c in insp.get_columns(table)}
        missing = needed - have
        if missing:
            raise ValueError(f"Table '{table}' is missing columns {sorted(missing)}. "
                             f"Found: {sorted(have)}")


def load_invoices(db_path: Path | str | None = None) -> pd.DataFrame:
    """Return one row per invoice joined with aggregated PO-line data."""
    engine = get_engine(db_path)
    validate_schema(engine)
    vendor_aware = "VendorNumber" in {c["name"] for c in inspect(engine).get_columns("purchases")}
    with engine.connect() as con:
        df = pd.read_sql(_invoice_query(vendor_aware), con)
    # 1 = purchase-order lines exist for this invoice's vendor AND PO number, 0 = they do not.
    df["po_matched"] = df["total_item_quantity"].notna().astype(int)
    unmatched = 1 - df["po_matched"].mean()
    if unmatched > 0.5:
        warnings.warn(f"{unmatched:.0%} of invoices have no matching purchase-order lines; "
                      "check that PONumber/VendorNumber types agree between the two tables.")
    df = df.drop_duplicates(subset=["vendor_number", "po_number"]).reset_index(drop=True)
    return df
