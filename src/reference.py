"""Reference statistics saved at training time for the app (vendor list, benchmarks)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import config


def save_reference(df: pd.DataFrame, models_dir: Path | str = config.MODELS_DIR) -> dict:
    """``df`` is the feature frame (output of build_features) with freight present."""
    d = df.copy()
    d["vendor_number"] = d["vendor_number"].astype(str)
    stats = (d.groupby("vendor_number")
             .agg(vendor_name=("vendor_name", "first"),
                  invoices=("po_number", "count"),
                  median_freight=("freight", "median"),
                  median_freight_ratio=("freight_to_dollar_ratio", "median"),
                  median_days_to_pay=("days_invoice_to_pay", "median"))
             .round(4))
    inv = pd.to_datetime(d["invoice_date"], errors="coerce")
    ref = {
        "vendors": {k: v for k, v in stats["vendor_name"].items()},
        "vendor_stats": stats.drop(columns="vendor_name").to_dict(orient="index"),
        "defaults": {
            "invoice_quantity": float(d["invoice_quantity"].median()),
            "invoice_dollars": float(d["invoice_dollars"].median()),
            "line_items": int(d["line_items"].median()),
            "avg_receiving_delay": float(d["avg_receiving_delay"].median()),
            "median_days_to_pay": float(d["days_invoice_to_pay"].median()),
        },
        "n_invoices": int(len(d)),
        "date_range": [str(inv.min().date()), str(inv.max().date())],
    }
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "reference.json").write_text(json.dumps(ref, indent=2))
    return ref


def load_reference(models_dir: Path | str = config.MODELS_DIR) -> dict:
    return json.loads((Path(models_dir) / "reference.json").read_text())
