"""Data-quality report: invoices that cannot be matched cleanly to their purchase orders.

This is deterministic SQL/pandas logic, not machine learning. It answers: how many invoices
fail the checks, which ones, and are the failures concentrated in particular months?
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from src.features import add_quality_flag


def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-invoice check results (one boolean column per rule) plus the combined flag."""
    d = add_quality_flag(df)
    d["no_po_match"] = (d["po_matched"] == 0).astype(int)
    matched = d["po_matched"] == 1
    d["qty_mismatch"] = (matched & (d["qty_diff"].fillna(0) != 0)).astype(int)
    d["dollar_mismatch"] = (matched & (d["dollars_diff_pct"].abs().fillna(0) > config.RISK_DOLLAR_TOLERANCE)).astype(int)
    d["late_receiving"] = (d["avg_receiving_delay"].fillna(0) > config.RISK_DELAY_DAYS).astype(int)
    d["month"] = pd.to_datetime(d["invoice_date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    return d


def quality_report(df: pd.DataFrame, reports_dir: Path | str = config.REPORTS_DIR) -> dict:
    reports_dir = Path(reports_dir)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    d = quality_table(df)
    n = len(d)

    by_month = d.groupby("month").agg(invoices=("quality_flag", "size"), failed=("quality_flag", "sum"))
    by_month["failed_pct"] = by_month["failed"] / by_month["invoices"] * 100
    worst = by_month.sort_values("failed_pct", ascending=False).head(3)

    report = {
        "invoices": int(n),
        "failing_any_check": int(d["quality_flag"].sum()),
        "failing_any_check_pct": float(d["quality_flag"].mean() * 100),
        "no_po_match": int(d["no_po_match"].sum()),
        "no_po_match_pct": float(d["no_po_match"].mean() * 100),
        "matched_but_qty_mismatch": int(d["qty_mismatch"].sum()),
        "matched_but_dollar_mismatch": int(d["dollar_mismatch"].sum()),
        "late_receiving": int(d["late_receiving"].sum()),
        "worst_months": [{"month": str(m.date())[:7], "failed_pct": float(r["failed_pct"]),
                          "invoices": int(r["invoices"])} for m, r in worst.iterrows()],
    }
    po = pd.to_numeric(d.loc[d["no_po_match"] == 1, "po_number"], errors="coerce").dropna()
    report["unmatched_po_number_range"] = [int(po.min()), int(po.max())] if len(po) else None

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_month.index.strftime("%Y-%m"), by_month["failed_pct"], color="#d9534f")
    ax.set(title="Share of invoices failing data-quality checks, by invoice month",
           ylabel="% of invoices", xlabel="")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(reports_dir / "figures" / "data_quality_by_month.png", dpi=130)
    plt.close(fig)

    (reports_dir / "data_quality.json").write_text(json.dumps(report, indent=2))
    return report
