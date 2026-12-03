"""Business-driven EDA: every chart answers a finance question, not just a distribution."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.features import add_quality_flag

sns.set_theme(style="whitegrid")


def run_eda(df: pd.DataFrame, reports_dir: Path | str = config.REPORTS_DIR) -> dict:
    """``df`` is the output of ``build_features``. Writes figures + an insights JSON."""
    reports_dir = Path(reports_dir)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    d = add_quality_flag(df)
    d["invoice_date"] = pd.to_datetime(d["invoice_date"], errors="coerce")
    d["month"] = d["invoice_date"].dt.to_period("M").dt.to_timestamp()

    insights = {
        "invoices": int(len(d)),
        "total_invoice_dollars": float(d["invoice_dollars"].sum()),
        "total_freight": float(d["freight"].sum()),
        "median_freight": float(d["freight"].median()),
        "freight_pct_of_spend": float(d["freight"].sum() / d["invoice_dollars"].sum() * 100),
        "quality_fail_rate_pct": float(d["quality_flag"].mean() * 100),
        "invoices_without_po_match": int((d["po_matched"] == 0).sum()),
    }
    over = d.loc[d["dollars_diff_pct"] > config.RISK_DOLLAR_TOLERANCE]
    insights["overbilled_dollars"] = float((over["invoice_dollars"] - over["total_item_dollars"]).sum())

    # Q1. Where does freight money go?
    top = d.groupby("vendor_name")["freight"].sum().nlargest(10).iloc[::-1]
    insights["top10_vendor_freight_share_pct"] = float(top.sum() / d["freight"].sum() * 100)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top.plot.barh(ax=ax, color="#2f6fed")
    ax.set(title="Which 10 vendors drive freight spend?", xlabel="Total freight ($)", ylabel="")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_top_vendors.png", dpi=130); plt.close(fig)

    # Q2. Is freight predictable from invoice value?
    sample = d.sample(min(len(d), 2000), random_state=config.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(data=sample, x="invoice_dollars", y="freight", alpha=0.35, s=14, ax=ax)
    ax.set(xscale="log", yscale="log", title="Freight scales with invoice value (log-log)",
           xlabel="Invoice dollars", ylabel="Freight ($)")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_freight_vs_dollars.png", dpi=130); plt.close(fig)
    pos = d[(d["freight"] > 0) & (d["invoice_dollars"] > 0)]
    insights["corr_log_freight_log_dollars"] = float(
        np.corrcoef(np.log(pos["freight"]), np.log(pos["invoice_dollars"]))[0, 1])

    # Q3. Is freight budgeting stable over time?
    monthly = d.groupby("month").agg(freight=("freight", "sum"), invoice_dollars=("invoice_dollars", "sum"))
    monthly["freight_pct"] = monthly["freight"] / monthly["invoice_dollars"] * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    monthly["freight"].plot(ax=ax, marker="o")
    ax.set(title="Monthly freight spend", xlabel="", ylabel="Freight ($)")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_monthly_freight.png", dpi=130); plt.close(fig)

    # Q4. Which vendors should auditors look at first?
    v = (d.groupby("vendor_name").agg(invoices=("po_number", "count"), risk_rate=("quality_flag", "mean"))
         .query("invoices >= 30").nlargest(10, "risk_rate").iloc[::-1])
    insights["worst_quality_vendor"] = (v.index[-1], float(v["risk_rate"].iloc[-1]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    (v["risk_rate"] * 100).plot.barh(ax=ax, color="#d9534f")
    ax.set(title="Vendors failing most data-quality checks (min. 30 invoices)", xlabel="% invoices failing checks", ylabel="")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_vendor_risk.png", dpi=130); plt.close(fig)

    (reports_dir / "eda_insights.json").write_text(json.dumps(insights, indent=2))
    return insights
