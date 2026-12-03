"""Generate README.md from the metrics files, so every number in it comes from YOUR last run.

Called automatically at the end of ``python -m src.run_pipeline``. Can also be run alone:
    python -m src.make_readme
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import config

FREIGHT_NAMES = {"vendor_ratio_baseline": "Vendor-ratio rule (no ML)", "random_forest": "Random Forest (tuned)",
                 "xgboost": "XGBoost (tuned)"}
RISK_NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest (tuned)",
              "xgboost": "XGBoost (tuned)"}


def _json(name: str, folder: Path = config.REPORTS_DIR) -> dict:
    path = Path(folder) / name
    return json.loads(path.read_text()) if path.exists() else {}


def is_demo(db_path: Path | str) -> bool:
    """True if the database was produced by src/generate_data.py (it carries a marker table)."""
    try:
        with sqlite3.connect(db_path) as con:
            return con.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE name='demo_marker'").fetchone()[0] > 0
    except sqlite3.Error:
        return False


def _freight_section(fm: dict, eda: dict, ref: dict | None = None) -> str:
    if not fm:
        return "_Run the pipeline to generate freight results._\n"
    rows, best = [], fm["best_model"]
    for name, v in fm["models"].items():
        t = v["test"]
        label = FREIGHT_NAMES.get(name, name) + (" **(deployed)**" if name == best else "")
        rows.append(f"| {label} | ${t['MAE']:,.2f} | ${t['RMSE']:,.2f} | {t['R2']:.3f} | {t['MAPE_pct']:.0f}% |")
    table = ("| Model | MAE | RMSE | R² | MAPE |\n|---|---|---|---|---|\n" + "\n".join(rows))

    base = fm["models"].get("vendor_ratio_baseline")
    ml = {k: v for k, v in fm["models"].items() if k != "vendor_ratio_baseline"}
    notes = []
    if base and ml:
        best_ml = max(ml.values(), key=lambda v: v["test"]["R2"])
        gap = best_ml["test"]["R2"] - base["test"]["R2"]
        if gap < 0.02:
            notes.append(f"A simple vendor-ratio rule (freight = the vendor's typical freight-to-invoice-value "
                         f"ratio × invoice dollars) is within {max(gap, 0):.3f} R² of the best ML model, so the "
                         "learning adds little. Testing against this baseline is what revealed it.")
        else:
            notes.append(f"The best ML model improves R² by {gap:.3f} over the vendor-ratio rule, so the "
                         "learning adds real value beyond a simple per-vendor percentage.")
        mape_base = base["test"]["MAPE_pct"]
        if mape_base < min(v["test"]["MAPE_pct"] for v in ml.values()):
            others = ", ".join(f"{FREIGHT_NAMES.get(n, n)} {v['test']['MAPE_pct']:.0f}%" for n, v in ml.items())
            notes.append(f"In relative terms the rule is also the most accurate (MAPE {mape_base:.0f}% versus "
                         f"{others}): the tree models struggle on small invoices, while a proportional rule scales "
                         "naturally.")
    ratios = sorted(s["median_freight_ratio"] for s in (ref or {}).get("vendor_stats", {}).values()
                    if s.get("median_freight_ratio") is not None and s["median_freight_ratio"] == s["median_freight_ratio"])
    if len(ratios) >= 10:
        p10, p50, p90 = (ratios[int(len(ratios) * q)] for q in (0.1, 0.5, 0.9))
        if p50 > 0 and (p90 - p10) / p50 < 0.25:
            notes.append(f"Freight is a nearly constant ≈{p50:.2%} of invoice value across vendors (vendor ratios "
                         f"{p10:.2%} to {p90:.2%}, 10th to 90th percentile). That is why a one-line rule is enough. "
                         "Real freight usually also depends on weight, distance and carrier, so such a flat pattern "
                         "suggests flat-rate allocation or a constructed dataset.")
    return table + "\n\n" + "\n\n".join(notes) + "\n"


def _risk_section(rm: dict) -> str:
    if not rm:
        return "_Run the pipeline to generate risk results._\n"
    if "skipped" in rm:
        return f"The late-payment model was skipped on this data: {rm['skipped']}.\n"
    rows = []
    b = rm["vendor_history_baseline"]
    rows.append(f"| Vendor-history rule (no ML) | {b['precision']:.3f} | {b['recall']:.3f} | {b['F1']:.3f} | {b['ROC_AUC']:.3f} |")
    for name, v in rm["models"].items():
        t = v["test"]
        label = RISK_NAMES.get(name, name) + (" **(deployed)**" if name == rm["best_model"] else "")
        rows.append(f"| {label} | {t['precision']:.3f} | {t['recall']:.3f} | {t['F1']:.3f} | {t['ROC_AUC']:.3f} |")
    table = ("| Model | Precision | Recall | F1 | ROC-AUC |\n|---|---|---|---|---|\n" + "\n".join(rows))

    best_auc = rm["models"][rm["best_model"]]["test"]["ROC_AUC"]
    gap = best_auc - b["ROC_AUC"]
    if best_auc < 0.6:
        verdict = ("ROC-AUC is close to 0.5 (chance), so invoice-time signals carry little information about "
                   "payment speed in this data. That is a legitimate finding, not a bug.")
    elif gap < 0.02:
        verdict = ("The ML model is no better than simply using each vendor's payment history, so the "
                   "history rule is the more sensible choice here.")
    else:
        verdict = (f"The ML model improves ROC-AUC by {gap:.3f} over the vendor-history rule, "
                   "so it finds signal beyond a vendor's typical payment time.")
    intro = (f"An invoice counts as **slow** if it takes more than **{rm['slow_days_threshold']:.0f} days** to be paid "
             f"(the {round(rm['slow_quantile'] * 100)}th percentile of the training data); {rm['positive_rate']:.0%} of invoices "
             f"are slow. Test set: {rm['n_test']:,} invoices.\n\n")
    return intro + table + "\n\n" + verdict + "\n"


def _quality_section(dq: dict) -> str:
    if not dq:
        return "_Run the pipeline to generate the data-quality report._\n"
    lines = [f"- **{dq['failing_any_check']:,}** of {dq['invoices']:,} invoices "
             f"({dq['failing_any_check_pct']:.1f}%) fail at least one rule-based check.",
             f"- **{dq['no_po_match']:,}** ({dq['no_po_match_pct']:.1f}%) have no purchase-order lines for "
             "their own vendor and PO number.",
             f"- Among invoices that do match, {dq['matched_but_qty_mismatch']:,} have a quantity mismatch and "
             f"{dq['matched_but_dollar_mismatch']:,} a dollar mismatch; {dq['late_receiving']:,} had goods arrive "
             "later than the limit."]
    if dq.get("worst_months"):
        w = ", ".join(f"{m['month']} ({m['failed_pct']:.0f}%)" for m in dq["worst_months"])
        lines.append(f"- Highest failure rate by invoice month: {w}.")
    if dq.get("unmatched_po_number_range"):
        lo, hi = dq["unmatched_po_number_range"]
        lines.append(f"- Unmatched PO numbers span {lo:,} to {hi:,}.")
    if dq.get("no_po_match_pct", 0) > 5:
        note = ("\nWhen failures cluster in a few months or a narrow PO-number range, that points to how the data "
                "was assembled rather than to billing behaviour. For that reason these checks are reported as "
                "**data quality**, not used as a machine-learning target: a model trained on them would only "
                "learn the calendar.\n")
    else:
        note = ("\nThese checks are deterministic rules, so they are reported as **data quality** and not used as a "
                "machine-learning target: a model trained on rule-derived labels would only re-learn the rule.\n")
    return "\n".join(lines) + "\n" + note


def write_readme(db_path: Path | str = config.DB_PATH, out: Path | str | None = None) -> Path:
    fm, rm, dq = _json("freight_metrics.json"), _json("risk_metrics.json"), _json("data_quality.json")
    eda = _json("eda_insights.json")
    ref = _json("reference.json", config.MODELS_DIR)
    demo = is_demo(db_path)

    if demo:
        banner = ("> ⚠️ **The results below come from synthetic demo data** generated by "
                  "`src/generate_data.py`. Put your own `inventory.db` in `data/` and run "
                  "`python -m src.run_pipeline` to replace every number here with results from real data.")
    else:
        rng = ref.get("date_range", ["?", "?"])
        banner = (f"> Results below were generated from `inventory.db`: {ref.get('n_invoices', 0):,} invoices, "
                  f"{rng[0]} to {rng[1]}. They update every time the pipeline runs.")

    text = f"""# 🧾 Invoice Intelligence System

End-to-end data science project for finance / supply-chain invoices: **SQL → feature engineering → two
models → data-quality report → Streamlit app.** Built to be honest about what the data can and cannot support.

{banner}

| Module | Task | Compared against |
|---|---|---|
| 01 Freight cost prediction | Regression | A no-ML vendor-ratio rule |
| 02 Late-payment risk | Binary classification | A no-ML vendor payment-history rule |
| Data-quality report | Rule-based checks (not ML) | n/a |

## Results

### Module 01: Freight cost prediction (test set)
{_freight_section(fm, eda, ref)}
### Module 02: Late-payment risk (test set)
{_risk_section(rm)}
### Data-quality findings
{_quality_section(dq)}
Figures are in `reports/figures/`. Full metrics are in `reports/*.json`.

## Project structure

```
app/streamlit_app.py     Streamlit UI (overview, freight predictor, payment risk, data quality, batch scoring, model report)
src/data_loader.py       SQL join of invoices and purchase-order lines (SQLAlchemy), schema validation
src/features.py          Feature engineering + data-quality rules (shared by training and inference)
src/train_freight.py     Module 01: tuning, selection by cross-validation, held-out evaluation
src/train_risk.py        Module 02: same, with a vendor-history baseline
src/data_quality.py      Rule-based data-quality report
src/predict.py           Inference class used by the app
src/make_readme.py       Writes this README from the latest metrics
src/run_pipeline.py      One command to run everything
tests/                   pytest suite (SQL join, features, train/predict round trip, app smoke test)
config.py                Paths, seeds and thresholds
```

## Quick start

```bash
python -m venv .venv
.venv\\Scripts\\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_pipeline         # trains everything and refreshes this README
streamlit run app/streamlit_app.py
pytest -q
```

Put your database at `data/inventory.db` with tables `vendor_invoice` (VendorNumber, VendorName, InvoiceDate,
PONumber, PODate, PayDate, Quantity, Dollars, Freight) and `purchases` (PONumber, VendorNumber, PODate,
ReceivingDate, Quantity, Dollars). If it is missing, a demo database is generated.

## Method notes

- **Joins:** PO lines are aggregated per PO **and vendor**. Joining on PO number alone mixed other vendors' lines
  into an invoice and produced thousands of false mismatches on the real data.
- **Validation:** hyperparameters are tuned with cross-validation on the training split only; the test set is
  used once. The late-payment cut-off is also learned from the training split.
- **No leakage:** payment date and days-to-pay are never model inputs.
- **Baselines first:** both modules are compared with simple business rules, and the README reports whether ML
  actually helps.
- **Explainability:** permutation importance is saved to `reports/` and shown in the app.

## Deploy (Streamlit Community Cloud)

1. `python pin_requirements.py` writes exact package versions to `requirements.txt` (so saved models load identically online).
2. Commit `models/`, `reports/`, `data/processed/invoices.csv` and the code. Do **not** commit the raw `inventory.db`.
3. Push to GitHub, open share.streamlit.io, choose the repository, set the main file to `app/streamlit_app.py`, deploy.

Docker: `docker build -t invoice-intelligence . && docker run -p 8501:8501 invoice-intelligence`.

## Limitations

- Results describe this dataset only; they are not evidence of business impact.
- Payment speed is predicted from invoice-time signals; real deployments would add payment terms and vendor contracts.
- SQLite is used for portability; a production system would read from a warehouse and monitor drift.

## Author

Prisha Verma, [github.com/prisha-2976](https://github.com/prisha-2976). The project layout follows the public
description of Ayushi Mishra's Invoice Intelligence System course; the data investigation, baselines, tests and
app were built on top of it.

## License

MIT
"""
    out = Path(out) if out else config.ROOT / "README.md"
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Wrote {write_readme()}")
