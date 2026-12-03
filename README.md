# 🧾 Invoice Intelligence System

End-to-end data science project for finance / supply-chain invoices: **SQL → feature engineering → two
models → data-quality report → Streamlit app.** Built to be honest about what the data can and cannot support.

> Results below were generated from `inventory.db`: 5,543 invoices, 2024-01-04 to 2025-01-10. They update every time the pipeline runs.

| Module | Task | Compared against |
|---|---|---|
| 01 Freight cost prediction | Regression | A no-ML vendor-ratio rule |
| 02 Late-payment risk | Binary classification | A no-ML vendor payment-history rule |
| Data-quality report | Rule-based checks (not ML) | n/a |

## Results

### Module 01: Freight cost prediction (test set)
| Model | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| Vendor-ratio rule (no ML) **(deployed)** | $21.24 | $124.90 | 0.970 | 7% |
| Random Forest (tuned) | $26.01 | $117.49 | 0.973 | 16% |
| XGBoost (tuned) | $28.66 | $123.85 | 0.970 | 108% |

A simple vendor-ratio rule (freight = the vendor's typical freight-to-invoice-value ratio × invoice dollars) is within 0.003 R² of the best ML model, so the learning adds little. Testing against this baseline is what revealed it.

In relative terms the rule is also the most accurate (MAPE 7% versus Random Forest (tuned) 16%, XGBoost (tuned) 108%): the tree models struggle on small invoices, while a proportional rule scales naturally.

Freight is a nearly constant ≈0.50% of invoice value across vendors (vendor ratios 0.49% to 0.52%, 10th to 90th percentile). That is why a one-line rule is enough. Real freight usually also depends on weight, distance and carrier, so such a flat pattern suggests flat-rate allocation or a constructed dataset.

### Module 02: Late-payment risk (test set)
An invoice counts as **slow** if it takes more than **40 days** to be paid (the 75th percentile of the training data); 22% of invoices are slow. Test set: 1,109 invoices.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Vendor-history rule (no ML) | 0.500 | 0.008 | 0.016 | 0.528 |
| Logistic Regression | 0.374 | 0.684 | 0.483 | 0.733 |
| Random Forest (tuned) | 0.394 | 0.709 | 0.507 | 0.768 |
| XGBoost (tuned) **(deployed)** | 0.365 | 0.758 | 0.493 | 0.760 |

The ML model improves ROC-AUC by 0.233 over the vendor-history rule, so it finds signal beyond a vendor's typical payment time.

### Data-quality findings
- **1,336** of 5,543 invoices (24.1%) fail at least one rule-based check.
- **1,336** (24.1%) have no purchase-order lines for their own vendor and PO number.
- Among invoices that do match, 0 have a quantity mismatch and 0 a dollar mismatch; 0 had goods arrive later than the limit.
- Highest failure rate by invoice month: 2025-01 (100%), 2024-12 (98%), 2024-11 (98%).
- Unmatched PO numbers span 12,311 to 13,661.

When failures cluster in a few months or a narrow PO-number range, that points to how the data was assembled rather than to billing behaviour. For that reason these checks are reported as **data quality**, not used as a machine-learning target: a model trained on them would only learn the calendar.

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
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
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

## Data

The invoice data comes from a publicly shared `inventory.db` file (source: <https://drive.google.com/file/d/1uDueh1hCUDPuQ6qdtIe7gv8qpH4iI5_G/view>).
I did not create this dataset and do not claim ownership of it; `data/processed/invoices.csv` is a
processed extract used only for this educational project. If the data owner asks for it to be removed,
I will remove it.

## Author

Prisha Verma, [github.com/prisha-2976](https://github.com/prisha-2976).

## License

MIT
