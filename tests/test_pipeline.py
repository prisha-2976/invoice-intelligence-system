"""Fast tests: run with `pytest -q` (no network, small synthetic DB)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

import config
from src import data_quality, train_freight, train_risk
from src.data_loader import load_invoices
from src.features import (FREIGHT_FEATURES, PAYMENT_FEATURES, add_payment_label, add_quality_flag,
                          build_features)
from src.generate_data import generate
from src.modeling import VendorRatioBaseline
from src.predict import InvoiceIntelligence


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    db = generate(tmp_path_factory.mktemp("db") / "inventory.db", n_vendors=15, n_po=700, seed=1)
    return build_features(load_invoices(db))


def test_sql_join_one_row_per_invoice(frame):
    assert len(frame) == 700
    assert frame["total_item_dollars"].notna().all()
    assert not frame.duplicated(["vendor_number", "po_number"]).any()


def test_features_present(frame):
    for col in set(FREIGHT_FEATURES) | set(PAYMENT_FEATURES) | {"days_invoice_to_pay"}:
        assert col in frame.columns, col


def test_quality_flag_has_both_classes(frame):
    y = add_quality_flag(frame)["quality_flag"]
    assert set(y.unique()) == {0, 1}


def test_payment_label_uses_given_threshold(frame):
    labelled = add_payment_label(frame, 40)
    assert labelled["slow_payment"].equals((frame["days_invoice_to_pay"] > 40).astype(int))


def test_build_features_handles_minimal_input():
    out = build_features(pd.DataFrame([{"vendor_number": 1, "invoice_quantity": 10, "invoice_dollars": 200.0}]))
    assert out.loc[0, "total_item_quantity"] == 10 and out.loc[0, "qty_diff"] == 0
    assert out.loc[0, "po_matched"] == 1
    assert np.isnan(out.loc[0, "days_po_to_invoice"])  # imputed later by the pipeline


def test_vendor_ratio_baseline_never_explodes():
    X = pd.DataFrame({"vendor_number": ["a", "a", "b"], "invoice_dollars": [100.0, 200.0, 300.0]})
    model = VendorRatioBaseline().fit(X, pd.Series([10.0, 20.0, 60.0]))
    pred = model.predict(pd.DataFrame({"vendor_number": ["a", "zzz"], "invoice_dollars": [1000.0, 5e6]}))
    assert pred[0] == pytest.approx(100.0)
    assert np.isfinite(pred).all() and pred[1] < 5e6  # unseen vendor -> global ratio, bounded


def test_invoice_whose_po_belongs_to_another_vendor_is_flagged(tmp_path):
    """Real-data case: the PO number exists but its lines belong to a different vendor."""
    db = generate(tmp_path / "inv.db", n_vendors=15, n_po=300, seed=2)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE vendor_invoice SET VendorNumber = -1, VendorName = 'Other' "
                    "WHERE PONumber IN (SELECT PONumber FROM vendor_invoice ORDER BY PONumber LIMIT 60)")
    df = build_features(load_invoices(db))
    assert (df["po_matched"] == 0).sum() == 60
    assert add_quality_flag(df).loc[df["po_matched"] == 0, "quality_flag"].eq(1).all()
    report = data_quality.quality_report(df, reports_dir=tmp_path)
    assert report["no_po_match"] == 60 and (tmp_path / "data_quality.json").exists()


def test_train_and_predict_roundtrip(frame, tmp_path):
    train_freight.train(frame, models_dir=tmp_path, reports_dir=tmp_path, n_iter=1)
    metrics = train_risk.train(frame, models_dir=tmp_path, reports_dir=tmp_path, n_iter=1)
    assert "vendor_history_baseline" in metrics
    engine = InvoiceIntelligence(tmp_path)

    vendor = frame["vendor_number"].iloc[0]
    rec = {"vendor_number": vendor, "invoice_quantity": 200, "invoice_dollars": 3000.0,
           "po_date": "2024-03-01", "invoice_date": "2024-03-15"}
    scored = engine.score(rec)
    assert scored["predicted_freight"].iloc[0] > 0
    assert 0 <= scored["slow_payment_probability"].iloc[0] <= 1

    # Unseen vendor and missing dates must not crash
    assert engine.score({**rec, "vendor_number": "999999"}).shape[0] == 1
    assert engine.score({"vendor_number": vendor, "invoice_quantity": 5, "invoice_dollars": 50.0}).shape[0] == 1


def test_risk_training_skips_gracefully_when_payment_days_do_not_vary(frame, tmp_path):
    flat = frame.copy()
    flat["days_invoice_to_pay"] = 30
    assert "skipped" in train_risk.train(flat, models_dir=tmp_path, reports_dir=tmp_path, n_iter=1)


def test_app_starts_without_exceptions():
    """Smoke-test the Streamlit app with Streamlit's built-in test runner."""
    pytest.importorskip("streamlit")
    if not (config.MODELS_DIR / "risk_model.joblib").exists():
        pytest.skip("models not trained yet; run python -m src.run_pipeline")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    assert not at.exception
