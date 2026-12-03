"""Invoice Intelligence System - Streamlit app.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src.data_loader import load_invoices
from src.data_quality import quality_table
from src.features import build_features
from src.generate_data import generate
from src.predict import InvoiceIntelligence
from src.reference import load_reference

st.set_page_config(page_title="Invoice Intelligence System", page_icon="🧾", layout="wide")


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading models ...")
def get_engine_models():
    return InvoiceIntelligence()


@st.cache_data(show_spinner="Loading invoices ...")
def get_data() -> pd.DataFrame:
    """Prefer the compact processed table (works online); fall back to the database."""
    if config.PROCESSED_CSV.exists():
        df = pd.read_csv(config.PROCESSED_CSV)
    else:
        if not config.DB_PATH.exists():
            generate(config.DB_PATH)  # demo data so a fresh clone still works
        df = build_features(load_invoices())
    return quality_table(df)


@st.cache_data
def get_reference() -> dict:
    return load_reference()


def read_json(name: str) -> dict:
    path = config.REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


try:
    models = get_engine_models()
    ref = get_reference()
except FileNotFoundError:
    st.error("Trained models not found. Run `python -m src.run_pipeline` first, then reload.")
    st.stop()

vendor_options = {f"{name} ({vid})": vid for vid, name in ref["vendors"].items()}
defaults = ref["defaults"]

st.sidebar.title("🧾 Invoice Intelligence")
page = st.sidebar.radio("Navigate", ["Overview", "Freight predictor", "Payment-delay risk",
                                     "Data quality", "Batch scoring", "Model report"])
st.sidebar.caption(f"Freight model: **{models.freight_model_name}**  \n"
                   f"Payment model: **{models.risk_model_name}**")


# ---------- pages ----------
def page_overview():
    df = get_data()
    st.title("Invoice Intelligence System")
    st.caption("Freight prediction, late-payment risk and data-quality checks for vendor invoices.")
    c = st.columns(4)
    c[0].metric("Invoices", f"{len(df):,}")
    c[1].metric("Total freight", f"${df['freight'].sum():,.0f}")
    c[2].metric("Freight % of spend", f"{df['freight'].sum() / df['invoice_dollars'].sum():.2%}")
    c[3].metric("Failing quality checks", f"{df['quality_flag'].mean():.1%}")

    left, right = st.columns(2)
    d = df.copy()
    d["month"] = pd.to_datetime(d["invoice_date"]).dt.to_period("M").dt.to_timestamp()
    monthly = d.groupby("month", as_index=False)["freight"].sum()
    left.plotly_chart(px.line(monthly, x="month", y="freight", markers=True,
                              title="Monthly freight spend"), width="stretch")
    top = d.groupby("vendor_name", as_index=False)["freight"].sum().nlargest(10, "freight")
    right.plotly_chart(px.bar(top.iloc[::-1], x="freight", y="vendor_name", orientation="h",
                              title="Top 10 vendors by freight spend"), width="stretch")

    left, right = st.columns(2)
    samp = d.sample(min(len(d), 1500), random_state=1)
    left.plotly_chart(px.scatter(samp, x="invoice_dollars", y="freight", log_x=True, log_y=True,
                                 opacity=0.4, title="Freight vs invoice value"), width="stretch")
    slow = (d.dropna(subset=["days_invoice_to_pay"]).groupby("vendor_name")
            .agg(invoices=("po_number", "count"), median_days=("days_invoice_to_pay", "median"))
            .query("invoices >= 30").nlargest(10, "median_days").reset_index())
    right.plotly_chart(px.bar(slow.iloc[::-1], x="median_days", y="vendor_name", orientation="h",
                              title="Slowest-paid vendors (median days, min. 30 invoices)"),
                       width="stretch")


def page_freight():
    st.header("Freight cost predictor")
    st.write("Estimate freight for an incoming invoice and compare it with the vendor's history.")
    with st.form("freight_form"):
        c1, c2 = st.columns(2)
        vendor_label = c1.selectbox("Vendor", list(vendor_options))
        qty = c1.number_input("Invoice quantity", 1, 1_000_000, int(defaults["invoice_quantity"]))
        dollars = c1.number_input("Invoice dollars ($)", 1.0, 10_000_000.0,
                                  float(round(defaults["invoice_dollars"], 2)))
        lines = c2.number_input("PO line items", 1, 5000, int(defaults["line_items"]))
        po_date = c2.date_input("PO date", pd.Timestamp("2016-06-01"))
        inv_date = c2.date_input("Invoice date", pd.Timestamp("2016-06-15"))
        go = st.form_submit_button("Predict freight", type="primary")
    if go:
        vid = vendor_options[vendor_label]
        rec = {"vendor_number": vid, "invoice_quantity": qty, "invoice_dollars": dollars,
               "total_item_quantity": qty, "line_items": lines, "po_date": str(po_date),
               "invoice_date": str(inv_date)}
        pred = float(models.predict_freight(rec)[0])
        stats = ref["vendor_stats"].get(vid, {})
        c = st.columns(3)
        c[0].metric("Predicted freight", f"${pred:,.2f}")
        c[1].metric("As % of invoice value", f"{pred / dollars:.2%}")
        if stats:
            c[2].metric("Vendor median freight", f"${stats['median_freight']:,.2f}")
        st.caption(f"Model: {models.freight_model_name}. Typical error is on the Model report page.")


def page_payment():
    st.header("Payment-delay risk")
    if models.slow_days is None:
        st.info("The payment model was not trained on this data.")
        return
    st.write(f"Predicts whether an invoice will be **slow to pay** (more than "
             f"**{models.slow_days:.0f} days** from invoice to payment, the slowest quarter historically) "
             "using only information available when the invoice arrives.")
    with st.form("risk_form"):
        c1, c2 = st.columns(2)
        vendor_label = c1.selectbox("Vendor", list(vendor_options))
        inv_qty = c1.number_input("Invoice quantity", 1, 1_000_000, int(defaults["invoice_quantity"]))
        inv_dollars = c1.number_input("Invoice dollars ($)", 1.0, 10_000_000.0,
                                      float(round(defaults["invoice_dollars"], 2)))
        freight = c2.number_input("Freight billed ($)", 0.0, 1_000_000.0, 0.0,
                                  help="Leave 0 to use the predicted freight.")
        po_date = c2.date_input("PO date", pd.Timestamp("2016-06-01"))
        inv_date = c2.date_input("Invoice date", pd.Timestamp("2016-06-20"))
        matched = c2.checkbox("PO lines found for this vendor + PO number", value=True)
        go = st.form_submit_button("Assess payment risk", type="primary")
    if go:
        vid = vendor_options[vendor_label]
        rec = {"vendor_number": vid, "invoice_quantity": inv_qty, "invoice_dollars": inv_dollars,
               "po_date": str(po_date), "invoice_date": str(inv_date), "po_matched": int(matched)}
        if freight > 0:
            rec["freight"] = freight
        out = models.score(rec).iloc[0]
        prob = float(out["slow_payment_probability"])
        stats = ref["vendor_stats"].get(vid, {})
        c = st.columns(3)
        c[0].metric("Probability of slow payment", f"{prob:.1%}")
        c[1].metric("Prediction", "SLOW" if out["slow_payment_flag"] else "NORMAL")
        if stats.get("median_days_to_pay") == stats.get("median_days_to_pay"):
            c[2].metric("Vendor's typical days to pay", f"{stats['median_days_to_pay']:.0f}")
        (st.warning if out["slow_payment_flag"] else st.success)(
            "Likely to settle slowly: plan cash flow accordingly." if out["slow_payment_flag"]
            else "Expected to settle within the usual time.")


def page_quality():
    st.header("Data quality")
    st.write("Rule-based checks (not machine learning): does each invoice match the purchase-order lines "
             "of its own vendor, and do quantities, dollars and delivery times agree?")
    d = get_data()
    c = st.columns(4)
    c[0].metric("Invoices", f"{len(d):,}")
    c[1].metric("Failing any check", f"{int(d['quality_flag'].sum()):,}")
    c[2].metric("No PO match", f"{int(d['no_po_match'].sum()):,}")
    c[3].metric("Matched, but mismatch", f"{int((d['qty_mismatch'] | d['dollar_mismatch']).sum()):,}")
    by = d.groupby("month", as_index=False).agg(invoices=("quality_flag", "size"), failed=("quality_flag", "sum"))
    by["failed_pct"] = by["failed"] / by["invoices"] * 100
    st.plotly_chart(px.bar(by, x="month", y="failed_pct", title="% of invoices failing checks, by month"),
                    width="stretch")
    rules = st.multiselect("Show invoices failing", ["no_po_match", "qty_mismatch", "dollar_mismatch",
                                                     "late_receiving"], default=["no_po_match"])
    mask = d[rules].any(axis=1) if rules else d["quality_flag"] == 1
    cols = ["po_number", "vendor_name", "invoice_date", "invoice_quantity", "total_item_quantity",
            "invoice_dollars", "total_item_dollars", "no_po_match", "qty_mismatch", "dollar_mismatch",
            "late_receiving"]
    table = d.loc[mask, cols]
    st.caption(f"{len(table):,} invoices")
    st.dataframe(table.head(500), width="stretch", hide_index=True)
    st.download_button("Download full list (CSV)", table.to_csv(index=False), "failed_quality_checks.csv")


TEMPLATE_COLS = ["vendor_number", "invoice_date", "po_date", "invoice_quantity", "invoice_dollars",
                 "freight", "po_matched"]


def page_batch():
    st.header("Batch scoring")
    st.write("Upload a CSV of invoices to get predicted freight and a slow-payment probability for each row.")
    example = pd.DataFrame([{
        "vendor_number": next(iter(ref["vendors"])), "invoice_date": "2016-06-20", "po_date": "2016-06-01",
        "invoice_quantity": 450, "invoice_dollars": 7200.0, "freight": "", "po_matched": 1}])[TEMPLATE_COLS]
    st.download_button("Download CSV template", example.to_csv(index=False), "invoice_template.csv")
    up = st.file_uploader("Invoices CSV", type="csv")
    if up is None:
        return
    df = pd.read_csv(up)
    required = {"vendor_number", "invoice_quantity", "invoice_dollars"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing required columns: {sorted(missing)}")
        return
    scored = models.score(df)
    st.success(f"Scored {len(scored):,} invoices: {int(scored['slow_payment_flag'].sum())} predicted slow.")
    st.dataframe(scored, width="stretch")
    st.download_button("Download scored CSV", scored.to_csv(index=False), "scored_invoices.csv")


def page_report():
    st.header("Model report")
    fm, rm, dq = read_json("freight_metrics.json"), read_json("risk_metrics.json"), read_json("data_quality.json")
    if not fm:
        st.info("Run the pipeline to generate metrics.")
        return
    st.subheader("Freight cost prediction (regression)")
    rows = [{"model": n, "CV RMSE": v["cv_RMSE"], **v["test"]} for n, v in fm["models"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
    st.caption(f"Selected on cross-validated RMSE: **{fm['best_model']}**. "
               "`vendor_ratio_baseline` is a no-ML rule: vendor's typical freight % x invoice dollars.")
    img = config.FIGURES_DIR / "freight_model.png"
    if img.exists():
        st.image(str(img))

    st.subheader("Late-payment risk (classification)")
    if not rm or "skipped" in rm:
        st.info("Not trained: " + (rm.get("skipped", "run the pipeline") if rm else "run the pipeline"))
    else:
        rows = [{"model": "vendor_history_baseline (no ML)", **{k: x for k, x in rm["vendor_history_baseline"].items()
                                                                 if k != "confusion"}}]
        rows += [{"model": n, "CV ROC-AUC": v["cv_ROC_AUC"], **{k: x for k, x in v["test"].items() if k != "confusion"}}
                 for n, v in rm["models"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)
        st.caption(f"Slow = more than {rm['slow_days_threshold']:.0f} days to pay "
                   f"({rm['positive_rate']:.0%} of invoices). Selected on cross-validated ROC-AUC: "
                   f"**{rm['best_model']}**.")
        img = config.FIGURES_DIR / "risk_model.png"
        if img.exists():
            st.image(str(img))

    if dq:
        st.subheader("Data-quality finding")
        st.info(f"{dq['no_po_match']:,} of {dq['invoices']:,} invoices ({dq['no_po_match_pct']:.1f}%) have no "
                "purchase-order lines for their own vendor. These are reported as data quality, not used as an "
                "ML target. See the Data quality page.")


{"Overview": page_overview, "Freight predictor": page_freight, "Payment-delay risk": page_payment,
 "Data quality": page_quality, "Batch scoring": page_batch, "Model report": page_report}[page]()
