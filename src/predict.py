"""Inference layer used by the Streamlit app and for batch scoring."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from src.features import FREIGHT_FEATURES, PAYMENT_FEATURES, build_features


class InvoiceIntelligence:
    """Loads both trained models and scores invoices (dicts, lists of dicts or DataFrames)."""

    def __init__(self, models_dir: Path | str = config.MODELS_DIR):
        models_dir = Path(models_dir)
        try:
            self._freight = joblib.load(models_dir / "freight_model.joblib")
            self._risk = joblib.load(models_dir / "risk_model.joblib")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Trained models not found. Run `python -m src.run_pipeline` first.") from exc
        self.freight_model_name = self._freight["name"]
        self.risk_model_name = self._risk["name"]
        self.threshold = self._risk.get("threshold", config.RISK_THRESHOLD)
        self.slow_days = self._risk.get("slow_days_threshold")

    @staticmethod
    def _frame(records) -> pd.DataFrame:
        if isinstance(records, dict):
            records = [records]
        return records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)

    def predict_freight(self, records) -> np.ndarray:
        feats = build_features(self._frame(records))
        return np.clip(self._freight["pipeline"].predict(feats[FREIGHT_FEATURES]), 0, None)

    def predict_risk(self, records) -> pd.DataFrame:
        """Probability that an invoice will be slow to pay. Missing freight is predicted first."""
        df = self._frame(records)
        if "freight" not in df:
            df["freight"] = np.nan
        missing = df["freight"].isna().to_numpy()
        if missing.any():
            df.loc[missing, "freight"] = self.predict_freight(df)[missing]
        feats = build_features(df)
        proba = self._risk["pipeline"].predict_proba(feats[PAYMENT_FEATURES])[:, 1]
        return pd.DataFrame({"slow_payment_probability": proba,
                             "slow_payment_flag": (proba >= self.threshold).astype(int)},
                            index=df.index)

    def score(self, records) -> pd.DataFrame:
        """Predicted freight + slow-payment probability/flag appended to the input."""
        df = self._frame(records)
        out = df.copy()
        out["predicted_freight"] = self.predict_freight(df)
        risk = self.predict_risk(df)
        return pd.concat([out, risk], axis=1)
