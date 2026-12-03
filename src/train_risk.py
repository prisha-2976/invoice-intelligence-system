"""Module 02 - Late-payment risk (binary classification).

Question: using only signals available when an invoice arrives, which invoices will be
SLOW to pay (more than the 75th percentile of historical days-to-pay)? Useful for cash-flow
planning and for deciding which invoices to chase or prioritise.

Models: logistic regression, Random Forest, XGBoost (tuned, selected by cross-validated
ROC-AUC on training data) and a no-ML baseline that predicts from each vendor's historical
median days-to-pay. The slow cut-off is learned from the TRAINING split only.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

import config
from src.features import PAYMENT_FEATURES
from src.modeling import full_pipeline


def classification_metrics(y_true, score, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, score)),
        "PR_AUC": float(average_precision_score(y_true, score)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _candidates(pos_weight: float):
    rs = config.RANDOM_STATE
    return {
        "logistic_regression": (
            full_pipeline(PAYMENT_FEATURES, LogisticRegression(max_iter=3000, class_weight="balanced"),
                          encoding="onehot", scale="quantile"),
            {"model__C": [0.1, 1.0, 10.0]}),
        "random_forest": (
            full_pipeline(PAYMENT_FEATURES, RandomForestClassifier(
                random_state=rs, n_jobs=-1, class_weight="balanced_subsample")),
            {"model__n_estimators": [150, 250], "model__max_depth": [None, 8, 16],
             "model__min_samples_leaf": [1, 3, 5, 10], "model__max_features": ["sqrt", 0.6]}),
        "xgboost": (
            full_pipeline(PAYMENT_FEATURES, XGBClassifier(
                random_state=rs, n_jobs=2, scale_pos_weight=pos_weight, eval_metric="logloss")),
            {"model__n_estimators": [150, 300], "model__max_depth": [2, 3, 4],
             "model__learning_rate": [0.03, 0.07, 0.1], "model__subsample": [0.7, 0.9, 1.0],
             "model__colsample_bytree": [0.7, 0.9, 1.0], "model__min_child_weight": [1, 3, 5]}),
    }


def _skip(reports_dir: Path, reason: str) -> dict:
    print(f"[risk]    SKIPPED: {reason}")
    metrics = {"skipped": reason}
    (reports_dir / "risk_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def train(df: pd.DataFrame, models_dir: Path | str = config.MODELS_DIR,
          reports_dir: Path | str = config.REPORTS_DIR, n_iter: int = config.N_SEARCH_ITER) -> dict:
    """``df`` must be the output of ``build_features`` (needs freight and days_invoice_to_pay)."""
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    data = df.dropna(subset=["freight", "days_invoice_to_pay"]).reset_index(drop=True)
    if data["days_invoice_to_pay"].nunique() < 3:
        return _skip(reports_dir, "days from invoice to payment barely varies in this data")

    tr_idx, te_idx = train_test_split(data.index, test_size=config.TEST_SIZE,
                                      random_state=config.RANDOM_STATE)
    slow_days = float(data.loc[tr_idx, "days_invoice_to_pay"].quantile(config.SLOW_PAYMENT_QUANTILE))
    y = (data["days_invoice_to_pay"] > slow_days).astype(int)
    y_tr, y_te = y.loc[tr_idx], y.loc[te_idx]
    if y_tr.sum() < 30 or y_te.sum() < 5:
        return _skip(reports_dir, f"too few 'slow' invoices to learn from (cut-off {slow_days:.0f} days)")
    X_tr, X_te = data.loc[tr_idx, PAYMENT_FEATURES], data.loc[te_idx, PAYMENT_FEATURES]

    pos_weight = float((y_tr == 0).sum() / y_tr.sum())
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    # No-ML baseline: a vendor's own history
    vendor_med = data.loc[tr_idx].groupby("vendor_number")["days_invoice_to_pay"].median()
    base_score = data.loc[te_idx, "vendor_number"].map(vendor_med).fillna(
        data.loc[tr_idx, "days_invoice_to_pay"].median())
    baseline = classification_metrics(y_te, base_score, (base_score > slow_days).astype(int))
    print(f"[risk]    slow = more than {slow_days:.0f} days to pay ({y.mean():.1%} of invoices)")
    print(f"[risk]    vendor_history_baseline test_F1={baseline['F1']:.3f} AUC={baseline['ROC_AUC']:.3f}")

    results, fitted = {}, {}
    for name, (pipe, grid) in _candidates(pos_weight).items():
        n_combos = 1
        for v in grid.values():
            n_combos *= len(v)
        search = RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, n_combos), cv=cv, scoring="roc_auc",
                                    random_state=config.RANDOM_STATE, n_jobs=1)
        search.fit(X_tr, y_tr)
        model = search.best_estimator_
        proba = model.predict_proba(X_te)[:, 1]
        results[name] = {
            "cv_ROC_AUC": float(search.best_score_),
            "test": classification_metrics(y_te, proba, (proba >= config.RISK_THRESHOLD).astype(int)),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        }
        fitted[name] = model
        t = results[name]["test"]
        print(f"[risk]    {name:19s} cv_AUC={search.best_score_:.3f}  test_AUC={t['ROC_AUC']:.3f}  "
              f"F1={t['F1']:.3f}  P={t['precision']:.3f} R={t['recall']:.3f}")

    best_name = max(results, key=lambda n: results[n]["cv_ROC_AUC"])
    best = fitted[best_name]
    proba = best.predict_proba(X_te)[:, 1]

    imp = permutation_importance(best, X_te, y_te, n_repeats=5, scoring="roc_auc",
                                 random_state=config.RANDOM_STATE)
    importance = (pd.DataFrame({"feature": PAYMENT_FEATURES, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False))
    importance.to_csv(reports_dir / "risk_feature_importance.csv", index=False)
    print("[risk]    top signals: " + ", ".join(
        f"{r.feature} ({r.importance:.3f})" for r in importance.head(4).itertuples()))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    RocCurveDisplay.from_predictions(y_te, proba, ax=axes[0], name=best_name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC curve (held-out test set)")
    top = importance.head(8).iloc[::-1]
    axes[1].barh(top["feature"], top["importance"])
    axes[1].set(xlabel="ROC-AUC drop when shuffled", title="Feature importance")
    fig.tight_layout()
    fig.savefig(reports_dir / "figures" / "risk_model.png", dpi=130)
    plt.close(fig)

    joblib.dump({"pipeline": best, "features": PAYMENT_FEATURES, "name": best_name,
                 "threshold": config.RISK_THRESHOLD, "slow_days_threshold": slow_days},
                models_dir / "risk_model.joblib")
    metrics = {"best_model": best_name, "slow_days_threshold": slow_days,
               "slow_quantile": config.SLOW_PAYMENT_QUANTILE, "positive_rate": float(y.mean()),
               "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "vendor_history_baseline": baseline, "models": results}
    (reports_dir / "risk_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[risk]    best model: {best_name}")
    return metrics
