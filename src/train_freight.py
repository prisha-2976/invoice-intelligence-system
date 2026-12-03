"""Module 01 - Freight cost prediction (regression).

Compares a vendor-ratio business-rule baseline, Random Forest and XGBoost. Tree models are tuned with
RandomizedSearchCV; the best model is chosen on cross-validated RMSE (training data
only), then reported once on the untouched test set.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from xgboost import XGBRegressor

import config
from src.features import FREIGHT_FEATURES
from src.modeling import VendorRatioBaseline, full_pipeline


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def _candidates():
    rs = config.RANDOM_STATE
    return {
        "vendor_ratio_baseline": (VendorRatioBaseline(), None),
        "random_forest": (
            full_pipeline(FREIGHT_FEATURES, RandomForestRegressor(random_state=rs, n_jobs=-1)),
            {"model__n_estimators": [150, 250], "model__max_depth": [None, 12, 20],
             "model__min_samples_leaf": [1, 3, 5], "model__max_features": [0.6, 0.8, 1.0]}),
        "xgboost": (
            full_pipeline(FREIGHT_FEATURES, XGBRegressor(random_state=rs, n_jobs=2,
                                                         objective="reg:squarederror")),
            {"model__n_estimators": [200, 400], "model__max_depth": [3, 4, 6],
             "model__learning_rate": [0.03, 0.07, 0.1], "model__subsample": [0.7, 0.9, 1.0],
             "model__colsample_bytree": [0.7, 0.9, 1.0], "model__min_child_weight": [1, 3, 5]}),
    }


def train(df: pd.DataFrame, models_dir: Path | str = config.MODELS_DIR,
          reports_dir: Path | str = config.REPORTS_DIR, n_iter: int = config.N_SEARCH_ITER) -> dict:
    """``df`` must be the output of ``build_features`` (with freight)."""
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    data = df[df["freight"].notna() & (df["freight"] > 0)].reset_index(drop=True)
    X, y = data[FREIGHT_FEATURES], data["freight"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE,
                                              random_state=config.RANDOM_STATE)
    cv = KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    results, fitted = {}, {}
    for name, (pipe, grid) in _candidates().items():
        if grid:
            search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=cv,
                                        scoring="neg_root_mean_squared_error",
                                        random_state=config.RANDOM_STATE, n_jobs=1)
            search.fit(X_tr, y_tr)
            model, cv_rmse = search.best_estimator_, -search.best_score_
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        else:
            cv_rmse = -cross_val_score(pipe, X_tr, y_tr, cv=cv,
                                       scoring="neg_root_mean_squared_error").mean()
            model, best_params = pipe.fit(X_tr, y_tr), {}
        pred = model.predict(X_te)
        results[name] = {"cv_RMSE": float(cv_rmse), "test": regression_metrics(y_te, pred),
                         "best_params": best_params}
        fitted[name] = model
        print(f"[freight] {name:15s} cv_RMSE={cv_rmse:8.2f}  test_MAE={results[name]['test']['MAE']:.2f}"
              f"  test_RMSE={results[name]['test']['RMSE']:.2f}  R2={results[name]['test']['R2']:.3f}")

    best_name = min(results, key=lambda n: results[n]["cv_RMSE"])
    best = fitted[best_name]
    pred = best.predict(X_te)

    # Explainability: permutation importance on held-out data (model-agnostic)
    imp = permutation_importance(best, X_te, y_te, n_repeats=5, random_state=config.RANDOM_STATE,
                                 scoring="neg_root_mean_squared_error")
    importance = (pd.DataFrame({"feature": FREIGHT_FEATURES, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False))
    importance.to_csv(reports_dir / "freight_feature_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(y_te, pred, s=8, alpha=0.5)
    lim = [0, max(y_te.max(), pred.max())]
    axes[0].plot(lim, lim, "r--", lw=1)
    axes[0].set(xlabel="Actual freight ($)", ylabel="Predicted freight ($)",
                title=f"Predicted vs actual ({best_name})")
    top = importance.head(8).iloc[::-1]
    axes[1].barh(top["feature"], top["importance"])
    axes[1].set(xlabel="RMSE increase when shuffled ($)", title="Feature importance")
    fig.tight_layout()
    fig.savefig(reports_dir / "figures" / "freight_model.png", dpi=130)
    plt.close(fig)

    joblib.dump({"pipeline": best, "features": FREIGHT_FEATURES, "name": best_name},
                models_dir / "freight_model.joblib")
    metrics = {"best_model": best_name, "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "models": results}
    (reports_dir / "freight_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[freight] best model: {best_name}")
    return metrics
