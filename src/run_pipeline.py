"""End-to-end pipeline: DB -> SQL join -> features -> quality report -> EDA -> train -> README.

Usage:
    python -m src.run_pipeline                 # uses data/inventory.db (creates a demo DB if missing)
    python -m src.run_pipeline --db path/to/inventory.db
    python -m src.run_pipeline --skip-eda
"""
from __future__ import annotations

import argparse
from pathlib import Path

import config
from src import data_quality, eda, make_readme, train_freight, train_risk
from src.data_loader import load_invoices
from src.features import build_features
from src.generate_data import generate
from src.reference import save_reference


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(config.DB_PATH), help="path to inventory.db")
    parser.add_argument("--skip-eda", action="store_true")
    parser.add_argument("--n-iter", type=int, default=config.N_SEARCH_ITER,
                        help="hyperparameter search iterations per model")
    args = parser.parse_args(argv)

    db = Path(args.db)
    if not db.exists():
        print(f"No database at {db} - generating a demo database.")
        generate(db)

    print("Loading and joining invoice data with SQL ...")
    df = build_features(load_invoices(db))
    print(f"  {len(df):,} invoices loaded")

    # Compact table for the app: lets it run without the (large) raw database.
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_CSV, index=False)

    save_reference(df)
    print("Checking data quality ...")
    dq = data_quality.quality_report(df)
    print(f"  {dq['no_po_match']:,} invoices ({dq['no_po_match_pct']:.1f}%) have no PO lines for their vendor; "
          f"{dq['failing_any_check']:,} fail at least one check")
    if not args.skip_eda:
        print("Running EDA ...")
        eda.run_eda(df)
    print("Training freight model ...")
    train_freight.train(df, n_iter=args.n_iter)
    print("Training late-payment risk model ...")
    train_risk.train(df, n_iter=args.n_iter)
    make_readme.write_readme(db)
    print("Done. README.md refreshed from your results. Launch the app with: "
          "streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
