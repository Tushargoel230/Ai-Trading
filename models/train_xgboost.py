from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor


FEATURE_COLS_DEFAULT = [
    "rsi",
    "macd_hist",
    "vwap_dist",
    "volatility",
    "volume_spike",
    "breakout_score",
    "orderbook_imbalance",
    "sentiment_score",
    "macro_0",
    "macro_1",
    "macro_2",
    "macro_3",
    "macro_4",
]


def train_from_dataframe(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_dir_col: str = "y_dir",
    label_ret_col: str = "y_return",
    *,
    model_dir: str = "models",
) -> tuple[str, str]:
    x = df[list(feature_cols)].to_numpy(dtype=float)
    y_dir = df[label_dir_col].to_numpy(dtype=int)
    y_ret = df[label_ret_col].to_numpy(dtype=float)

    # Keep training parameters conservative for tabular features.
    clf = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
    )
    reg = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="reg:squarederror",
    )

    clf.fit(x, y_dir)
    reg.fit(x, y_ret)

    p = Path(model_dir)
    p.mkdir(parents=True, exist_ok=True)
    classifier_path = str(p / "xgb_classifier.joblib")
    regressor_path = str(p / "xgb_regressor.joblib")
    joblib.dump(clf, classifier_path)
    joblib.dump(reg, regressor_path)
    return classifier_path, regressor_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost direction + return models")
    parser.add_argument("--csv", required=True, help="Training dataset CSV")
    parser.add_argument("--model-dir", default="models", help="Where to save joblib models")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    for c in FEATURE_COLS_DEFAULT:
        if c not in df.columns:
            raise ValueError(f"Missing feature column: {c}")
    if "y_dir" not in df.columns or "y_return" not in df.columns:
        raise ValueError("CSV must include 'y_dir' and 'y_return' columns")

    train_from_dataframe(df, feature_cols=FEATURE_COLS_DEFAULT, model_dir=args.model_dir)


if __name__ == "__main__":
    main()

