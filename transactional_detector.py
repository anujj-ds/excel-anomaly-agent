"""
Transactional Anomaly Detector

Combines three detection layers for transaction-style data (expenses,
sales, payments):
  1. Business rules   - duplicate payments, weekend transactions, round numbers
  2. Statistical       - Z-score per category (category-aware, not global)
  3. ML (IsolationForest) - multivariate pattern anomalies

Returns a single DataFrame of flagged rows with a "flags" column listing
every reason(s) it was caught, so overlapping detections aren't lost.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest


def _add_flag(flags_dict, idx, reason):
    flags_dict.setdefault(idx, []).append(reason)


def detect_duplicate_payments(df, flags, amount_col="Amount", vendor_col="Vendor",
                                date_col="Date", window_days=2):
    df_sorted = df.sort_values(date_col)
    grouped = df_sorted.groupby([vendor_col, amount_col])
    for _, group in grouped:
        if len(group) < 2:
            continue
        dates = group[date_col].tolist()
        idxs = group.index.tolist()
        for i in range(len(dates) - 1):
            if abs((dates[i + 1] - dates[i]).days) <= window_days:
                _add_flag(flags, idxs[i], "duplicate_payment")
                _add_flag(flags, idxs[i + 1], "duplicate_payment")


def detect_weekend_transactions(df, flags, date_col="Date"):
    weekend_mask = pd.to_datetime(df[date_col]).dt.weekday >= 5
    for idx in df[weekend_mask].index:
        _add_flag(flags, idx, "weekend_transaction")


def detect_round_numbers(df, flags, amount_col="Amount", threshold=1000):
    # Flags amounts that are suspiciously round (multiples of the threshold)
    round_mask = (df[amount_col] % threshold == 0) & (df[amount_col] >= threshold)
    for idx in df[round_mask].index:
        _add_flag(flags, idx, "round_number")


def detect_category_zscore(df, flags, amount_col="Amount", category_col="Category", z_thresh=3.0):
    for category, group in df.groupby(category_col):
        mean = group[amount_col].mean()
        std = group[amount_col].std()
        if std == 0 or pd.isna(std):
            continue
        z_scores = (group[amount_col] - mean) / std
        outlier_idxs = group.index[np.abs(z_scores) > z_thresh]
        for idx in outlier_idxs:
            _add_flag(flags, idx, "amount_outlier_zscore")


def detect_iqr_outliers(df, flags, amount_col="Amount", category_col="Category", multiplier=1.5):
    for category, group in df.groupby(category_col):
        q1 = group[amount_col].quantile(0.25)
        q3 = group[amount_col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        outlier_idxs = group.index[(group[amount_col] < lower) | (group[amount_col] > upper)]
        for idx in outlier_idxs:
            _add_flag(flags, idx, "amount_outlier_iqr")


def detect_isolation_forest(df, flags, amount_col="Amount", category_col="Category",
                              date_col="Date", contamination=0.03):
    features = pd.DataFrame()
    features["amount"] = df[amount_col]
    features["day_of_week"] = pd.to_datetime(df[date_col]).dt.weekday
    features["day_of_month"] = pd.to_datetime(df[date_col]).dt.day
    # one-hot encode category so the model has multivariate signal
    cat_dummies = pd.get_dummies(df[category_col], prefix="cat")
    features = pd.concat([features, cat_dummies], axis=1)

    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(features)  # -1 = anomaly, 1 = normal

    anomaly_idxs = df.index[preds == -1]
    for idx in anomaly_idxs:
        _add_flag(flags, idx, "multivariate_pattern_ml")


def run_transactional_detection(df: pd.DataFrame,
                                  amount_col="Amount",
                                  category_col="Category",
                                  vendor_col="Vendor",
                                  date_col="Date") -> pd.DataFrame:
    """
    Runs all detection layers and returns the original DataFrame filtered
    to flagged rows only, with an added 'flags' column (list of reasons)
    and 'flag_count' column (how many methods caught it - a rough severity signal).
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    flags = {}  # idx -> list of reasons

    detect_duplicate_payments(df, flags, amount_col, vendor_col, date_col)
    detect_weekend_transactions(df, flags, date_col)
    detect_round_numbers(df, flags, amount_col)
    detect_category_zscore(df, flags, amount_col, category_col)
    detect_iqr_outliers(df, flags, amount_col, category_col)
    detect_isolation_forest(df, flags, amount_col, category_col, date_col)

    if not flags:
        return df.iloc[0:0].assign(flags=[], flag_count=[])

    flagged_idxs = list(flags.keys())
    result = df.loc[flagged_idxs].copy()
    result["flags"] = [flags[idx] for idx in flagged_idxs]
    result["flag_count"] = result["flags"].apply(len)
    result = result.sort_values("flag_count", ascending=False)
    return result


if __name__ == "__main__":
    df = pd.read_excel("/home/claude/excel-anomaly-agent/data/synthetic_expenses.xlsx")
    flagged = run_transactional_detection(df)
    print(f"Total rows: {len(df)}")
    print(f"Flagged rows: {len(flagged)}")
    print()
    print(flagged[["Date", "Category", "Vendor", "Amount", "flags", "flag_count"]].to_string())

    # Tally flag types
    all_flags = [f for flags_list in flagged["flags"] for f in flags_list]
    print()
    print("Flag type counts:")
    print(pd.Series(all_flags).value_counts())
