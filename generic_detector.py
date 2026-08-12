"""
Generic Detector

Fallback for sheets that don't match the transactional or balance-sheet
pattern - most commonly multi-column numeric time-series data (economic
indicators, KPI trackers, sensor logs, etc).

Three checks, each aware that this is likely sequential/time-series data:
  1. Rolling Z-score per numeric column (vs. a moving window, not a flat
     dataset-wide average - more meaningful for series that drift over time)
  2. Rate-of-change spikes (day-over-day % change far outside normal)
  3. Basic structural sanity checks (nulls, duplicate rows, constant columns)
"""

import pandas as pd
import numpy as np


def _find_date_column(df: pd.DataFrame):
    for c in df.columns:
        if "date" in str(c).lower():
            return c
    return None


def detect_structural_issues(df: pd.DataFrame) -> list:
    issues = []
    null_counts = df.isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            issues.append({
                "check": "missing_values",
                "column": col,
                "severity": "medium",
                "detail": f"Column '{col}' has {count} missing value(s)."
            })

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        issues.append({
            "check": "duplicate_rows",
            "column": None,
            "severity": "medium",
            "detail": f"{dup_count} fully duplicate row(s) found."
        })

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].nunique() == 1:
            issues.append({
                "check": "constant_column",
                "column": col,
                "severity": "low",
                "detail": f"Column '{col}' has the same value in every row — "
                          f"likely not carrying useful information."
            })

    return issues


def detect_rolling_zscore_anomalies(df: pd.DataFrame, date_col=None, window=30, z_thresh=3.0) -> list:
    issues = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    df_sorted = df.sort_values(date_col) if date_col else df

    for col in numeric_cols:
        series = df_sorted[col]
        rolling_mean = series.rolling(window=window, min_periods=max(5, window // 3)).mean()
        rolling_std = series.rolling(window=window, min_periods=max(5, window // 3)).std()
        z_scores = (series - rolling_mean) / rolling_std
        anomaly_mask = z_scores.abs() > z_thresh

        for idx in df_sorted.index[anomaly_mask.fillna(False)]:
            row = df_sorted.loc[idx]
            date_val = row[date_col] if date_col else idx
            issues.append({
                "check": "rolling_zscore_outlier",
                "column": col,
                "severity": "high",
                "row_index": idx,
                "detail": f"'{col}' value {row[col]:,.2f} on {date_val} deviates sharply "
                          f"(z={z_scores.loc[idx]:.2f}) from its recent {window}-period trend."
            })

    return issues


def detect_rate_of_change_spikes(df: pd.DataFrame, date_col=None, pct_thresh=0.10) -> list:
    """Flags day-over-day (or row-over-row) % changes that exceed pct_thresh
    by more than 3x the column's typical rate of change."""
    issues = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df_sorted = df.sort_values(date_col) if date_col else df

    for col in numeric_cols:
        pct_change = df_sorted[col].pct_change().abs()
        typical = pct_change.median()
        if pd.isna(typical) or typical == 0:
            continue
        spike_mask = pct_change > max(pct_thresh, typical * 5)

        for idx in df_sorted.index[spike_mask.fillna(False)]:
            row = df_sorted.loc[idx]
            date_val = row[date_col] if date_col else idx
            issues.append({
                "check": "rate_of_change_spike",
                "column": col,
                "severity": "medium",
                "row_index": idx,
                "detail": f"'{col}' changed {pct_change.loc[idx]*100:.1f}% from the previous "
                          f"row on {date_val} — far above its typical movement."
            })

    return issues


def run_generic_detection(df: pd.DataFrame, window=30, z_thresh=3.0) -> dict:
    date_col = _find_date_column(df)

    structural = detect_structural_issues(df)
    zscore_issues = detect_rolling_zscore_anomalies(df, date_col, window, z_thresh)
    roc_issues = detect_rate_of_change_spikes(df, date_col)

    all_issues = structural + zscore_issues + roc_issues

    return {
        "date_column_used": date_col,
        "issues": all_issues,
        "issue_count": len(all_issues),
        "is_clean": len(all_issues) == 0
    }


if __name__ == "__main__":
    df = pd.read_excel(
        "/mnt/user-data/uploads/Financial_Market_Economic_Indicators_CaseStudy.xlsx"
    )
    result = run_generic_detection(df)
    print(f"Date column used: {result['date_column_used']}")
    print(f"Total issues: {result['issue_count']}")
    print()

    by_check = {}
    for issue in result["issues"]:
        by_check.setdefault(issue["check"], 0)
        by_check[issue["check"]] += 1
    print("Issue counts by check type:")
    for check, count in by_check.items():
        print(f"  {check}: {count}")

    print()
    print("Sample issues:")
    for issue in result["issues"][:15]:
        print(f"  [{issue['severity'].upper()}] {issue['detail']}")
