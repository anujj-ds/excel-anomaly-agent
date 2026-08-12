"""
Balance Sheet Detector

Unlike transactional data, a balance sheet is a small set of aggregated
line items as of one date - so statistical/ML outlier detection doesn't
apply well. Instead this module runs classic audit-style integrity checks:

  1. Accounting identity: Assets = Liabilities + Equity
  2. Negative balances where they shouldn't logically occur
  3. Basic liquidity/leverage ratio red flags

Expects a DataFrame with two columns: an item/label column and an amount
column (auto-detected by name, with sensible fallbacks to the first two
columns).
"""

import pandas as pd
import re


def _find_columns(df: pd.DataFrame):
    label_col, amount_col = None, None
    for c in df.columns:
        cl = str(c).lower()
        if label_col is None and any(k in cl for k in ["item", "particular", "account", "line"]):
            label_col = c
        if amount_col is None and any(k in cl for k in ["amount", "value", "balance", "total"]):
            amount_col = c
    # fallback: assume first col is label, second is amount
    if label_col is None:
        label_col = df.columns[0]
    if amount_col is None:
        amount_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    return label_col, amount_col


def _lookup(df, label_col, amount_col, keyword):
    """Finds the row whose label contains `keyword` (case-insensitive) and
    returns its amount, or None if not found."""
    matches = df[df[label_col].astype(str).str.lower().str.contains(keyword, na=False)]
    if matches.empty:
        return None
    return matches.iloc[0][amount_col]


def run_balance_sheet_detection(df: pd.DataFrame, tolerance=1.0) -> dict:
    """
    Returns a dict:
    {
        "issues": [ {"check": str, "severity": str, "detail": str}, ... ],
        "is_clean": bool
    }
    """
    label_col, amount_col = _find_columns(df)
    issues = []

    total_assets = _lookup(df, label_col, amount_col, "total assets")
    total_liabilities = _lookup(df, label_col, amount_col, "total liabilities")
    total_equity = _lookup(df, label_col, amount_col, "total equity")

    # 1. Core accounting identity check
    if total_assets is not None and total_liabilities is not None and total_equity is not None:
        expected = total_liabilities + total_equity
        diff = total_assets - expected
        if abs(diff) > tolerance:
            issues.append({
                "check": "accounting_identity",
                "severity": "critical",
                "detail": (
                    f"Total Assets ({total_assets:,.2f}) does not equal "
                    f"Total Liabilities + Equity ({expected:,.2f}). "
                    f"Mismatch of {diff:,.2f}."
                )
            })
    else:
        issues.append({
            "check": "accounting_identity",
            "severity": "warning",
            "detail": "Could not locate Total Assets / Total Liabilities / Total Equity rows "
                      "to verify the accounting identity — check row labels."
        })

    # 2. Negative balance checks (line items that should never be negative)
    non_negative_keywords = ["cash", "inventory", "accounts receivable", "fixed asset",
                              "total assets", "share capital"]
    for _, row in df.iterrows():
        label = str(row[label_col]).lower()
        amount = row[amount_col]
        if not isinstance(amount, (int, float)):
            continue
        if any(k in label for k in non_negative_keywords) and amount < 0:
            issues.append({
                "check": "negative_balance",
                "severity": "high",
                "detail": f"'{row[label_col]}' is negative ({amount:,.2f}), which is unusual "
                          f"for this line item and may indicate a data entry error."
            })

    # 3. Simple leverage ratio flag: Liabilities > 2x Equity is a common red flag
    if total_liabilities is not None and total_equity not in (None, 0):
        leverage_ratio = total_liabilities / total_equity
        if leverage_ratio > 2:
            issues.append({
                "check": "leverage_ratio",
                "severity": "medium",
                "detail": f"Debt-to-Equity ratio is {leverage_ratio:.2f} (Liabilities "
                          f"{total_liabilities:,.2f} vs Equity {total_equity:,.2f}), "
                          f"above the common 2.0 threshold for elevated financial risk."
            })

    return {"issues": issues, "is_clean": len(issues) == 0}


if __name__ == "__main__":
    for fname in ["synthetic_balance_sheet_clean.xlsx", "synthetic_balance_sheet_broken.xlsx"]:
        path = f"/home/claude/excel-anomaly-agent/data/{fname}"
        df = pd.read_excel(path)
        result = run_balance_sheet_detection(df)
        print(f"--- {fname} ---")
        print(f"Clean: {result['is_clean']}")
        for issue in result["issues"]:
            print(f"  [{issue['severity'].upper()}] {issue['check']}: {issue['detail']}")
        print()
