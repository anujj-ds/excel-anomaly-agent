"""
Sheet Classifier
Inspects a DataFrame's columns and structure to determine what kind of
business data it likely represents, so the right detection strategy
can be routed downstream.

Sheet types:
- "transactional" : many rows, has Date + Amount-like columns (expenses, sales, payments)
- "balance_sheet"  : has Assets/Liabilities/Equity-style keywords, few rows
- "generic"        : anything else -> fallback to basic checks
"""

import pandas as pd
import re


TRANSACTIONAL_KEYWORDS = {
    "date", "amount", "vendor", "category", "department",
    "payment", "transaction", "invoice", "expense", "price",
    "quantity", "revenue", "sale", "cost"
}

BALANCE_SHEET_KEYWORDS = {
    "asset", "liability", "liabilities", "equity", "balance",
    "capital", "reserve", "payable", "receivable", "depreciation",
    "goodwill", "inventory", "fixed asset", "current asset",
    "current liability", "shareholder"
}


def _normalize_columns(df: pd.DataFrame):
    return [re.sub(r"[^a-z0-9 ]", "", str(c).lower()).strip() for c in df.columns]


def classify_sheet(df: pd.DataFrame) -> dict:
    """
    Returns a dict:
    {
        "type": "transactional" | "balance_sheet" | "generic",
        "confidence": float (0-1),
        "reason": str
    }
    """
    if df.empty:
        return {"type": "generic", "confidence": 0.0, "reason": "Empty sheet"}

    cols = _normalize_columns(df)
    col_text = " ".join(cols)

    # Balance sheets often list line items as ROW VALUES (e.g. an "Item" or
    # "Particulars" column containing "Total Assets", "Equity", etc.) rather
    # than as column headers, so we also scan the first text-like column.
    row_text = ""
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(text_cols) > 0:
       row_text = " ".join(df[text_cols[0]].fillna("").astype(str).str.lower().tolist())

    combined_text = col_text + " " + row_text

    bs_hits = sum(1 for kw in BALANCE_SHEET_KEYWORDS if kw in combined_text)
    tx_hits = sum(1 for kw in TRANSACTIONAL_KEYWORDS if kw in col_text)

    has_date_col = any("date" in c for c in cols)
    has_amount_col = any(k in c for c in cols for k in ["amount", "value", "price", "total"])
    row_count = len(df)

    # Balance sheet heuristic: strong keyword match + relatively few rows
    if bs_hits >= 2 and row_count < 200:
        confidence = min(0.95, 0.5 + 0.1 * bs_hits)
        return {
            "type": "balance_sheet",
            "confidence": round(confidence, 2),
            "reason": f"Matched {bs_hits} balance-sheet keywords across columns/line items; "
                      f"row count ({row_count}) consistent with a summary statement."
        }

    # Transactional heuristic: date + amount + enough rows to be a log, not a summary
    if has_date_col and has_amount_col and row_count >= 20:
        confidence = min(0.95, 0.6 + 0.05 * tx_hits)
        return {
            "type": "transactional",
            "confidence": round(confidence, 2),
            "reason": f"Found date and amount-like columns with {row_count} rows, "
                      f"consistent with a transaction log."
        }

    # Fallback
    return {
        "type": "generic",
        "confidence": 0.4,
        "reason": "No strong match to known patterns; falling back to generic checks."
    }


if __name__ == "__main__":
    # quick smoke test
    test_tx = pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=50),
        "Amount": range(50),
        "Vendor": ["A"] * 50,
        "Category": ["Travel"] * 50
    })
    test_bs = pd.DataFrame({
        "Item": ["Cash", "Accounts Receivable", "Total Assets", "Accounts Payable", "Equity"],
        "Amount": [100000, 50000, 150000, 30000, 120000]
    })
    print("Transactional test ->", classify_sheet(test_tx))
    print("Balance sheet test ->", classify_sheet(test_bs))
