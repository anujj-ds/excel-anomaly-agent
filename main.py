"""
Main Orchestrator - Excel Anomaly Detection Agent

Usage:
    python3 main.py path/to/file.xlsx
    python3 main.py path/to/file.xlsx --no-ai   (skip Claude API calls, just run detectors)

Pipeline:
    1. Load Excel file (all sheets)
    2. Classify each sheet (transactional / balance_sheet / generic)
    3. Route to the matching detector
    4. Send flagged items to Claude for business-context explanations
    5. Export a single color-coded Excel report + print a console summary
"""

import sys
import os
import argparse
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from modules.classifier import classify_sheet
from modules.transactional_detector import run_transactional_detection
from modules.balance_sheet_detector import run_balance_sheet_detection
from modules.generic_detector import run_generic_detection

SEVERITY_COLORS = {
    "critical": "FFC7CE",  # red
    "high": "FFE5A0",      # orange
    "medium": "FFF6B3",    # yellow
    "low": "D9EAD3",       # green
}


def process_sheet(sheet_name: str, df: pd.DataFrame, use_ai: bool = True) -> dict:
    classification = classify_sheet(df)
    sheet_type = classification["type"]

    print(f"\n[{sheet_name}] classified as '{sheet_type}' "
          f"(confidence: {classification['confidence']}) — {classification['reason']}")

    flagged_items = []  # normalized list of dicts for reporting/AI context

    if sheet_type == "transactional":
        flagged_df = run_transactional_detection(df)
        for idx, row in flagged_df.iterrows():
            flagged_items.append({
                "id": f"{sheet_name}_{idx}",
                "row_index": idx,
                "summary": f"{row.get('Category', '')} | {row.get('Vendor', '')} | "
                           f"Amount: {row.get('Amount', '')}",
                "detail": ", ".join(row["flags"]),
                "raw": {k: str(v) for k, v in row.to_dict().items() if k not in ("flags",)}
            })

    elif sheet_type == "balance_sheet":
        result = run_balance_sheet_detection(df)
        for i, issue in enumerate(result["issues"]):
            flagged_items.append({
                "id": f"{sheet_name}_bs_{i}",
                "row_index": None,
                "summary": issue["check"],
                "detail": issue["detail"],
                "raw": {"severity_hint": issue["severity"]}
            })

    else:  # generic
        result = run_generic_detection(df)
        for i, issue in enumerate(result["issues"]):
            flagged_items.append({
                "id": f"{sheet_name}_gen_{i}",
                "row_index": issue.get("row_index"),
                "summary": f"{issue['check']} ({issue.get('column', 'N/A')})",
                "detail": issue["detail"],
                "raw": {"severity_hint": issue["severity"]}
            })

    print(f"  -> {len(flagged_items)} anomalies flagged")

    ai_context = {}
    if use_ai and flagged_items:
        try:
            from modules.business_context import get_business_context
            ai_items = [{"id": item["id"], "summary": item["summary"], "detail": item["detail"]}
                        for item in flagged_items]
            ai_results = get_business_context(sheet_type, ai_items)
            ai_context = {r["id"]: r for r in ai_results}
            print(f"  -> AI business context generated for {len(ai_context)} items")
        except Exception as e:
            print(f"  -> [WARN] AI context generation failed ({e}); continuing without it")

    return {
        "sheet_name": sheet_name,
        "sheet_type": sheet_type,
        "classification": classification,
        "flagged_items": flagged_items,
        "ai_context": ai_context
    }


def build_report(results: list, out_path: str):
    wb = Workbook()
    wb.remove(wb.active)  # remove default blank sheet

    for res in results:
        ws = wb.create_sheet(title=res["sheet_name"][:31])  # Excel sheet name limit
        headers = ["Summary", "Detection Detail", "AI Explanation", "Severity", "Suggested Action"]
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(bold=True)

        for item in res["flagged_items"]:
            ai = res["ai_context"].get(item["id"], {})
            severity = ai.get("severity", "medium")
            row = [
                item["summary"],
                item["detail"],
                ai.get("explanation", ""),
                severity,
                ai.get("suggested_action", "")
            ]
            ws.append(row)
            fill = PatternFill(start_color=SEVERITY_COLORS.get(severity, "FFFFFF"),
                                end_color=SEVERITY_COLORS.get(severity, "FFFFFF"),
                                fill_type="solid")
            for cell in ws[ws.max_row]:
                cell.fill = fill

        # basic column widths
        for col_letter, width in zip("ABCDE", [35, 40, 55, 12, 40]):
            ws.column_dimensions[col_letter].width = width

    if len(wb.sheetnames) == 0:
        wb.create_sheet(title="No Anomalies")
        wb["No Anomalies"].append(["No anomalies detected across all sheets."])

    wb.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Excel Anomaly Detection Agent")
    parser.add_argument("filepath", help="Path to the Excel file to analyze")
    parser.add_argument("--no-ai", action="store_true", help="Skip Claude API business-context calls")
    args = parser.parse_args()

    print(f"Loading: {args.filepath}")
    xl = pd.ExcelFile(args.filepath)

    results = []
    for sheet_name in xl.sheet_names:
        df = pd.read_excel(xl, sheet_name=sheet_name)
        result = process_sheet(sheet_name, df, use_ai=not args.no_ai)
        results.append(result)

    total_flagged = sum(len(r["flagged_items"]) for r in results)
    print(f"\n{'='*50}")
    print(f"TOTAL ANOMALIES FLAGGED ACROSS ALL SHEETS: {total_flagged}")
    print(f"{'='*50}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"reports/anomaly_report_{timestamp}.xlsx"
    build_report(results, out_path)
    print(f"\nReport saved to: {out_path}")


if __name__ == "__main__":
    main()
