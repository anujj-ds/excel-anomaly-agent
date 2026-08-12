# Excel Anomaly Detection Agent

An AI agent that reads any Excel file, automatically figures out what kind
of business data it's looking at, detects anomalies using the right
strategy for that data type, and uses Gemini to explain *why* each anomaly
matters in plain business language.

## Why this is different from a basic outlier detector

Most anomaly detection scripts assume one fixed data shape. This agent
first **classifies** the sheet (transactional log / balance sheet /
generic time-series), then routes to a purpose-built detection strategy —
because "anomalous" means something different for a stock market index
than it does for a vendor payment.

## Architecture

```
Excel file
    │
    ▼
Sheet Classifier  ──►  transactional / balance_sheet / generic
    │
    ▼
Detector (routed by type)
    │  transactional  → rule-based + Z-score/IQR + IsolationForest
    │  balance_sheet   → accounting identity + ratio checks
    │  generic          → rolling Z-score + rate-of-change + structural checks
    ▼
Claude API — business context layer
    (explains each flagged item, assigns severity, suggests an action)
    │
    ▼
Excel report (color-coded by severity)
```

## Setup

```bash
pip install pandas openpyxl scikit-learn faker anthropic --break-system-packages
export GEMINI_API_KEY="your-key-here"
```

## Usage

```bash
# Full run, with AI-generated business context
python3 main.py path/to/your_file.xlsx

# Just run the detectors, skip Claude API calls (faster, free)
python3 main.py path/to/your_file.xlsx --no-ai
```

Output: a timestamped report in `reports/anomaly_report_<timestamp>.xlsx`,
color-coded by severity (critical = red, high = orange, medium = yellow,
low = green).

## Project structure

```
excel-anomaly-agent/
├── main.py                        # orchestrator: classify → detect → contextualize → report
├── modules/
│   ├── classifier.py               # decides sheet type
│   ├── transactional_detector.py   # rules + statistical + ML for expense/sales-style data
│   ├── balance_sheet_detector.py   # accounting identity + ratio checks
│   ├── generic_detector.py         # rolling z-score + rate-of-change for time-series data
│   └── business_context.py         # Gemini API integration
├── data/
│   ├── generate_expense_data.py    # synthetic test data with known planted anomalies
│   └── generate_balance_sheet.py   # synthetic balance sheet (clean + intentionally broken)
└── reports/                        # generated output lands here
```

## Validation

Tested against three data types before use on real data:

| File | Detector used | Result |
|---|---|---|
| Synthetic expense log (516 rows, 16 planted anomalies) | Transactional | 26 flagged, all planted anomaly types caught |
| Synthetic balance sheet (intentional ₹50,000 mismatch) | Balance sheet | Mismatch caught exactly, zero false positives on the clean version |
| Real macroeconomic indicator data (2,000 rows, 5 indicators, 2015–2020) | Generic | 88 anomalies flagged (~4.4%), all plausible trend/rate-of-change breaks |

## Known limitations / next steps

- Gemini API calls are batched (15 anomalies per call) to control cost —
  for very large flagged sets this means multiple API calls per run
- Sheet classifier uses keyword + structural heuristics, not ML — works
  well on the tested formats but may need tuning for very unusual layouts
- No persistence/history yet — each run is independent; a "seen before"
  memory layer would reduce repeat alerts in a production setting
- Email/Slack alerting was scoped but not built in this session — the
  report currently needs to be opened manually
