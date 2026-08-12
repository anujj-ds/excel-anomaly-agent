"""
Business Context Layer

Takes raw flagged anomalies (from any of the three detectors) and calls
the Gemini API to generate:
  - A plain-English explanation of why this matters in business terms
  - A severity rating (low / medium / high / critical)
  - A suggested next action
"""

import os
import json
from google import genai
from google.genai import types

SYSTEM_PROMPT = """You are a financial analyst assistant helping review flagged \
anomalies in business data. For each anomaly you're given, produce a concise, \
plain-English explanation of why it might matter from a business/audit \
perspective, a severity rating, and a suggested next action.

Respond ONLY with a valid JSON array, no preamble, no markdown code fences. \
Each element must have exactly these keys:
  "id": the same id you were given for that anomaly
  "explanation": 1-2 sentences, plain English, business-focused
  "severity": one of "low", "medium", "high", "critical"
  "suggested_action": 1 short sentence, concrete and actionable
"""

MODEL = "gemini-3.5-flash-lite"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _build_user_prompt(sheet_type: str, anomalies: list) -> str:
    lines = [f"Sheet type: {sheet_type}", "", "Flagged anomalies:"]
    for a in anomalies:
        lines.append(json.dumps(a))
    lines.append("")
    lines.append(f"Return a JSON array with exactly {len(anomalies)} elements, one per anomaly, "
                  f"in the same order, using the given 'id' values.")
    return "\n".join(lines)


def get_business_context(sheet_type: str, anomalies: list, batch_size: int = 15) -> list:
    if not anomalies:
        return []

    results = []
    for i in range(0, len(anomalies), batch_size):
        batch = anomalies[i:i + batch_size]
        prompt = _build_user_prompt(sheet_type, batch)

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
        )
        text = response.text.strip()
        text = text.replace("```json", "").replace("```", "").strip()

        try:
            parsed = json.loads(text)
            results.extend(parsed)
        except json.JSONDecodeError as e:
            print(f"[WARN] Failed to parse Gemini response for batch {i}-{i+len(batch)}: {e}")
            print(f"Raw response: {text[:500]}")
            for a in batch:
                results.append({
                    "id": a["id"],
                    "explanation": "Could not generate AI explanation for this item.",
                    "severity": "medium",
                    "suggested_action": "Review manually."
                })

    return results


if __name__ == "__main__":
    test_anomalies = [
        {
            "id": 1,
            "category": "Software/Subscriptions",
            "amount": 48570.25,
            "vendor": "Jenkins, Williams and Hanson",
            "flags": ["weekend_transaction", "amount_outlier_zscore", "amount_outlier_iqr"]
        }
    ]
    out = get_business_context("transactional", test_anomalies)
    print(json.dumps(out, indent=2))