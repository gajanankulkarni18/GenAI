"""
Evaluation harness for the Code Review Assistant.

Two complementary signals, deliberately kept simple and cheap (no LLM-as-judge
required, though that's noted as an extension):

1. Recall on known-issue test cases: for each snippet with a known injected
   bug, did the model report a finding whose comment contains at least one
   expected keyword (a crude but effective proxy for "caught the real issue")?

2. False-positive check on clean code: does the model stay quiet on code that
   has no real issues? Flagging non-issues erodes developer trust fast, so
   this is tracked as its own metric, not folded into recall.

Run:
    python evaluate.py

Writes a scored report to eval_report.json and prints a summary table.
"""

import json
import os
import sys

from app import review_code, MODEL_ID

TEST_CASES_PATH = os.path.join(os.path.dirname(__file__), "test_cases.json")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "eval_report.json")


def keyword_hit(findings, expected_keywords):
    if not expected_keywords:
        return None  # not applicable (clean-code case)
    text = " ".join(f.get("comment", "").lower() for f in (findings or []))
    return any(kw.lower() in text for kw in expected_keywords)


def run_eval():
    with open(TEST_CASES_PATH) as f:
        cases = json.load(f)

    results = []
    n_recall_applicable = 0
    n_recall_hit = 0
    n_clean_cases = 0
    n_clean_false_positive = 0
    n_parse_failures = 0
    latencies = []

    for case in cases:
        findings, raw, latency, error = review_code(case["code"])
        latencies.append(latency)

        if findings is None:
            n_parse_failures += 1
            results.append({"id": case["id"], "status": "parse_error", "error": error})
            continue

        is_clean_case = len(case["expected_keywords"]) == 0

        if is_clean_case:
            n_clean_cases += 1
            flagged = len(findings) > 0
            if flagged:
                n_clean_false_positive += 1
            results.append({
                "id": case["id"], "status": "clean_case",
                "false_positive": flagged, "num_findings": len(findings)
            })
        else:
            n_recall_applicable += 1
            hit = keyword_hit(findings, case["expected_keywords"])
            if hit:
                n_recall_hit += 1
            results.append({
                "id": case["id"], "status": "bug_case",
                "caught": hit, "num_findings": len(findings)
            })

    recall = n_recall_hit / n_recall_applicable if n_recall_applicable else None
    fp_rate = n_clean_false_positive / n_clean_cases if n_clean_cases else None
    avg_latency = sum(latencies) / len(latencies) if latencies else None

    report = {
        "model": MODEL_ID,
        "num_cases": len(cases),
        "recall_on_known_bugs": recall,
        "false_positive_rate_on_clean_code": fp_rate,
        "parse_failure_rate": n_parse_failures / len(cases),
        "avg_latency_s": avg_latency,
        "details": results,
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nModel: {MODEL_ID}")
    print(f"Recall on known bugs:        {recall:.2%}" if recall is not None else "Recall: n/a")
    print(f"False-positive rate (clean): {fp_rate:.2%}" if fp_rate is not None else "FP rate: n/a")
    print(f"Parse failure rate:          {report['parse_failure_rate']:.2%}")
    print(f"Avg latency:                 {avg_latency:.2f}s" if avg_latency else "Latency: n/a")
    print(f"\nFull report written to {REPORT_PATH}")

    # Simple CI gate: fail the run if quality drops below a bar.
    if recall is not None and recall < 0.6:
        print("\n❌ Recall below 60% threshold.")
        sys.exit(1)
    if fp_rate is not None and fp_rate > 0.3:
        print("\n❌ False-positive rate above 30% threshold.")
        sys.exit(1)


if __name__ == "__main__":
    run_eval()
