"""
Monitoring for the Code Review Assistant.

The app writes one JSONL line per request to logs/requests.jsonl (request_id,
timestamp, model, input_chars, latency_s, num_findings, parse_ok, error).

This script rolls that log up into the health metrics you'd actually wire into
a dashboard (Grafana / Langfuse / a simple cron + Slack alert) for a
production GenAI feature:

- Request volume over time
- p50/p95 latency
- Parse-failure rate (structured-output reliability -- the GenAI-specific
  "did the model follow the contract" signal, analogous to a schema-drift
  check for a classic ML API)
- Error rate (rate limits, network errors, etc.)
- Avg findings per request (proxy for "is the model still finding issues,
  or has something changed upstream (model swap, prompt regression)?")

Run:
    python monitor.py                 # prints summary for all logged requests
    python monitor.py --since-hours 24
"""

import argparse
import json
import os
import statistics
from datetime import datetime, timedelta, timezone

LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "requests.jsonl")


def load_entries(since_hours=None):
    if not os.path.exists(LOG_PATH):
        return []
    entries = []
    cutoff = None
    if since_hours is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    with open(LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if cutoff:
                ts = datetime.fromisoformat(entry["timestamp"])
                if ts < cutoff:
                    continue
            entries.append(entry)
    return entries


def summarize(entries):
    if not entries:
        print("No log entries found for the selected window.")
        return

    n = len(entries)
    errors = [e for e in entries if e.get("error")]
    parsed = [e for e in entries if "parse_ok" in e]
    parse_failures = [e for e in parsed if not e.get("parse_ok")]
    latencies = [e["latency_s"] for e in entries if e.get("latency_s") is not None]
    findings_counts = [e["num_findings"] for e in entries if e.get("num_findings") is not None]

    print(f"Requests analyzed:         {n}")
    print(f"Error rate:                {len(errors)/n:.2%}")
    if parsed:
        print(f"Parse failure rate:        {len(parse_failures)/len(parsed):.2%}")
    if latencies:
        latencies_sorted = sorted(latencies)
        p50 = statistics.median(latencies_sorted)
        p95_idx = int(len(latencies_sorted) * 0.95)
        p95 = latencies_sorted[min(p95_idx, len(latencies_sorted) - 1)]
        print(f"Latency p50 / p95 (s):     {p50:.2f} / {p95:.2f}")
    if findings_counts:
        print(f"Avg findings / request:    {statistics.mean(findings_counts):.2f}")

    models = {}
    for e in entries:
        models[e.get("model", "unknown")] = models.get(e.get("model", "unknown"), 0) + 1
    print(f"Requests by model:         {models}")

    # Alerting thresholds you'd hook into Slack/PagerDuty in a real deployment
    alerts = []
    if parsed and len(parse_failures) / len(parsed) > 0.15:
        alerts.append("Parse failure rate > 15% -- model output contract may be drifting (model swap? prompt regression?).")
    if latencies and p95 > 8.0:
        alerts.append("p95 latency > 8s -- check inference provider status / rate limits.")
    if n > 0 and len(errors) / n > 0.1:
        alerts.append("Error rate > 10% -- check HF_TOKEN validity / provider availability.")

    if alerts:
        print("\n🚨 ALERTS:")
        for a in alerts:
            print(f"  - {a}")
    else:
        print("\n✅ No alert thresholds breached.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--since-hours", type=float, default=None)
    args = parser.parse_args()
    summarize(load_entries(since_hours=args.since_hours))
