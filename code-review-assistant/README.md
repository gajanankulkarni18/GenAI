---
title: GenAI Code Review Assistant
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# GenAI Code Review Assistant

A prompt-engineered LLM code reviewer — paste code, get structured findings
(bug/security/performance/style, with severity). No fine-tuning, no vector DB:
this blueprint is deliberately the "simple" one in the 5-blueprint set, built
to demonstrate the full production loop (prompt design → structured output →
eval → monitor → deploy → public URL) without extra moving parts.

## How it works

1. `app.py` — Gradio UI + `review_code()`: sends a system prompt (rubric +
   one few-shot example) plus the user's code to an instruction-tuned code
   model via the Hugging Face Inference API, parses the JSON findings, and
   logs every request to `logs/requests.jsonl`.
2. `test_cases.json` — 8 snippets, each with a known injected issue (SQL
   injection, divide-by-zero, hardcoded secret, resource leak, mutable
   default arg, N+1 query, bare except) plus one clean snippet to check for
   false positives.
3. `evaluate.py` — runs every test case through the live model, scores
   **recall** (did it catch the known issue) and **false-positive rate** (did
   it stay quiet on clean code), and exits non-zero if either falls below a
   threshold — this is the CI quality gate.
4. `monitor.py` — rolls up the JSONL request log into p50/p95 latency, error
   rate, parse-failure rate (the GenAI-specific "did the model honor its
   output contract" signal), and prints alert lines when thresholds are
   breached.

## Run locally

```bash
cd code-review-assistant
pip install -r requirements.txt
export HF_TOKEN=hf_xxxxxxxxxxxx   # free token: https://huggingface.co/settings/tokens
python app.py
# -> http://127.0.0.1:7860 (localhost only)
```

## Evaluate

```bash
export HF_TOKEN=hf_xxxxxxxxxxxx
python evaluate.py
# prints recall / false-positive rate / latency, writes eval_report.json
# exits 1 if recall < 60% or false-positive rate > 30% (tune thresholds as you like)
```

## Monitor

```bash
python monitor.py                  # full history
python monitor.py --since-hours 24 # rolling window, e.g. for a daily cron job
```

In a real production setup you'd point this at a proper store (Postgres,
or an OSS LLM-observability tool like **Langfuse**, self-hostable for free)
instead of a flat JSONL file, and wire the alert lines into Slack/PagerDuty.
The JSONL approach here is intentionally the free/local-first version of the
same pattern.

## Deploy to a public URL (Hugging Face Spaces, free tier)

This gives you a real public URL like `https://<your-username>-code-review-assistant.hf.space`
— not localhost.

**Option A — manual, 5 minutes:**
1. Create a free account at huggingface.co, then create a new **Space**
   (Settings → New Space → SDK: **Docker**).
2. Upload everything in this `code-review-assistant/` folder (or `git push`
   to the Space's own git remote — every HF Space is a git repo).
3. In the Space's **Settings → Repository secrets**, add `HF_TOKEN` (a token
   with inference permissions — this is what lets the deployed app call the
   model; it's separate from any auth on the Space itself).
4. The Space builds the Dockerfile automatically and serves on port 7860 —
   you'll get a public URL within a minute or two.

**Option B — automated via GitHub Actions (what `.github/workflows/deploy.yml` does):**
1. Push this repo to GitHub.
2. In the GitHub repo's **Settings → Secrets and variables → Actions**, add:
   - `HF_TOKEN` — your Hugging Face token
   - (edit the workflow's `HF_SPACE_REPO` default to `your-username/code-review-assistant`)
3. On every push to `main`, the workflow re-runs `evaluate.py` as a quality
   gate, then syncs the folder to your HF Space via `huggingface_hub.upload_folder`.
4. This mirrors the CI/CD pattern already used for your RAG assistant Space —
   same idea, different repo.

**Why Hugging Face Spaces specifically:** free CPU tier is enough (all the
actual model inference happens on HF's Inference API, not on the Space's own
compute), the URL is persistent (doesn't sleep like some other free tiers),
and Docker SDK support means this exact same Dockerfile could later be
redeployed on Render/Fly.io/Railway with zero changes if you outgrow the free
tier.

## Extending this blueprint

- Swap `MODEL_ID` to compare code models (Qwen2.5-Coder variants, DeepSeek-Coder, CodeLlama).
- Add an LLM-as-judge scorer to `evaluate.py` for review *quality* (not just recall) — have a second model rate each finding's helpfulness 1-5.
- Add a GitHub webhook so this reviews real PRs and posts findings as PR comments (the actual CodeGuru/Copilot pattern) instead of a manual paste-in UI.
- Add response caching (hash of code → cached findings) to cut cost on repeated reviews of unchanged files — a common production cost-control pattern (see interview question #22 in the guide).
