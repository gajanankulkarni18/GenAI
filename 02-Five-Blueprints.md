# 5 Real-World GenAI Blueprints (widely used across the IT industry)

Each one is scoped to be buildable solo, with free/open-source tools, deployable to a
public URL. **Blueprint #1 is fully implemented** in `code-review-assistant/` (see
`03-Implementation-README.md`). The other four are specified in enough depth that you
could build any of them next using the same pattern.

---

## Blueprint 1 — AI Code Review Assistant ✅ (fully implemented below)

**Where it's used:** Google (internal review-assist tooling), Amazon CodeGuru/Q Developer,
GitHub Copilot code review, every eng org doing PR automation.

- **Input:** a git diff or code snippet.
- **Output:** structured review — bugs, security issues, style, performance, with severity.
- **Architecture:** Prompt-engineered LLM call (few-shot + rubric in system prompt) → HF
  Inference API (free tier, e.g. Qwen2.5-Coder or similar instruct model) → Gradio UI.
- **Why it's "simple":** no fine-tuning, no vector DB — pure prompt engineering + structured
  output parsing. This is intentionally the easiest of the 5, which is why it's the one
  built out fully.
- **Eval:** curated set of code snippets with known injected bugs; check recall (did it
  catch the known issue) + LLM-as-judge score for review quality/false-positive rate.
- **Monitor:** JSONL request/response log with latency, model, and a lightweight
  "issue-catch-rate" rolling metric computed from the eval set re-run on a schedule.

---

## Blueprint 2 — RAG Enterprise Knowledge Assistant (you've already built this one)

**Where it's used:** every MAANG company's internal "ask HR/IT/policy questions" bot.

- **Input:** natural language question.
- **Output:** grounded answer + cited source chunks.
- **Architecture:** sentence-transformers embeddings → ChromaDB → hybrid retrieval → LLM
  synthesis with citation → Gradio/Streamlit.
- **Eval:** RAGAS (faithfulness, answer relevance, context precision/recall) against a
  held-out QA set.
- **Monitor:** log query, retrieved chunk IDs, answer, "no-answer-found" rate, and drift in
  query topics over time (cluster embeddings of incoming queries weekly).
- **Deploy:** Docker + HF Spaces + GitHub Actions (you already have this pipeline).

*(Not rebuilt here since it's already in your history — happy to extend it further, e.g.
add re-ranking or multi-hop reasoning, if useful.)*

---

## Blueprint 3 — Customer Support Ticket Triage + Draft Responder

**Where it's used:** Amazon customer service tooling, Zendesk/Intercom AI features, most
SaaS support desks.

- **Input:** incoming support ticket text.
- **Output:** (a) urgency/category classification, (b) a *draft* response grounded in a
  knowledge base (RAG), (c) escalation flag if confidence is low.
- **Architecture:** hybrid — reuse your existing classic-ML urgency classifier (BiGRU/XGBoost
  from your earlier codelab) for step (a) since it's cheaper/faster/more auditable than an
  LLM call, then RAG (Blueprint 2's stack) for step (b). This is the "use classic ML +
  GenAI together" pattern MAANG teams actually favor — don't reach for an LLM for
  everything.
- **Eval:** classification metrics (F1/precision/recall) for triage; RAGAS for the drafted
  response; human-in-the-loop agreement rate (% of drafts sent unedited).
- **Monitor:** edit-distance between draft and final sent response (proxy for draft
  quality over time), escalation rate, category drift.
- **Deploy:** FastAPI backend (classifier + RAG) + Gradio front-end demo → HF Spaces (demo)
  + Dockerfile (production-style backend, same as your churn/fraud FastAPI pattern).

---

## Blueprint 4 — Synthetic Data Generator for ML Training

**Where it's used:** Netflix/Amazon use synthetic data to stress-test recsys and fraud
models pre-launch; you already do a *simplified* version of this by hand in your
churn/fraud codelabs (rule-based dirty data injection) — this blueprint replaces the
rule-based generator with an LLM-driven one for *text* fields (e.g. realistic support
ticket text, product reviews, chat transcripts) that's harder to hand-write realistically.

- **Input:** a schema + a handful of seed examples + desired class distribution.
- **Output:** N synthetic rows with realistic natural-language fields, matching target
  label distribution (e.g., balanced fraud/not-fraud with realistic free-text
  justifications).
- **Architecture:** few-shot prompted LLM generates rows in batches → schema validation
  (Pydantic) → deduplication (embedding similarity threshold) → dataset written to
  Parquet/CSV, feeding directly into your existing sklearn/XGBoost pipelines.
- **Eval:** compare synthetic vs real data distributions (PSI/KS-test — you already have
  this from your drift-monitoring code); downstream check: does a model trained on
  synthetic+real outperform real-only on a held-out real test set?
- **Monitor:** track generation cost/row, rejection rate (rows failing schema/dedup), and
  distributional drift of each new batch vs the original seed set.
- **Deploy:** this is a batch job, not a live app — deploy as a scheduled GitHub Action or
  a simple CLI; optionally wrap in a Gradio "generate & download CSV" demo for HF Spaces.

---

## Blueprint 5 — Multi-Step Agent with Tool Use ("Order Status + Email" style agent)

**Where it's used:** the current frontier — Amazon's agentic shopping assistants, internal
DevOps agents (investigate an alert → query logs → post a Slack summary), IT helpdesk
agents.

- **Input:** natural language task ("check order #1234's status and email the customer an
  update").
- **Output:** completed multi-step action with a transcript of tool calls made.
- **Architecture:** LLM with function-calling (HF Inference API models that support tool
  use, or Ollama + a tool-calling-capable open model) + a small set of mock tools
  (`get_order_status(id)`, `send_email(to, body)`) + a loop: plan → call tool → observe →
  decide next step → stop condition. LangGraph is the standard OSS framework for this
  loop; can also be hand-rolled in ~150 lines (good interview prep exercise, similar spirit
  to your hand-rolled TinyGPT).
- **Eval:** task success rate over a fixed set of scripted scenarios (did it call the right
  tools with the right args, in the right order, and stop correctly); measure "tool-call
  accuracy" and "unnecessary-loop rate" (agent looping without progress).
- **Monitor:** log full tool-call transcripts, flag runs exceeding a step budget (infinite
  loop guard), track cost/task (agents can burn many tokens across steps).
- **Deploy:** Gradio chat UI showing the tool-call trace step by step → HF Spaces.
- **Safety note:** this is the pattern where prompt-injection matters most (a malicious
  order description could try to hijack the agent) — always sandbox tool execution and
  validate args before calling real APIs.

---

## Comparison table

| # | Use case | New skill vs. what you've built | Complexity | Needs GPU? |
|---|---|---|---|---|
| 1 | Code Review Assistant | Structured prompting + output parsing | Low | No (Inference API) |
| 2 | RAG Knowledge Assistant | *(already built)* | Medium | No |
| 3 | Support Triage + Draft Responder | Combining classic ML + RAG in one service | Medium | No |
| 4 | Synthetic Data Generator | Few-shot generation + schema validation + dedup | Low-Medium | No |
| 5 | Multi-step Tool-use Agent | Agent loop, function calling, loop-safety | Medium-High | No (Inference API with tool-calling models) |

**Suggested order to build them (if you want to keep going after #1):** 4 → 3 → 5, since
each adds one new capability on top of things you already know (synthetic data is closest
to your existing dirty-data generators; triage reuses your classifiers; the agent is the
biggest conceptual jump, saved for last).
