"""
GenAI Code Review Assistant
============================
A prompt-engineered LLM code reviewer. No fine-tuning, no vector DB — pure
prompt engineering + structured output parsing + logging for monitoring.

Model access: Hugging Face Inference Providers (free tier). Falls back to a
clear error message if no HF_TOKEN is set, so the app degrades gracefully in
a public demo.
"""

import os
import json
import time
import uuid
from datetime import datetime, timezone

import gradio as gr
from huggingface_hub import InferenceClient

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Any instruction-tuned code-capable model available on HF Inference Providers.
# Swap freely -- this is the only line you need to change to try a different model.
MODEL_ID = os.environ.get("REVIEW_MODEL_ID", "Qwen/Qwen2.5-Coder-32B-Instruct")

HF_TOKEN = os.environ.get("HF_TOKEN")  # set as a secret in the HF Space

LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "requests.jsonl")
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

SYSTEM_PROMPT = """You are a senior software engineer performing a code review, in the \
style of review bots used at large tech companies (Google's internal review-assist, \
Amazon CodeGuru, GitHub Copilot code review).

Review the given code or diff and return findings ONLY as a JSON array. Each finding is \
an object with exactly these keys:
- "severity": one of "critical", "high", "medium", "low", "nit"
- "category": one of "bug", "security", "performance", "style", "test-coverage"
- "line_hint": a short quote or line reference from the code (or "general" if it applies broadly)
- "comment": a concise, actionable review comment (1-2 sentences)

Rules:
- Only report real issues. If the code is clean, return an empty JSON array: []
- Do not repeat the same issue twice.
- Do not include any text outside the JSON array -- no preamble, no markdown fences.
- Prioritize correctness and security issues over style nits.
"""

FEW_SHOT_USER = """def get_user(user_id):
    query = "SELECT * FROM users WHERE id = " + user_id
    result = db.execute(query)
    return result[0]"""

FEW_SHOT_ASSISTANT = json.dumps([
    {
        "severity": "critical",
        "category": "security",
        "line_hint": 'query = "SELECT * FROM users WHERE id = " + user_id',
        "comment": "SQL injection: user_id is concatenated directly into the query. Use a parameterized query instead."
    },
    {
        "severity": "medium",
        "category": "bug",
        "line_hint": "return result[0]",
        "comment": "Will raise IndexError if the query returns no rows. Handle the empty-result case explicitly."
    }
])

# ---------------------------------------------------------------------------
# Core review function
# ---------------------------------------------------------------------------

def _client():
    if not HF_TOKEN:
        return None
    return InferenceClient(model=MODEL_ID, token=HF_TOKEN)


def _parse_findings(raw_text: str):
    """Best-effort JSON extraction -- LLMs sometimes wrap output in fences anyway."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    try:
        findings = json.loads(text)
        if isinstance(findings, list):
            return findings
    except json.JSONDecodeError:
        pass
    return None  # signal parse failure


def review_code(code: str, model_id: str = None):
    """
    Returns (findings_list_or_None, raw_model_text, latency_seconds, error_or_None)
    Also appends a structured log line for monitoring.
    """
    request_id = str(uuid.uuid4())[:8]
    started = time.time()
    mid = model_id or MODEL_ID
    client = InferenceClient(model=mid, token=HF_TOKEN) if HF_TOKEN else None

    log_entry = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": mid,
        "input_chars": len(code or ""),
    }

    if client is None:
        error = "No HF_TOKEN configured. Set it as a Space secret to enable live review."
        log_entry.update({"error": error, "latency_s": 0})
        _append_log(log_entry)
        return None, "", 0.0, error

    if not code or not code.strip():
        return [], "", 0.0, None

    try:
        completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": FEW_SHOT_USER},
                {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
                {"role": "user", "content": code},
            ],
            max_tokens=1024,
            temperature=0.2,  # low temperature: we want consistent, judgment-style output
        )
        raw_text = completion.choices[0].message.content
        latency = time.time() - started
        findings = _parse_findings(raw_text)

        log_entry.update({
            "latency_s": round(latency, 3),
            "num_findings": len(findings) if findings is not None else None,
            "parse_ok": findings is not None,
        })
        _append_log(log_entry)

        if findings is None:
            return None, raw_text, latency, "Model output could not be parsed as JSON."
        return findings, raw_text, latency, None

    except Exception as e:  # network / rate limit / model errors
        latency = time.time() - started
        log_entry.update({"latency_s": round(latency, 3), "error": str(e)})
        _append_log(log_entry)
        return None, "", latency, f"Inference error: {e}"


def _append_log(entry: dict):
    try:
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass  # never let logging break the app


def _format_findings_markdown(findings):
    if findings == []:
        return "✅ No issues found."
    if not findings:
        return "_(no findings to display)_"
    sev_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵", "nit": "⚪"}
    lines = []
    for f in findings:
        emoji = sev_emoji.get(f.get("severity", ""), "•")
        lines.append(
            f"{emoji} **[{f.get('severity','?').upper()} / {f.get('category','?')}]** "
            f"`{f.get('line_hint','')}`\n\n{f.get('comment','')}\n"
        )
    return "\n---\n".join(lines)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def run_review(code):
    findings, raw, latency, error = review_code(code)
    if error and findings is None:
        return f"⚠️ {error}", f"latency: {latency:.2f}s"
    md = _format_findings_markdown(findings)
    return md, f"latency: {latency:.2f}s · model: {MODEL_ID} · findings: {len(findings)}"


EXAMPLE_SNIPPET = """def divide(a, b):
    return a / b

def load_config(path):
    f = open(path)
    data = f.read()
    return json.loads(data)

API_KEY = "sk-live-51H8f9aXyZ..."
"""

with gr.Blocks(title="GenAI Code Review Assistant") as demo:
    gr.Markdown(
        "# 🔍 GenAI Code Review Assistant\n"
        "Paste a code snippet or diff. An LLM reviews it for bugs, security issues, "
        "performance, style, and missing test coverage — the same pattern used by "
        "internal code-review-assist tooling at large tech companies.\n\n"
        "_This is a prompt-engineered demo (no fine-tuning) — see the eval/monitor "
        "scripts in the repo for how this is scored and tracked over time._"
    )
    with gr.Row():
        with gr.Column():
            code_in = gr.Code(label="Code / Diff", language="python", value=EXAMPLE_SNIPPET, lines=18)
            btn = gr.Button("Review Code", variant="primary")
        with gr.Column():
            out_md = gr.Markdown(label="Review Findings")
            out_meta = gr.Markdown()

    btn.click(fn=run_review, inputs=code_in, outputs=[out_md, out_meta])

if __name__ == "__main__":
    demo.launch()
