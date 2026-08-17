# GenAI Primer — Start Here

This package has three parts:

1. **`01-GenAI-Guide.md`** — the conceptual guide: what GenAI is, alternatives,
   why it's trending, real-world MAANG use cases, the OSS tool stack, and 30
   MAANG-style GenAI interview questions organized by depth (foundational →
   RAG → fine-tuning → production/MLOps → agents → behavioral).

2. **`02-Five-Blueprints.md`** — five widely-used real-world GenAI use cases
   (code review assistant, RAG knowledge assistant, support triage, synthetic
   data generator, tool-using agent), each with architecture, eval strategy,
   monitoring strategy, and deployment notes.

3. **`code-review-assistant/`** — Blueprint #1 fully implemented end to end:
   Gradio app, eval harness with a curated bug-catching test set, a
   monitoring/alerting script over the request log, a Dockerfile, and a
   GitHub Actions workflow that runs the eval gate and deploys to a public
   Hugging Face Space. Full instructions (local run → evaluate → monitor →
   deploy to a public URL) are in `code-review-assistant/README.md`.

**Suggested path:** read `01` and `02` first for the mental model and
interview prep, then open `code-review-assistant/README.md` and actually
deploy it — get the public HF Spaces URL live, then run `evaluate.py`
against it and `monitor.py` on the resulting logs so you have a concrete
story for interview questions #18–25 in the guide (production judgment for
GenAI systems).
