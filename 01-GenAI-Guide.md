# Generative AI — A MAANG-Style Working Guide

This is a practitioner's guide, not a textbook chapter. It's written the way you'd explain
GenAI to a new engineer joining a MAANG team that ships LLM-powered features — grounded in
what's actually deployed, not just what's trendy on Twitter/X.

---

## 1. What is GenAI? Alternatives? Why is it trending now?

### 1.1 What GenAI actually is

**Generative AI** = models that *produce* new content (text, code, images, audio, video,
structured data) conditioned on an input prompt, rather than just classifying or scoring
existing content. Under the hood, almost everything you hear about — ChatGPT, Claude,
Gemini, Copilot, Midjourney — is one of these model families:

| Family | What it generates | Core architecture | Examples |
|---|---|---|---|
| LLMs (text/code) | Text, code, structured data | Decoder-only Transformer | GPT-4o, Claude, Gemini, Llama 3, Qwen, DeepSeek |
| Diffusion models | Images, audio, video | U-Net / DiT + iterative denoising | Stable Diffusion, Flux, Sora |
| Multimodal models | Text+image+audio jointly | Transformer w/ modality encoders | GPT-4o, Gemini, LLaVA |
| VAEs / GANs | Images, tabular synthetic data | Encoder-decoder / adversarial | StyleGAN, used in synthetic data pipelines |

The core mechanism that makes modern LLMs work: **next-token prediction** at massive scale
(pretraining), followed by **alignment** (SFT + RLHF/DPO) to make the model follow
instructions and be safe/helpful. You've already done a hand-rolled version of this in your
TinyGPT + SFT + DPO codelab — that pipeline is architecturally the same one OpenAI/Anthropic/
Google run, just at a different scale (billions vs ~20M params, trillions vs millions of
tokens).

### 1.2 Alternatives to GenAI (for the same business problems)

GenAI isn't always the right tool. For a given problem, the real alternatives are:

| Problem | Classic ML alternative | When classic ML wins |
|---|---|---|
| "Summarize this doc" | Extractive summarization (TextRank) | Cost-sensitive, deterministic output needed |
| "Classify this ticket" | Logistic Regression / XGBoost (your churn/fraud codelabs) | You have labeled data, need low latency + auditability |
| "Search my docs" | BM25 / classic search (Elasticsearch) | Query is keyword-heavy, no need for reasoning |
| "Generate an image variant" | Rule-based image editing / filters | Deterministic, cheap, no creativity needed |
| "Detect fraud" | Supervised tabular models | Regulatory need for explainability |
| "Forecast demand" | ARIMA / Prophet / gradient boosting | Structured time-series, no need for language |

**Rule of thumb MAANG teams actually use:** if the task can be framed as a well-defined
classification/regression problem with labeled data and needs low latency, high
throughput, or auditability — use classic ML (cheaper, faster, more predictable). Reach
for GenAI when the task needs *open-ended language understanding/generation*,
*reasoning over unstructured data*, or *flexibility across many unseen inputs* that would
be impossible to enumerate as fixed classes.

### 1.3 Why GenAI is trending *now*, specifically

1. **Transformer + scaling laws (2017–2022):** "Attention is All You Need" (2017) gave a
   parallelizable architecture; scaling laws (Kaplan et al., Chinchilla) showed
   performance improves predictably with more data/compute/params — this de-risked
   throwing huge budgets at bigger models.
2. **Compute got cheap enough & available at scale:** cloud GPU/TPU clusters + better
   training frameworks (Megatron, DeepSpeed, JAX) made trillion-token training runs
   tractable.
3. **RLHF/instruction-tuning made models *usable*:** raw pretrained LLMs were unruly;
   InstructGPT (2022) showed alignment turns a next-token predictor into a helpful
   assistant. This is the unlock that led to ChatGPT's launch (Nov 2022) — the real
   inflection point.
4. **Open-source parity:** Llama, Mistral, Qwen, DeepSeek closed the gap with closed
   models, so companies can self-host, fine-tune, and avoid vendor lock-in — this is why
   every MAANG company now runs *both* proprietary and open-weight models internally.
5. **Tooling matured:** vector DBs, RAG frameworks, serving stacks (vLLM, TGI),
   evaluation frameworks — the "plumbing" needed to ship GenAI in production didn't
   exist in 2019; it does now.
6. **Cost per token has collapsed** (~10-100x drop 2023→2026 for comparable quality),
   making previously-uneconomical use cases (per-request LLM calls at scale) viable.

---

## 2. Real-world GenAI use cases in the market (what MAANG teams actually ship)

| Company | Use case | Notes |
|---|---|---|
| **Google** | Gemini in Search (AI Overviews), Workspace (Docs/Gmail smart compose), code review assist in internal tooling, NotebookLM | Search + productivity surfaces |
| **Amazon** | CodeWhisperer/Q Developer (code gen), Rufus (shopping assistant), warehouse robotics planning, Alexa+ | Commerce + dev tooling |
| **Meta** | Llama (open weights), Meta AI in WhatsApp/Instagram, ad copy/creative generation for advertisers, Reels recommendation reasoning | Consumer + ads |
| **Netflix** | Synthetic data for recsys testing, metadata generation for content tagging, personalized artwork selection reasoning | Content ops |
| **Apple** | Apple Intelligence (on-device summarization, writing tools, Siri), private cloud compute for larger requests | Privacy-first, on-device small models |
| **Microsoft/OpenAI (adjacent)** | Copilot across Office/GitHub/Azure, enterprise RAG assistants | Productivity + dev tooling |

### Cross-industry patterns (these repeat everywhere, including MAANG internal tooling)

1. **RAG-based internal knowledge assistants** — "ask a bot about our internal docs/policies/runbooks" (you've already built this one).
2. **Code generation / code review copilots** — autocomplete, PR summarization, review comments, test generation.
3. **Customer support automation** — ticket triage, draft responses, chatbots grounded in a knowledge base.
4. **Content generation at scale** — ad copy, product descriptions, SEO content, personalized emails.
5. **Data augmentation / synthetic data generation** — for training classic ML models (you've done this in your churn/fraud codelabs — GenAI can generate the synthetic rows too).
6. **Document intelligence** — contract review, invoice extraction, summarization of long reports.
7. **Conversational agents / copilots with tool use** — agents that call APIs/tools to complete multi-step tasks (this is the frontier area — "agentic AI").
8. **Search & recommendation reasoning** — re-ranking, query understanding, generating explanations for recommendations.
9. **Voice/multimodal assistants** — Alexa+, Siri, Gemini Live.

---

## 3. Tools & technologies used to build GenAI applications

### 3.1 Layered stack

```
┌─────────────────────────────────────────────┐
│ UI / App layer: Gradio, Streamlit, React     │
├─────────────────────────────────────────────┤
│ Orchestration: LangChain, LlamaIndex,        │
│ Haystack, DSPy, custom Python                │
├─────────────────────────────────────────────┤
│ Agents/Tool-use: LangGraph, CrewAI,          │
│ AutoGen, MCP (Model Context Protocol)        │
├─────────────────────────────────────────────┤
│ Retrieval: ChromaDB, FAISS, Qdrant, Weaviate,│
│ Pinecone, pgvector, Elasticsearch (hybrid)   │
├─────────────────────────────────────────────┤
│ Embeddings: sentence-transformers, OpenAI    │
│ text-embedding-3, Cohere embed, BGE, E5      │
├─────────────────────────────────────────────┤
│ Model access: HF Inference API/Providers,    │
│ Ollama (local), vLLM/TGI (self-host serving),│
│ OpenAI/Anthropic/Gemini APIs (managed)       │
├─────────────────────────────────────────────┤
│ Fine-tuning: PEFT/LoRA/QLoRA, TRL (SFT/DPO/  │
│ PPO/GRPO), Axolotl, Unsloth                  │
├─────────────────────────────────────────────┤
│ Eval: RAGAS, DeepEval, promptfoo, LangSmith, │
│ TruLens, custom LLM-as-judge harnesses       │
├─────────────────────────────────────────────┤
│ Monitoring/Observability: LangSmith, Langfuse│
│ (open source), Prometheus+Grafana, Arize     │
├─────────────────────────────────────────────┤
│ Guardrails/Safety: Presidio (PII), Detoxify, │
│ Llama Guard, NeMo Guardrails, Guardrails AI  │
├─────────────────────────────────────────────┤
│ Deployment: Docker, HF Spaces, Modal, Fly.io,│
│ Render, Railway, K8s + KServe/Seldon         │
└─────────────────────────────────────────────┘
```

### 3.2 What's actually free / open-source (used throughout the 5 blueprints below)

| Purpose | Free/OSS tool |
|---|---|
| Embeddings | `sentence-transformers` (BAAI/bge-small, all-MiniLM-L6-v2) |
| Vector DB | ChromaDB, FAISS (both free, run locally or embedded) |
| LLM access (no local GPU needed) | Hugging Face Inference Providers (free tier), Groq free tier (very fast), Ollama (fully local, no API cost) |
| Orchestration | LangChain / LlamaIndex (OSS core) |
| Fine-tuning | PEFT + TRL + bitsandbytes (QLoRA) on free Colab/Kaggle T4 |
| Eval | RAGAS (OSS), DeepEval (OSS), custom LLM-as-judge |
| Monitoring | Langfuse (OSS, self-hostable) or simple JSONL + Prometheus |
| UI | Gradio / Streamlit (both free, both deploy free on HF Spaces) |
| Hosting w/ public URL | **Hugging Face Spaces** (free CPU tier, persistent public URL) — this is what you've used before and what we'll use again below |
| CI/CD | GitHub Actions (free for public repos) |

---

## 4. GenAI interview questions — MAANG-flavored

Organized the way a Staff-level GenAI/ML-infra interview loop actually probes: concepts →
system design → production judgment.

### 4.1 Foundational / conceptual

1. Explain the Transformer architecture — walk through self-attention, multi-head attention, and why decoder-only models dominate for generation.
2. What's the difference between pretraining, SFT, RLHF, and DPO? Why do you need alignment after pretraining at all?
3. Explain KV caching and why it matters for inference latency/cost.
4. What is temperature/top-p/top-k sampling, and how do they trade off diversity vs coherence?
5. What is catastrophic forgetting, and how does LoRA/QLoRA mitigate it during fine-tuning?
6. Explain the difference between quantization (INT8/INT4), distillation, and pruning for model compression — when would you use each?
7. What are scaling laws, and why do they matter for deciding model size vs data budget?
8. Explain the difference between embeddings-based retrieval (dense) and BM25 (sparse), and why hybrid retrieval usually wins.

### 4.2 RAG / retrieval system design

9. Design a RAG system for an internal company knowledge base serving 10K employees. Walk through chunking strategy, embedding choice, vector DB choice, retrieval + re-ranking, and how you'd handle stale documents.
10. How do you evaluate a RAG system? (faithfulness, answer relevance, context precision/recall — RAGAS-style metrics)
11. How would you reduce hallucination in a RAG system without fine-tuning the base model?
12. What's the difference between RAG and long-context (just stuffing everything into a 1M-token context)? When would you pick one over the other, and what are the cost/latency tradeoffs?
13. How do you handle multi-hop questions (questions that need info from 2+ documents) in RAG?

### 4.3 Fine-tuning & training

14. When would you fine-tune vs prompt-engineer vs use RAG? Give a decision framework.
15. Walk through a QLoRA fine-tuning pipeline end to end — data prep, quantization config, LoRA rank/alpha choice, training, merging adapters.
16. What's the difference between SFT, DPO, and PPO/GRPO for alignment? Why might a team pick DPO over full RLHF?
17. How do you prevent overfitting/reward hacking when fine-tuning with a small preference dataset?

### 4.4 Production / systems / MLOps for GenAI

18. Design an LLM-powered customer support system that needs to serve 1M requests/day with <2s p99 latency and a strict cost budget. What's your architecture?
19. How do you do canary/shadow deployment for a new LLM version safely?
20. How do you detect and monitor "drift" in an LLM application (since it's not the same as classic feature drift)? — think prompt drift, output distribution drift, user behavior drift.
21. What's your strategy for prompt versioning and rollback in production?
22. How would you cache LLM responses to cut cost, and what are the risks (staleness, cache poisoning)?
23. How do you handle PII in prompts/logs for a GenAI product at enterprise scale (GDPR/compliance angle)?
24. Explain the cost/latency/quality tradeoff between using a hosted frontier model API vs self-hosting an open-weight model with vLLM. When does self-hosting make financial sense (rough request-volume breakeven)?
25. How would you design guardrails to prevent prompt injection in an agentic system that has tool access (e.g., can send emails, query a database)?

### 4.5 Agents / tool use (the current frontier — expect this at Staff+ loops)

26. Design an agent that can answer "what's the status of order #1234 and email the customer an update" — walk through planning, tool calling, error handling if a tool call fails, and how you prevent infinite loops.
27. What is the Model Context Protocol (MCP) and what problem does it solve vs each app building custom tool integrations?
28. How do you evaluate an agentic system (as opposed to a single-turn LLM call)? What does "success" mean when there are multiple steps?

### 4.6 Behavioral/judgment (Staff-level bar — evaluates tradeoff reasoning)

29. Tell me about a time you had to decide between a heavier GenAI solution and a simpler classic-ML/heuristic solution. What was your framework?
30. How do you communicate the failure modes/uncertainty of an LLM-based feature to non-technical stakeholders/PMs?

---

## 5. "All the details" — a consolidated reference

### 5.1 Core terminology cheat-sheet

- **Token**: sub-word unit models operate on (not word, not character).
- **Context window**: max tokens a model can attend to in one call.
- **Embedding**: dense vector representation of text capturing semantic meaning.
- **RAG (Retrieval-Augmented Generation)**: retrieve relevant docs, inject into prompt, generate grounded answer.
- **Fine-tuning**: further training a pretrained model on task-specific data (full FT, or parameter-efficient: LoRA/QLoRA).
- **Alignment**: SFT + preference optimization (RLHF/DPO/GRPO) to make a model helpful/safe/instruction-following.
- **Hallucination**: model generating plausible-sounding but false/unsupported content.
- **Prompt engineering**: designing inputs (few-shot examples, system prompts, chain-of-thought) to steer output without training.
- **Agent**: an LLM given tools + a loop (plan → act → observe → repeat) to complete multi-step tasks autonomously.
- **Guardrails**: input/output filters for safety, PII, prompt injection, toxicity.
- **LLM-as-judge**: using a (usually stronger) LLM to score another model's outputs against a rubric, for scalable evaluation.

### 5.2 Evaluation metrics you'll actually use

| Task | Metrics |
|---|---|
| RAG | Faithfulness, answer relevance, context precision/recall (RAGAS), exact-match/F1 if there's ground truth |
| Summarization | ROUGE/BLEU (weak signal), LLM-as-judge for coherence/factuality, human eval |
| Code generation | pass@k (execute generated code against test cases) |
| Chat/agents | Task success rate, turn efficiency, tool-call accuracy, human preference (Elo via pairwise comparison) |
| Safety | Toxicity classifiers (Detoxify), jailbreak/red-team pass rate, PII leakage rate |
| Production health | Latency (p50/p95/p99), cost/request, cache hit rate, thumbs-up/down rate, escalation rate to human |

### 5.3 Deployment patterns (mirrors what you already use for classic ML — same discipline applies)

- **Shadow deployment**: run new model/prompt alongside production, log outputs, don't serve to users yet — compare offline.
- **Canary**: serve new version to 1-5% of traffic, monitor, ramp up.
- **A/B test**: split traffic, compare business metrics (CSAT, resolution rate, cost/query).
- **Blue-green**: full cutover with instant rollback capability.

### 5.4 Free hosting options that give you a public URL (not just localhost)

| Platform | Free tier | Good for |
|---|---|---|
| **Hugging Face Spaces** | Free CPU (2 vCPU/16GB), persistent URL `<user>-<space>.hf.space` | Gradio/Streamlit apps, small models via Inference API — **what we use below** |
| Render | Free web service tier (sleeps after inactivity) | FastAPI backends |
| Railway | Free trial credits | Full-stack apps |
| Fly.io | Free small VM allowance | Dockerized apps |
| Streamlit Community Cloud | Free, unlimited public apps | Streamlit-only apps |
| Google Colab (not hosting, but free GPU for fine-tuning/experiments) | Free T4 GPU, ~12hr sessions | Training/fine-tuning, not persistent hosting |

We'll use **Hugging Face Spaces** below since it's free, persistent (doesn't sleep the way Render's free tier does), gives a real public URL, and supports GitHub Actions auto-sync — the same pattern you used for your RAG assistant and Gradio playgrounds.
