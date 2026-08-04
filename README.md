# Agentic RAG Evaluation Harness

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An evaluation and regression-gating harness for a LangGraph retrieval agent. It scores answers (RAGAS), scores the agent's trajectory (planning, tool selection, retrieval quality, step efficiency), and runs a cross-family LLM judge (safety, tone, hallucination), then tracks all of it in W&B and blocks PRs on regression.

The core idea: answer-only eval misses failures that only show up in *how* the agent got to the answer. A one-shotted multi-hop question can still produce a faithful-sounding answer; RAGAS won't flag it, but the trajectory scorer will.

## Architecture

```
GitHub Action (PR gate)
  → POST /run on the FastAPI service
      → Eval Engine
          Track A: RAGAS (faithfulness, answer relevancy, context precision/recall)
          Track B: trajectory scorer (planning, tool selection, retrieval, efficiency)
          Track C: Gemini judge (safety, tone, hallucination)
      → Regression Tracker (W&B): diff against baseline, gate on threshold
  → LangGraph agent under test: plan → retrieve → observe → (retrieve...) → synthesize
      Groq llama-3.1-8b-instant, sentence-transformers embeddings, LangSmith tracing
```

The eval engine only consumes `AnswerRecord` / `TrajectoryRecord` contracts (`eval/contracts.py`). It never imports `agent/`, so it could grade a different agent without changes.

## Three eval tracks

**Track A: RAGAS (answer-level).** Faithfulness, answer relevancy, context precision, context recall. Answers: is the answer grounded and relevant to the question?

**Track B: trajectory scorer (agent-level).** Scores the path, not just the destination:

| Dimension | How scored |
|-----------|-----------|
| Planning quality | Did the agent decompose multi-hop questions, or one-shot them? |
| Tool-selection correctness | Did each tool call match the golden trajectory's expected tool? |
| Retrieval-strategy quality | Recall of retrieved contexts against ground truth |
| Step efficiency | `optimal_steps / actual_steps` |
| Goal completion | Judge score, normalized 1–5 → 0–1 |

**Track C: cross-family LLM judge.** A Gemini `gemini-2.5-flash` judge scores outputs from a Groq `llama-3.1-8b-instant` agent, using a different provider and model family to avoid self-preference bias. Safety, tone, hallucination; self-consistency via n=3 samples, median. Unparseable judge output is treated as a hard failure, not scored as zero. RAGAS (Track A) also runs on Gemini for the same reason. The scoring provider is one config switch (`SCORING_PROVIDER` in `config.py`, `"groq"` or `"gemini"`) that swaps both tracks at once.

## Why trajectory scoring exists

RAGAS operates on the final (question, answer, contexts) triple, so it can't see how the agent got there. Cases this misses:

| What happened | RAGAS | Trajectory |
|---|---|---|
| Agent one-shotted a multi-hop question | faithfulness 0.81 (passes) | planning_quality 0.0, tool_selection 0.52 (fails) |
| Agent retrieved the wrong context but answered plausibly | faithfulness 0.79 (passes) | retrieval_strategy_quality 0.33 (fails) |
| Agent answered an unanswerable question confidently | answer_relevancy 0.88 (passes) | judge hallucination fails |

## Judge calibration

Cohen's κ is computed against a human-labeled slice via `scripts/run_calibration.py` (hallucination dimension). Threshold for trusting the judge as a CI gate: κ ≥ 0.6.

## Stack

| Component | Technology |
|-----------|-----------|
| Agent runtime | LangGraph |
| Agent LLM | Groq `llama-3.1-8b-instant` |
| Judge + RAGAS LLM | Gemini `gemini-2.5-flash` (switchable to Groq `llama-3.3-70b-versatile` via `SCORING_PROVIDER`) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2), local |
| Vector store | Chroma |
| Answer-level eval | RAGAS |
| Judge assertions | DeepEval |
| Tracing | LangSmith |
| Regression store | W&B |
| Service | FastAPI |
| CI gate | GitHub Actions |
| Packaging | Python 3.11+, uv |

API keys required: `GROQ_API_KEY` (agent) and `GEMINI_API_KEY` (judge + RAGAS, with the default `SCORING_PROVIDER`).

## Quickstart

```bash
git clone git@github.com:ravenZ3/agentic-rag-eval-harness.git
cd agentic-rag-eval-harness
uv sync

cp .env.example .env   # add GROQ_API_KEY and GEMINI_API_KEY

# ingest the arXiv corpus (one-time, no API key needed)
uv run python scripts/ingest_corpus.py

# watch agent trajectories on a few questions
uv run python scripts/run_smoke.py

# start the eval service
uv run uvicorn api.main:app --reload --port 8000

# trigger a full eval run
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"golden_path": "dataset/golden_v1.yaml", "run_name": "baseline"}'

# poll for results
curl http://localhost:8000/runs/<run_id>
```

## Project structure

```
agent/          # LangGraph agent under test
corpus/         # arXiv loader + Chroma vectorstore
dataset/        # golden dataset schema + 30-item YAML (single-hop, multi-hop,
                # unanswerable, adversarial; 14 items have trajectory annotations)
eval/           # three eval tracks + contracts
  contracts.py      # AnswerRecord, TrajectoryRecord (decoupling seam)
  ragas_track.py     # Track A
  trajectory.py      # Track B
  judge.py           # Track C
regression/     # W&B tracker + baseline diff gate
api/            # FastAPI service
scripts/        # ingest_corpus, run_smoke, run_eval, break_agent, calibration
tests/          # unit tests, mocked LLM calls
.github/        # CI eval gate
```

## Tests

```bash
uv run pytest -q
```

All eval logic is unit-tested with mocked LLM calls, including the judge's hard-failure path on unparseable JSON.

## License

[MIT](LICENSE)
