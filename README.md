# Agentic RAG Evaluation Harness

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An evaluation and regression-gating harness for a LangGraph retrieval agent. It scores answers (RAGAS), scores the agent's trajectory (planning, tool selection, retrieval quality, step efficiency), and runs a cross-family LLM judge (safety, tone, hallucination), then tracks all of it in W&B and blocks PRs on regression.

The core idea: answer-only eval misses failures that only show up in *how* the agent got to the answer. A one-shotted multi-hop question can still produce a faithful-sounding answer; RAGAS won't flag it, but the trajectory scorer will.

## Architecture

<p align="center">
  <img src="docs/images/eval-pipeline.svg" alt="Evaluation pipeline" width="500">
</p>

The eval engine only consumes `AnswerRecord` / `TrajectoryRecord` contracts (`eval/contracts.py`). It never imports `agent/`, so it could grade a different agent without changes.

The agent under test (`agent/graph.py`, LangGraph), on Groq `llama-3.1-8b-instant` with sentence-transformers embeddings and LangSmith tracing:

<p align="center">
  <img src="docs/images/agent-graph.svg" alt="Agent graph" width="500">
</p>

See [Agent tools](#agent-tools) below for the retrieval loop's tool-selection and retry behavior.

## Agent tools

The agent has three retrieval tools and picks between them per sub-goal via LLM tool-calling (`agent/nodes.py`, `_llm_with_tools`), not a fixed call:

- **`vector_search`** — dense semantic search (Chroma + sentence-transformers). Best for conceptual, paraphrased questions.
- **`keyword_search`** — lexical BM25 search over the same corpus (`rank-bm25`). Best when the sub-goal names a specific model, method, or acronym that should match literally.
- **`hybrid_search`** — both of the above, fused via Reciprocal Rank Fusion (`corpus/vectorstore.py:_reciprocal_rank_fusion`). Best when the sub-goal is ambiguous about whether semantic or exact-term matching will work better. RRF combines by rank, not raw score, since BM25 and cosine-similarity scores aren't on comparable scales.

`eval/trajectory.py` scores against a `RETRIEVAL_TOOL_NAMES` set rather than a hardcoded tool name, so the trajectory scorer generalizes to any of the three (or a fourth, if added) without code changes.

The golden dataset's `expected_tool` annotations are currently all `vector_search` — the scorer and agent support all three tools, but no golden item exercises `keyword_search` or `hybrid_search` yet, so tool-selection accuracy across them is unit-tested, not yet dataset-verified end to end.

## Three eval tracks

**Track A: RAGAS (answer-level).** Faithfulness, answer relevancy, context precision, context recall. Answers: is the answer grounded and relevant to the question?

**Track B: trajectory scorer (agent-level).** Scores the path, not just the destination:

| Dimension | How scored |
|-----------|-----------|
| Planning quality | Did the agent decompose multi-hop questions, or one-shot them? |
| Tool-selection correctness | Did each tool call match the golden trajectory's expected tool (`vector_search` / `keyword_search` / `hybrid_search`)? |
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
| Lexical search | rank-bm25 |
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
