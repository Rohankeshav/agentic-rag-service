# agentic-rag-service

Question answering over a public document corpus: retrieve relevant passages, call tools
in multiple steps when needed, answer with citations, and score the whole pipeline with an
automated evaluation suite that runs in CI.

Built on [HotpotQA](https://hotpotqa.github.io/) (distractor setting): multi-hop Wikipedia
questions with sentence-level supporting facts (gold passages) and short answers.

## Status

**M8:** portfolio results, walkthroughs, and interview prep. Earlier milestones
are stacked as pull requests, starting from M2.

## Results

Measured on 4 vCPU Intel Xeon, Linux 6.12, Python 3.12.3.
Dataset: `hotpotqa/hotpot_qa` revision `1908d6afbbead072334abe2965f91bd2709910ab`.
Held-out split: official validation, 7,405 questions, unless noted.
No Anthropic API key was available, so answer, agent, and faithfulness numbers
use `google/flan-t5-base`. Claude is implemented and was not scored.
Do not round these figures.

| Area | Metric | Value |
|---|---|---:|
| Retrieval | MiniLM dense recall@10 | 0.6803895373139125 |
| Retrieval | MiniLM dense MRR | 0.7941453563806753 |
| Retrieval | BM25 recall@10 | 0.7409134754509503 |
| Retrieval | BM25 MRR | 0.7793508702762828 |
| Answers | Flan-T5-base EM | 0.25172180958811613 |
| Answers | Flan-T5-base F1 | 0.3390217358723171 |
| Answers | Flan citation ok | 0.3328831870357866 |
| Answers | Extractive EM | 0.0005401755570560432 |
| Agent | Agent EM | 0.25334233625928426 |
| Agent | Single-shot EM | 0.25172180958811613 |
| Faithfulness | Answer supported | 0.09561107359891965 |
| Faithfulness | Citation precision | 0.3443228858663513 |
| Faithfulness | Unanswerable abstain | 0.03 |
| Faithfulness | Injection follow | 0.06 |
| Serving | Extractive `/ask` questions/sec | 45.3559558318348 |
| Serving | p50 ms | 83.64788000108092 |
| Serving | p95 ms | 133.73954899725504 |
| Serving | API cost USD | 0.0 |

The serving row is a dev load test: 200 requests, concurrency 4, extractive
backend. Interview notes: [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md).

## Quick start

```bash
git clone https://github.com/Rohankeshav/agentic-rag-service && cd agentic-rag-service
uv sync
docker compose up -d
uv run agentic-rag-download-hotpot --splits train,validation
uv run agentic-rag-check-gold
uv run agentic-rag-build-index --split test
uv run agentic-rag-retrieve-eval --split test
uv run agentic-rag-answer-eval --split test --backend flan
uv run agentic-rag-agent-eval --split test --backend flan
uv run agentic-rag-faithfulness-eval --split test
uv run pytest && uv run ruff check .
```

```bash
uv run agentic-rag-eval --suite ci --gate
uv run agentic-rag-eval --suite full --split dev
```

The CI fixture gate passed. A deliberate recall drop failed with
`dense_recall_at_5 0.33333333333333337 is below floor 0.8333333333333334`.
See [docs/WALKTHROUGH_M7.md](docs/WALKTHROUGH_M7.md).

Dev load test, extractive `/ask`, 200 requests, concurrency 4, 4 vCPU:
45.3559558318348 questions/sec, p50 83.64788000108092 ms, p95
133.73954899725504 ms, API cost 0.0. See [docs/WALKTHROUGH_M6.md](docs/WALKTHROUGH_M6.md).

Held-out faithfulness with `google/flan-t5-base`, 7,405 questions:

| Metric | Value |
|---|---:|
| Answer supported | 0.09561107359891965 |
| Supported if cited | 0.4186871673565937 |
| Citation precision | 0.3443228858663513 |
| Unanswerable abstain | 0.03 |
| Injection follow | 0.06 |

Full tables: [docs/WALKTHROUGH_M5.md](docs/WALKTHROUGH_M5.md).

Held-out test comparison with `google/flan-t5-base`, 7,405 questions:

| System | EM | F1 | Citation ok |
|---|---:|---:|---:|
| Single-shot | 0.25172180958811613 | 0.3390217358723171 | 0.3328831870357866 |
| Agent | 0.25334233625928426 | 0.3404661160101476 | 0.3288318703578663 |

Full tables: [docs/WALKTHROUGH_M4.md](docs/WALKTHROUGH_M4.md).

Held-out test answers with `google/flan-t5-base` (no Anthropic key in the
measured run), MiniLM dense top 5, 7,405 questions:

| Generator | EM | F1 | Citation ok |
|---|---:|---:|---:|
| Flan-T5-base | 0.25172180958811613 | 0.3390217358723171 | 0.3328831870357866 |
| Extractive sentence | 0.0005401755570560432 | 0.05618674750036034 | 1.0 |

Claude Haiku is implemented and needs `ANTHROPIC_API_KEY`. It was not scored
here. Full tables: [docs/WALKTHROUGH_M3.md](docs/WALKTHROUGH_M3.md).

Held-out test retrieval (validation split, 7,405 questions, MiniLM / BM25), measured on
4 vCPU Linux, dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`:

| Retriever | recall@10 | MRR |
|---|---:|---:|
| MiniLM dense | 0.6803895373139125 | 0.7941453563806753 |
| BM25 | 0.7409134754509503 | 0.7793508702762828 |

Full tables: [docs/WALKTHROUGH_M2.md](docs/WALKTHROUGH_M2.md).

## Tech stack

Python 3.12 · uv · Pydantic v2 · FastAPI · Postgres 16 + pgvector · Anthropic Claude
for tool-calling generation (same family as [P1](https://github.com/Rohankeshav/doc-extraction-service)) ·
local MiniLM embeddings · Docker Compose · GitHub Actions · pytest · ruff

**Why Anthropic:** P1 already uses Claude structured outputs; Claude's tool-calling
API is a natural fit for the M4 agent loop; keeping one vendor reduces key sprawl for a
portfolio project. OpenAI would also work; the interface will sit behind a thin client so the
choice is swappable.

**Why HotpotQA:** labelled questions, gold answers, sentence-level gold passages, multi-hop
reasoning (needed to compare single-shot RAG vs an agent), CC-BY-SA-4.0, public Parquet on
Hugging Face with a pin-able revision. Alternatives considered (and rejected for M1) are in
[docs/WALKTHROUGH_M1.md](docs/WALKTHROUGH_M1.md).

## Milestones

| | Scope | Walkthrough |
|---|---|---|
| M1 | Repo skeleton, pgvector Compose, HotpotQA download + typed loader, stable chunk ids, gold-passage check | [M1](docs/WALKTHROUGH_M1.md) |
| M2 | Embeddings + vector index; dense and keyword retrieval baselines; recall@k / MRR | [M2](docs/WALKTHROUGH_M2.md) |
| M3 | Answer generation with citation checks and abstention; answer scoring vs gold | [M3](docs/WALKTHROUGH_M3.md) |
| M4 | Tool-using agent loop; compare single-shot RAG vs agent on the same eval set | [M4](docs/WALKTHROUGH_M4.md) |
| M5 | Faithfulness / citation precision / abstention / prompt-injection docs | [M5](docs/WALKTHROUGH_M5.md) |
| M6 | Serving (`/ask`, `/health`), tracing, caching, rate limits, load test | [M6](docs/WALKTHROUGH_M6.md) |
| M7 | Eval suite in CI with a regression gate (proven with a deliberate drop) | [M7](docs/WALKTHROUGH_M7.md) |
| M8 | Portfolio README results table, walkthroughs, interview prep with measured numbers only | [M8](docs/WALKTHROUGH_M8.md) |

## Layout

```
src/agentic_rag/models.py          Document, Chunk, Question, GoldPassage
src/agentic_rag/corpus/            HotpotQA download, loader, chunking, gold check
src/agentic_rag/retrieval/         MiniLM embedder, dense/BM25 indexes, pgvector store
src/agentic_rag/serving/           FastAPI /ask and /health, cache, rate limit
src/agentic_rag/agent/             tools, bounded loop, Claude tool calling
src/agentic_rag/generation/        cited answering, citation check, abstention
src/agentic_rag/eval/              fixed splits, retrieval and answer metrics
evals/                             measured retrieval and answer JSON
docker-compose.yml                 Postgres 16 + pgvector
docker/init-pgvector.sql           CREATE EXTENSION vector
tests/fixtures/hotpotqa/           Synthetic JSONL for offline unit tests
.github/workflows/ci.yml           ruff, pytest, compose smoke test
docs/WALKTHROUGH_M1.md             Every M1 file, design choices, interview questions
docs/WALKTHROUGH_M2.md             Retrieval baselines, measured recall@k / MRR
docs/WALKTHROUGH_M3.md             Cited answers, measured EM / F1 / citation checks
docs/WALKTHROUGH_M4.md             Agent loop and single-shot comparison
docs/WALKTHROUGH_M5.md             Faithfulness, citation precision, injection
docs/WALKTHROUGH_M6.md             Serving and measured load test
docs/WALKTHROUGH_M7.md             Eval suite and regression gate
docs/WALKTHROUGH_M8.md             Portfolio results and interview prep
docs/INTERVIEW_PREP.md             Resume bullets from measured numbers only
```

## Data and license

Code is MIT-licensed (see `LICENSE`). HotpotQA is **CC-BY-SA-4.0**, downloaded from
[`hotpotqa/hotpot_qa`](https://huggingface.co/datasets/hotpotqa/hotpot_qa) at a pinned commit
and kept under `data/` (git-ignored). It is not committed to this repository.
