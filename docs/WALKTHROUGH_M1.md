# M1 walkthrough: skeleton, HotpotQA loader, chunking, gold check

This document explains every file added in M1, why it exists, and the trade-offs behind it.
Read it alongside the code; each section points at the file it describes.

**What M1 delivers:** a Python package `agentic_rag` that can (1) download the HotpotQA
distractor dataset pinned to a Hugging Face revision, (2) load it as typed documents and
questions with gold supporting sentences, (3) chunk documents with stable ids without
splitting gold sentences, and (4) verify that every gold passage appears in the chunks. M1
also brings up Postgres + pgvector via Docker Compose. There is no retrieval, LLM, or HTTP
API yet; those build on top of this.

---

## 1. File by file

### `pyproject.toml`
The single config file for the project (PEP 621). It declares:

- **Package metadata and dependencies.** Two runtime dependencies for M1:
  - `pydantic` for the typed records.
  - `pyarrow` to read the Parquet files HotpotQA ships as.
- **`[project.scripts]`**: `agentic-rag-download-hotpot` and `agentic-rag-check-gold`.
- **`[dependency-groups] dev`**: `pytest`, `ruff`, and `psycopg` (for optional local DB checks).
- **`[build-system]`**: `hatchling`, required for the src layout.
- **`[tool.ruff]` / `[tool.pytest.ini_options]`**: same lint and test defaults as P1.

### `uv.lock` and `.python-version`
`uv.lock` pins every package hash. `.python-version` selects Python 3.12.

### `.gitignore`
Ignores `data/` (re-downloadable, separate license), `.venv/`, tool caches, and `.env`.

### `.env.example`
Documents `DATABASE_URL` and placeholder API key names. M1 needs no secrets; the file exists
so later milestones do not invent a new pattern.

### `LICENSE`
MIT for the code. HotpotQA keeps CC-BY-SA-4.0 (recorded in `data/hotpotqa/LICENSE.txt` on
download).

### `docker-compose.yml` and `docker/init-pgvector.sql`
One service: `pgvector/pgvector:pg16`, healthcheck, named volume, init script that runs
`CREATE EXTENSION IF NOT EXISTS vector`. The API container arrives in M6; M1 only needs the
store so retrieval work in M2 has somewhere to land.

### `.github/workflows/ci.yml`
Two jobs:

1. **Backend:** `uv sync --frozen`, `ruff check`, `ruff format --check`, `pytest`.
2. **Postgres smoke:** `docker compose up --wait`, then `SELECT` the `vector` extension.

### `src/agentic_rag/models.py`
Four frozen Pydantic models with `extra="forbid"`:

| Model | Role |
|---|---|
| `Document` | One Wikipedia paragraph: `id`, `title`, `sentences`, joined `text`, `source_split` |
| `Chunk` | Contiguous sentence span with stable `id` = `{doc_id}::c{index:04d}` |
| `GoldPassage` | One supporting-fact sentence: title, `sent_id`, `doc_id`, `text` |
| `Question` | Labelled QA item with `gold_passages` |

`Document.from_sentences` joins with `""` because HotpotQA's non-first sentences usually
already start with a leading space.

### `src/agentic_rag/corpus/download.py`
The `agentic-rag-download-hotpot` command.

1. Downloads Parquet from Hugging Face into `data/hotpotqa/raw/`, skipping if present
   (`--force` re-downloads).
2. URL is **pinned to commit** `1908d6afbbead072334abe2965f91bd2709910ab`.
3. Writes to a `.part` file, renames on success.
4. Unpacks to `<split>/questions.jsonl` (human-readable, greppable).
5. Writes `meta.json` (revision, license, counts) and `LICENSE.txt`.

Default split is **validation** (7,405 questions, ~27 MB). Train is opt-in; when requested,
only shard `train-00000-of-00002` is fetched in M1 (documented in `meta.json`) so a laptop
download stays bounded. Full train can be added later if eval needs it.

### `src/agentic_rag/corpus/loader.py`
- `title_to_doc_id`: lowercase slug for stable document ids.
- `build_corpus`: walks questions, records supporting-fact paragraphs first, then distractors.
  Supporting texts always win on title conflicts (validation has 0 supporting conflicts and
  54 distractor-only conflicts).
- `load_questions` / `load_questions_with_report`: resolves each supporting fact to a
  `GoldPassage` with corpus `doc_id` and exact sentence text. Supporting facts that point at a
  missing title or an out-of-range `sent_id` are skipped and returned in `skipped_gold` (one
  such fact exists in the pinned validation split — see §3). Pass `strict=True` to raise
  instead (used by the synthetic fixture tests).

### `src/agentic_rag/corpus/chunking.py`
Sentence-aware packing up to `max_chars` (default 800). A sentence longer than the window
becomes its own chunk; sentences are never split. That guarantees structural coverage of
sentence-level gold facts. Chunk ids are deterministic.

### `src/agentic_rag/corpus/gold_check.py`
The `agentic-rag-check-gold` command. For every gold passage it checks that some chunk of the
matching document both (1) covers the sentence index and (2) contains the exact sentence
text. Exit code 1 on any miss. `--json` prints the full report.

### `tests/fixtures/hotpotqa/`
Three synthetic questions in the same JSONL layout as the real unpack. No redistributed
HotpotQA rows. Covers comparison + bridge types, shared supporting titles, and a long
padding paragraph for packing.

### Tests
- `test_models.py`: join behaviour, frozen/forbid.
- `test_loader.py`: dedupe, gold resolution, missing-data errors.
- `test_chunking.py`: stable ids, no splits, packing.
- `test_gold_check.py`: full fixture coverage; deliberate miss paths.
- `test_download.py`: URL pin; unpack + load round-trip from a tiny in-memory Parquet table
  (no network).

---

## 2. Design choices and alternatives

### Dataset: HotpotQA distractor vs SQuAD 2.0 vs MS MARCO
| Option | Gold passages | Multi-hop | Unanswerable | Size / friction |
|---|---|---|---|---|
| **HotpotQA distractor** | sentence-level supporting facts | yes | no (add later via adversarial docs in M5) | validation ~27 MB |
| SQuAD 2.0 | paragraph context | no | yes | small, but single-hop only |
| MS MARCO | passage labels | no | partial | large; weaker multi-hop story |

HotpotQA was chosen because M4 needs multi-hop to make an agent-vs-single-shot comparison
meaningful, and M2 needs gold passages for recall@k / MRR. SQuAD 2.0's unanswerable questions
are attractive for M5 abstention; we can still add a small synthetic unanswerable / injection
set in M5 without switching the main corpus. Fullwiki HotpotQA was rejected for M1 because it
expects a Wikipedia dump.

### src layout vs flat layout
Same reasoning as P1: the package is importable only after install, so local cwd accidents
cannot mask packaging mistakes. Cost: hatchling + one directory level.

### uv vs pip / Poetry
One tool for venv, lockfile, and `uv run`. Standard `pyproject.toml`, no lock-in.

### Sentence-aware chunking vs fixed character windows with overlap
Gold facts are sentences. Character windows can split a gold sentence across two chunks so
neither contains it fully, producing a false "corpus integrity" failure or a silent recall
ceiling. Packing whole sentences avoids that class of bug. Overlap is unnecessary when
sentences are atomic units. If M2's embedding model wants more uniform lengths, we can add a
second chunker then and keep this one as the integrity baseline.

### Stable chunk ids: `{doc_id}::c{index:04d}` vs content hashes
Index-based ids are stable given the same documents and `max_chars`, readable in citations,
and cheap. Content hashes stay valid if chunk order changes but are opaque in logs. Citations
in M3 will show these ids to users and to the citation checker, so readability wins.

### Supporting-first corpus merge vs "first title wins"
On validation, 54 titles have conflicting sentence lists, all among distractors; supporting
titles have zero conflicts. Recording supporting paragraphs first (and letting them overwrite)
guarantees gold sentence text matches the indexed document. First-wins would risk indexing a
distractor variant and failing the gold check.

### JSONL unpack vs reading Parquet in the loader
JSONL is greppable and makes the test fixture a plain text file. Raw Parquet stays in
`data/hotpotqa/raw/` as a cache. The loader therefore needs no awareness of Hugging Face
beyond what `download.py` already encapsulated.

### Why download with `urllib` instead of `datasets` / `huggingface_hub`
Fewer dependencies, visible on-disk layout, no hidden HF cache directory, and a URL we can
pin and unit-test. The trade-off is a few dozen lines of download/unpack code.

### Postgres + pgvector now vs later
M1's compose file exists so M2 does not mix "introduce a database" with "introduce
embeddings." The CI smoke test proves `CREATE EXTENSION vector` works. No application tables
yet.

### LLM vendor (decision recorded early, code in M3+)
Anthropic Claude for generation/tool use, matching P1 and avoiding two paid APIs. Embeddings
stay local. The generation client will be behind an interface so OpenAI remains an option.

---

## 3. Facts about the data (observed on the pinned validation split)

Measured from
`distractor/validation-00000-of-00001.parquet` at revision
`1908d6afbbead072334abe2965f91bd2709910ab`:

| Fact | Value |
|---|---|
| Questions | 7,405 |
| Unique context titles | 66,581 |
| Unique supporting-fact titles | 13,783 |
| Supporting titles with conflicting sentence lists | 0 |
| Titles with any conflicting sentence lists | 54 (distractors only) |
| Supporting facts total | 18,005 |
| Unresolvable supporting facts | 1 (`sent_id=902` on question `5ae61bfd5542992663a4f261`, title `Jimmy Butler (basketball)`, context length 5) |
| Documents after dedupe (validation) | 66,581 |
| Chunks at `max_chars=800` | 77,848 |
| Resolvable gold passages covered | 18,004 / 18,004 (coverage 1.0000) |
| License | CC-BY-SA-4.0 |
| Parquet size | ~26.1 MB |

After `uv run agentic-rag-download-hotpot && uv run agentic-rag-check-gold`, the gold-check
command prints live document/chunk/coverage counts, including `skipped_source_facts`. Those
numbers belong in the PR description and later README results table **exactly as printed** —
do not round them up.

---

## 4. Likely interview questions

**Q1. Why HotpotQA instead of SQuAD?**
SQuAD is single-hop and pairs each question with its paragraph already in hand. HotpotQA
requires combining evidence across paragraphs and ships sentence-level supporting facts, which
map cleanly onto retrieval metrics and onto an agent that must call search more than once.

**Q2. How do you keep the dataset reproducible?**
The download URL embeds a Hugging Face commit SHA, `uv.lock` pins Python deps, downloads write
through a `.part` file, and `meta.json` records revision + license + counts.

**Q3. What does "stable chunk id" mean?**
Given the same document set and `max_chars`, chunking always emits the same
`{doc_id}::c{index:04d}` strings. Citations and caches can key on them without regenerating
ids every run.

**Q4. Why not split sentences when they exceed `max_chars`?**
Because gold labels are sentence ids. Splitting would force a policy for partial credit in the
integrity check and in recall. Keeping sentences atomic makes "is this gold fact in the index?"
a yes/no question.

**Q5. How do tests run without downloading HotpotQA?**
A three-question synthetic fixture mirrors the JSONL layout. The Parquet unpack path is tested
by writing a tiny table to a temp directory. CI never needs network access to Hugging Face.

**Q6. What happens if a supporting sentence is missing from the chunks?**
`agentic-rag-check-gold` exits non-zero and lists the question id, doc id, sentence index, and
reason. That is intentional: a broken corpus should fail before retrieval metrics look "fine"
with a hidden ceiling.

**Q7. Why is pgvector in M1 if you do not embed yet?**
To separate infrastructure bring-up from retrieval logic, and to have CI prove the extension
loads. M2 can focus on embedding quality and recall numbers.

**Q8. How will you split train/dev/test?**
HotpotQA distractor has no public labelled test set. Plan (executed in M2): keep the official
**validation** split as the held-out test set; carve a fixed dev subset out of **train** by
sorted id (no random seed surprises); never tune on validation.
