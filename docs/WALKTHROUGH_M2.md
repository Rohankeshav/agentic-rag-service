# M2 walkthrough: embeddings, retrieval baselines, recall@k and MRR

**What M2 delivers:** a local MiniLM embedding of every chunk, a brute-force dense
index, an Okapi BM25 keyword baseline, the same vectors stored in pgvector, and
recall@k / MRR on a fixed dev/test split.

---

## 1. File by file

### `src/agentic_rag/eval/splits.py`
HotpotQA distractor has no public labelled test set.

- **test** = official validation (7,405 questions). Corpus = every paragraph in
  that split (66,581 documents / 77,848 chunks at `max_chars=800`).
- **dev** = the first 500 **train** question ids after sorting ids as strings.
  Corpus = paragraphs that appear in those 500 questions (not the full train
  dump). Tuning, if any, happens here. We did not retune `max_chars` or the
  embedding model after seeing test numbers.

### `src/agentic_rag/retrieval/embed.py`
`MiniLMEmbedder` wraps `sentence-transformers/all-MiniLM-L6-v2` (384-d, local,
no API cost). `HashEmbedder` is a deterministic test double so CI never
downloads weights.

### `src/agentic_rag/retrieval/search.py`
- `DenseIndex`: cosine search via a dot product on L2-normalized vectors.
- `Bm25Index`: Okapi BM25, `k1=1.5`, `b=0.75`, alnum tokenization.

Eval scores these in-memory indexes so a metric run does not depend on query
planner choices. `pg.py` writes the same vectors into Postgres.

### `src/agentic_rag/retrieval/pg.py`
Creates `chunks` with a `vector(384)` column, HNSW cosine index, and a
generated `tsvector` for Postgres full-text. Later serving can query this
table.

### `src/agentic_rag/eval/retrieval_metrics.py`
A chunk hits a gold passage when the gold sentence is a substring of the
chunk. **recall@k** is the mean, over questions, of (gold passages found in
the top k) / (gold passages). **MRR** uses the rank of the first chunk that
covers any gold passage.

### `src/agentic_rag/corpus/download.py`
Train now downloads **both** official shards (90,447 questions). Validation
is unchanged.

### CLIs
- `uv run agentic-rag-download-hotpot --splits train,validation`
- `uv run agentic-rag-build-index --split dev|test`
- `uv run agentic-rag-retrieve-eval --split dev|test`

---

## 2. Design choices and alternatives

### MiniLM vs a larger encoder vs an API embedding model
MiniLM is small, local, and standard for a first dense baseline. A larger
model (e.g. `bge-base`) may raise recall and cost more CPU. An API embedding
model would add spend and a network dependency. We can swap the encoder later
without changing the metric code.

### BM25 vs Postgres full-text as the reported keyword baseline
BM25 is the usual IR baseline and is what the eval CLI reports. Postgres FTS
is implemented for serving. Reporting BM25 keeps the number comparable to
published IR work.

### Brute-force cosine vs HNSW for the reported dense numbers
Brute-force is exact, so the eval is not mixing retrieval quality with ANN
approximation error. HNSW is created in Postgres for later latency work.

### Shared split corpus vs per-question 10-paragraph distractor setting
The official HotpotQA distractor setting hands the model 10 paragraphs per
question. A QA **service** searches a corpus. We index the union of paragraphs
in the eval split, which is a harder retrieval problem and matches the
product.

### Why not tune on test
Validation is the held-out test set. Dev is a fixed slice of train.

---

## 3. Measured retrieval (this machine)

Hardware for the runs: 4 vCPU Intel Xeon, Linux 6.12, Python 3.12.3.
Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
Dataset: `hotpotqa/hotpot_qa` revision `1908d6afbbead072334abe2965f91bd2709910ab`.

Dev (500 questions, 5,806 chunks):

| Retriever | recall@1 | recall@5 | recall@10 | recall@20 | MRR |
|---|---:|---:|---:|---:|---:|
| MiniLM dense | 0.390833333333333 | 0.7675000000000002 | 0.8493333333333334 | 0.8935 | 0.8478103821015582 |
| BM25 | 0.36736666666666656 | 0.7262000000000003 | 0.8688333333333335 | 0.9430000000000003 | 0.8167340909090903 |

Test / held-out validation (7,405 questions, 77,848 chunks):

| Retriever | recall@1 | recall@5 | recall@10 | recall@20 | MRR |
|---|---:|---:|---:|---:|---:|
| MiniLM dense | 0.36228015176360895 | 0.6126489501945263 | 0.6803895373139125 | 0.7327438024500819 | 0.7941453563806753 |
| BM25 | 0.34955966046107795 | 0.6331301244332973 | 0.7409134754509503 | 0.819960129899361 | 0.7793508702762828 |

On this harder 66k-paragraph corpus, BM25 beats MiniLM at recall@5 and above.
Dense still has the higher MRR. Full JSON is in `evals/retrieval-dev.json` and
`evals/retrieval-test.json`. Do not round these figures.

---

## 4. Likely interview questions

**Q1. Why recall@k and MRR?**
Recall@k asks whether the gold sentences appear in the retrieved set the
generator will see. MRR asks how high the first useful chunk ranks. Together
they separate "found it somewhere in k" from "found it first."

**Q2. Why is a gold hit defined as substring match?**
M1 guaranteed each gold sentence lives intact in some chunk. Substring match
is therefore equivalent to retrieving a chunk that contains that sentence.

**Q3. Why MiniLM?**
It runs locally, 384 dimensions fit pgvector easily, and it is a fair first
baseline before spending on a larger encoder.

**Q4. Why is BM25 competitive with MiniLM here?**
HotpotQA questions often copy entity names from the supporting articles.
Lexical overlap is strong. Dense retrieval can still win at small k when the
question paraphrases.

**Q5. What would you try next if recall@10 is the bottleneck for answering?**
A stronger encoder, hybrid fusion of BM25 and dense scores, or retrieving
more chunks. Those belong after a measured baseline, which is this milestone.
