# M6 walkthrough: serving, tracing, cache, rate limit, load test

**What M6 delivers:** `/health` and `/ask`, a per-request timing trace,
caches for embeddings and repeated questions, a rate limit, and a measured
load test.

The load test used the extractive generator. Local Flan generation is much
slower on this CPU, so it was not the load-test backend. API cost is 0
because the measured path does not call a paid model.

---

## 1. File by file

### `src/agentic_rag/serving/app.py`
`GET /health` reports whether the index is loaded. `POST /ask` returns the
answer, citations, and `trace.total_ms`. A repeated question returns the
cached response.

### `src/agentic_rag/serving/cache.py`
`CachingEmbedder` stores one vector per exact query string.
`ResponseCache` stores the `/ask` payload.

### `src/agentic_rag/serving/rate_limit.py`
A fixed window per client address. The default is 30 requests per 60
seconds. `RAG_RATE_LIMIT` raises that for a load test.

### `src/agentic_rag/serving/load_test.py`
Sends questions to `/ask` and reports p50, p95, throughput, and errors.

### Run
```bash
RAG_SPLIT=dev RAG_BACKEND=extractive RAG_RATE_LIMIT=10000 \
  uv run uvicorn agentic_rag.serving.app:app --host 127.0.0.1 --port 8000
uv run agentic-rag-load-test --split dev --limit 200 --concurrency 4
```

---

## 2. Design choices and alternatives

### Why extractive for the load test
The serving overhead is retrieval, cache, and HTTP. Flan on CPU would make
the latency a model measurement rather than a serving measurement. The
backend is stated with the numbers.

### Why an in-memory cache
One process is enough for this service. A shared cache such as Redis would
matter with several workers. This run used one uvicorn worker.

### Why a fixed window
It is short to explain and to test. A token bucket would smooth bursts.
The load test raised the limit so the measurement is not a 429 count.

---

## 3. Measured load test

Hardware: 4 vCPU Intel Xeon, Linux 6.12, Python 3.12.3.
Split: dev, first 200 questions. Backend: extractive. Concurrency: 4.
Requests: 200. Errors: 0.

| Metric | Value |
|---|---:|
| questions/sec | 45.3559558318348 |
| p50 latency ms | 83.64788000108092 |
| p95 latency ms | 133.73954899725504 |
| mean latency ms | 87.74812884998028 |
| max latency ms | 184.61102800210938 |
| wall seconds | 4.409564220000902 |
| API cost USD | 0.0 |

Do not round these figures. Full JSON is in `evals/load-test-dev.json`.

---

## 4. Likely interview questions

**Q1. What does `/health` check?**
That the process is up and the retrieval index loaded. It does not answer a
question.

**Q2. What is cached?**
Query embeddings, and the full `/ask` response for an identical question.
A cache hit skips retrieval and generation.

**Q3. Why report p95 as well as p50?**
p50 is the typical request. p95 shows the slow tail, including cache misses
and contention at concurrency 4.

**Q4. Why is API cost zero?**
The measured backend is local extractive generation. A Claude `/ask` path
exists, but it was not part of this load test.
