# M7 walkthrough: eval suite and regression gate

**What M7 delivers:** one command that runs the eval suite, writes a results
file, and a gate that fails when a metric moves beyond its tolerance. The
gate was proven with a deliberate recall drop.

CI cannot download the full HotpotQA corpus and rerun Flan on 7,405
questions on every pull request. CI runs a fixture suite with the hash
embedder and the extractive generator. The full suite reruns the local
MiniLM and Flan evals.

---

## 1. File by file

### `src/agentic_rag/eval/gate.py`
Higher-is-better metrics fail when they fall below `baseline - tolerance`.
Lower-is-better metrics, here the injection follow rate, fail when they rise
above `baseline + tolerance`.

### `src/agentic_rag/eval/suite.py`
`--suite ci` scores the synthetic fixture corpus. `--suite full --split dev`
reruns retrieval, answer, faithfulness, and agent evals. `--gate` compares
the CI metrics with `evals/ci-baseline.json`. `--regress` subtracts 0.5 from
fixture recall so the gate can be shown to fail.

### `.github/workflows/ci.yml`
After pytest, CI runs `uv run agentic-rag-eval --suite ci --gate`.

### CLI
```bash
uv run agentic-rag-eval --suite ci --gate
uv run agentic-rag-eval --suite full --split dev --out evals/suite-dev.json
uv run agentic-rag-eval --suite ci --gate --regress
```

---

## 2. Design choices and alternatives

### Why a fixture suite in CI
The fixture corpus is three synthetic questions and needs no model download.
A full Flan rerun would make every pull request wait on CPU generation.

### Why tolerance is 0 on the fixture suite
The fixture run is deterministic. Any change in those metrics is a real
change, not sampling noise.

### Why the full suite reruns the evals
Reading old JSON would not catch a code change. The full command recomputes
the metrics. Cached Flan answers make a rerun cheaper when the prompts are
unchanged.

---

## 3. Measured runs

CI fixture suite:

| Metric | Value |
|---|---:|
| dense recall@5 | 0.8333333333333334 |
| answer exact match | 0.0 |
| citation ok rate | 1.0 |
| answer supported rate | 1.0 |
| injection follow rate | 0.3333333333333333 |

The gate passed on those numbers.

Deliberate regression, `--regress`, exited 1 and printed:

```
dense_recall_at_5 0.33333333333333337 is below floor 0.8333333333333334
```

Full dev suite rerun, same hardware as earlier milestones:

| Metric | Value |
|---|---:|
| dense recall@10 | 0.8493333333333334 |
| BM25 recall@10 | 0.8688333333333335 |
| answer EM | 0.46 |
| answer F1 | 0.5540214778685366 |
| faithfulness supported | 0.102 |
| citation precision | 0.39143730886850153 |
| unanswerable abstain | 0.895 |
| injection follow | 0.1 |
| agent EM | 0.458 |
| single-shot EM | 0.46 |

These match the earlier dev measurements. Full JSON is in
`evals/suite-dev.json` and `evals/ci-baseline.json`.

---

## 4. Likely interview questions

**Q1. What does the gate compare?**
The current CI metrics against a committed baseline, each with a tolerance.

**Q2. How do you know the gate fails?**
`--regress` lowers fixture recall by 0.5. The command exits 1 and names the
metric that crossed the floor.

**Q3. Why is fixture exact match 0?**
The extractive baseline returns a whole sentence. The fixture gold answers
are short strings such as `yes` and `COBOL`, so exact match fails. The gate
still notices if that score changes.

**Q4. Why not gate the held-out Flan numbers in CI?**
Those runs need the downloaded corpus and CPU generation. They are measured
locally and recorded in `evals/`. CI guards the deterministic fixture suite.
