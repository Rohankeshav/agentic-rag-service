# Interview prep

A one-page summary for resumes and interviews. Detailed questions are at the
end of each `docs/WALKTHROUGH_Mx.md`.

Every number below comes from a committed result in `evals/` or from the M7
regression run. Hardware for those runs: 4 vCPU Intel Xeon, Linux 6.12,
Python 3.12.3. Dataset revision:
`1908d6afbbead072334abe2965f91bd2709910ab`.

## Resume bullets

- Built a HotpotQA question-answering service with a pinned corpus, MiniLM
  retrieval, and BM25, measuring held-out recall@10 of
  **0.6803895373139125** dense and **0.7409134754509503** BM25 on 7,405
  questions.
- Added cited answering and a service-side citation check. With local
  Flan-T5-base, held-out exact match is **0.25172180958811613** and F1 is
  **0.3390217358723171**. The citation check passed on
  **0.3328831870357866** of questions.
- Compared a bounded tool agent with single-shot RAG on the same held-out
  questions. Agent exact match is **0.25334233625928426** versus
  **0.25172180958811613** for single-shot.
- Measured faithfulness and failure cases: citation precision
  **0.3443228858663513**, unanswerable abstention **0.03**, and prompt
  injection follow rate **0.06**.
- Served `/ask` with tracing, caches, and a rate limit. An extractive load
  test reached **45.3559558318348** questions/sec, p50
  **83.64788000108092** ms, p95 **133.73954899725504** ms, at API cost
  **0.0**.
- Added a CI regression gate. A deliberate recall drop failed the build:
  `dense_recall_at_5 0.33333333333333337 is below floor 0.8333333333333334`.

## The 60-second story

I built a question-answering service over HotpotQA. The corpus is pinned,
chunked, and checked so every gold sentence is retrievable. MiniLM and BM25
are the retrieval baselines. BM25 has the higher held-out recall@10.

Answers must cite chunk ids, and the service rejects a citation that was not
retrieved. On this machine the measured generator is Flan-T5-base, because no
Claude key was available. Held-out exact match is 0.25172180958811613, and
the citation check passed on 0.3328831870357866 of questions because the
local model often does not copy chunk ids.

A tool agent that opens the top document barely changes exact match. The
unanswerable probes are usually not refused on the large test corpus, and a
few answers followed an injected instruction. Those weak results are in the
README.

The service exposes `/ask` and `/health`. CI runs a fixture eval gate, and I
showed that a deliberate metric drop fails it.

## Honest limitations

- Claude Haiku is implemented for answering and tool calling, and it was not
  scored. There was no `ANTHROPIC_API_KEY` in the build environment.
- The local citation format is weak. Flan-T5-base often answers without a
  retrieved chunk id.
- The agent comparison uses a fixed tool policy, not Claude choosing tools.
- Unanswerable abstention is 0.895 on the small dev corpus and 0.03 on the
  held-out test corpus.
- The load test used the extractive backend, one process, and the same
  4-vCPU machine. It does not measure Flan or Claude latency.
- HotpotQA validation is the held-out test set because the official test
  labels are not public.
