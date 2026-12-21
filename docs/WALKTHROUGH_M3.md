# M3 walkthrough: cited answers, citation checks, abstention, answer scoring

**What M3 delivers:** single-shot answering over the M2 dense retriever. The
generator must cite chunk ids. The service checks that every cited id was in
the retrieved set. Weak retrieval returns `not in the sources`. Answers are
scored with exact match and token F1, overall and by HotpotQA question type.

Claude Haiku (`claude-haiku-4-5`) is the generator the service is built for,
the same family as P1. This environment had no `ANTHROPIC_API_KEY`, so the
measured runs below use a local `google/flan-t5-base` generator and an
extractive sentence baseline. Claude numbers are not reported because they
were not run.

---

## 1. File by file

### `src/agentic_rag/generation/schema.py`
`AnswerDraft` is what the model returns: answer, cited chunk ids, abstain.
`AnswerResult` is what the service returns after the citation check.

### `src/agentic_rag/generation/pipeline.py`
Retrieve the top 5 dense chunks, abstain if retrieval is weak, otherwise call
the generator, then check citations. Weak retrieval means no hits, best cosine
below `0.39`, or no content-token overlap between the question and the
retrieved chunks. `0.39` sits just under the lowest dev top-1 score
(`0.3966408669948578`), so the score gate does not abstain on dev.

### `src/agentic_rag/generation/citations.py`
A citation is accepted only when the id is in the retrieved set. An answer
with no accepted citation fails the check. An abstention fails if it cites
anything. The answer text is still kept so EM/F1 and citation validity can be
reported separately.

### `src/agentic_rag/generation/claude.py`
Calls Claude with a Pydantic structured output. The SDK reads
`ANTHROPIC_API_KEY`. The key is never passed as an argument, and error text
redacts `sk-ant-` strings.

### `src/agentic_rag/generation/local.py`
CPU fallback. One call asks for a short answer. A second call asks for source
ids. The service keeps an id only when the model copied a retrieved id
exactly. It does not attach a citation the model omitted.

### `src/agentic_rag/generation/extractive.py`
Floor baseline: return the retrieved sentence with the most question-token
overlap, and cite the chunk that sentence came from.

### `src/agentic_rag/generation/cache.py`
Generator outputs are cached under `data/cache/generations/` (git-ignored) so
an eval rerun does not repeat model calls.

### `src/agentic_rag/eval/answer_metrics.py`
Official-style HotpotQA normalization, exact match, and token F1. Abstaining
on an answerable question scores as a miss. Yes/no answers must match exactly.

### CLI
`uv run agentic-rag-answer-eval --split dev|test --backend claude|flan|extractive`

---

## 2. Design choices and alternatives

### Why check citations in the service
A model can cite a chunk it never saw, or invent an id. The check is a string
membership test against the retrieved ids. The alternative, trusting the
model, would make citation precision meaningless.

### Why not fill in missing citations by string match
If the answer string appears in a chunk, the service could cite that chunk
itself. That would hide a model that does not cite. M3 requires the model to
cite, so a missing citation fails the check.

### Why Flan-T5-base for the measured run
No API key was available. Flan-T5-base runs on this CPU and can emit short
HotpotQA answers. It is a weaker citation follower than Claude, and the
citation numbers show that.

### Why an extractive baseline
It always cites a retrieved chunk, so its citation rate is 1. The low EM/F1
shows that copying a whole sentence is not enough for HotpotQA's short gold
answers.

### Why top 5
Five chunks keep the local model inside its 1024-token window. Claude can use
a larger k later; this milestone keeps one k for every backend.

---

## 3. Measured answers

Hardware: 4 vCPU Intel Xeon, Linux 6.12, Python 3.12.3.
Retriever: MiniLM dense, top 5.
Dataset revision: `1908d6afbbead072334abe2965f91bd2709910ab`.
No Anthropic calls were made. Token counts for the local backends are 0
because they do not use the API.

Held-out test (7,405 questions), Flan-T5-base:

| Type | Questions | EM | F1 | Citation ok | Abstain |
|---|---:|---:|---:|---:|---:|
| all | 7405 | 0.25172180958811613 | 0.3390217358723171 | 0.3328831870357866 | 0.10452397029034437 |
| bridge | 5918 | 0.2010814464346063 | 0.2919168541966088 | 0.3676917877661372 | 0.12301453193646503 |
| comparison | 1487 | 0.45326160053799597 | 0.5264909287148466 | 0.19435104236718226 | 0.03093476798924008 |

Abstentions on that run: 768 from the model, 6 from no lexical overlap.
The first Flan test run made 7399 generator calls and 0 cache hits.
API tokens: 0. The extractive JSON files and the Flan dev JSON were later
rewritten from that cache; the scores did not change.

Dev (500 questions), Flan-T5-base: EM 0.46, F1 0.5540214778685366,
citation ok 0.272, abstain 0.054. Bridge EM 0.4217171717171717.
Comparison EM 0.6057692307692307.

Extractive sentence baseline, test: EM 0.0005401755570560432,
F1 0.05618674750036034, citation ok 1.0, abstain 0.0008102633355840649.
Dev extractive: EM 0.002, F1 0.08711036199735235, citation ok 1.0,
abstain 0.0.

Do not round these figures. Full JSON is in `evals/answers-*.json`.
Claude was not scored in this environment because `ANTHROPIC_API_KEY` was unset.

---

## 4. Likely interview questions

**Q1. What does the citation check guarantee?**
Only that every cited id was retrieved. It does not prove the cited passage
supports the claim. Faithfulness is M5.

**Q2. Why can citation validity be low while EM is higher?**
The local model often answers with a span and then fails to copy a chunk id.
The answer can still match the gold string. The service records that split.

**Q3. Why abstain before calling the model?**
If retrieval is weak, generating an answer invites a guess from outside the
sources. The score floor was set from the dev retrieval scores, not from test
answers.

**Q4. Why report EM and F1?**
EM requires the normalized strings to match. F1 gives partial credit when the
prediction shares tokens with the gold answer. Comparison questions and
bridge questions are reported separately because their answer shapes differ.

**Q5. Why is the extractive EM near zero?**
Gold answers are short spans. The extractive baseline returns a whole
sentence, so exact match fails even when the sentence contains the answer.
F1 can still be above zero when gold tokens appear in that sentence.
