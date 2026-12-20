# M4 walkthrough: tool use, the agent loop, and single-shot comparison

**What M4 delivers:** tools for corpus search, document lookup, and
arithmetic; a bounded loop with a step limit, a timeout, and a logged trace;
and a comparison of single-shot RAG against that loop on the same questions.

Claude tool calling is implemented. This environment had no
`ANTHROPIC_API_KEY`, so the measured comparison uses the local Flan-T5-base
generator and a fixed tool policy. The policy always searches, then opens the
top document. Claude numbers were not run.

---

## 1. File by file

### `src/agentic_rag/agent/tools.py`
- `search_corpus(query, k)` dense-searches chunks.
- `get_document(doc_id_or_title)` returns every chunk of one document.
- `calculator(expression)` evaluates `+ - * /` through `ast`. It rejects
  names, calls, and division by zero.

### `src/agentic_rag/agent/loop.py`
The local loop runs at most 4 tool steps and stops after 30 seconds. Each
step records the tool, arguments, success, a short result, and elapsed
milliseconds. The answer call sees at most 8 chunks, because Flan-T5
truncates at 1024 tokens.

### `src/agentic_rag/agent/claude_agent.py`
Claude chooses the tools. The loop ends when Claude answers, when the step
limit is hit, or when the timeout fires. Citations are checked against chunk
ids the tools actually returned.

### `src/agentic_rag/eval/agent_eval.py`
Scores single-shot RAG and the agent on the same split with the same
generator. Reports EM, F1, citation validity, mean tool steps, timeouts, and
tool errors.

### CLI
`uv run agentic-rag-agent-eval --split dev|test --backend flan|claude|extractive`

---

## 2. Design choices and alternatives

### Why a fixed local policy
Flan-T5-base does not reliably emit tool calls. A fixed policy still
exercises the tools, the step limit, the timeout, and the trace. Claude is
the path that chooses tools from the model.

### Why open the top document
HotpotQA questions are often multi-hop. The first search chunk may name an
article whose later sentences hold the answer. Opening that document is a
small, inspectable second step.

### Why the calculator uses `ast`
`eval` would run whatever string the model passed. The parser accepts only
numeric arithmetic.

### Why compare on the same questions
A different sample could make the agent look better or worse by chance. Both
systems see the same split, retriever, and generator.

---

## 3. Measured comparison

Hardware: 4 vCPU Intel Xeon, Linux 6.12, Python 3.12.3.
Generator: `google/flan-t5-base`.
Dataset revision: `1908d6afbbead072334abe2965f91bd2709910ab`.

Dev (500 questions):

| System | EM | F1 | Citation ok | Abstain |
|---|---:|---:|---:|---:|
| Single-shot | 0.46 | 0.5540214778685366 | 0.272 | 0.054 |
| Agent | 0.458 | 0.5525214778685367 | 0.276 | 0.054 |

Agent mean steps 2.004, timeouts 0, tool errors 2. On dev the extra document
lookup did not raise exact match.

Held-out test (7,405 questions):

| System | EM | F1 | Citation ok | Abstain |
|---|---:|---:|---:|---:|
| Single-shot | 0.25172180958811613 | 0.3390217358723171 | 0.3328831870357866 | 0.10452397029034437 |
| Agent | 0.25334233625928426 | 0.3404661160101476 | 0.3288318703578663 | 0.1012829169480081 |

Agent mean steps 2.0033760972316004, timeouts 0, tool errors 15.
Bridge EM: single-shot 0.2010814464346063, agent 0.2027712064886786.
Comparison EM: single-shot 0.45326160053799597, agent 0.4546065904505716.

The held-out exact-match gain is small. The agent did not clearly beat
single-shot RAG on this corpus with the local generator.

Do not round these figures. Full JSON is in `evals/agent-flan-*.json`.

---

## 4. Likely interview questions

**Q1. What stops a runaway agent?**
A maximum of 4 tool steps and a 30 second timeout. Either limit ends the run
and the trace shows how far it got.

**Q2. Why log a trace?**
The trace is how you see which tool ran, whether it failed, and how long it
took. Without it, a wrong answer does not say whether search or the model
failed.

**Q3. Why did the agent not beat single-shot on dev?**
The local policy always opens the top document, even when the first search
already contained the answer. Extra chunks can also crowd the generator's
token window. A model that chooses when to search again may do better; that
path is the Claude loop, and it was not measured here.

**Q4. What may the agent cite?**
Only chunk ids returned by its tools. The same citation check as M3 applies.
