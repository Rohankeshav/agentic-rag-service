# M8 walkthrough: portfolio README, interview prep

**What M8 delivers:** a results table in the README, this walkthrough, and
`docs/INTERVIEW_PREP.md`. Every number in those files is copied from a
committed `evals/*.json` result or from the M7 regression output.

No new model run was required for M8. The earlier milestone walkthroughs
remain the file-by-file record.

## Files

- `README.md` — status and the results table
- `docs/INTERVIEW_PREP.md` — resume bullets, a short project story, and
  limitations
- `docs/WALKTHROUGH_M1.md` through `docs/WALKTHROUGH_M7.md` — unchanged
  except where a later milestone already updated the README links

## Design choice

The results table uses held-out test numbers for retrieval, answers, the
agent, and faithfulness. The load-test row is the dev serving measurement,
and the README says so. Claude numbers are absent because they were not
measured.

## Likely interview question

**Q. Which number would you put on a resume?**
Use a held-out figure and name the model. For example, BM25 recall@10 is
0.7409134754509503 on 7,405 validation questions, and Flan-T5-base answer EM
is 0.25172180958811613. Do not quote a rounded or unmeasured Claude score.
