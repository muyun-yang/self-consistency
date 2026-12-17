# SC train-200: complete raw evidence for all three budgets

This package fills the raw-log gap in the current team presentation.
It contains original raw outputs for all 200 questions at B=1024,2048,4096,
not just aggregate slide numbers. There are 600 problem-budget records and
1200 sampled outputs, covering the same 200 distinct questions.

## What is included

- runs/<original-run-id>/results.jsonl: UID, question, unchanged gold, exact prompt
  and generated token IDs, both raw sample texts, extracted answers, mathematical
  vote, correctness, token counts, finish reasons, truncation and request latency.
- Each run also contains original summary.json, manifest.json, runtime.json,
  batch_timings.json, shared question files, and its original SHA256SUMS.json.
- shared_input/: the frozen 200-question data and prompt/protocol.
- src/evaluation/ and scripts/sc_vllm_baseline.py: original grading code;
  source hashes were checked against each run manifest.
- replay_sc.py: CPU-only replay; no model weights or GPU generation.
- automatic_replay.json and replay_problem_checks.csv: replay results for every row.

## Local replay outcome

All original artifact hashes and question IDs/order passed. Re-decoding the
1200 saved sampled token sequences exactly reproduced their stored raw texts.
The original v5 extraction, voting and grading produced 1/200, 6/200, and
67/200 correct at B=1024,2048,4096 respectively, with zero row mismatches.
Generated-token counts and finish/truncation records also matched.

Core grading stack matched the original runs: Math-Verify 0.9.0,
SymPy 1.14.0, latex2sympy2_extended 1.11.0 and ANTLR 4.13.2.
The local replay's tokenizer library versions are recorded in automatic_replay.json;
although different from the original runtime, exact decoded-text equality was
checked for every sample. requirements-audit.txt pins the original tokenizer versions
for a recipient replay.

## What this establishes, and what it does not

This is reproducibility of the saved automatic metric, not a manual semantic audit,
not a corrected-gold re-evaluation and not an independent implementation of the grader.
The original gold and v5 scoring rule were preserved. Known gold/extraction limitations
must still be reported and, if corrected, handled consistently across all methods.
The team's separate manual audit unknown counts are NOT automatically reassigned here.

The slide statement that SC raw responses are unavailable no longer describes the
supplied evidence. All three budgets have complete original raw logs; B=4096 is not
only a slide-reported result. Give this package to the auditor, then update the
presentation's evidence-availability statement and audit status using their review.
Do not silently change “Audit unknown 200/200” to “0/200 manually verified.”

## Replay in a separate CPU environment

```bash
python3 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r requirements-audit.txt
python replay_sc.py
```

The tokenizer is fetched at the pinned Qwen3-14B commit if absent locally;
no model weights are loaded. Add --local-files-only when its tokenizer is cached.
For a local check, run the replay first, then validate package hashes: a replay can
rewrite its own output report with a different local environment record.

Original raw logs are under runs/. Do not edit them. shared v5 automatic scores
and separate human-audit labels are different columns and should stay distinguishable.
