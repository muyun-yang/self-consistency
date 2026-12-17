# SC results: shared MATH train 200

All three Qwen3-14B BF16 / L40S runs completed, using the same 200 questions and N=2.
These are MATH source **train** questions, not MATH-500 test results.

| Total token budget | Correct / 200 | Automatic accuracy | Mean generated tokens | Mean request latency |
|---:|---:|---:|---:|---:|
| 1024 | 1 | 0.5% | 1023.34 | 22.63 s |
| 2048 | 6 | 3.0% | 1994.78 | 44.80 s |
| 4096 | 67 | 33.5% | 3469.81 | 79.79 s |

- `b*.summary.json` / `b*.manifest.json`: original completion summaries/configurations.
- `metrics.csv`: full-precision aggregate measurements.
- [evidence/runs/](evidence/runs/): complete raw texts, prompt/generated token IDs,
  extracted answers, votes, scores, costs, timing and original artifact checksums.
- [evidence/automatic_replay.json](evidence/automatic_replay.json): CPU replay report.
- [evidence/replay_problem_checks.csv](evidence/replay_problem_checks.csv): all 600 row checks.
- [evidence/README.md](evidence/README.md): audit scope and pinned CPU dependencies.
- [run/replay guide](../../docs/TEAM_TRAIN200_SC.md).

Automatic replay reproduces 1, 6 and 67 correct with no row mismatches. This is not a
manual semantic audit or corrected-gold evaluation. Extraction/parsing failures count
as incorrect under this metric; known evaluator limitations must remain disclosed.

Latency is batch submission to each problem's final engine-step output (both samples),
at batch size 2. Match hardware, engine, batching and timing definitions across methods.
Recorded engine wall time excludes model loading, grading and failed calls.

Historical manifests hash the original collection workspace. The portable launcher
has path/default changes for a fresh clone and produces different run IDs. Use original
job source to resume historical cloud runs; immutable scoring sources are in evidence/.
