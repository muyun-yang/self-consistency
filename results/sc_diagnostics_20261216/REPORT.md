# SC post-hoc diagnostics

CPU only. Original scores and generation artifacts are unchanged.

| B | Thinking ended / 400 | Extracted / 400 | Parseable / 400 | No valid candidate / 200 | Tie / 200 | Original correct | EOS-cleaned diagnostic correct |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 5 | 1 | 1 | 199 | 0 | 1 | 1 |
| 2048 | 87 | 40 | 8 | 194 | 0 | 6 | 23 |
| 4096 | 199 | 163 | 101 | 133 | 0 | 67 | 91 |

EOS-cleaned results are post-hoc sensitivity scores, not the official shared-v5 score.
All methods need the same raw-output repair and rescoring before comparing corrected scores.
The oracle uses gold; the first stored sample is not a full-budget Single experiment.
Intervals reflect problem resampling only, not multiple model seeds or human grading validation.
Use answer_review.csv for manual review; it contains no new human correctness judgments.
