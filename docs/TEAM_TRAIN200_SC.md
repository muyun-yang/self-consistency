# Shared 200-question SC baseline (Qwen3-14B, Modal/vLLM)

This is a **full-problem baseline**: start from the original question, sample N independent
answers, group by mathematical equivalence and vote. No partial state or controller action
is consumed or produced. Branch remains a separate interface documented in `CHEN_BRANCH_HANDOFF.md`.

## For teammates reviewing the implementation

- `scripts/modal_sc_team.py`: Modal CPU weight-cache stage, one detached GPU job, downloads.
- `scripts/sc_vllm_baseline.py`: vLLM batching, seed/budget control, durable per-problem
  records, mathematical voting/scoring and timing. Gold is used only after generation.
- `src/evaluation/math500.py`: version `math500-v5-wrapped-labels`; final-answer extraction,
  Math-Verify parsing/equivalence, conservative mathematical groups and tie abstention.
- `src/evaluation/normalization.py`: shared mathematical normalization.
- `scripts/dev300_collection.py`: shared pinned model, template rendering, I/O helpers.
  Its separate state-collection functions are not invoked by this SC launcher.
- `tests/test_sc_team_baseline.py`: unfinished thinking, EOS accounting and timing tests.

SC's total budget includes **thinking + final answer + generated special tokens** for all
N samples. Prompt/prefill tokens do not consume this generated-token budget. Each sample
receives B/N; natural early stopping is allowed and unused tokens are not redistributed.
There is no separate answer reserve or forced final answer. Thinking not terminated with
`</think>` does not supply a candidate answer; tied largest mathematical groups abstain.
This is a unique-plurality vote, not a requirement that a winner exceed 50% of all samples.

## Frozen common input

`counterfactual_pilot_bundle/shared_baseline_train200_v1/` is the fixed 200-question list.
An identical ZIP is alongside the folder. Its source is pinned MATH **train**, not MATH-500 test.
IDs and normalized question texts are disjoint from the reference dev-300, historical
1900-question collection and three pilot questions, and from normalized MATH-500 text.
No semantic/pretraining contamination guarantee is implied by exact-text checks.

SC, BF and Adaptive must use the same `problems_nogold.jsonl`, order and UID values.
`problems.jsonl` has gold for offline grading only. `prompt.txt` and `prompts_nogold.jsonl`
fix the common input. `protocol.json`, `selection.json` and audits document the choices.
Do not fit/tune Adaptive or the controller on these questions if reporting a held-out comparison.
Method owners must confirm their complete training/tuning lists are disjoint.

## Setup and preview

Install the Modal client in its own local environment; the pinned inference packages
are installed in the remote image, not into this local environment:

```bash
python3 -m venv .venv-modal
source .venv-modal/bin/activate
python -m pip install modal==1.6.3
python -m modal setup
python -m modal run scripts/modal_sc_team.py --total-budget 1024 --plan-only
```

The preview makes no remote function calls. The default dataset is the bundled **200 questions**.
The actual command below requests a GPU and incurs usage; keep the preview/actual commands distinct.

## Run one budget at a time

```bash
MODAL_SC_GPU=L40S python -m modal run --detach scripts/modal_sc_team.py --total-budget 1024 --num-samples 2 --batch-size 2 --seed 42
```

Repeat with `--total-budget 2048` and `4096` for the same 200 questions.
`--num-samples 1` runs the single-sample baseline, using the full B per sample.
No model training is needed for SC. Do not silently change the per-problem sampling seed rule.
The base seed is 42; each vLLM parent request uses `(42 + problem position) % 2**32` with N samples.

Wait for **CLOUD SUBMITTED** before disconnecting. A single remote GPU function runs the
whole list. Original question IDs, exact prompt/generated IDs, raw decoded responses,
answers, correctness, cost and latency are persisted in `results.jsonl`.
Small batches commit to a Modal Volume; repeat the exact command/code/environment to
resume committed records. A changed code/configuration hash creates a different run ID.
Avoid concurrently submitting the same run. A failure before a batch commits can require
recomputing that batch; checkpoints are not an account-level spending cap.

Download later using the actual run ID printed on submission:

```bash
python -m modal run scripts/modal_sc_team.py --download-run sc_team_REPLACE_WITH_16_HEX_DIGITS
```

Only `summary.json` with `complete=true` and `problems=200` confirms the full result.
The launcher reports the download directory under `results/modal_sc_team/`.
Volumes are `cactest-baseline-model-cache` and `cactest-sc-team-baseline-results`;
download and verify data before cleanup. The script does not schedule recurring jobs.

## Environment and metrics

Remote Python 3.11; vLLM 0.11.0; Transformers 4.55.2; torch 2.8.0 (resolved by vLLM);
datasets 4.3.0; huggingface-hub 0.36.0; Math-Verify 0.9.0. Main pins are explicit in the image;
the full resolved environment and actual GPU/driver are saved in `runtime.json`.
Model/tokenizer: Qwen/Qwen3-14B at `40c069824f4251a91eefaf281ebe4c544efd3e18`,
BF16, no quantization, one L40S; temperature 0.6, top_p 0.95, top_k 20, thinking on.

Per-problem latency measures batch submission to the final observed engine-step output
for that parent request, including all N samples and batch enqueue overhead. Native vLLM
V1 output metrics may be absent, so the code records completion timing explicitly.
Do not divide batch wall time by batch size and call that single-request latency.
Recorded engine wall time excludes model load, grading and failed calls that never returned.
Match GPU/count, software/engine, batching and timing definition across methods before
comparing latency. Different engines/seeds are not claimed to reproduce identical samples.

## Verified measurements already available

`results/team_train200_sc/` contains the original manifests and summaries for all three
completed runs. `evidence/runs/` includes their full raw results and exact generated IDs.

| Total B | N | Correct | Accuracy | Mean generated tokens | Mean request latency |
|---:|---:|---:|---:|---:|---:|
| 1024 | 2 | 1/200 | 0.5% | 1023.34 | 22.63 s |
| 2048 | 2 | 6/200 | 3.0% | 1994.78 | 44.80 s |
| 4096 | 2 | 67/200 | 33.5% | 3469.81 | 79.79 s |

Sample truncation rates were 99.75%, 89.5% and 57.5%. These are automatic scores under
shared v5 extraction and grading, not manually corrected accuracy. Truncation and
answer extraction/parsing both affect the results. These runs vary B with N fixed at 2;
they do not establish an optimal N or an advantage over a matched Single baseline.

The original raw records cover 600 problem-budget records (1200 sampled outputs) for
200 distinct questions. CPU replay reproduced all saved texts, extracted answers,
votes, correctness and cost fields with zero row mismatches. This checks reproducibility
of the existing automatic metric, not independent semantic correctness or manual audit.
Do not change human-audit unknown counts to zero on the basis of this replay.

### CPU-only review (no GPU or model weights)

Use a separate environment, with the original grading/tokenizer package pins:

```bash
python3 -m venv .venv-audit
source .venv-audit/bin/activate
python -m pip install -r results/team_train200_sc/evidence/requirements-audit.txt
python scripts/replay_sc_evidence.py
```

The script downloads only the pinned tokenizer if missing. Use `--local-files-only`
when it is already cached. Saved replay reports document actual local package versions;
the owner's replay used different tokenizer library versions but checked every decoded
sample against the original raw text. Original grading dependencies matched.

For the complete source snapshot, run hashes and evidence map, see
[the evidence README](../results/team_train200_sc/evidence/README.md).

Two launcher-only adaptations make this release work in a fresh clone: the default
dataset points to the bundled 200 questions, and the prompt path points into that bundle.
They do not change sampling, scoring or the frozen question files, but they change code
hashes/run IDs. This checkout cannot automatically resume historical jobs submitted
from the original collection workspace. Use those jobs' original source to resume them.

The frozen data package contains its original build script as provenance; regenerating
it requires the original reference/exclusion files and collection workspace. Those are
not necessary for running the already packaged SC inputs.

## Additional CPU diagnostics (December 16)

See [SC follow-up guide](../scripts/SC_FINAL_FOLLOWUP.md) and
[diagnostic report](../results/sc_diagnostics_20261216/REPORT.md) for the answer
funnel, first stored sample, exact versus mathematical vote, gold oracle, and
terminal-marker sensitivity. None rewrites original result files or changes
the default v5 evaluator. CPU-only replay uses the original grading dependencies.
Corrected scores require the same repair and rescoring for all methods.
