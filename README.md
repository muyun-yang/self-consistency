# Self-Consistency

Initial contribution: **Single and Self-Consistency (SC)** on MATH-500, including
mathematical equivalence voting, scoring, token accounting and resumable logging.
This is the independent Self-Consistency repository, referenced by CACTest using
a Git submodule at `self_consistency/`. Other method owners maintain separate repos.

Run all commands below from this repository root (or from
`CACTest/self_consistency/` when cloned through the parent repository).

## Shared train-200 baseline on Modal / vLLM

The team's new fixed 200-question MATH train list, Qwen3-14B BF16 SC launcher,
mathematical scoring, token accounting and per-request timing are now included.
These runs start from original questions and are separate from Branch/controller states.

**Start here:** [SC code map, setup and reproducible run guide](docs/TEAM_TRAIN200_SC.md).
**Shared input:** [fixed 200-question package](counterfactual_pilot_bundle/shared_baseline_train200_v1/README.md).
**B=1024/2048/4096 results, raw logs and CPU replay:** [results and provenance](results/team_train200_sc/README.md).

## SC saved-output diagnostics and Single follow-up

[Diagnostic results](results/sc_diagnostics_20261216/REPORT.md) and
[reproduction / follow-up instructions](scripts/SC_FINAL_FOLLOWUP.md) are included.
The CPU-only script `scripts/analyze_sc_diagnostics.py` uses the bundled raw run
records under `results/team_train200_sc/evidence/runs/` in a fresh clone.

Original shared-v5 scores remain **0.5% / 3.0% / 33.5%**. A separate post-hoc
analysis strips only trailing Qwen EOS markers from isolated answer strings and
obtains **0.5% / 11.5% / 45.5%**. These are sensitivity scores, not a uniform
corrected cross-method comparison or a new model-generation experiment.
No default extractor or scoring rule has been changed. First stored sample and
gold-oracle analyses are diagnostics, not full-budget Single baselines.

`scripts/run_sc_single_followup.sh` prepares a matched N=1 control on the same
200 questions and L40S setup. It defaults to plan-only; `--submit` explicitly
requests a billed GPU run. No new N=1 measurements are claimed in this release.

## Branch action for the team controller

The current Branch action performs **natural branching -> same-base-model branch
selection -> injected common-policy completion**. It returns the common policy's
final result and aggregates every stage's charged tokens.

```python
from src.methods.controller_branch import run_action

outcome = run_action(
    backend, state, action="branch",
    protocol={"delta": 512, "num_branches": 2,
              "selector_budget": 256, "selector_max_new_tokens": 32},
    shared_policy=chen_shared_policy,
    seed=43,
)
```

Chen supplies `chen_shared_policy(state, backend, *, max_new_tokens, seed)` and
binds the team's common prompt. This action already calls it: do not apply a
second common completion outside the action. The SAME loaded backend is passed
through branches, the selector and the common policy.

`delta` caps branch+selector generated/inserted tokens, never forces that many
tokens. Native EOS may end each branch early; all unused budget passes to the
common policy. The selected exact original prefix is forwarded, not selector
text. Gold is never used for selection.

Public outcomes contain the final answer, status, costs and brief phase summaries.
Reasoning text, token IDs, intermediate states, nested policy traces and callback
`final_text`/extra fields are not returned. Full prefixes remain internal for
selection and common-policy continuation; they are not automatically saved.

**Integration contract and callback result fields:** [Chen Branch handoff](docs/CHEN_BRANCH_HANDOFF.md).
Missing `shared_policy` is an error; the old vote-only diagnostic is explicitly
named `branch_step_action`. SC baseline voting is unchanged.
The new pipeline is tested with simulated generation, not a new GPU experiment.
The archived A100 smoke covers the historical step API only.

### Standalone Branch step experiment

This historical vote-only step diagnostic has a standalone JSONL runner. It does
not run the new selector/common-policy pipeline. Prepare real shared
states with Chen's exact token fields before running; this does not generate states.

```bash
python -m src.experiments.run_branch_experiment \
  --states shared/chen_states.jsonl \
  --output results/branch_step/smoke/outcomes.jsonl \
  --model-name Qwen/Qwen3-14B \
  --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --max-states 1 \
  --action-budget 512 --num-branches 2 --rollout-seeds 43 44
```

Remove `--max-states 1` to process all supplied states. Optional `--evaluate`
accepts inline gold_answer or a separate `--labels labels.jsonl` file and scores only terminal outcomes offline;
ongoing outcomes retain correct=null. The runner loads the HF model once and
saves outcomes, traces, cost accounting, a manifest and a step-summary.

**SC baseline, Branch single-step validation and full controller rollout are
different experiments.** This command has no finisher, does not select subsequent
actions and does not report full-problem accuracy. See the
[experiment distinction and run guide](docs/BRANCH_EXPERIMENT_GUIDE.md).

```bash
python -m unittest tests.test_controller_branch tests.test_branch_experiment -v
```

## Setup

Use Linux/WSL with Python 3.10+; checkpoint locking uses `fcntl`.
Install a PyTorch build suitable for your GPU and driver. Then, from this root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Dependency ranges are not a frozen environment. Historical recorded versions and
reproduction limits are listed in [HISTORICAL_ENVIRONMENT.md](docs/HISTORICAL_ENVIRONMENT.md).
Freeze your resolved environment before shared experimental runs.

## Run SC

Default model: `Qwen/Qwen3-0.6B`, BF16. For an independent 3-problem smoke run:

```bash
python -m src.experiments.run_math500 \
  --model-name Qwen/Qwen3-0.6B --thinking \
  --start-index 0 --num-problems 3 \
  --num-samples 2 --max-new-tokens 1024 --seed 42
```

The completed comparison uses indices 10–109, base seed 42 and a per-problem
2048-generated-token cap:

```bash
# Single control: 1 x 2048
python -m src.experiments.run_math500 --thinking \
  --start-index 10 --num-problems 100 \
  --num-samples 1 --max-new-tokens 2048 --seed 42

# SC: 2 x 1024
python -m src.experiments.run_math500 --thinking \
  --start-index 10 --num-problems 100 \
  --num-samples 2 --max-new-tokens 1024 --seed 42
```

Results default to `results/baselines/single_sc/runs/`. Resume a new interrupted
run using its exact CSV path, with the same code, packages and model:

```bash
python -m src.experiments.run_math500 --resume PATH_TO_RUN.csv
```

Do not use rescored historical CSVs as inference checkpoints. This subset preserves
the existing shared backend and its `ReasoningState` dependency, including backend
helpers for other actions. The Branch interface is included; BF/controller methods
remain owned by their respective method repositories.

## Evaluation and archived results

The MATH-500 runner explicitly selects the math extractor/voter; the generic
`run_self_consistency()` function has legacy numeric defaults, so external callers
must also supply `extract_math_answer` and `math_majority_vote` for MATH-500.
Votes choose a unique largest mathematical-equivalence group and abstain on ties.

| Existing experiment | Model/precision | v4 score | v5 score |
|---|---|---:|---:|
| Single 1 x 2048 | Qwen3-0.6B BF16 | 57/100 | 57/100 |
| SC 2 x 1024 | Qwen3-0.6B BF16 | 40/100 | 40/100 |
| Single 1 x 2048 | Qwen3-14B BF16 | 36/100 | 44/100 |
| SC 2 x 1024 | Qwen3-14B BF16 | 27/100 | 26/100 |

v5 (`math500-v5-wrapped-labels`) is the current scorer. It leaves every 0.6B
grade unchanged (`tests/test_wrapped_final_answer_labels.py`).

CSV files include raw model responses. Latest v4 CSVs end in `7e9a009c.csv`
(Single) and `b76c079e.csv` (SC), in `results/baselines/single_sc/benchmark/`.
The 14B runs are in `results/baselines/single_sc/qwen3_14b/`; their v5 rescores
end in `41f3e6a7.csv` (Single) and `2294a99c.csv` (SC).
Offline rescoring does not generate model responses:

```bash
python -m src.experiments.rescore_math500 PATH_TO_SINGLE.csv PATH_TO_SC.csv
```

- [Personal SC report](results/reports/SELF_CONSISTENCY_REPORT.md)
- [SC/BF alignment handoff](results/reports/SC_BF_ALIGNMENT_HANDOFF.md)
- [14B BF16 planning guide](results/reports/SELF_CONSISTENCY_QWEN3_14B_RUN_GUIDE.md)
- [Qwen3-14B Single/SC results](results/reports/SELF_CONSISTENCY_QWEN3_14B_RESULTS.md)
- [Team contribution workflow](CONTRIBUTING.md)

**14B status:** Single and SC were run with the planning guide's commands at commit
`1f4e87d` (BF16, one H200, 2026-11-08). At a 2048-token total cap most 14B samples
are truncated, so these scores mainly measure truncation. A possible L4 / 14B 4-bit
experiment still needs quantized-loading code and its own recorded configuration;
these commands do not enable quantization.

## License

Original code is provided under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for dataset, checkpoint and dependency terms.
