# Self-Consistency

Initial contribution: **Single and Self-Consistency (SC)** on MATH-500, including
mathematical equivalence voting, scoring, token accounting and resumable logging.
This is the independent Self-Consistency repository, referenced by CACTest using
a Git submodule at `self_consistency/`. Other method owners maintain separate repos.

Run all commands below from this repository root (or from
`CACTest/self_consistency/` when cloned through the parent repository).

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
helpers for other actions; it does not claim to deliver the BF/controller methods.

## Evaluation and archived results

The MATH-500 runner explicitly selects the math extractor/voter; the generic
`run_self_consistency()` function has legacy numeric defaults, so external callers
must also supply `extract_math_answer` and `math_majority_vote` for MATH-500.
Votes choose a unique largest mathematical-equivalence group and abstain on ties.

| Existing experiment | Model/precision | v4 score |
|---|---|---:|
| Single 1 x 2048 | Qwen3-0.6B BF16 | 57/100 |
| SC 2 x 1024 | Qwen3-0.6B BF16 | 40/100 |

CSV files include raw model responses. Latest v4 CSVs end in `7e9a009c.csv`
(Single) and `b76c079e.csv` (SC), in `results/baselines/single_sc/benchmark/`.
Offline rescoring does not generate model responses:

```bash
python -m src.experiments.rescore_math500 PATH_TO_SINGLE.csv PATH_TO_SC.csv
```

- [Personal SC report](results/reports/SELF_CONSISTENCY_REPORT.md)
- [SC/BF alignment handoff](results/reports/SC_BF_ALIGNMENT_HANDOFF.md)
- [14B BF16 planning guide](results/reports/SELF_CONSISTENCY_QWEN3_14B_RUN_GUIDE.md)
- [Team contribution workflow](CONTRIBUTING.md)

**14B status:** no completed Qwen3-14B experiment is included. The existing backend
loads BF16. A possible L4 / 14B 4-bit experiment still needs quantized-loading code
and its own recorded configuration; these commands do not enable quantization.
