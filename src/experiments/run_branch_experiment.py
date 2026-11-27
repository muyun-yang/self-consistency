"""Standalone K=2 single-step Branch validation in Chen's state/outcome format.

This is neither SC baseline generation nor a complete controller/finisher run.
"""

import argparse
import hashlib
import json
import math
import os
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.evaluation.math500 import EVALUATION_VERSION, math_answers_equivalent
from src.methods.controller_branch import _internal_state, branch_step_action as branch_action


STATE_FIELDS = (
    "state_id", "problem_id", "prompt_ids", "prefix_ids", "total_budget", "spent_tokens",
    "question", "enable_thinking", "model_name", "model_revision",
    "tokenizer_fingerprint", "generation_signature",
)


def load_states(path, *, model_name, limit=None, evaluate=False, labels_path=None):
    """Validate input before loading a model; keep grading data separate."""
    source = Path(path).read_bytes()
    states, labels, seen = [], {}, set()
    for line_number, line in enumerate(source.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number}: state must be an object")
        for key in STATE_FIELDS[:6]:
            if key not in record:
                raise ValueError(f"Line {line_number}: missing {key}; text-only states are unsupported")
        sid = record["state_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError(f"Line {line_number}: empty or duplicate state_id")
        seen.add(sid)
        if not isinstance(record["problem_id"], (str, int)) or isinstance(record["problem_id"], bool):
            raise ValueError(f"Line {line_number}: problem_id must be a string or integer")
        for key in ("prompt_ids", "prefix_ids"):
            ids = record[key]
            if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"Line {line_number}: invalid {key}")
        total, spent = record["total_budget"], record["spent_tokens"]
        if (not record["prompt_ids"] or type(total) is not int or type(spent) is not int
                or not 0 <= len(record["prefix_ids"]) <= spent <= total or total <= 0):
            raise ValueError(f"Line {line_number}: invalid token budget/prefix")
        state = {key: record[key] for key in STATE_FIELDS if key in record}
        # Accept the earlier envelope's model alias, but never silently relabel IDs.
        declared = [record[key] for key in ("model", "model_name") if key in record]
        if any(value != model_name for value in declared):
            raise ValueError(f"Line {line_number}: state model differs from --model-name")
        if "question" in state and not isinstance(state["question"], str):
            raise ValueError(f"Line {line_number}: question must be a string")
        if "enable_thinking" in state and state["enable_thinking"] is not True:
            raise ValueError("This experiment entry point requires thinking-mode shared states")
        if evaluate and labels_path is None:
            gold = record.get("gold_answer")
            if not isinstance(gold, (str, int, float)) or isinstance(gold, bool):
                raise ValueError(f"Line {line_number}: --evaluate requires a scalar gold_answer")
            labels[sid] = str(gold).strip()
        states.append(state)
    if not states:
        raise ValueError("Shared-state file is empty")
    if limit is not None:
        states = states[:limit]
    if evaluate and labels_path is not None:
        if Path(labels_path).resolve() == Path(path).resolve():
            raise ValueError("--labels must be separate from --states")
        for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            sid, gold = record.get("state_id"), record.get("gold_answer")
            if (not isinstance(sid, str) or not sid or sid in labels
                    or not isinstance(gold, (str, int, float)) or isinstance(gold, bool)):
                raise ValueError("Invalid/duplicate state_id or gold_answer in labels file")
            labels[sid] = str(gold).strip()
        if any(s["state_id"] not in labels for s in states):
            raise ValueError("Labels missing selected state_id(s)")
    labels = {s["state_id"]: labels[s["state_id"]] for s in states} if evaluate else {}
    return states, labels, hashlib.sha256(source).hexdigest()


def write_jsonl(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def grade_step(outcome, gold, question):
    """An unfinished step has unknown eventual correctness, not an incorrect solution."""
    row = dict(outcome)
    eligible = outcome["status"] == "ok" and outcome["done"]
    row["evaluation_version"] = EVALUATION_VERSION
    row["correct"] = int(math_answers_equivalent(
        gold, outcome["final_answer"], question=question,
    )) if eligible else None
    row["grading_scope"] = "terminal_step_outcome_only"
    return row


def summarize(outcomes, graded, states):
    ok = [r for r in outcomes if r["status"] == "ok"]
    scored = [r for r in graded if r["correct"] is not None]
    return {
        "experiment": "branch_single_step_k2", "complete": True,
        "is_full_problem_accuracy": False, "states": len(states),
        "unique_problems": len({str(s["problem_id"]) for s in states}),
        "expected_outcomes": len(states) * 2, "recorded_outcomes": len(outcomes),
        "ok_outcomes": len(ok), "infeasible_outcomes": len(outcomes) - len(ok),
        "ongoing_outcomes": sum(not r["done"] for r in ok),
        "terminal_outcomes": sum(r["done"] for r in ok),
        "outcomes_with_final_answer": sum(r["final_answer"] is not None for r in ok),
        "terminal_scored_outcomes": len(scored),
        "correct_terminal_outcomes": sum(r["correct"] for r in scored) if graded else None,
        "total_delta_generated_tokens": sum(r["delta_generated_tokens"] for r in ok),
        "total_delta_inserted_tokens": sum(r["delta_inserted_tokens"] for r in ok),
        "total_delta_charged_tokens": sum(r["delta_charged_tokens"] for r in ok),
        "mean_delta_charged_tokens_per_ok_outcome": (
            sum(r["delta_charged_tokens"] for r in ok) / len(ok) if ok else None
        ),
        "total_generation_latency_sec": sum(r["latency_sec"] for r in ok),
        "note": "No finisher/controller was run. done=false has correct=null; no full-solution accuracy is reported.",
    }


def main(argv=None, *, backend_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen3-14B")
    parser.add_argument("--revision", help="Pinned model/tokenizer commit used by the shared builder")
    parser.add_argument("--labels", type=Path, help="Separate labels.jsonl; used only with --evaluate")
    parser.add_argument("--action-budget", type=int, default=512)
    parser.add_argument("--num-branches", type=int, default=2)
    parser.add_argument("--rollout-seeds", type=int, nargs=2, default=[43, 44])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-states", type=int)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)
    if args.labels is not None and not args.evaluate:
        parser.error("--labels requires --evaluate")
    if args.action_budget < args.num_branches or args.num_branches < 2:
        parser.error("Require action-budget >= num-branches >= 2")
    if len(set(args.rollout_seeds)) != 2 or any(not 0 <= s < 2**32 for s in args.rollout_seeds):
        parser.error("K=2 needs two distinct 32-bit seeds")
    if (not math.isfinite(args.temperature) or args.temperature <= 0
            or not math.isfinite(args.top_p) or not 0 < args.top_p <= 1 or args.top_k < 0):
        parser.error("Invalid sampling parameters")
    if args.max_states is not None and args.max_states < 1:
        parser.error("max-states must be positive")
    try:
        states, labels, source_hash = load_states(
            args.states, model_name=args.model_name, limit=args.max_states, evaluate=args.evaluate,
            labels_path=args.labels,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    paths = {
        "outcomes": args.output,
        "manifest": args.output.with_suffix(".manifest.json"),
        "summary": args.output.with_suffix(".summary.json"),
    }
    if args.evaluate:
        paths["graded"] = args.output.with_suffix(".graded.jsonl")
    resolved = [p.resolve() for p in paths.values()]
    if (len(set(resolved)) != len(resolved) or args.states.resolve() in resolved
            or args.labels is not None and args.labels.resolve() in resolved):
        parser.error("Output paths must be distinct and must not replace the shared states")
    if any(p.exists() for p in paths.values()):
        parser.error("Output exists; choose a new output name (no overwrite or automatic resume)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        handles = {key: stack.enter_context(path.open("x", encoding="utf-8"))
                   for key, path in paths.items()}
        if backend_factory is None:
            from src.backends.transformers_backend import TransformersBackend
            backend_factory = TransformersBackend
        revision_args = {"revision": args.revision} if args.revision is not None else {}
        backend = backend_factory(model_name=args.model_name, enable_thinking=True, **revision_args)
        # Check every state's optional identity metadata before any costly rollout.
        for state in states:
            _internal_state(state, backend, seed=args.rollout_seeds[0],
                            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
        root = Path(__file__).resolve().parents[2]
        code_paths = ["experiments/run_branch_experiment.py", "methods/controller_branch.py",
                      "methods/branch.py", "methods/action_utils.py", "methods/state.py",
                      "evaluation/math500.py", "evaluation/normalization.py", "backends/transformers_backend.py"]
        packages = {}
        for name in ("torch", "transformers", "accelerate", "math-verify"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        write_jsonl(handles["manifest"], {
            "experiment": "branch_single_step_k2", "source_states_sha256": source_hash,
            "source_labels_sha256": (hashlib.sha256(args.labels.read_bytes()).hexdigest()
                                     if args.labels is not None else None),
            "evaluation_version": EVALUATION_VERSION,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "package_versions": packages, "model_revision": backend.model_revision(),
            "tokenizer_fingerprint": backend.tokenizer_fingerprint(),
            "generation_signature": backend.generation_signature(),
            "code_sha256": {p: hashlib.sha256((root / "src" / p).read_bytes()).hexdigest() for p in code_paths},
            "selected_state_ids": [s["state_id"] for s in states],
            "identity_note": "Minimal states without provenance rely on the team's model/tokenizer agreement.",
        })
        outcomes, graded = [], []
        for state in states:
            for rollout_id, seed in enumerate(args.rollout_seeds):
                row = branch_action(
                    state, backend, action_budget=args.action_budget, seed=seed,
                    num_branches=args.num_branches, temperature=args.temperature,
                    top_p=args.top_p, top_k=args.top_k,
                )
                row = {**row, "rollout_id": rollout_id, "evaluation_version": EVALUATION_VERSION}
                write_jsonl(handles["outcomes"], row)  # Durable before optional grading.
                outcomes.append(row)
                if args.evaluate:
                    scored = grade_step(row, labels[state["state_id"]], state.get("question", ""))
                    write_jsonl(handles["graded"], scored)
                    graded.append(scored)
                print(f"{row['state_id']} branch rollout={rollout_id} status={row['status']} "
                      f"done={row['done']} charged={row['delta_charged_tokens']}", flush=True)
        write_jsonl(handles["summary"], summarize(outcomes, graded, states))
    print(f"Saved Branch single-step outcomes: {args.output}")


if __name__ == "__main__":
    main()
