import argparse
import csv
import fcntl
import hashlib
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from datasets import load_dataset
from transformers import set_seed

from src.backends.transformers_backend import TransformersBackend
from src.methods.self_consistency import run_self_consistency
from src.evaluation.math500 import EVALUATION_VERSION, extract_math_answer, math_answers_equivalent, math_majority_vote
from src.experiments.checkpointing import atomic_json, save_checkpoint, restore_checkpoint, truncate_uncommitted_tail


def extract_math500_gold(example):
    answer = example.get("answer")
    if answer is None:
        return None
    return str(answer).strip()


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return value


CONFIG_DEFAULTS = {
    "model_name": "Qwen/Qwen3-0.6B", "num_problems": 10, "start_index": 0,
    "num_samples": 1, "max_new_tokens": 512, "thinking": False,
    "seed": 42, "output_dir": "results/baselines/single_sc/runs",
}
SEED_POLICY = "per_problem_v1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Reproducible MATH-500 diagnostics")
    parser.add_argument("--model-name")
    parser.add_argument("--num-problems", type=positive_int)
    parser.add_argument("--start-index", type=nonnegative_int, help="Zero-based index in the test split")
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument("--max-new-tokens", type=positive_int)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=nonnegative_int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume a CSV created with a .run.json manifest and checkpoint")
    args = parser.parse_args(argv)
    defaults = CONFIG_DEFAULTS
    if args.resume:
        try:
            manifest = json.loads(args.resume.with_suffix(".run.json").read_text())
            if manifest["format_version"] != 1:
                raise ValueError("Unsupported run manifest version")
            defaults = manifest["config"]
            if not all(key in defaults for key in CONFIG_DEFAULTS):
                raise ValueError("Incomplete run configuration")
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"Cannot resume this run: {error}. Historical CSVs without manifests can only be rescored.")
    for key in CONFIG_DEFAULTS:
        supplied = getattr(args, key)
        expected = Path(defaults[key]) if key == "output_dir" else defaults[key]
        if args.resume and supplied is not None and supplied != expected:
            parser.error(f"--resume configuration mismatch for {key}; omit other flags to reuse the saved configuration")
        setattr(args, key, expected if supplied is None else supplied)
    return args


def build_row(idx, example, gold, result, args):
    predicted = result["voted_answer"]
    def encode(value):
        return json.dumps(value, ensure_ascii=False)

    return {
        "problem_id": idx,
        "unique_id": example.get("unique_id", str(idx)),
        "question": example["problem"],
        "gold_answer": gold,
        "responses": encode(result["responses"]),
        "raw_responses": encode(result["raw_responses"]),
        "sample_answers": encode(result["answers"]),
        "voted_answer": predicted,
        "voting_method": result["voting_method"],
        "correct": int(math_answers_equivalent(gold, predicted, question=example["problem"])),
        "extracted_samples": sum(a is not None for a in result["answers"]),
        "abstained": int(predicted is None),
        "model_name": args.model_name,
        "enable_thinking": result["enable_thinking"],
        "seed": args.seed,
        "problem_seed": getattr(args, "problem_seed", None),
        "seed_policy": getattr(args, "seed_policy", "legacy_sequential"),
        "evaluation_version": EVALUATION_VERSION,
        "num_samples": args.num_samples,
        "max_new_tokens": args.max_new_tokens,
        "temperature": result["sampling"]["temperature"],
        "top_p": result["sampling"]["top_p"],
        "top_k": result["sampling"]["top_k"],
        "prompt_tokens": result["prompt_tokens"],
        "sample_generated_tokens": encode(result["generated_tokens"]),
        "total_generated_tokens": result["total_generated_tokens"],
        "finish_reasons": encode(result["finish_reasons"]),
        "truncated": encode(result["truncated"]),
        "has_thinking_end": encode(result["has_thinking_end"]),
        "latency_seconds": round(result["latency"], 4),
    }


def summarize(rows):
    problems = len(rows)
    samples = sum(row["num_samples"] for row in rows)
    return {
        "problems": problems,
        "samples": samples,
        "voting_method": rows[0]["voting_method"],
        "correct": sum(row["correct"] for row in rows),
        "accuracy": sum(row["correct"] for row in rows) / problems,
        "answer_extraction_rate": sum(row["extracted_samples"] for row in rows) / samples,
        "abstention_rate": sum(row["abstained"] for row in rows) / problems,
        "truncation_rate": sum(sum(json.loads(row["truncated"])) for row in rows) / samples,
        "thinking_end_rate": (
            sum(sum(json.loads(row["has_thinking_end"])) for row in rows) / samples
            if rows[0]["enable_thinking"] else None
        ),
        "average_generated_tokens_per_problem": sum(row["total_generated_tokens"] for row in rows) / problems,
        "average_generation_latency_seconds": sum(row["latency_seconds"] for row in rows) / problems,
    }


ROW_FIELDS = (
    "problem_id", "unique_id", "question", "gold_answer", "responses", "raw_responses",
    "sample_answers", "voted_answer", "voting_method", "correct", "extracted_samples",
    "abstained", "model_name", "enable_thinking", "seed", "problem_seed", "seed_policy",
    "evaluation_version", "num_samples", "max_new_tokens", "temperature", "top_p", "top_k",
    "prompt_tokens", "sample_generated_tokens", "total_generated_tokens", "finish_reasons",
    "truncated", "has_thinking_end", "latency_seconds",
)


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


def typed_row(row):
    result = dict(row)
    for key in ("problem_id", "correct", "extracted_samples", "abstained", "seed", "problem_seed",
                "num_samples", "max_new_tokens", "top_k", "prompt_tokens", "total_generated_tokens"):
        result[key] = int(result[key])
    for key in ("temperature", "top_p", "latency_seconds"):
        result[key] = float(result[key])
    if result["enable_thinking"] not in ("True", "False"):
        raise ValueError("Invalid thinking flag in checkpoint")
    result["enable_thinking"] = result["enable_thinking"] == "True"
    return result


def execute(args, output):
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    end = args.start_index + args.num_problems
    if end > len(dataset):
        raise ValueError(f"Requested [{args.start_index}, {end}), but dataset has {len(dataset)} examples")
    dataset = dataset.select(range(args.start_index, end))
    config = {key: getattr(args, key) for key in CONFIG_DEFAULTS}
    config["output_dir"] = str(args.output_dir)
    expected = {
        "format_version": 1, "config": config, "seed_policy": SEED_POLICY,
        "evaluation_version": EVALUATION_VERSION, "code_sha256": code_hashes(),
        "dataset": {
            "name": "HuggingFaceH4/MATH-500", "split": "test", "fingerprint": dataset._fingerprint,
            "unique_ids": [example.get("unique_id", str(args.start_index + i)) for i, example in enumerate(dataset)],
        },
        "package_versions": {
            package: version(package) for package in ("torch", "transformers", "datasets", "math-verify")
        },
    }
    manifest_path = output.with_suffix(".run.json")
    elapsed_before = 0.0
    rows = []
    if args.resume:
        manifest = json.loads(manifest_path.read_text())
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"Resume refused: {key} changed; keep the original setup or start a new run")
        saved, fieldnames, checkpoint = restore_checkpoint(output)
        if fieldnames != list(ROW_FIELDS):
            raise ValueError("Resume CSV schema mismatch")
        rows = [typed_row(row) for row in saved]
        if len(rows) > len(dataset):
            raise ValueError("Checkpoint has too many rows")
        for i, row in enumerate(rows):
            if (row["problem_id"] != args.start_index + i
                    or row["unique_id"] != expected["dataset"]["unique_ids"][i]):
                raise ValueError("Checkpoint problem IDs do not match the selected dataset")
        truncate_uncommitted_tail(output, checkpoint)
        elapsed_before = checkpoint["experiment_seconds"]
    else:
        manifest = {**expected, "model_revision": None}
        with output.open("x", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=ROW_FIELDS).writeheader()
            save_checkpoint(output, handle, 0, 0.0)
        atomic_json(manifest_path, manifest)

    print(f"Results: {output} | completed {len(rows)}/{len(dataset)}", flush=True)
    args.seed_policy = SEED_POLICY
    if len(rows) < len(dataset):
        set_seed(args.seed)
        backend = TransformersBackend(model_name=args.model_name, enable_thinking=args.thinking)
        revision = getattr(backend.model.config, "_commit_hash", None)
        if manifest["model_revision"] is not None and manifest["model_revision"] != revision:
            raise ValueError("Resume model revision mismatch")
        manifest["model_revision"] = revision
        atomic_json(manifest_path, manifest)
        start = time.perf_counter()
        with output.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
            for offset in range(len(rows), len(dataset)):
                idx = args.start_index + offset
                example = dataset[offset]
                args.problem_seed = (args.seed + idx) % (2 ** 32)
                set_seed(args.problem_seed)
                result = run_self_consistency(
                    question=example["problem"], backend=backend,
                    num_samples=args.num_samples, max_new_tokens=args.max_new_tokens,
                    answer_extractor=extract_math_answer, answer_voter=math_majority_vote,
                    vote_kwargs={"question": example["problem"]},
                )
                row = build_row(idx, example, extract_math500_gold(example), result, args)
                writer.writerow(row)
                rows.append(row)
                elapsed = elapsed_before + time.perf_counter() - start
                save_checkpoint(output, handle, len(rows), elapsed)
                print(
                    f"Problem {offset + 1}/{len(dataset)} (index {idx}) | "
                    f"answers={result['answers']} | correct={row['correct']} | "
                    f"tokens={result['generated_tokens']} | finish={result['finish_reasons']} | "
                    f"latency={result['latency']:.2f}s", flush=True,
                )
        elapsed_before = elapsed

    summary = {
        **summarize(rows), "experiment_seconds": elapsed_before,
        "config": config, "dataset": manifest["dataset"],
        "package_versions": manifest["package_versions"],
        "model_revision": manifest["model_revision"], "seed_policy": SEED_POLICY,
        "evaluation_version": EVALUATION_VERSION, "code_sha256": manifest["code_sha256"],
        "complete": True,
    }
    atomic_json(output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved results: {output}")


def main(argv=None):
    args = parse_args(argv)
    if args.resume:
        output = args.resume
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        mode = "thinking" if args.thinking else "nonthinking"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = args.output_dir / (
            f"math500_{mode}_start{args.start_index}_n{args.num_samples}_t{args.max_new_tokens}"
            f"_seed{args.seed}_{stamp}_{uuid4().hex[:8]}.csv"
        )
    # OS releases this lock after a crash; two processes cannot append together.
    with output.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This run is already active in another process") from None
        execute(args, output)


if __name__ == "__main__":
    main()
