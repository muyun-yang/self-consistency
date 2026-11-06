"""Re-evaluate saved diagnostic responses without running the model."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from src.evaluation.math500 import EVALUATION_VERSION, extract_math_answer, math_majority_vote
from src.experiments.run_math500 import build_row, summarize, code_hashes
from src.methods.self_consistency import run_self_consistency


class SavedBackend:
    def __init__(self, row):
        self.row = row

    def generate_samples(self, **kwargs):
        row = self.row
        return {
            key: json.loads(row[key]) for key in (
                "responses", "raw_responses", "finish_reasons", "truncated", "has_thinking_end",
            )
        } | {
            "generated_tokens": json.loads(row["sample_generated_tokens"]),
            "latency": float(row["latency_seconds"]),
            "prompt_tokens": int(row["prompt_tokens"]),
            "enable_thinking": row["enable_thinking"].lower() == "true",
            "sampling": {"temperature": float(row["temperature"]), "top_p": float(row["top_p"]), "top_k": int(row["top_k"])},
        }


def rescore_file(input_csv):
    with input_csv.open(newline="", encoding="utf-8") as handle:
        saved_rows = list(csv.DictReader(handle))
    if not saved_rows:
        raise ValueError("Input CSV has no completed problems")
    rows = []
    for saved in saved_rows:
        config = SimpleNamespace(
            model_name=saved["model_name"], seed=int(saved["seed"]),
            num_samples=int(saved["num_samples"]), max_new_tokens=int(saved["max_new_tokens"]),
            problem_seed=int(saved["problem_seed"]) if saved.get("problem_seed") else None,
            seed_policy=saved.get("seed_policy") or "legacy_sequential",
        )
        result = run_self_consistency(
            saved["question"], SavedBackend(saved), num_samples=config.num_samples,
            max_new_tokens=config.max_new_tokens, answer_extractor=extract_math_answer,
            answer_voter=math_majority_vote,
            vote_kwargs={"question": saved["question"]},
        )
        rows.append(build_row(
            int(saved["problem_id"]), {"problem": saved["question"], "unique_id": saved["unique_id"]},
            saved["gold_answer"], result, config,
        ))
    output = input_csv.with_name(f"{input_csv.stem}_rescored_{uuid4().hex[:8]}.csv")
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    original_summary = input_csv.with_suffix(".summary.json")
    summary = json.loads(original_summary.read_text()) if original_summary.exists() else {}
    summary.update(summarize(rows))
    summary["rescored_from"] = str(input_csv)
    summary["evaluation_version"] = EVALUATION_VERSION
    summary["rescoring_changes"] = [
        {
            "problem_id": int(old["problem_id"]),
            "old_correct": int(old["correct"]), "new_correct": new["correct"],
            "old_voted_answer": old["voted_answer"] or None,
            "new_voted_answer": new["voted_answer"],
        }
        for old, new in zip(saved_rows, rows)
        if int(old["correct"]) != new["correct"]
        or (old["voted_answer"] or None) != new["voted_answer"]
    ]
    # A rescored CSV is an analysis artifact, not an inference checkpoint.
    summary["rescore_code_sha256"] = code_hashes()
    with output.with_suffix(".summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"Accuracy: {summary['accuracy']:.3f}\nSaved results: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, nargs="+", help="One or more diagnostic CSV files")
    args = parser.parse_args(argv)
    for input_csv in args.input_csv:
        rescore_file(input_csv)


if __name__ == "__main__":
    main()
