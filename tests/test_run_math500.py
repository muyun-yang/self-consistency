import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.experiments.run_math500 import main, parse_args
from src.experiments.rescore_math500 import main as rescore
from src.methods.self_consistency import run_self_consistency


class DiagnosticLoggingTests(unittest.TestCase):
    def test_unfinished_thinking_is_not_an_answer(self):
        class Backend:
            def generate_samples(self, **kwargs):
                return {
                    "responses": ["Final answer: 4", "</think>Final answer: 9"],
                    "generated_tokens": [20, 12], "latency": 1,
                    "enable_thinking": True, "has_thinking_end": [False, True],
                    "finish_reasons": ["length", "eos"],
                }
        result = run_self_consistency("question", Backend())
        self.assertEqual(result["answers"], [None, "9"])
        self.assertEqual(result["finish_reasons"], ["length", "eos"])

    def test_cli_modes(self):
        self.assertFalse(parse_args([]).thinking)
        self.assertTrue(parse_args(["--thinking"]).thinking)
        self.assertFalse(parse_args(["--no-thinking"]).thinking)

    def test_csv_and_summary_use_all_problems_and_preserve_runs(self):
        class Dataset(list):
            _fingerprint = "fixture"

            def select(self, indices):
                return Dataset(self[i] for i in indices)

        class Backend:
            def __init__(self, model_name, enable_thinking):
                self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="fixture"))
                self.calls = 0

            def generate_samples(self, **kwargs):
                self.calls += 1
                response = "Final answer: 4" if self.calls == 1 else "unfinished"
                return {
                    "responses": [response], "raw_responses": [response],
                    "generated_tokens": [12], "latency": 0.5,
                    "enable_thinking": False, "has_thinking_end": [False],
                    "finish_reasons": ["eos" if self.calls == 1 else "length"],
                    "truncated": [self.calls != 1], "prompt_tokens": 50,
                    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
                }

        dataset = Dataset([{"problem": "2+2?", "answer": "4", "unique_id": str(i)} for i in range(2)])
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.experiments.run_math500.load_dataset", return_value=dataset), patch("src.experiments.run_math500.TransformersBackend", Backend), redirect_stdout(io.StringIO()):
                for _ in range(2):
                    main(["--num-problems", "2", "--output-dir", directory])
            self.assertEqual(len(list(Path(directory).glob("*.csv"))), 2)
            for path in Path(directory).glob("*.summary.json"):
                summary = json.loads(path.read_text())
                self.assertEqual(summary["accuracy"], 0.5)
                self.assertEqual(summary["answer_extraction_rate"], 0.5)
                self.assertEqual(summary["truncation_rate"], 0.5)
                self.assertIsNone(summary["thinking_end_rate"])
                self.assertEqual(summary["dataset"]["unique_ids"], ["0", "1"])
            for path in Path(directory).glob("*.csv"):
                with path.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(json.loads(rows[1]["sample_answers"]), [None])
                self.assertEqual(json.loads(rows[0]["raw_responses"]), ["Final answer: 4"])
            source = next(Path(directory).glob("*.csv"))
            original = source.read_text()
            with patch("src.experiments.run_math500.TransformersBackend", side_effect=AssertionError("Rescoring must not load a model")), redirect_stdout(io.StringIO()):
                rescore([str(source)])
            self.assertEqual(source.read_text(), original)
            rescored = next(Path(directory).glob("*_rescored_*.summary.json"))
            self.assertEqual(json.loads(rescored.read_text())["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
