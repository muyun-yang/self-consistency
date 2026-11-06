import csv
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.experiments.run_math500 import main


class Dataset(list):
    _fingerprint = "resume-fixture"

    def select(self, indices):
        return Dataset(self[index] for index in indices)


class ResumeTests(unittest.TestCase):
    def dataset(self):
        return Dataset({"problem": f"q{i}", "answer": "4", "unique_id": f"id{i}"} for i in range(20))

    def backend(self, state):
        class Backend:
            def __init__(self, **kwargs):
                self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="fixture"))

            def generate_samples(self, question, **kwargs):
                state["draws"].append((question, random.random()))
                if question == "q11" and state["interrupt"]:
                    raise RuntimeError("simulated interruption")
                return {
                    "responses": ["Final answer: 4"], "raw_responses": ["Final answer: 4"],
                    "generated_tokens": [12], "latency": 0.1,
                    "enable_thinking": False, "has_thinking_end": [False],
                    "finish_reasons": ["eos"], "truncated": [False], "prompt_tokens": 50,
                    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
                }
        return Backend

    def create_interrupted_run(self, directory, state):
        with patch("src.experiments.run_math500.load_dataset", return_value=self.dataset()), patch(
            "src.experiments.run_math500.TransformersBackend", self.backend(state)
        ), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                main(["--start-index", "10", "--num-problems", "2", "--output-dir", directory])
        return next(Path(directory).glob("*.csv"))

    def test_resume_skips_completed_rows_and_restores_problem_seed(self):
        state = {"interrupt": True, "draws": []}
        with tempfile.TemporaryDirectory() as directory:
            output = self.create_interrupted_run(directory, state)
            with output.open("ab") as handle:
                handle.write(b'"incomplete CSV tail')
            state["interrupt"] = False
            with patch("src.experiments.run_math500.load_dataset", return_value=self.dataset()), patch(
                "src.experiments.run_math500.TransformersBackend", self.backend(state)
            ), redirect_stdout(io.StringIO()):
                main(["--resume", str(output)])
            with output.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["problem_id"] for r in rows], ["10", "11"])
            self.assertEqual([r["unique_id"] for r in rows], ["id10", "id11"])
            self.assertEqual([r["problem_seed"] for r in rows], ["52", "53"])
            self.assertEqual([q for q, _ in state["draws"]], ["q10", "q11", "q11"])
            self.assertEqual(state["draws"][1][1], state["draws"][2][1])
            self.assertEqual(state["draws"][2][1], random.Random(53).random())
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["problems"], 2)
            self.assertEqual(summary["accuracy"], 1.0)
            self.assertTrue(summary["complete"])
            # Resuming an already completed run must not load a model.
            with patch("src.experiments.run_math500.load_dataset", return_value=self.dataset()), patch(
                "src.experiments.run_math500.TransformersBackend", side_effect=AssertionError("No inference needed")
            ), redirect_stdout(io.StringIO()):
                main(["--resume", str(output)])

    def test_resume_rejects_changed_configuration(self):
        state = {"interrupt": True, "draws": []}
        with tempfile.TemporaryDirectory() as directory:
            output = self.create_interrupted_run(directory, state)
            original = output.read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--resume", str(output), "--num-samples", "2"])
            self.assertEqual(output.read_bytes(), original)

    def test_resume_rejects_modified_committed_csv(self):
        state = {"interrupt": True, "draws": []}
        with tempfile.TemporaryDirectory() as directory:
            output = self.create_interrupted_run(directory, state)
            output.write_bytes(output.read_bytes().replace(b"id10", b"bad0"))
            with patch("src.experiments.run_math500.load_dataset", return_value=self.dataset()), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                    main(["--resume", str(output)])

    def test_requested_range_must_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.experiments.run_math500.load_dataset", return_value=self.dataset()), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "Requested"):
                    main(["--start-index", "15", "--num-problems", "10", "--output-dir", directory])


if __name__ == "__main__":
    unittest.main()
