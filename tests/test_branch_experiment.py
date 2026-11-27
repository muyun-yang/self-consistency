"""Standalone runner contracts; all model generation is simulated."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from src.experiments.run_branch_experiment import load_states, main
from tests.test_controller_branch import make_backend, make_state


class BranchExperimentTests(TestCase):
    def test_separate_labels_and_revision_are_forwarded_without_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = make_state()
            state.pop("gold_answer")
            source, labels, output = root / "states.jsonl", root / "labels.jsonl", root / "out.jsonl"
            source.write_text(json.dumps(state) + "\n")
            labels.write_text(json.dumps({"state_id": state["state_id"], "gold_answer": "0.5"}) + "\n")
            original_labels = labels.read_bytes()
            factory = Mock(return_value=make_backend())
            main(["--states", str(source), "--labels", str(labels), "--output", str(output),
                  "--model-name", "test-model", "--revision", "pinned-commit",
                  "--action-budget", "8", "--evaluate"], backend_factory=factory)
            factory.assert_called_once_with(model_name="test-model", enable_thinking=True,
                                            revision="pinned-commit")
            self.assertEqual(labels.read_bytes(), original_labels)
            states, golds, _ = load_states(source, model_name="test-model", evaluate=True, labels_path=labels)
            self.assertNotIn("gold_answer", states[0])
            self.assertEqual(golds[state["state_id"]], "0.5")

    def test_k2_outputs_costs_and_gold_free_action_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = make_state()
            state["gold_answer"] = "0.5"
            source, output = root / "states.jsonl", root / "branch.jsonl"
            source.write_text(json.dumps(state) + "\n")
            original = source.read_bytes()
            backend = make_backend()
            factory = Mock(return_value=backend)
            main(["--states", str(source), "--output", str(output), "--model-name", "test-model",
                  "--action-budget", "8", "--evaluate"], backend_factory=factory)
            factory.assert_called_once_with(model_name="test-model", enable_thinking=True)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row["seed"] for row in rows], [43, 44])
            self.assertEqual([row["rollout_id"] for row in rows], [0, 1])
            self.assertEqual([row["total_charged_tokens"] for row in rows], [7, 7])
            self.assertTrue(all("gold_answer" not in row and "correct" not in row for row in rows))
            self.assertEqual(source.read_bytes(), original)
            scored = [json.loads(line) for line in output.with_suffix(".graded.jsonl").read_text().splitlines()]
            self.assertEqual([row["correct"] for row in scored], [1, 1])
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertFalse(summary["is_full_problem_accuracy"])
            self.assertEqual(summary["total_delta_charged_tokens"], 10)
            self.assertEqual(summary["correct_terminal_outcomes"], 2)
            self.assertNotIn("accuracy", summary)
            for call in backend.continue_from_state.call_args_list:
                self.assertFalse(hasattr(call.args[0], "gold_answer"))
            with self.assertRaises(SystemExit):
                main(["--states", str(source), "--output", str(output), "--model-name", "test-model"],
                     backend_factory=factory)
            self.assertEqual(factory.call_count, 1)

    def test_ongoing_step_is_not_scored_as_a_failed_solution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = make_state()
            state["gold_answer"] = "0.5"
            source, output = root / "states.jsonl", root / "branch.jsonl"
            source.write_text(json.dumps(state) + "\n")
            main(["--states", str(source), "--output", str(output), "--model-name", "test-model",
                  "--action-budget", "8", "--evaluate"],
                 backend_factory=Mock(return_value=make_backend(answers=False)))
            scored = [json.loads(line) for line in output.with_suffix(".graded.jsonl").read_text().splitlines()]
            self.assertEqual([row["correct"] for row in scored], [None, None])
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["ongoing_outcomes"], 2)
            self.assertEqual(summary["terminal_scored_outcomes"], 0)

    def test_invalid_states_fail_before_backend_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "states.jsonl"
            state = make_state()
            state["model"] = "different-model"
            source.write_text(json.dumps(state) + "\n")
            factory = Mock()
            with self.assertRaises(SystemExit):
                main(["--states", str(source), "--output", str(Path(directory) / "out.jsonl"),
                      "--model-name", "test-model"], backend_factory=factory)
            factory.assert_not_called()
            source.write_text((json.dumps(make_state()) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_states(source, model_name="test-model")
