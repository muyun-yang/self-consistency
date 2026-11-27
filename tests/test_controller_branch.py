"""Chen-format Branch integration contracts, with simulated backend output."""

import copy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from src.methods.controller_branch import branch_step_action as branch_action


def make_state():
    return {"state_id": "s001", "problem_id": "math_123", "prompt_ids": [1, 2],
            "prefix_ids": [3, 4], "total_budget": 20, "spent_tokens": 2,
            "question": "What is one half?", "gold_answer": "never used"}


def make_backend(answers=True):
    backend = Mock()
    backend.model_name = "test-model"
    backend.enable_thinking = True
    backend.tokenizer_fingerprint.return_value = "test-vocab"
    backend.model_revision.return_value = None
    backend.generation_signature.return_value = "test-config"
    backend.tokenizer.encode.return_value = [8]
    backend.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=9))
    backend.continue_from_state.return_value = {
        "responses": ["</think>Final answer: 1/2", "</think>Final answer: 0.5"] if answers else ["unfinished", "unfinished"],
        "raw_responses": ["raw first", "raw second"],
        "generated_tokens": [3, 2], "generated_token_ids": [[5, 8, 9], [8, 9]],
        "response_token_ids": [[3, 4, 5, 8, 9], [3, 4, 8, 9]],
        "finish_reasons": ["eos", "eos"], "has_thinking_end": [answers, answers],
        "latency": 0.5, "input_tokens": 4,
    }
    return backend


class ControllerBranchTests(TestCase):
    def test_schema_costs_and_exact_prefix(self):
        state = make_state()
        original = copy.deepcopy(state)
        backend = make_backend()
        result = branch_action(state, backend, action_budget=8)
        self.assertEqual(state, original)
        self.assertEqual(result["action"], "branch")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["done"])
        self.assertEqual(result["final_answer"], "1/2")
        self.assertEqual(result["delta_generated_tokens"], 5)
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["delta_charged_tokens"], 5)
        self.assertEqual(result["total_charged_tokens"], 7)
        self.assertEqual(sum(t["delta_charged_tokens"] for t in result["traces"]), 5)
        passed = backend.continue_from_state.call_args.args[0]
        self.assertEqual(passed.prompt_token_ids, (1, 2))
        self.assertEqual(passed.prefix_token_ids, (3, 4))
        self.assertFalse(hasattr(passed, "gold_answer"))
        self.assertEqual(backend.continue_from_state.call_args.kwargs["max_new_tokens"], 4)
        self.assertEqual(result["traces"][0]["prefix_ids"], [3, 4, 5, 8, 9])

    def test_step_finished_is_not_problem_done(self):
        backend = make_backend(answers=False)
        result = branch_action(make_state(), backend, action_budget=8)
        self.assertFalse(result["done"])
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["finish_reason"], "action_step_complete")
        self.assertEqual(len(result["traces"]), 2)
        self.assertIsNone(result["selected_branch_index"])

    def test_global_exhaustion_finishes_without_answer(self):
        state = make_state()
        state["total_budget"] = 8
        backend = make_backend(answers=False)
        value = backend.continue_from_state.return_value
        value["generated_tokens"] = [3, 3]
        value["generated_token_ids"][1] = [7, 8, 9]
        value["response_token_ids"][1] = [3, 4, 7, 8, 9]
        result = branch_action(state, backend, action_budget=100)
        self.assertTrue(result["done"])
        self.assertEqual(result["finish_reason"], "budget_exhausted")
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["total_charged_tokens"], 8)

    def test_model_mismatch_and_infeasible_state_never_generate(self):
        backend = make_backend()
        state = make_state()
        state["model_name"] = "different-model"
        with self.assertRaisesRegex(ValueError, "model_name"):
            branch_action(state, backend, action_budget=8)
        del state["model_name"]
        state["spent_tokens"] = state["total_budget"]
        result = branch_action(state, backend, action_budget=8)
        self.assertTrue(result["done"])
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["delta_charged_tokens"], 0)
        backend.continue_from_state.assert_not_called()
