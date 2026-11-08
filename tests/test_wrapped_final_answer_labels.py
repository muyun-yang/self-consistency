"""Final-answer labels wrapped in markdown or LaTeX, as Qwen3-14B writes them.

v4 read `**Final answer:** 1 + i` as `** 1 + i` and `\\text{Final answer: } 80`
as `} 80`. v5 skips only the wrapper. The archived Qwen3-0.6B v4 results must
not change.
"""

import csv
import json
import unittest
from pathlib import Path

from src.evaluation.math500 import extract_math_answer, math_answers_equivalent, math_majority_vote

BENCHMARK = Path(__file__).resolve().parents[1] / "results/baselines/single_sc/benchmark"
ARCHIVED_V4 = {
    "single_1x2048": ("math500_thinking_start10_n1_t2048_seed42_20261026T124427Z_223dff49"
                      "_rescored_62d8b7d9_rescored_7e9a009c.csv", 57),
    "sc_2x1024": ("math500_thinking_start10_n2_t1024_seed42_20261026T154753Z_34c6613b"
                  "_rescored_ae1ce27b_rescored_b76c079e.csv", 40),
}


class WrappedLabelTests(unittest.TestCase):
    def test_markdown_emphasis(self):
        for text in ("**Final answer:** 1 + i", "**Final Answer**: 1 + i", "**Final answer: 1 + i**",
                     "__Final answer:__ 1 + i", "Done.\n\n---\n\n**Final answer:** 1 + i"):
            with self.subTest(text=text):
                self.assertEqual(extract_math_answer(text), "1 + i")
        self.assertTrue(math_answers_equivalent("1+i", extract_math_answer("**Final answer:** 1 + i")))

    def test_latex_text_command(self):
        for text in ("### Final Answer:\n\n$$\n\\text{Final answer: } 80\n$$", "\\textbf{Final answer:} 80",
                     "$\\text{Final answer: } 80$", "\\[\\text{Final answer:} 80\\]",
                     "$$\\text{Final answer: } 80$$"):
            with self.subTest(text=text):
                self.assertEqual(extract_math_answer(text), "80")

    def test_unchanged_cases(self):
        # A later boxed answer still wins; plain labels and empty labels behave as in v4.
        self.assertEqual(extract_math_answer("\\text{Final answer: } \\boxed{80^\\circ}"), "80^\\circ")
        self.assertEqual(extract_math_answer("Final answer: (3, \\pi/2)"), "(3, \\pi/2)")
        self.assertEqual(extract_math_answer("Final answer: $\\frac{1}{2}$"), "$\\frac{1}{2}$")
        self.assertIsNone(extract_math_answer("**Final answer:**"))
        self.assertIsNone(extract_math_answer("\\text{Final answer: }"))
        # Out of scope here, left for the scorer owner: an answer on the line after the
        # label, and sentence answers.
        self.assertIsNone(extract_math_answer("### Final Answer:\n\n$$\n149\n$$"))
        self.assertEqual(extract_math_answer("Final answer: Jerry is 6 years old."), "Jerry is 6 years old.")

    def test_archived_qwen3_0_6b_results_unchanged(self):
        csv.field_size_limit(10**9)
        for name, (filename, expected_correct) in ARCHIVED_V4.items():
            with self.subTest(run=name):
                with (BENCHMARK / filename).open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                correct = 0
                for row in rows:
                    responses = json.loads(row["responses"])
                    ended = json.loads(row["has_thinking_end"])
                    # Unfinished thinking never provides a final answer (self_consistency.py).
                    answers = [extract_math_answer(r) if done else None for r, done in zip(responses, ended)]
                    self.assertEqual(answers, json.loads(row["sample_answers"]), row["problem_id"])
                    voted = math_majority_vote(answers, question=row["question"])
                    self.assertEqual(voted or "", row["voted_answer"], row["problem_id"])
                    correct += math_answers_equivalent(row["gold_answer"], voted, question=row["question"])
                self.assertEqual(correct, expected_correct)


if __name__ == "__main__":
    unittest.main()
