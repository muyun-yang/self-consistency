import unittest

from src.evaluation.math500 import math_answers_equivalent, math_majority_vote
from src.evaluation.normalization import normalize_math_answer
from src.methods.self_consistency import run_self_consistency


class MathNormalizationTests(unittest.TestCase):
    def test_currency_and_scalar_units(self):
        for answer, expected in (
            ("$78", "78"), (r"\$78", "78"), ("$78$", "78"),
            ("USD 1,200.50", "1200.50"), ("$114", "114"),
            ("2000 calories.", "2000"), ("78 dollars", "78"),
            ("1/2 miles.", "1/2"), (r"2000\,\text{calories}", "2000"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(normalize_math_answer(answer), expected)

    def test_counting_noun_requires_question_context(self):
        question = "The combined weight of how many treeks equals the weight of one squig?"
        self.assertEqual(normalize_math_answer("3 treeks.", question), "3")
        self.assertEqual(normalize_math_answer("3 treeks."), "3 treeks")
        self.assertEqual(normalize_math_answer("3 squigs.", question), "3 squigs")
        self.assertEqual(normalize_math_answer("3 xy", "How many xy are there?"), "3 xy")

    def test_expressions_and_multiple_quantities_are_preserved(self):
        for answer in (
            "3x", "3 x", "3 m", "3 g", "3+x", "x=3", "3/4x", "3:4",
            "(3, 4)", "3 < x", "3 or 4", "3 miles and 4 feet",
            "$78 + 1", "$x+1", r"3\sqrt{13}", r"3\text{x}",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(normalize_math_answer(answer), answer)

    def test_numeric_units_are_graded_equivalently(self):
        self.assertTrue(math_answers_equivalent("78", "$78"))
        self.assertTrue(math_answers_equivalent("2000", "2000 calories."))
        self.assertFalse(math_answers_equivalent("78", "$114"))
        self.assertFalse(math_answers_equivalent("3", "3x"))
        self.assertFalse(math_answers_equivalent("3", "3+x"))
        question = "How many treeks equal one squig?"
        self.assertTrue(math_answers_equivalent("3", "3 treeks.", question=question))

    def test_votes_merge_units_and_preserve_currency_disagreements(self):
        self.assertEqual(math_majority_vote(["2000 calories.", "2000"]), "2000 calories.")
        self.assertIsNone(math_majority_vote(["$114", "78"]))
        self.assertEqual(math_majority_vote(["$78", "78"]), "$78")
        self.assertEqual(
            math_majority_vote(["3 treeks.", "3"], question="How many treeks equal one squig?"),
            "3 treeks.",
        )

    def test_pipeline_forwards_question_to_voter(self):
        class Backend:
            def generate_samples(self, **kwargs):
                return {
                    "responses": ["Final answer: 3 treeks.", "Final answer: 3"],
                    "generated_tokens": [10, 11], "latency": 1.0,
                }

        from src.evaluation.math500 import extract_math_answer
        question = "How many treeks equal one squig?"
        result = run_self_consistency(
            question, Backend(), num_samples=2, answer_extractor=extract_math_answer,
            answer_voter=math_majority_vote, vote_kwargs={"question": question},
        )
        self.assertEqual(result["voted_answer"], "3 treeks.")
        self.assertEqual(result["answers"], ["3 treeks.", "3"])


if __name__ == "__main__":
    unittest.main()
