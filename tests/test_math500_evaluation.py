import unittest

from src.evaluation.answer_utils import majority_vote
from src.evaluation.math500 import extract_math_answer, math_answers_equivalent
from src.experiments.run_math500 import extract_math500_gold
from src.methods.self_consistency import run_self_consistency


class Math500EvaluationTests(unittest.TestCase):
    def test_coordinate_with_component_math_delimiters(self):
        gold = r"\left(3, \frac{\pi}{2}\right)"
        answer = extract_math_answer(r"</think>Final answer: (3, $\frac{\pi}{2}$)")
        self.assertEqual(answer, r"(3, $\frac{\pi}{2}$)")
        self.assertTrue(math_answers_equivalent(gold, answer))
        self.assertFalse(math_answers_equivalent(gold, r"(4, $\frac{\pi}{2}$)"))
        self.assertFalse(math_answers_equivalent("3", answer))

    def test_gold_is_preserved(self):
        gold = r"\left( 3, \frac{\pi}{2} \right)"
        self.assertEqual(extract_math500_gold({"answer": f" {gold} "}), gold)
        self.assertIsNone(extract_math500_gold({"solution": "42"}))
        self.assertIsNone(extract_math500_gold({"answer": None}))

    def test_vote_abstains_on_ties(self):
        self.assertIsNone(majority_vote(['4', '12', None, None]))
        self.assertIsNone(majority_vote([None, None]))
        self.assertEqual(majority_vote(['4', '4', '12', None]), '4')
        self.assertEqual(majority_vote(['4', None]), '4')

    def test_complete_final_answers(self):
        self.assertEqual(extract_math_answer(r"Answer: \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(extract_math_answer(r"Final answer: (3, \pi/2)"), r"(3, \pi/2)")
        self.assertEqual(extract_math_answer("Final answer: 4\nFinal answer: 12"), '12')
        self.assertIsNone(extract_math_answer("We used 42 in step 3."))
        self.assertIsNone(extract_math_answer(r"\boxed{\frac{1}{2}"))
        self.assertIsNone(extract_math_answer("Final answer: <answer>"))
        self.assertIsNone(extract_math_answer("Final answer:\nWe used 42 in step 3."))
        self.assertIsNone(extract_math_answer("Final answer: $$"))
        self.assertEqual(extract_math_answer("Final answer: Final answer: 4"), "4")

    def test_mathematical_equivalence(self):
        self.assertTrue(math_answers_equivalent(r"\left( 3, \frac{\pi}{2} \right)", r"(3, \pi/2)"))
        self.assertTrue(math_answers_equivalent(r"\frac{1}{2}", "0.5"))
        self.assertTrue(math_answers_equivalent("27", "27."))
        self.assertTrue(math_answers_equivalent(r"90^\circ", "90 degrees."))
        self.assertFalse(math_answers_equivalent("27", "28."))
        self.assertTrue(math_answers_equivalent("p-q", "-q+p"))
        self.assertFalse(math_answers_equivalent("p-q", "q-p"))
        self.assertFalse(math_answers_equivalent("9", "4"))
        self.assertFalse(math_answers_equivalent("9", None))
        self.assertFalse(math_answers_equivalent("", ""))

    def test_pipeline_preserves_math_and_logging(self):
        class Backend:
            def generate_samples(self, **kwargs):
                return {
                    "responses": [r"Final answer: \frac{1}{2}"] * 2,
                    "latency": 1.25,
                    "generated_tokens": [12, 14],
                }

        result = run_self_consistency("question", Backend(), answer_extractor=extract_math_answer)
        self.assertEqual(result['voted_answer'], r"\frac{1}{2}")
        self.assertEqual(result['total_generated_tokens'], 26)
        self.assertEqual(result['latency'], 1.25)

    def test_text_labels_with_explanatory_final_answer(self):
        gold = r"\text{Evelyn}"
        self.assertTrue(math_answers_equivalent(gold, "Evelyn has the greatest average speed."))
        self.assertTrue(math_answers_equivalent(gold, "The answer is Evelyn."))
        self.assertTrue(math_answers_equivalent(gold, "Evelyn"))
        for wrong in (
            "Carla has the greatest average speed.", "Not Evelyn",
            "The answer is not Evelyn.", "Evelyn or Carla",
            "Carla, not Evelyn, has the greatest average speed.",
            "Evelyn does not have the greatest average speed.",
        ):
            with self.subTest(wrong=wrong):
                self.assertFalse(math_answers_equivalent(gold, wrong))


if __name__ == '__main__':
    unittest.main()
