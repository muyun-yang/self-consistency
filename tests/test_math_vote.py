import unittest
from unittest.mock import patch

from src.evaluation.math500 import extract_math_answer, math_majority_vote
from src.methods.self_consistency import run_self_consistency


class MathVoteTests(unittest.TestCase):
    def test_coordinate_component_math_spans_share_complete_votes(self):
        mixed = r"(3, $\frac{\pi}{2}$)"
        self.assertEqual(math_majority_vote([mixed]), mixed)
        self.assertEqual(math_majority_vote([mixed, r"(3, \pi/2)", "9"]), mixed)
        self.assertIsNone(math_majority_vote([mixed, r"(4, \pi/2)"]))

    def test_text_label_templates_share_votes_without_gold(self):
        self.assertEqual(
            math_majority_vote(["Evelyn", "Evelyn has the greatest average speed.", "Carla"]),
            "Evelyn",
        )

    def test_fraction_decimal_and_latex_share_votes(self):
        self.assertEqual(
            math_majority_vote(["1/2", "0.5", r"\frac{1}{2}", "2"]),
            "1/2",
        )

    def test_coordinates_and_symbolic_answers(self):
        coordinate = r"\left(3, \frac{\pi}{2}\right)"
        self.assertEqual(
            math_majority_vote([coordinate, r"(3, \pi/2)", "9", None]),
            coordinate,
        )
        self.assertEqual(math_majority_vote(["p-q", "-q+p", "q-p"]), "p-q")

    def test_tied_mathematical_groups_abstain(self):
        self.assertIsNone(math_majority_vote(["1/2", "0.5", "2", "2.0"]))
        self.assertIsNone(math_majority_vote(["4", "12", None, None]))

    def test_missing_and_invalid_answers_do_not_vote(self):
        self.assertIsNone(math_majority_vote([None, "", "$$", "<answer>"]))
        self.assertEqual(math_majority_vote([None, "$$", "4"]), "4")

    def test_unique_plurality_does_not_require_over_half(self):
        self.assertEqual(math_majority_vote(["0.5", "1/2", "2", "3"]), "0.5")

    def test_directional_matches_do_not_merge(self):
        with patch("src.evaluation.math500._parse_answer", side_effect=lambda a: [a]), patch(
            "src.evaluation.math500.verify", side_effect=lambda a, b: a[0] == b[0] or (a[0], b[0]) == ("a", "b"),
        ):
            self.assertIsNone(math_majority_vote(["a", "b"]))

    def test_approximate_match_chain_does_not_merge_all_members(self):
        def verify_neighbors(a, b):
            return abs(int(a[0]) - int(b[0])) <= 1

        with patch("src.evaluation.math500._parse_answer", side_effect=lambda a: [a]), patch(
            "src.evaluation.math500.verify", side_effect=verify_neighbors,
        ):
            # 0~1 and 1~2, but 0 is not equivalent to 2.
            self.assertEqual(math_majority_vote(["1", "0", "2", "4", "4"]), None)

    def test_unparseable_duplicates_are_ignored_and_parsed_once(self):
        with patch("src.evaluation.math500._parse_answer", return_value=[]) as parser:
            self.assertIsNone(math_majority_vote(["invalid", "invalid"]))
            parser.assert_called_once_with("invalid")

    def test_self_consistency_accepts_math_voter(self):
        class Backend:
            def generate_samples(self, **kwargs):
                return {
                    "responses": ["Final answer: 1/2", "Final answer: 0.5", "Final answer: 2"],
                    "latency": 1.0, "generated_tokens": [10, 11, 12],
                }

        result = run_self_consistency(
            "question", Backend(), num_samples=3,
            answer_extractor=extract_math_answer, answer_voter=math_majority_vote,
        )
        self.assertEqual(result["voted_answer"], "1/2")
        self.assertEqual(result["answers"], ["1/2", "0.5", "2"])
        self.assertEqual(result["voting_method"], "math_majority_vote")
        self.assertEqual(result["total_generated_tokens"], 33)


if __name__ == "__main__":
    unittest.main()
