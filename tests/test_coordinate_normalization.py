import unittest

from src.evaluation.normalization import normalize_math_answer


class CoordinateNormalizationTests(unittest.TestCase):
    def test_only_full_coordinate_components_are_unwrapped(self):
        for source, expected in (
            (r"(3, $\frac{\pi}{2}$)", r"(3, \frac{\pi}{2})"),
            (r"($3$, $\pi/2$).", r"(3, \pi/2)"),
            (r"(3, $\frac{1}{2}$, $4$)", r"(3, \frac{1}{2}, 4)"),
        ):
            self.assertEqual(normalize_math_answer(source), expected)

    def test_money_prose_and_malformed_components_are_preserved(self):
        for source in (
            r"(3, $\pi/2)", r"(3, $\pi/2$ or $0$)",
            r"(3, $$)", r"(3, price $4$)", r"(3, $\frac{1}{2}$]",
            r"(3, $\pi/2$) or (4, 0)", r"(3, \$4)",
        ):
            self.assertEqual(normalize_math_answer(source), source)
        self.assertEqual(normalize_math_answer("$78"), "78")
        self.assertEqual(normalize_math_answer(r"\$78"), "78")


if __name__ == "__main__":
    unittest.main()
