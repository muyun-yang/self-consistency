import unittest
from scripts.analyze_sc_diagnostics import clean_terminal_special, unique_plurality, paired_interval, diagnose_row


class SCDiagnosticBoundaryTests(unittest.TestCase):
    def test_only_terminal_control_strings_are_removed(self):
        self.assertEqual(clean_terminal_special('135<|im_end|>'), '135')
        self.assertEqual(clean_terminal_special('135 <|im_end|> <|endoftext|> '), '135')
        self.assertEqual(clean_terminal_special('x<|im_end|>y'), 'x<|im_end|>y')
        self.assertEqual(clean_terminal_special(r'\frac{1}{2}'), r'\frac{1}{2}')
        self.assertIsNone(clean_terminal_special('<|im_end|>'))
        self.assertIsNone(clean_terminal_special(None))

    def test_exact_vote_keeps_tie_and_missing_rules(self):
        self.assertIsNone(unique_plurality(['1/2', '0.5']))
        self.assertEqual(unique_plurality(['1/2', None]), '1/2')
        self.assertEqual(unique_plurality(['1/2', '1/2']), '1/2')
        self.assertIsNone(unique_plurality([None, None]))

    def test_resampling_is_paired_and_reproducible(self):
        self.assertEqual(paired_interval([0,1], [0,1], 100, 42), [0,0])
        self.assertEqual(paired_interval([0,0], [1,1], 100, 42), [1,1])
        one = paired_interval([0,1,0], [1,0,1], 200, 42)
        self.assertEqual(one,paired_interval([0,1,0], [1,0,1], 200, 42))
        with self.assertRaises(ValueError):
            paired_interval([0], [], 100, 42)

    def test_terminal_marker_sensitivity_does_not_rewrite_record(self):
        import copy
        row = dict(uid='example', question='Compute 1+1.', gold='2',
                   sample_answers=['2<|im_end|>',None], voted_answer=None, correct=0,
                   samples=[dict(gen_ids=[151668,151645],finish_reason='stop'),
                            dict(gen_ids=[123],finish_reason='length')])
        original = copy.deepcopy(row)
        result = diagnose_row(row)
        self.assertEqual(row, original)
        self.assertEqual(result['original_correct'],0)
        self.assertEqual(result['original_category'],'no_parseable_candidate')
        self.assertEqual(result['cleaned_correct'],1)
        self.assertEqual(result['cleaned_vote'],'2')


if __name__ == '__main__':
    unittest.main()
