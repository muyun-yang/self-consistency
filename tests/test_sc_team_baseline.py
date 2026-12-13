import unittest

from scripts.sc_vllm_baseline import score_samples, read_problems, timed_generate
from types import SimpleNamespace


class Tokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return '<think>working</think>Final answer: 2' if 151668 in ids else '<think>Final answer: 2'


class TeamSCTests(unittest.TestCase):
    def test_timing_tracks_completion_per_request_and_restores_step(self):
        first = SimpleNamespace(request_id='a', finished=True)
        second = SimpleNamespace(request_id='b', finished=True)
        pending = SimpleNamespace(request_id='b', finished=False)
        batches = iter([[first, pending], [second]])
        original = lambda: next(batches)
        engine = SimpleNamespace(llm_engine=SimpleNamespace(step=original))
        def generate(prompts, parameters):
            engine.llm_engine.step()
            engine.llm_engine.step()
            return [first, second]
        engine.generate = generate
        ticks = iter([10, 12, 15, 16])
        outputs, wall, latencies = timed_generate(engine, [], [], lambda: next(ticks))
        self.assertEqual(latencies, [2, 5])
        self.assertEqual(wall, 6)
        self.assertIs(engine.llm_engine.step, original)

    def test_timing_restores_step_on_engine_failure(self):
        original = lambda: []
        engine = SimpleNamespace(llm_engine=SimpleNamespace(step=original))
        def generate(*args):
            raise RuntimeError('engine failure')
        engine.generate = generate
        with self.assertRaises(RuntimeError):
            timed_generate(engine, [], [])
        self.assertIs(engine.llm_engine.step, original)

    def test_unfinished_reasoning_cannot_vote(self):
        result = score_samples(Tokenizer(), [{'gen_ids':[151667, 7], 'finish_reason':'length'}],
                               '2', 'Compute 1+1', {151645})
        self.assertEqual(result['sample_answers'], [None])
        self.assertEqual(result['correct'], 0)

    def test_hidden_eos_is_charged_without_modifying_exact_ids(self):
        sample = {'gen_ids':[151667,151668,7], 'finish_reason':'stop'}
        result = score_samples(Tokenizer(), [sample], '2', 'Compute 1+1', {151645})
        self.assertEqual(result['generated_tokens'], [4])
        self.assertEqual(sample['gen_ids'], [151667,151668,7])
        self.assertEqual(result['correct'], 1)

    def test_returned_eos_is_not_double_counted(self):
        result = score_samples(Tokenizer(), [{'gen_ids':[151668,7,151645], 'finish_reason':'stop'}],
                               '2', 'Compute 1+1', {151645})
        self.assertEqual(result['generated_tokens'], [3])


if __name__ == '__main__':
    unittest.main()
