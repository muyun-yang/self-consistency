import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import BatchEncoding

from src.backends.transformers_backend import TransformersBackend


class ModelBackendTests(unittest.TestCase):
    def make_backend(self, eos_ids, pad_id):
        backend = TransformersBackend.__new__(TransformersBackend)
        backend.enable_thinking = True
        backend.tokenizer = Mock()
        backend.tokenizer.pad_token_id = pad_id
        backend.tokenizer.eos_token_id = 9
        backend.tokenizer.apply_chat_template.return_value = "chat prompt"
        backend.tokenizer.return_value = BatchEncoding({
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        })
        backend.tokenizer.batch_decode.side_effect = [
            ["Final answer: 4", "unfinished"],
            ["</think>Final answer: 4<eos>", "unfinished"],
        ]
        backend.model = SimpleNamespace(
            device=torch.device("cpu"),
            generation_config=SimpleNamespace(eos_token_id=eos_ids),
            generate=Mock(return_value=torch.tensor([
                [1, 2, 3, 9, pad_id, pad_id],
                [1, 2, 3, 4, 5, 6],
            ])),
        )
        return backend

    def test_counts_eos_and_excludes_batch_padding(self):
        for pad_id in (0, 9):
            with self.subTest(pad_id=pad_id):
                backend = self.make_backend([8, 9], pad_id)
                result = backend.generate_samples("2+2?", num_samples=2, max_new_tokens=4)
                self.assertNotIn('min_new_tokens', backend.model.generate.call_args.kwargs)
                self.assertNotIn('min_length', backend.model.generate.call_args.kwargs)
                self.assertEqual(result['generated_tokens'], [2, 4])
                self.assertEqual(result['finish_reasons'], ['eos', 'length'])
                self.assertEqual(result['truncated'], [False, True])
                self.assertEqual(result['has_thinking_end'], [True, False])
                self.assertEqual(result['prompt_tokens'], 2)
                self.assertEqual(result['sampling']['temperature'], 0.6)
                self.assertTrue(backend.tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'])
                self.assertEqual(backend.tokenizer.batch_decode.call_args_list[0].args[0], [[3, 9], [3, 4, 5, 6]])

    def test_non_thinking_override_and_custom_sampling(self):
        backend = self.make_backend(9, 0)
        result = backend.generate_samples("2+2?", enable_thinking=False)
        self.assertFalse(result['enable_thinking'])
        self.assertEqual(result['sampling'], {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20})
        backend.tokenizer.batch_decode.side_effect = [["4"], ["4"]]
        result = backend.generate_samples("2+2?", temperature=0.5, top_p=0.85, top_k=10)
        self.assertEqual(result['sampling'], {'temperature': 0.5, 'top_p': 0.85, 'top_k': 10})

    def test_explicit_revision_is_passed_to_model_and_tokenizer(self):
        pin = "40c069824f4251a91eefaf281ebe4c544efd3e18"
        with patch("src.backends.transformers_backend.AutoTokenizer.from_pretrained") as tokenizer, \
             patch("src.backends.transformers_backend.AutoModelForCausalLM.from_pretrained") as model:
            TransformersBackend(model_name="test-model", revision=pin)
        tokenizer.assert_called_once_with("test-model", revision=pin)
        self.assertEqual(model.call_args.kwargs["revision"], pin)

    def test_revision_fallback_only_trusts_immutable_pins(self):
        backend = TransformersBackend.__new__(TransformersBackend)
        backend.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=None))
        pin = "40c069824f4251a91eefaf281ebe4c544efd3e18"
        backend.requested_revision = pin
        self.assertEqual(backend.model_revision(), pin)
        for ref in (None, "main", "v1", "not-a-commit"):
            backend.requested_revision = ref
            self.assertIsNone(backend.model_revision())
        backend.model.config._commit_hash = "resolved-commit"
        self.assertEqual(backend.model_revision(), "resolved-commit")

    def test_invalid_budget(self):
        backend = self.make_backend(9, 0)
        with self.assertRaises(ValueError):
            backend.generate_samples("2+2?", max_new_tokens=0)


if __name__ == '__main__':
    unittest.main()
