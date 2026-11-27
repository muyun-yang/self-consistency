import time
import hashlib
import json
from importlib.metadata import version
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

from src.evaluation.math500 import extract_math_answer
from src.methods.state import ReasoningState


class TransformersBackend:
    def __init__(self, model_name="Qwen/Qwen3-0.6B", enable_thinking=True, revision=None):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.requested_revision = revision

        print(f"Loading model: {model_name}")

        revision_args = {"revision": revision} if revision is not None else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **revision_args)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            **revision_args,
        )
        self.model.eval()

        print("Model loaded.")
        print("Device:", self.model.device)

    def generate_samples(
        self,
        question,
        num_samples=4,
        max_new_tokens=256,
        temperature=None,
        top_p=None,
        top_k=20,
        enable_thinking=None,
    ):
        if num_samples < 1 or max_new_tokens < 1:
            raise ValueError("num_samples and max_new_tokens must be positive")
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        if temperature is None:
            temperature = 0.6 if thinking else 0.7
        if top_p is None:
            top_p = 0.95 if thinking else 0.8

        inputs = self._problem_inputs(question, thinking)
        return self._generate_from_inputs(
            inputs, num_samples, max_new_tokens, temperature, top_p, top_k, thinking,
        )

    def _problem_inputs(self, question, thinking):
        prompt = f"""
Solve the following math problem step by step.

At the end of your response, write exactly one line beginning with
"Final answer:" followed by your final answer.

Problem:
{question}
"""

        chat_prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.strip()}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        inputs = self.tokenizer(
            chat_prompt,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.model.device)

        return inputs

    def initial_state(self, question, total_budget, seed, problem_id, dataset_index):
        inputs = self._problem_inputs(question, True)
        return ReasoningState(
            question=question, problem_id=problem_id, dataset_index=dataset_index,
            model_name=self.model_name, model_revision=self.model_revision(),
            tokenizer_fingerprint=self.tokenizer_fingerprint(), generation_signature=self.generation_signature(),
            prompt_token_ids=tuple(inputs["input_ids"][0].tolist()), prefix_token_ids=(),
            total_budget=total_budget, spent_tokens=0, enable_thinking=True,
            temperature=0.6, top_p=0.95, top_k=20, seed=seed,
            finish_reason="initial", has_thinking_end=False,
        )

    def forcing_step(self, state, max_new_tokens, seed):
        """Stop at the first thinking-end delimiter, retaining all sampled IDs."""
        self._validate_state_identity(state)
        if state.finish_reason == "eos" or state.has_thinking_end:
            raise ValueError("Forcing step requires an unfinished thinking trajectory")
        if not 0 < max_new_tokens <= state.remaining_tokens:
            raise ValueError("Invalid forcing allocation")
        end_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        if len(end_ids) != 1:
            raise ValueError("Budget forcing currently requires a single-token </think> delimiter")
        native_eos = self.model.generation_config.eos_token_id
        if native_eos is None:
            native_eos = self.tokenizer.eos_token_id
        native_eos = [native_eos] if isinstance(native_eos, int) else (native_eos or [])
        if end_ids[0] in native_eos:
            raise ValueError("Thinking-end token must differ from native EOS")
        ids = torch.tensor([state.prompt_token_ids + state.prefix_token_ids], dtype=torch.long, device=self.model.device)
        set_seed(seed)
        result = self._generate_from_inputs(
            {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, 1, max_new_tokens,
            state.temperature, state.top_p, state.top_k, True,
            prefix_token_ids=state.prefix_token_ids, extra_eos_token_ids=end_ids,
        )
        result["stopped_at_thinking_end"] = result["generated_token_ids"][0][-1] == end_ids[0]
        return result

    def _generate_from_inputs(
        self, inputs, num_samples, max_new_tokens, temperature, top_p, top_k,
        thinking, prefix_token_ids=(), extra_eos_token_ids=(),
    ):
        if num_samples < 1 or max_new_tokens < 1:
            raise ValueError("num_samples and max_new_tokens must be positive")
        limit = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        if isinstance(limit, int) and inputs["input_ids"].shape[1] + max_new_tokens > limit:
            raise ValueError("Requested continuation exceeds the model context length")
        eos_ids = self.model.generation_config.eos_token_id
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        eos_ids = set(eos_ids or [])
        eos_ids.update(extra_eos_token_ids)
        generation_overrides = {"eos_token_id": sorted(eos_ids)} if extra_eos_token_ids else {}
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = next(iter(eos_ids), None)

        # Synchronize around generation so latency includes completed GPU work.
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        start_time = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_samples,
                pad_token_id=pad_id,
                return_dict_in_generate=False,
                **generation_overrides,
            )
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)

        latency = time.perf_counter() - start_time

        prompt_len = inputs["input_ids"].shape[1]

        response_ids = []
        generated_tokens = []
        finish_reasons = []

        for output in outputs:
            token_ids = output[prompt_len:].tolist()
            # Include the first generated EOS in compute cost, but exclude all
            # padding after it. Do not filter pad IDs: pad may equal EOS.
            eos_position = next(
                (i for i, token_id in enumerate(token_ids) if token_id in eos_ids),
                None,
            )
            if eos_position is not None:
                token_ids = token_ids[:eos_position + 1]
                finish_reasons.append("eos")
            else:
                finish_reasons.append("length")
            generated_tokens.append(len(token_ids))
            response_ids.append(token_ids)

        full_response_ids = [list(prefix_token_ids) + tokens for tokens in response_ids]
        responses = self.tokenizer.batch_decode(full_response_ids, skip_special_tokens=True)
        raw_responses = self.tokenizer.batch_decode(full_response_ids, skip_special_tokens=False)

        return {
            "responses": responses,
            "latency": latency,
            "generated_tokens": generated_tokens,
            "raw_responses": raw_responses,
            "finish_reasons": finish_reasons,
            "truncated": [reason == "length" for reason in finish_reasons],
            "has_thinking_end": ["</think>" in text for text in raw_responses],
            "prompt_tokens": prompt_len,
            "enable_thinking": thinking,
            "sampling": {"temperature": temperature, "top_p": top_p, "top_k": top_k},
            "prompt_token_ids": inputs["input_ids"][0].tolist(),
            "generated_token_ids": response_ids,
            "response_token_ids": full_response_ids,
            "input_tokens": prompt_len,
        }

    def tokenizer_fingerprint(self):
        if not hasattr(self, "_tokenizer_fingerprint"):
            data = {
                "vocab": self.tokenizer.get_vocab(),
                "chat_template": self.tokenizer.chat_template,
                "special_tokens": self.tokenizer.special_tokens_map,
            }
            self._tokenizer_fingerprint = hashlib.sha256(
                json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        return self._tokenizer_fingerprint

    def model_revision(self):
        resolved = getattr(getattr(self.model, "config", None), "_commit_hash", None)
        if resolved:
            return resolved
        # Some Transformers versions omit _commit_hash. Only an immutable
        # commit explicitly passed to both from_pretrained calls is a fallback.
        requested = getattr(self, "requested_revision", None)
        if (isinstance(requested, str) and len(requested) == 40
                and all(c in "0123456789abcdefABCDEF" for c in requested)):
            return requested
        return None

    def generation_signature(self):
        config = self.model.generation_config
        data = {
            "generation_config": config.to_dict(),
            "transformers": version("transformers"), "torch": version("torch"),
            "dtype": str(self.model.dtype),
        }
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def capture_state(
        self, question, total_budget=2048, prefix_tokens=128, seed=42,
        problem_id="debug", dataset_index=None,
    ):
        if not 0 < prefix_tokens <= total_budget or not 0 <= seed < 2**32:
            raise ValueError("Invalid prefix budget or seed")
        set_seed(seed)
        result = self.generate_samples(question, num_samples=1, max_new_tokens=prefix_tokens)
        complete_thinking = not result["enable_thinking"] or result["has_thinking_end"][0]
        candidate = extract_math_answer(result["responses"][0]) if complete_thinking else None
        return ReasoningState(
            problem_id=problem_id, dataset_index=dataset_index, question=question,
            model_name=self.model_name, model_revision=self.model_revision(),
            tokenizer_fingerprint=self.tokenizer_fingerprint(),
            generation_signature=self.generation_signature(),
            prompt_token_ids=tuple(result["prompt_token_ids"]),
            prefix_token_ids=tuple(result["generated_token_ids"][0]),
            total_budget=total_budget, spent_tokens=result["generated_tokens"][0],
            enable_thinking=result["enable_thinking"], **result["sampling"], seed=seed,
            finish_reason=result["finish_reasons"][0],
            has_thinking_end=result["has_thinking_end"][0], candidate_answer=candidate,
            generation_latency_seconds=result["latency"],
        )

    def _validate_state_identity(self, state):
        if state.model_name != self.model_name or state.model_revision != self.model_revision():
            raise ValueError("State model identity mismatch")
        if state.tokenizer_fingerprint != self.tokenizer_fingerprint():
            raise ValueError("State tokenizer mismatch")
        if state.generation_signature != self.generation_signature():
            raise ValueError("State generation configuration or software version mismatch")

    def continue_from_state(self, state, num_samples=1, max_new_tokens=256, seed=43):
        self._validate_state_identity(state)
        if state.finish_reason == "eos":
            raise ValueError("Cannot continue a state that already ended with EOS")
        if num_samples < 1 or max_new_tokens < 1 or num_samples * max_new_tokens > state.remaining_tokens:
            raise ValueError("Continuation allocation exceeds the remaining global budget")
        if not 0 <= seed < 2**32:
            raise ValueError("seed must fit in 32 bits")
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        if any(token in eos for token in state.prefix_token_ids):
            raise ValueError("State prefix contains EOS")
        # Do not decode/re-encode or rebuild chat messages: continue exact IDs.
        ids = torch.tensor(
            [state.prompt_token_ids + state.prefix_token_ids], dtype=torch.long,
            device=self.model.device,
        )
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        set_seed(seed)
        result = self._generate_from_inputs(
            inputs, num_samples, max_new_tokens, state.temperature, state.top_p,
            state.top_k, state.enable_thinking, prefix_token_ids=state.prefix_token_ids,
        )
        result["prompt_tokens"] = len(state.prompt_token_ids)
        result["prompt_token_ids"] = list(state.prompt_token_ids)
        return result

    def restart_from_state(self, state, max_new_tokens=256, seed=43):
        """Resample from the original prompt; previously spent tokens stay spent."""
        self._validate_state_identity(state)
        if max_new_tokens < 1 or max_new_tokens > state.remaining_tokens:
            raise ValueError("Restart allocation exceeds the remaining global budget")
        if not 0 <= seed < 2**32:
            raise ValueError("seed must fit in 32 bits")
        ids = torch.tensor([state.prompt_token_ids], dtype=torch.long, device=self.model.device)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        set_seed(seed)
        return self._generate_from_inputs(
            inputs, 1, max_new_tokens, state.temperature, state.top_p, state.top_k, state.enable_thinking,
        )

    def verify_from_state(self, state, max_new_tokens=256, seed=43):
        """Check the existing candidate in a separate, gold-free review prompt."""
        self._validate_state_identity(state)
        if state.candidate_answer is None:
            raise ValueError("Verify requires an existing final candidate")
        if max_new_tokens < 1 or max_new_tokens > state.remaining_tokens:
            raise ValueError("Verification allocation exceeds remaining global budget")
        if not 0 <= seed < 2**32:
            raise ValueError("seed must fit in 32 bits")
        prompt = (
            "Check whether the proposed final answer correctly solves the problem. "
            "The proposed answer may be wrong. Do not produce a replacement answer. "
            "Return exactly one line: Final verdict: ACCEPT or Final verdict: REJECT.\n\n"
            f"<problem>\n{state.question}\n</problem>\n\n"
            f"<proposed_answer>\n{state.candidate_answer}\n</proposed_answer>"
        )
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(chat, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        set_seed(seed)
        # Fixed non-thinking verifier protocol; reasoning-state settings are
        # preserved separately for any subsequent Continue/Restart action.
        return self._generate_from_inputs(inputs, 1, max_new_tokens, 0.7, 0.8, 20, False)
