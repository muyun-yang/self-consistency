"""Portable token-exact reasoning states; never store a gold answer."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReasoningState:
    problem_id: str
    question: str
    model_name: str
    tokenizer_fingerprint: str
    prompt_token_ids: tuple[int, ...]
    prefix_token_ids: tuple[int, ...]
    total_budget: int
    spent_tokens: int
    enable_thinking: bool
    temperature: float
    top_p: float
    top_k: int
    seed: int
    finish_reason: str
    has_thinking_end: bool
    candidate_answer: str | None = None
    model_revision: str | None = None
    generation_signature: str | None = None
    dataset_index: int | None = None
    generation_latency_seconds: float = 0.0
    parent_state_id: str | None = None
    schema_version: int = 1

    def __post_init__(self):
        if self.schema_version != 1:
            raise ValueError("Unsupported reasoning state version")
        if not self.prompt_token_ids:
            raise ValueError("A state requires exact prompt token IDs")
        if type(self.prompt_token_ids) is not tuple or type(self.prefix_token_ids) is not tuple:
            raise ValueError("Token sequences must be immutable tuples")
        if type(self.total_budget) is not int or type(self.spent_tokens) is not int:
            raise ValueError("Budget values must be integers")
        if any(type(token) is not int or token < 0 for token in self.prompt_token_ids + self.prefix_token_ids):
            raise ValueError("Token IDs must be nonnegative integers")
        if not 0 <= len(self.prefix_token_ids) <= self.spent_tokens <= self.total_budget:
            raise ValueError("Invalid state budget accounting")
        if self.total_budget <= 0 or self.generation_latency_seconds < 0:
            raise ValueError("Invalid budget or latency")
        if self.finish_reason not in {"initial", "length", "eos"}:
            raise ValueError("Invalid state finish reason")
        if self.temperature <= 0 or not 0 < self.top_p <= 1 or type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("Invalid sampling parameters")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must fit in 32 bits")
        if self.dataset_index is not None and (type(self.dataset_index) is not int or self.dataset_index < 0):
            raise ValueError("Invalid dataset index")
        if self.enable_thinking and not self.has_thinking_end and self.candidate_answer is not None:
            raise ValueError("Unfinished thinking cannot provide a final candidate")

    @property
    def remaining_tokens(self):
        return self.total_budget - self.spent_tokens

    @property
    def state_id(self):
        data = asdict(self)
        data.pop("generation_latency_seconds")
        return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def to_dict(self):
        return {**asdict(self), "state_id": self.state_id}

    def save(self, path):
        # Exclusive creation preserves the source state for counterfactual reuse.
        with Path(path).open("x", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        state_id = data.pop("state_id")
        data["prompt_token_ids"] = tuple(data["prompt_token_ids"])
        data["prefix_token_ids"] = tuple(data["prefix_token_ids"])
        state = cls(**data)
        if state.state_id != state_id:
            raise ValueError("State checksum mismatch")
        return state
