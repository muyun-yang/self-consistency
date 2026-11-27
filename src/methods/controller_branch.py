"""Chen-format Branch rollout, plus the explicitly named historical step API."""

from src.methods.action_utils import validate_seed
from src.methods.branch import run_branch
from src.methods.state import ReasoningState


def _has_sequence(tokens, pattern):
    return bool(pattern) and any(
        list(tokens[i:i + len(pattern)]) == list(pattern)
        for i in range(len(tokens) - len(pattern) + 1)
    )


def _internal_state(state, backend, *, seed, temperature, top_p, top_k):
    """Map exact IDs without decoding/rebuilding the prompt or reading gold.

    The minimal shared state has no model provenance. Its tokenizer/model identity
    must be guaranteed by the controller. Optional provenance fields are checked.
    """
    for field in ("state_id", "problem_id", "prompt_ids", "prefix_ids",
                  "total_budget", "spent_tokens"):
        if field not in state:
            raise ValueError(f"Missing shared-state field: {field}")
    if not isinstance(state["state_id"], str) or not state["state_id"]:
        raise ValueError("state_id must be a nonempty string")
    if not isinstance(state["prompt_ids"], (list, tuple)) or not isinstance(state["prefix_ids"], (list, tuple)):
        raise ValueError("prompt_ids and prefix_ids must be token ID sequences")
    fingerprint = backend.tokenizer_fingerprint()
    revision = backend.model_revision()
    signature = backend.generation_signature()
    for field, actual in (("model_name", backend.model_name), ("model_revision", revision),
                          ("tokenizer_fingerprint", fingerprint), ("generation_signature", signature)):
        if field in state and state[field] != actual:
            raise ValueError(f"Shared state {field} does not match backend")
    thinking = state.get("enable_thinking", backend.enable_thinking)
    if type(thinking) is not bool or thinking != backend.enable_thinking:
        raise ValueError("Shared thinking mode must match backend")
    # Test the exact stored sequence; never decode it and then tokenize again.
    prefix = tuple(state["prefix_ids"])
    end = backend.tokenizer.encode("</think>", add_special_tokens=False) if thinking else []
    eos = backend.model.generation_config.eos_token_id
    if eos is None:
        eos = backend.tokenizer.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    ended = any(token in eos for token in prefix)
    return ReasoningState(
        problem_id=str(state["problem_id"]), question=state.get("question", ""),
        model_name=backend.model_name, model_revision=revision,
        tokenizer_fingerprint=fingerprint, generation_signature=signature,
        prompt_token_ids=tuple(state["prompt_ids"]), prefix_token_ids=prefix,
        total_budget=state["total_budget"], spent_tokens=state["spent_tokens"],
        enable_thinking=thinking, temperature=temperature, top_p=top_p, top_k=top_k,
        seed=seed, finish_reason="eos" if ended else ("length" if prefix else "initial"),
        has_thinking_end=not thinking or _has_sequence(prefix, end),
    )


def branch_step_action(
    state, backend, *, action_budget, seed=43, num_branches=2,
    temperature=0.7, top_p=0.9, top_k=20,
):
    """Return one outcome; Chen's wrapper owns state selection and later actions.

    action_budget is the aggregate cap across branches, not a per-branch cap.
    All generated tokens are charged, including discarded branches and EOS.
    No tokens are inserted, no finisher is called, and gold is never read.
    done means the whole problem terminates (answer found or global budget spent).
    """
    validate_seed(seed)
    if type(action_budget) is not int or action_budget < 1:
        raise ValueError("action_budget must be a positive integer")
    if type(num_branches) is not int or num_branches < 2:
        raise ValueError("Branch requires at least two continuations")
    source = _internal_state(state, backend, seed=seed, temperature=temperature,
                             top_p=top_p, top_k=top_k)
    budget = min(action_budget, source.remaining_tokens)
    outcome = {
        "state_id": state["state_id"], "action": "branch", "status": "ok",
        "done": False, "final_answer": None, "finish_reason": None,
        "delta_generated_tokens": 0, "delta_inserted_tokens": 0,
        "delta_charged_tokens": 0, "total_charged_tokens": source.spent_tokens,
        "traces": [],
        "problem_id": state["problem_id"], "latency_sec": 0.0,
        "seed": seed, "num_branches": num_branches,
        "requested_action_budget": action_budget, "allocated_action_budget": budget,
        "selected_branch_index": None,
    }
    if source.remaining_tokens == 0 or source.finish_reason == "eos" or budget < num_branches:
        outcome.update(
            status="infeasible", done=source.remaining_tokens == 0,
            finish_reason=("budget_exhausted" if source.remaining_tokens == 0 else
                           "prefix_ended" if source.finish_reason == "eos" else
                           "insufficient_branch_budget"),
        )
        return outcome

    result = run_branch(source, backend, num_branches=num_branches, action_budget=budget, seed=seed)
    charged = result["action_generated_tokens"]
    answer = result["voted_answer"]
    exhausted = result["remaining_tokens"] == 0
    for i in range(num_branches):
        count = result["generated_tokens"][i]
        outcome["traces"].append({
            "branch_index": i,
            "generated_ids": list(result["generated_token_ids"][i]),
            "prefix_ids": list(result["response_token_ids"][i]),
            "raw_response": result["raw_responses"][i],
            "candidate_answer": result["answers"][i],
            "finish_reason": result["finish_reasons"][i],
            "has_thinking_end": result["has_thinking_end"][i],
            "delta_generated_tokens": count, "delta_inserted_tokens": 0,
            "delta_charged_tokens": count,
        })
    outcome.update(
        done=answer is not None or exhausted, final_answer=answer,
        finish_reason="answer_found" if answer is not None else
                      "budget_exhausted" if exhausted else "action_step_complete",
        delta_generated_tokens=charged, delta_charged_tokens=charged,
        total_charged_tokens=source.spent_tokens + charged,
        latency_sec=result["latency"], selected_branch_index=result["selected_branch_index"],
    )
    return outcome


def branch_action(state, backend, *, shared_policy, action_budget, seed=43,
                  num_branches=2, selector_budget=256, selector_max_new_tokens=32,
                  min_shared_policy_tokens=1, temperature=0.6, top_p=0.95, top_k=20):
    """Natural branches -> same-model selection -> injected common completion.

    This public action returns the shared policy's final outcome with aggregate
    accounting. Use branch_step_action explicitly for the historical vote-only
    diagnostic. No shared-policy prompt is implemented here.
    """
    from src.methods.branch_rollout import run_branch_rollout
    return run_branch_rollout(
        state, backend, shared_policy=shared_policy, action_budget=action_budget,
        seed=seed, num_branches=num_branches, selector_budget=selector_budget,
        selector_max_new_tokens=selector_max_new_tokens,
        min_shared_policy_tokens=min_shared_policy_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k,
    )


def run_action(backend, state, *, action="branch", protocol, shared_policy, seed=43):
    """Team-style adapter; Chen supplies/binds the common prompt in shared_policy."""
    from collections.abc import Mapping
    if action != "branch":
        raise ValueError("This module implements only the branch action")
    if not isinstance(protocol, Mapping) or "delta" not in protocol:
        raise ValueError("protocol must provide delta (total native-stage budget)")
    return branch_action(
        state, backend, shared_policy=shared_policy, action_budget=protocol["delta"], seed=seed,
        num_branches=protocol.get("num_branches", 2),
        selector_budget=protocol.get("selector_budget", 256),
        selector_max_new_tokens=protocol.get("selector_max_new_tokens", 32),
        min_shared_policy_tokens=protocol.get("min_shared_policy_tokens", 1),
        temperature=protocol.get("temperature", 0.6), top_p=protocol.get("top_p", 0.95),
        top_k=protocol.get("top_k", 20),
    )
