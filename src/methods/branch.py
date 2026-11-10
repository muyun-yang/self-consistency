"""Same-prefix stochastic branching with an explicit global token budget."""

from dataclasses import replace

from src.evaluation.math500 import extract_math_answer, math_majority_vote
from src.methods.action_utils import (
    action_budget_for, continuation_feasibility, validate_continuation_result, validate_seed,
)


def branch_feasibility(state, num_branches=2, action_budget=None):
    if type(num_branches) is not int or num_branches < 2:
        raise ValueError("Branch requires at least two continuations")
    return continuation_feasibility(state, action_budget, min_tokens=num_branches)


def run_branch(state, backend, num_branches=2, action_budget=None, seed=43):
    """Vote on full continuations; the action never receives a gold answer.

    The prefix was paid for once. Every new token on every branch is charged,
    including discarded branches and EOS. Input prefill is logged separately.
    A fixed equal per-branch cap leaves division remainders unused, and early
    EOS savings are not automatically redistributed.
    """
    feasible, reason = branch_feasibility(state, num_branches, action_budget)
    if not feasible:
        raise ValueError(f"Branch is infeasible: {reason}")
    validate_seed(seed)
    budget = action_budget_for(state, action_budget)
    per_branch = budget // num_branches
    result = backend.continue_from_state(
        state, num_samples=num_branches, max_new_tokens=per_branch, seed=seed,
    )
    validate_continuation_result(state, result, num_branches, per_branch)
    action_tokens = sum(result["generated_tokens"])
    answers = [
        extract_math_answer(response)
        if not state.enable_thinking or ended else None
        for response, ended in zip(result["responses"], result["has_thinking_end"])
    ]
    voted = math_majority_vote(answers, question=state.question)
    selected = answers.index(voted) if voted is not None else None
    next_state = None
    if selected is not None:
        next_state = replace(
            state, prefix_token_ids=tuple(result["response_token_ids"][selected]),
            spent_tokens=state.spent_tokens + action_tokens,
            seed=seed, finish_reason=result["finish_reasons"][selected],
            has_thinking_end=result["has_thinking_end"][selected], candidate_answer=voted,
            generation_latency_seconds=state.generation_latency_seconds + result["latency"],
            parent_state_id=state.state_id,
        )
    return {
        **result, "action": "branch", "source_state_id": state.state_id,
        "rollout_seed": seed, "num_branches": num_branches,
        "num_continuations": num_branches,
        "answers": answers, "voted_answer": voted, "voting_method": "math_majority_vote",
        "selected_branch_index": selected, "next_state": next_state,
        "selected_continuation_index": selected,
        "allocated_action_budget": budget, "per_branch_token_limit": per_branch,
        "per_continuation_token_limit": per_branch,
        "unallocated_remainder": budget % num_branches,
        "unused_action_budget": budget - action_tokens,
        "action_generated_tokens": action_tokens,
        "tokens_before_action": state.spent_tokens,
        "total_generated_tokens": state.spent_tokens + action_tokens,
        "remaining_tokens": state.remaining_tokens - action_tokens,
        "total_generation_latency_seconds": state.generation_latency_seconds + result["latency"],
    }
