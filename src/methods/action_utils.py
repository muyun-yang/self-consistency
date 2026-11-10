"""Shared feasibility and token accounting checks for continuation actions."""


def action_budget_for(state, action_budget=None):
    budget = state.remaining_tokens if action_budget is None else action_budget
    if type(budget) is not int or budget < 0 or budget > state.remaining_tokens:
        raise ValueError("Invalid continuation action budget")
    return budget


def continuation_feasibility(state, action_budget=None, min_tokens=1):
    budget = action_budget_for(state, action_budget)
    if state.finish_reason == "eos":
        return False, "state_already_ended"
    if budget < min_tokens:
        return False, "insufficient_remaining_budget"
    return True, None


def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("rollout seed must fit in 32 bits")


def validate_continuation_result(
    state, result, num_samples, per_sample_limit, prefix_token_ids=None, expected_input_tokens=None,
):
    prefix = state.prefix_token_ids if prefix_token_ids is None else prefix_token_ids
    for key in ("responses", "raw_responses", "generated_tokens", "generated_token_ids",
                "response_token_ids", "finish_reasons", "has_thinking_end"):
        if len(result[key]) != num_samples:
            raise ValueError(f"Backend returned the wrong number of {key}")
    for count, tokens, full in zip(
        result["generated_tokens"], result["generated_token_ids"], result["response_token_ids"]
    ):
        if type(count) is not int or not 0 < count == len(tokens) <= per_sample_limit:
            raise ValueError("Backend token counts exceed allocation or disagree with token IDs")
        if full != list(prefix) + tokens:
            raise ValueError("Continuation does not share the saved prefix")
    if any(reason not in ("eos", "length") for reason in result["finish_reasons"]):
        raise ValueError("Unsupported backend finish reason")
    input_length = len(state.prompt_token_ids) + len(prefix) if expected_input_tokens is None else expected_input_tokens
    if "input_tokens" in result and result["input_tokens"] != input_length:
        raise ValueError("Backend input length does not match the saved state")
