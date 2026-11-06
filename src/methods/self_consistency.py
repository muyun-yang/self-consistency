from src.evaluation.answer_utils import extract_answer, majority_vote


def run_self_consistency(
    question,
    backend,
    num_samples=4,
    max_new_tokens=256,
    answer_extractor=extract_answer,
    answer_voter=majority_vote,
    vote_kwargs=None,
):
    result = backend.generate_samples(
        question=question,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
    )

    responses = result["responses"]

    answers = []
    for index, response in enumerate(responses):
        # Never treat a truncated thinking trace as a final answer.
        unfinished_thinking = (
            result.get("enable_thinking", False)
            and not result["has_thinking_end"][index]
        )
        answers.append(None if unfinished_thinking else answer_extractor(response))

    voted_answer = answer_voter(answers, **(vote_kwargs or {}))

    return {
        **result,
        "answers": answers,
        "voted_answer": voted_answer,
        "voting_method": answer_voter.__name__,
        "latency": result["latency"],
        "generated_tokens": result["generated_tokens"],
        "total_generated_tokens": sum(
            result["generated_tokens"]
        ),
    }
