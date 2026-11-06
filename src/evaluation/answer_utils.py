import re
from collections import Counter


def normalize_answer(answer):
    if answer is None:
        return None

    answer = answer.strip()

    # reject placeholders
    if not answer or "<answer>" in answer.lower():
        return None

    # remove common prefixes like "x ="
    match = re.search(r"=\s*(-?\d+(?:\.\d+)?)$", answer)
    if match:
        return match.group(1)

    # exact numeric answer
    match = re.fullmatch(r"-?\d+(?:\.\d+)?", answer)
    if match:
        return match.group(0)

    # fallback: extract a single number from short answer text
    numbers = re.findall(r"-?\d+(?:\.\d+)?", answer)
    if len(numbers) == 1:
        return numbers[0]

    return None


def extract_answer(text: str):
    # 1. boxed answer
    match = re.search(r"\\boxed\{([^}]*)\}", text)
    if match:
        return normalize_answer(match.group(1))

    # 2. use LAST occurrence of "Final answer:"
    matches = re.findall(
        r"final answer\s*[:=]\s*([^\n]+)",
        text,
        re.IGNORECASE,
    )

    if matches:
        # search from the end
        for candidate in reversed(matches):
            answer = normalize_answer(candidate)
            if answer is not None:
                return answer

    # Do NOT fall back to arbitrary last number.
    # This avoids extracting random reasoning-step numbers.
    return None


def majority_vote(answers):
    valid_answers = [a for a in answers if a is not None]

    if not valid_answers:
        return None

    ranked = Counter(valid_answers).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]
