"""Preserve complete final answers and score mathematical equivalence."""

import re

from math_verify import LatexExtractionConfig, parse, verify
from src.evaluation.normalization import normalize_math_answer

EVALUATION_VERSION = "math500-v5-wrapped-labels"

# "Final answer:" labels, including the wrapped forms larger thinking models
# (e.g. Qwen3-14B) write: markdown emphasis (**Final answer:** x,
# **Final Answer**: x) or a LaTeX text command (\text{Final answer: } x).
# Plain labels match exactly as in v4; for wrapped labels only the wrapper's
# closer is skipped, and the answer is never rewritten or reduced to a number.
_FINAL_ANSWER_LABEL = re.compile(
    r"(?P<lead>\*\*|__)?(?P<cmd>\\(?:text|textbf|textit|mathrm|mathbf)\{[ \t]*)?"
    r"final answer[ \t]*(?P<pre>\*\*|__)?[ \t]*[:=][ \t]*(?P<rest>[^\n]+)",
    re.I,
)


def _text_label(answer):
    """Recognize a small, explicit set of final-answer label formats.

    This never searches for a gold substring. Negations, alternatives and
    arbitrary explanatory sentences are deliberately outside these templates.
    """
    text = answer.strip().removesuffix(".").strip()
    for opening, closing in (("$", "$"), (r"\(", r"\)"), (r"\boxed{", "}")):
        if text.startswith(opening) and text.endswith(closing):
            text = text[len(opening):-len(closing)].strip()
    explicit = re.fullmatch(r"\\(?:text|mathrm)\{([A-Za-z]+(?:[ -][A-Za-z]+)*)\}", text)
    if explicit:
        return " ".join(explicit.group(1).casefold().split())
    name = r"([A-Za-z]{2,}(?:[ -][A-Za-z]{2,})*)"
    templates = (
        rf"(?:the answer is|the answer is:|answer:)\s+{name}",
        rf"{name}\s+is the answer",
        rf"{name}\s+has the (?:greatest|highest) average speed",
    )
    for template in templates:
        match = re.fullmatch(template, text, flags=re.I)
        if match:
            label = match.group(1)
            if not re.search(r"\b(?:not|no|or|and|maybe|perhaps)\b", label, re.I):
                return " ".join(label.casefold().split())
    # Bare proper names only: lowercase algebra such as xy keeps its math meaning.
    if re.fullmatch(r"[A-Z][a-z]+(?:[ -][A-Z][a-z]+)*", text):
        if not re.search(r"\b(?:Not|No|Maybe|Perhaps)\b", text):
            return text.casefold()
    return None


def _clean_answer(answer):
    answer = answer.strip()
    if not answer or "<answer>" in answer.lower() or answer in {"$", "$$", "\\"}:
        return None
    return answer


def _unwrap_label_answer(match):
    """Answer text after a final-answer label, minus the closers of a wrapped label."""
    answer = match.group("rest")
    if match.group("lead") or match.group("pre"):
        # **Final answer:** x  |  **Final Answer**: x  |  **Final answer: x**
        answer = re.sub(r"^(?:\*\*|__)[ \t]*", "", answer)
        answer = re.sub(r"[ \t]*(?:\*\*|__)[ \t]*$", "", answer)
    if match.group("cmd"):
        # \text{Final answer: } x, also inside $...$, $$...$$, \(...\) or \[...\]
        answer = re.sub(r"^\}[ \t]*", "", answer)
        answer = re.sub(r"[ \t]*(?:\$\$?|\\\]|\\\))[ \t]*$", "", answer)
    return answer


def extract_math_answer(text):
    """Extract the last boxed/final answer without reducing it to a number."""
    # Restrict extraction to the response, excluding any Qwen thinking block.
    text = text.rsplit("</think>", 1)[-1]
    candidates = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            char = text[index]
            # Escaped braces represent literal set delimiters.
            if char in "{}" and (index == 0 or text[index - 1] != "\\"):
                depth += 1 if char == "{" else -1
            if depth == 0:
                candidates.append((match.start(), text[start:index]))
                break

    for match in _FINAL_ANSWER_LABEL.finditer(text):
        candidate = re.sub(
            r"^(?:final answer[ \t]*[:=][ \t]*)+", "", _unwrap_label_answer(match), flags=re.I
        )
        # A boxed answer on this line is already captured in full above.
        if "\\boxed" not in candidate:
            candidates.append((match.start(), candidate))

    if not candidates:
        return None
    return _clean_answer(max(candidates, key=lambda candidate: candidate[0])[1])


def _parse_answer(answer, question=""):
    # Both arguments are isolated answers, so wrap bare LaTeX in a math
    # environment. Never parse arbitrary reasoning for a convenient number.
    # Sentence punctuation is not part of the mathematical expression.
    answer = normalize_math_answer(answer, question=question)
    label = _text_label(answer)
    if label is not None:
        answer = rf"\text{{{label}}}"
    if not answer.startswith(("$", r"\(", r"\[", r"\boxed")):
        answer = f"${answer}$"
    return parse(
        answer,
        extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def math_answers_equivalent(gold, predicted, question=""):
    """Verify gold first; missing or unparseable answers are incorrect."""
    if gold is None or predicted is None:
        return False
    gold_label = _text_label(gold)
    if gold_label is not None:
        predicted_label = _text_label(predicted)
        bare = predicted.strip().removesuffix(".").strip()
        if predicted_label is None and re.fullmatch(r"[A-Za-z]+", bare):
            predicted_label = bare.casefold()
        return gold_label == predicted_label
    parsed_gold = _parse_answer(gold, question=question) if question else _parse_answer(gold)
    parsed_prediction = _parse_answer(predicted, question=question) if question else _parse_answer(predicted)
    return bool(parsed_gold and parsed_prediction and verify(parsed_gold, parsed_prediction))


def math_majority_vote(answers, question=""):
    """Return the first answer in the uniquely largest mathematical group.

    Missing, empty, placeholder and unparseable answers do not vote. This is
    unique plurality, matching majority_vote's tie policy, not a >50% rule.
    Math-Verify grading is directional, so grouping requires verification in
    both directions against every group member. Groups are built in sample
    order; this conservative rule avoids merging via an asymmetric match or
    a chain of approximate matches. Each distinct answer is parsed once.
    """
    parsed_cache = {}
    groups = []
    for answer in answers:
        if answer is None:
            continue
        answer = _clean_answer(answer)
        if answer is None:
            continue
        if answer not in parsed_cache:
            parsed_cache[answer] = _parse_answer(answer, question=question) if question else _parse_answer(answer)
        parsed = parsed_cache[answer]
        if not parsed:
            continue

        for group in groups:
            if all(
                answer == member_answer
                or (verify(member_parsed, parsed) and verify(parsed, member_parsed))
                for member_answer, member_parsed in group
            ):
                group.append((answer, parsed))
                break
        else:
            groups.append([(answer, parsed)])

    if not groups:
        return None
    ranked = sorted(groups, key=len, reverse=True)
    if len(ranked) > 1 and len(ranked[0]) == len(ranked[1]):
        return None
    return ranked[0][0][0]
