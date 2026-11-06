"""Conservative formatting normalization for isolated MATH answers.

No gold answers are used. Every rewrite matches the entire answer; expressions
with variables, operators, multiple quantities or unsupported units are retained.
"""

import re


_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_SCALAR = rf"{_NUMBER}(?:\s*/\s*{_NUMBER})?"
_KNOWN_UNIT = re.compile(
    r"(?:calories?|dollars?|USD|euros?|pounds?|inches|inch|feet|foot|yards?|miles?|"
    r"centimeters?|centimetres?|millimeters?|millimetres?|meters?|metres?|"
    r"kilometers?|kilometres?|grams?|kilograms?|"
    r"seconds?|minutes?|hours?|days?|degrees?|units?|"
    r"(?:square|cubic) (?:inches|inch|feet|foot|yards?|miles?|meters?|metres?|centimeters?))",
    re.I,
)


def _allowed_unit(unit, question):
    unit = " ".join(unit.casefold().split())
    if _KNOWN_UNIT.fullmatch(unit):
        return True
    # A noun explicitly requested by "how many" can be a counting label.
    # Do not infer units from arbitrary words or from one/two-letter variables.
    nouns = re.findall(r"\bhow many\s+([a-z][a-z-]{2,})\b", question, flags=re.I)
    return unit in {noun.casefold() for noun in nouns}


def _coordinate_math_spans(text):
    """Unwrap complete $...$ coordinate components, never extract a substring.

    For example (3, $\\frac{\\pi}{2}$) becomes (3, \\frac{\\pi}{2}).
    Leave money, unmatched delimiters and prose surrounding math untouched.
    """
    if not (text.startswith("(") and text.endswith(")")):
        return text
    stack = []
    parts = []
    start = 1
    pairs = {")": "(", "]": "[", "}": "{"}
    for i in range(1, len(text) - 1):
        char = text[i]
        if i and text[i - 1] == "\\":
            continue
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack.pop() != pairs[char]:
                return text
        elif char == "," and not stack:
            parts.append(text[start:i].strip())
            start = i + 1
    if stack or not parts:
        return text
    parts.append(text[start:-1].strip())
    normalized = []
    changed = False
    for part in parts:
        if not part:
            return text
        if "$" in part:
            if not (part.startswith("$") and part.endswith("$") and part.count("$") == 2):
                return text
            if "\\$" in part or not part[1:-1].strip():
                return text
            part = part[1:-1].strip()
            changed = True
        normalized.append(part)
    return "(" + ", ".join(normalized) + ")" if changed else text


def normalize_math_answer(answer, question=""):
    """Remove only recognized scalar formatting; retain unsupported expressions."""
    if answer is None:
        return None
    text = answer.strip().removesuffix(".").rstrip()
    if not text:
        return text

    # Unwrap a single complete math environment, not multiple math spans.
    if text.startswith("$$") and text.endswith("$$") and text.count("$") == 4:
        text = text[2:-2].strip()
    elif text.startswith("$") and text.endswith("$") and text.count("$") == 2:
        text = text[1:-1].strip()
    elif text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()
    elif text.startswith(r"\[") and text.endswith(r"\]"):
        text = text[2:-2].strip()

    text = _coordinate_math_spans(text)

    # A lone dollar prefix on an otherwise scalar answer denotes money.
    # "$114" must remain a valid vote against "78", rather than be ignored.
    currency = re.fullmatch(
        rf"(?:US\\?\$|\\?\$|USD\s+|£|€)\s*(?P<number>{_SCALAR})", text, flags=re.I,
    )
    if currency:
        return currency.group("number").replace(",", "")

    if re.fullmatch(_SCALAR, text):
        return text.replace(",", "")

    plain_unit = re.fullmatch(
        rf"(?P<number>{_SCALAR})\s+(?P<unit>[A-Za-z][A-Za-z -]*)", text,
    )
    latex_unit = re.fullmatch(
        rf"(?P<number>{_SCALAR})(?:\s|\\[,;! ])*"
        r"\\(?:text|mathrm)\{(?P<unit>[A-Za-z][A-Za-z -]*)\}", text,
    )
    match = plain_unit or latex_unit
    if match and _allowed_unit(match.group("unit"), question):
        return match.group("number").replace(",", "")
    return text
