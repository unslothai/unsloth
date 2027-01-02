# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Importable without torch, so the route validates with the same code the worker runs."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from functools import lru_cache
from itertools import islice, takewhile
from typing import Any, Callable, Iterable, Optional

try:  # `regex` matchers take a timeout; plain `re` is the fallback.
    import regex as _re
    _HAS_TIMEOUT = True
except ImportError:  # pragma: no cover - transformers always brings it
    import re as _re
    _HAS_TIMEOUT = False

REWARD_TYPES = ("exact_match", "numeric_match", "regex_match", "length_penalty", "xml_format")
ANSWER_REWARDS = frozenset({"exact_match", "numeric_match"})
DEFAULT_TOLERANCE = (
    1e-6  # Absolute tolerance for numeric_match; must match the request model's default.
)
EXTRACT_MODES = ("auto", "full", "xml_answer", "boxed", "hash", "last_line", "last_number")
LOSS_TYPES = ("grpo", "bnpo", "dr_grpo", "dapo")
MAX_REWARDS = 8
# A pathological user pattern gives up and scores 0 instead of hanging the run.
REGEX_TIMEOUT_SECONDS = 0.25
PROMPT_COLUMN_CANDIDATES = ("prompt", "question", "problem", "query", "input", "instruction")
ANSWER_COLUMN_CANDIDATES = ("answer", "solution", "final_answer", "target", "output", "label")
SINGLE_PROCESS_MODES = (None, "auto", "single")


class GRPOConfigError(ValueError):
    """A GRPO request the worker cannot run; the route turns it into a 400."""


class EmptyPromptError(GRPOConfigError):
    """One row without a prompt: it is left out, not a reason to refuse the dataset."""


def _reply_text(message: dict) -> str:
    """TRL may split off the reasoning; a reply cut inside it has no content."""
    content = message.get("content")
    text = _content_text(content)
    for key in ("reasoning_content", "thinking", "reasoning"):
        reasoning = message.get(key)
        if isinstance(reasoning, str) and reasoning.strip() and "</think>" not in text:
            return f"<think>{reasoning}" + (f"</think>{text}" if content else "")
    return text


def _completion_text(completion: Any) -> str:
    """TRL passes a message list for conversational prompts, else a string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return _reply_text(completion)
    if isinstance(completion, (list, tuple)):
        return "".join(_reply_text(m) if isinstance(m, dict) else str(m) for m in completion)
    return "" if completion is None else str(completion)


_THINK_TAGS = {
    "<|channel>thought\n": "<think>",
    "<|channel>": "<think>",
    "<channel|>": "</think>",
    "[THINK]": "<think>",
    "[/THINK]": "</think>",
    "<|content_thinking|>": "<think>",
    "<|content_text|>": "</think>",
}
_HEADER_TOKENS = ("<|start|>", "<|channel|>", "<|message|>")
_REASONING_TOKENS = {*_THINK_TAGS, "<think>", "</think>", *_HEADER_TOKENS}
# GPT-OSS answers in the channel "final", Muse Glimmer with "to=user".
_HEADER = _re.compile(
    r"(?:^|<\|start\|>|(?=<\|channel\|>))([^<]*(?:<\|channel\|>[^<]*)?)(<\|message\|>|$)"
)
_ANSWER_HEADER = _re.compile(r"[^<]*<\|channel\|>\s*final\b[^<]*|\w*\s*(?:to=user\s*)?")


def _with_think_tags(text: str, opened: bool = False) -> str:
    if any(token in text for token in _HEADER_TOKENS):
        parts = ["", "<|message|>", *_HEADER.split(text)]
        messages = [
            (_ANSWER_HEADER.fullmatch(header) is not None, body)
            for header, sent, body in zip(parts[::3], parts[1::3], parts[2::3])
            if sent and body.strip()
        ]
        thoughts = "\n".join(body for answers, body in messages if not answers)
        final = [body for answers, body in messages if answers]
        text = f"<think>{thoughts}" + (f"</think>{final[-1]}" if final else "")
    for mark, tag in _THINK_TAGS.items():
        text = text.replace(mark, tag)
    if opened:  # an empty reasoning still shows that the one from the prompt has ended
        return text
    if text.startswith("</think>"):
        text = text[len("</think>") :]
    return _re.sub(r"<think>\s*</think>\s*", "", text)


def _reasoning_reader(tokenizer: Any, opened: bool = False) -> Optional[Callable]:
    """TRL decodes without special tokens, which glues the reasoning of some models to their answer."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    added = getattr(tok, "added_tokens_decoder", None) or {}
    special = {i: str(token) for i, token in added.items() if getattr(token, "special", False)}
    if not opened and _REASONING_TOKENS.isdisjoint(special.values()):
        return None
    hidden = {i for i, token in special.items() if token not in _REASONING_TOKENS}
    hidden |= {i for i in getattr(tok, "all_special_ids", ()) if i not in special}

    last = [None, None]

    def read(completion_ids) -> list[str]:
        if last[0] is not completion_ids:  # every reward gets the same list: decode it once
            kept = [[i for i in ids if i not in hidden] for ids in completion_ids]
            texts = tok.batch_decode(kept, skip_special_tokens = False)
            last[:] = completion_ids, [_with_think_tags(text, opened) for text in texts]
        return last[1]

    return read


def _prompt_opens_reasoning(tokenizer: Any) -> bool:
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}], tokenize = False, add_generation_prompt = True
        )
        return _with_think_tags(prompt).rstrip().endswith("<think>")
    except Exception:
        return False


def _on_readable_replies(func: Callable, read: Callable, opened: bool) -> Callable:
    def reward(
        prompts = None,
        completions = None,
        completion_ids = None,
        **kwargs,
    ) -> list[float]:
        replies = list(completions or [])
        if completion_ids is not None and len(completion_ids) == len(replies):
            replies = [
                reply if isinstance(reply, (list, tuple)) and len(reply) > 1 else text
                for reply, text in zip(replies, read(completion_ids))
            ]
        if opened:
            texts = [_completion_text(reply) for reply in replies]
            replies = [t if "think>" in t else f"<think>{t}" for t in texts]
        return func(prompts = prompts, completions = replies, **kwargs)

    return reward


class _AutoReference(str):
    """An automatic `ground_truth` column: only a cell with one answer counts."""


class _AutoRule(_AutoReference):
    """An automatic `reward_spec` column: only a rule-based reward has a reference answer."""


class _AutoCompletion(str):
    """A prompt-completion pair supplies one reply, never a whole dialogue."""


def _single_answer(value: Any) -> Any:
    if isinstance(value, dict):
        # Arrow fills the fields a row does not have with null.
        fields = {key: field for key, field in value.items() if field is not None}
        value = fields["target"] if list(fields) == ["target"] else None
    if isinstance(value, (list, tuple)):
        value = value[0] if len(value) == 1 else None
    if not isinstance(value, (str, int, float)) or not str(value).strip():
        return None
    return None if _holds_json_dicts(value) else value


def _rule_answer(value: Any) -> Any:
    if isinstance(value, dict) and value.get("method") == "rule":
        return _single_answer(value.get("ground_truth"))
    return None


def _nested_answer(value: Any) -> Any:
    for key in ("ground_truth", "answer", "target") if isinstance(value, dict) else ():
        answer = value.get(key)
        if answer is not None and str(answer).strip():
            return _single_answer(answer)
    return None


def _holds_json_dicts(answer: Any) -> bool:
    """Code tasks store their test cases as JSON text, which no completion can match."""
    if not isinstance(answer, str) or not answer.lstrip().startswith(("{", "[")):
        return False
    try:
        cases = json.loads(answer)
    except (ValueError, RecursionError):
        return False
    return isinstance(cases, dict) or any(isinstance(case, dict) for case in cases)


def _answer_text(value: Any, column: Any = None) -> str:
    """The first non-blank answer, as SFT trains the first SQuAD answer."""
    if isinstance(column, _AutoCompletion) and isinstance(value, (list, tuple, dict)):
        return (_final_assistant(value) or "") if len(value) == 1 else ""
    if isinstance(column, _AutoReference):
        value = _rule_answer(value) if isinstance(column, _AutoRule) else _single_answer(value)
    if isinstance(value, dict) and value.get("content") is None:
        answer = value.get("value")
        if answer is None:
            answer = value.get("text")
        value = _nested_answer(value) if answer is None else answer
    if isinstance(value, (list, tuple)) and value and not isinstance(value[0], dict):
        value = next((v for v in value if v is not None and str(v).strip()), None)
    if value is None:
        return ""
    return str(value) if isinstance(value, (int, float)) else _completion_text(value)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(text)
            for part in content
            if isinstance(part, dict) and (text := part.get("text")) is not None
        )
    return "" if content is None else str(content)


def _boxed(text: str) -> Optional[str]:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    begin = i
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[begin:i]
        i += 1
    return None


def _tagged(text: str, tag: str) -> Optional[str]:
    open_tag, close_tag = f"<{tag}>", f"</{tag}>"
    end = text.rfind(close_tag)
    if end < 0:
        return None
    start = text.rfind(open_tag, 0, end)
    if start < 0:
        return None
    return text[start + len(open_tag) : end]


def _after_hash(text: str) -> Optional[str]:
    # GSM8K writes the final answer after "####".
    if "####" not in text:
        return None
    return text.rsplit("####", 1)[1]


def _last_line(text: str) -> Optional[str]:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else None


_NUMBER = _re.compile(r"-?(?:\d[\d,]*(?:\.(?:\d+|(?=[eE][-+]?\d)))?|\.\d+)(?:[eE][-+]?\d+)?")
# "-$5" is negative unless it joins two numbers ("$3-$5"); a spaced "- $5" is a bullet or subtraction.
_MINUS_BEFORE_CURRENCY = _re.compile(r"(?<![\w.,])-(?:\\?\$|[\u20ac\u00a3\u00a5])\s*$")
_LATEX_GROUP_COMMA = _re.compile(r"(?<=\d)(?:,\\!|\{,\})(?=\d{3}(?!\d))")
_UNICODE_GROUP_SPACE = r"[\u2009\u202f\u00a0]"
_GROUP_SPACE = rf"(?:\\,|{_UNICODE_GROUP_SPACE})"
_GROUP_SEPARATOR = _re.compile(_GROUP_SPACE)
_TEX_ARGUMENT_SPACE = _re.compile(
    r"((?:[_^]|\\sqrt(?:\s*\[[^\[\]]+\])?|\\[dt]?frac\s*(?:\{(?:[^{}]|\{[^{}]*\})*\}|[^\s{}]))"
    rf"\s*[+-]?\d+){_GROUP_SPACE}(?=\d)"
)
# Match the entire run so a malformed group cannot leave a valid-looking suffix.
_SPACED_INTEGER = _re.compile(
    rf"(?<![\d.])(?<!\d\\,)(?<!\d{_UNICODE_GROUP_SPACE})"
    rf"\d{{1,3}}(?:{_GROUP_SPACE}(\d{{3}}))+(?!\d|{_GROUP_SPACE}\d)"
)
_BASE_DIGITS = r"(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_BASE_INNER = rf"\s*[+−-]?{_BASE_DIGITS}\s*"
_BASE_ATOM = (
    rf"(?:{_BASE_DIGITS}|(?:\\left\s*)?\({_BASE_INNER}(?:\\right\s*)?\)|\{{{_BASE_INNER}\}})"
)
_BASE_SUFFIX = r"\s*_\s*(?:\{\s*(\d{1,2})\s*\}|(\d{1,2})(?!\w))"
_BASE_SUBSCRIPT = _re.compile(rf"(?<![\w.])({_BASE_ATOM}){_BASE_SUFFIX}")
_BOXED_BASE = _re.compile(rf"(\\boxed\{{\s*[+−-]?{_BASE_ATOM})\s*\}}({_BASE_SUFFIX})")
_EXPONENT = r"\s?(?:\^|\*\*)\s?(?:\{\s*[+-]?\d\s*\}|[+-]?\d)(?!\.?\d)"
_UNIT_POWER = rf"(?:\s?\${_EXPONENT}\s?\$|\s?\\\({_EXPONENT}\s?\\\)|{_EXPONENT})"
_UNIT_SPACE = r"(?:~|\\[,:;! ]|\\(?:q?quad|enspace|(?:neg)?(?:thin|med|thick)space)\b)"
_AFTER_QUANTITY = rf"(?:(?<=[\d}}π)$])|(?<=(?<![A-Za-z])pi))(?:\s|{_UNIT_SPACE})+"
_UNIT = (
    r"(?:[cdkmnµμ]m|in|inch(?:es)?|ft|foot|feet|yd|yards?|mi|miles?|units?"
    r"|(?:centi|milli|micro|nano|kilo|deci)?met(?:er|re)s?|seconds?"
    rf"|sec(?=(?:\s*\}})?{_UNIT_POWER}(?:[\s}}$.,;:!?)]|\\[)\]])*$))"
)
_UNIT_WRAPPER = r"\\(?:text(?:rm|bf|it)?|[mh]box|mathrm)"
_UNIT_SYMBOL = r"(?:kg|g|[cdkmnµμ]?m|[sNJW]|ft|in)"
_UNIT_FACTOR = (
    rf"(?:{_UNIT_SYMBOL}|{_UNIT_WRAPPER}\s*\{{\s*{_UNIT_SYMBOL}(?:{_UNIT_POWER})?\s*\}})"
    rf"(?:{_UNIT_POWER})?"
)
_UNIT_PAIR = rf"{_UNIT_FACTOR}\s*[/·*]\s*{_UNIT_FACTOR}(?![A-Za-z])"
_UNIT_RATIO = rf"\\[dt]?frac\s*\{{\s*{_UNIT_FACTOR}\s*\}}\s*\{{\s*{_UNIT_FACTOR}\s*\}}"
_UNIT_EXPONENT = _re.compile(
    rf"(?:{_AFTER_QUANTITY}|(?<=[\d}}π$])|(?<=\\\())(?:{_UNIT_PAIR}|{_UNIT_RATIO})"
    rf"|{_UNIT_WRAPPER}\s*\{{\s*(?:sq\.\s*|[a-z]+/)?(?:{_UNIT}|[ms])\.?"
    rf"(?:\s*\}}{_UNIT_POWER}|{_UNIT_POWER}\s*\}})"
    rf"|(?:(?<![A-Za-z\\]){_UNIT}"
    rf"|{_AFTER_QUANTITY}[ms]"
    rf"|(?<![A-Za-z])(?:kg|g|[ckm]?m|N|J|W)[/·*][ms]){_UNIT_POWER}"
)
_UNIT_SPAN = _re.compile(
    _AFTER_QUANTITY + r"(?:\$\$([^$\n]+)\$\$|\$([^$\n]+)\$|\\\(([^()\n]+)\\\)|\\\[([^\[\]\n]+)\\\])"
)


def _strip_unit_span(match) -> str:
    inner = match[match.lastindex]
    if "^" not in inner and "**" not in inner:
        return match[0]
    unit = inner.strip()
    start = match.start(match.lastindex) + len(inner) - len(inner.lstrip())
    power = _UNIT_EXPONENT.match(match.string, start)
    if (power and power[0] == unit) or _re.fullmatch(rf"[ms]{_EXPONENT}", unit):
        return " "
    return match[0]


def _without_unit_exponents(text: str) -> str:
    if "^" not in text and "**" not in text:
        return text
    plain = _UNIT_SPAN.sub(_strip_unit_span, text) if "$" in text or "\\" in text else text
    plain = _UNIT_EXPONENT.sub(lambda m: " " if "^" in m[0] or "**" in m[0] else m[0], plain)
    return plain if _re.search(r"[\dπ]|\bpi\b", plain) else text


def _last_number_text(text: str) -> Optional[str]:
    found = _NUMBER.findall(_without_unit_exponents(text or ""))
    return found[-1] if found else None


def extract_answer(text: Any, mode: str = "auto") -> str:
    text = _completion_text(text)
    if mode == "full":
        return text.strip()
    if mode == "xml_answer":
        found = _tagged(text, "answer")
    elif mode == "boxed":
        found = _boxed(text)
    elif mode == "hash":
        found = _after_hash(text)
    elif mode == "last_line":
        found = _last_line(text)
    elif mode == "last_number":
        found = _last_number_text(text)
    else:
        # The prompt may open <think>; drafts in the reasoning never override the final response.
        text = text.rpartition("</think>")[2]
        if "<think>" in text:
            return ""
        found = _tagged(text, "answer")
        if found is None:
            found = _boxed(text)
        if found is None:
            found = _after_hash(text)
        if found is None:
            found = text
    return (found if found is not None else "").strip()


def _normalize_text(value: str, case_sensitive: bool) -> str:
    value = " ".join(value.split()).strip().rstrip(".")
    if value.startswith("$") and value.endswith("$") and len(value) > 1:
        value = value.strip("$").strip()
    return value if case_sensitive else value.casefold()


# A fraction is one number: grade it by its value, not its denominator.
_INTEGER = r"[+-]?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)"
_FRAC_SHORTHAND = _re.compile(
    rf"(\\[dt]?frac)\s*(?:\{{\s*({_INTEGER})\s*\}}|(\d))"
    rf"\s*(?:\{{\s*({_INTEGER})\s*\}}|(\d)(?![.,]?\d))"
)
_TEX_SPACE = r"(?:\s|~|\\[,:;! ])*"
# A number may touch these: \approx3 \times 10^8.
_TEX_RELATION = _re.compile(
    r"\\(?:approx|sim|simeq|cong|equiv|propto|asymp|pm|mp|ll|gg|neq?|[gl]eq?(?:slant)?"
    r"|gtrsim|lesssim|to|Rightarrow|implies|q?quad)(?![A-Za-z])"
)
_FRACTION = _re.compile(
    rf"(?:(?:(?<![\w.,/^+-])|{_TEX_RELATION.pattern})(?P<whole>{_INTEGER})"
    r"(?:[^\S\r\n]|~|\\[,:;! ])*)?"
    rf"(?:(?:(?<![\w.,])|(?<=\\,))({_INTEGER})\s*/\s*({_INTEGER})"
    rf"|([+-]?)\\[dt]?frac\s*\{{\s*({_INTEGER})\s*\}}\s*\{{\s*({_INTEGER})\s*\}})"
)
_POWER_OF_TEN = _re.compile(
    r"(?:(?<![\w.,/^+-])|(?<=\\[,:;!])(?<![\w)}\]]\\[,:;!]))"
    rf"(?:(?P<mantissa>{_FRACTION.pattern}|[+-]?(?:\d+(?:,\d+)*(?:\.\d+)?|\.\d+))"
    rf"{_TEX_SPACE}(?:\\times|\\cdot|\{{\\(?:times|cdot)\}}|[×·⋅*xX]){_TEX_SPACE}|(?P<sign>[+-]?))"
    r"(?:10|(?<!\})\{\s*10\s*\})(?:\s*\^\s*|\*\*(?=[+\d-])|\s\*\*\s)"
    r"(?:\{\s*(?P<braced>[+-]?\d+)\s*\}|(?P<bare>[+-]?\d+))"
)


def _expression_pattern(*, mixed = False):
    opening = r"(?:[({\[|]|\\(?:\{|lbrack|lbrace|l?[vV]ert))" if mixed else r"[({]"
    closing = r"|(?<!(?<!\w)\[[A-Za-z])\]|(?<=\S)\||\\(?:rbrack|rbrace|r?[vV]ert)" if mixed else ""
    negated_group = rf"|-(?={_TEX_SPACE}(?:\\left)?{opening})" if mixed else ""
    radicals = "√∛∜" if mixed else ""
    index = r"\s*(?:_\s*(?:\w+|\{[^{}]+\})|\[[^\[\]]+\])" if mixed else r"_(?:\w+|\{\w+\})|\[\w+\]"
    # A sign after a line break, an option label "(C)" or "\text{is }" belongs to the number.
    return _re.compile(
        r"(?:(?:\d|(?<!(?<!\w)\([A-Za-z])\)|(?<![A-Za-z:]{2}\s)(?<!(?<!\w)\([A-Z]\))\}"
        rf"{closing})"
        r"(?:[^\S\n]*[-+*xX]|\*\*(?=[({+-]|\Z)|[^\S\n]+\*\*[^\S\n])"
        rf"|[/^×·⋅÷{radicals}]{negated_group}"
        r"|\\(?:times|cdot|div)\}?|\\[cdt]?frac|\}\s*\{|\{,\}"
        rf"|(?<![A-Za-z])(?:log|ln|lg|sqrt)(?:{index})?)"
        rf"{_TEX_SPACE}(?:(?:\\left)?{opening}{_TEX_SPACE})*[+-]?$"
    )


_INSIDE_EXPRESSION = _expression_pattern()
_MIXED_EXPRESSION = _expression_pattern(mixed = True)


def _inside_expression(
    text: str,
    start: int,
    pattern = _INSIDE_EXPRESSION,
) -> bool:
    digits = start + (text[start] in "+-")
    return pattern.search(text, 0, digits) is not None


def _fraction_value(match) -> tuple[int, Optional[Fraction]]:
    whole, top, bottom, sign, latex_top, latex_bottom = match.groups()
    start = match.start(2 if top is not None else 4)
    top, bottom = top or latex_top, bottom or latex_bottom
    try:
        value = Fraction(int(top.replace(",", "")), int(bottom.replace(",", "")))
    except (ValueError, ZeroDivisionError):
        return start, None
    if (
        whole
        and not sign
        and top[0] not in "+-"
        and bottom[0] not in "+-"
        and 0 < value < 1
        and not _inside_expression(match.string, match.start("whole"), _MIXED_EXPRESSION)
    ):
        value += abs(int(whole.replace(",", "")))
        start, sign = match.start("whole"), whole[0]
    return start, -value if sign == "-" else value


def _power_of_ten_value(match) -> tuple[int, Optional[float]]:
    start = match.start()
    exponent = match["braced"] or match["bare"]
    fraction = match["mantissa"] and _FRACTION.fullmatch(match.string, *match.span("mantissa"))
    try:
        if not fraction:
            mantissa = match["mantissa"] or f"{match['sign']}1"
            return start, float(f"{mantissa.replace(',', '')}e{exponent}")
        start, value = _fraction_value(fraction)
        if value is None:
            return start, None
        power = int(exponent)
        # int() reads at most 4300 digits, so |power| > 5000 is out of float range for any mantissa.
        if abs(power) > 5000:
            return start, 0.0 if power < 0 or not value else None
        return start, float(value * Fraction(10) ** power)
    except (ValueError, OverflowError):
        return start, None


def _join_digit_groups(text: str) -> str:
    text = _LATEX_GROUP_COMMA.sub(",", text)
    if not _GROUP_SEPARATOR.search(text):
        return text
    if "^" in text or "_" in text or r"\sqrt" in text or "frac" in text:
        text = _TEX_ARGUMENT_SPACE.sub(r"\1 ", text)
    mixed = set()
    if "/" in text:
        for fraction in _FRACTION.finditer(text):
            if not fraction["whole"] or not fraction[2]:
                continue
            if fraction[3][0] in "+-" or _SPACED_INTEGER.match(text, fraction.start(3)):
                continue
            try:
                if 0 < int(fraction[2].replace(",", "")) < int(fraction[3].replace(",", "")):
                    mixed.add(fraction.start(2))
            except ValueError:
                mixed.add(fraction.start(2))
    return _SPACED_INTEGER.sub(
        lambda m: m[0] if m.start(1) in mixed else _GROUP_SEPARATOR.sub(",", m[0]), text
    )


def _plain_math(text: str) -> str:
    text = _without_unit_exponents(text.replace("\N{MINUS SIGN}", "-"))
    text = _join_digit_groups(text)
    if "_" in text:
        text = _BASE_SUBSCRIPT.sub(r"\1", text)
    return _FRAC_SHORTHAND.sub(
        lambda frac: f"{frac[1]}{{{frac[2] or frac[3]}}}{{{frac[4] or frac[5]}}}", text
    )


def _plain_math_and_number_end(text: str) -> tuple[str, Optional[int]]:
    text = _plain_math(text)
    text = _TEX_RELATION.sub(lambda relation: "=" * len(relation.group()), text)
    number_end = None
    for last in _NUMBER.finditer(text):
        number_end = last.start() + len(last.group().rstrip(","))
    return text, number_end


def _trailing_power_of_ten(text: str) -> Optional[tuple[int, Optional[float]]]:
    text, number_end = _plain_math_and_number_end(text)
    for match in _POWER_OF_TEN.finditer(text):
        if match.end("braced" if match["braced"] else "bare") == number_end:
            start, value = _power_of_ten_value(match)
            if start != match.start() and not _POWER_OF_TEN.match(text, start):
                return None
            return None if _inside_expression(text, start) else (start, value)
    return None


def _trailing_fraction(text: str, number_end: int) -> Optional[tuple[int, Optional[float]]]:
    for match in _FRACTION.finditer(text):
        if match.end(match.lastindex) != number_end:
            continue
        try:
            start, value = _fraction_value(match)
            return start, None if value is None else float(value)
        except (ValueError, OverflowError):
            return match.start(), None
    return None


_DECIMAL = r"(?:\d+(?:\.\d+)?|\.\d+)"
# A coefficient may touch Euler's number (11e/24), but 2e-3 is scientific notation.
_EULER = _re.compile(r"(?<![\w.\\])e\b|(?<=\d)e\b(?![+-]\d)")
# "3 e -3" and "-√2 e √2" can be two answers: "e" is "and" in Portuguese and Italian.
_EULER_OR_AND = _re.compile(r"(?:[\d)}π]|pi)\s+e\s+(?:[-+]\S|\\(?:sqrt|pi)|sqrt|pi|[√π(])")
_ROOT_TOKEN = _re.compile(
    rf"\s*(?:(?P<number>{_DECIMAL})|(?P<root>\\sqrt(?:\s*\[\s*\d+\s*\])?|sqrt|√)|(?P<pi>\\pi|pi|π)|(?P<pair>\\[dt]?(?:frac|binom))"
    rf"|(?P<euler>{_EULER.pattern})"
    r"|(?P<ln>\\?ln(?![a-zA-Z])|\\(?:text|mathrm|operatorname)\{\s*ln\s*\})"
    r"|(?P<times>[×*·]|\\times|\\cdot)|(?:\\left\s*|\\right\s*)?(?P<mark>[-+/^(){}]))\s*"
)


def _binomial(n: float, k: float) -> float:
    # A completion chooses these numbers: math.comb of huge ones would never return.
    if not (0 <= n <= 10000 and 0 <= k <= 10000 and n == int(n) and k == int(k)):
        raise ValueError("not a number")
    value = math.comb(int(n), int(k))
    if value.bit_length() > 1000:
        raise ValueError("not a number")
    return float(value)


# A completion chooses the numbers: exact arithmetic on longer ones takes seconds.
_MAX_BITS = 32768


def _bits(value: Fraction) -> int:
    return max(value.numerator.bit_length(), value.denominator.bit_length())


def _exact_power(base, exponent):
    if isinstance(base, float) or isinstance(exponent, float) or exponent.denominator != 1:
        if base < 0:
            raise ArithmeticError("not a real number")
        value = float(base) ** float(exponent)
        # A tiny power underflows, it is not 0.
        if base and not value:
            raise OverflowError("not a number")
        return value
    if abs(exponent) * _bits(base) > _MAX_BITS:
        raise OverflowError("not a number")
    return base ** int(exponent)


class _RootExpression:
    """Reads a whole answer such as 2√2 + 4 or \\binom{16}{10}. ValueError for anything else in it."""

    def __init__(self, text: str):
        self.tokens, end = [], 0
        while end < len(text):
            match = _ROOT_TOKEN.match(text, end)
            if not match:
                raise ValueError("not a number")
            kind = match.lastgroup
            self.tokens.append((match[kind] if kind == "mark" else kind, match[kind]))
            end = match.end()
        self.tokens.append((None, ""))
        self.at = self.depth = 0
        self.has_euler = ("euler", "e") in self.tokens
        inexact = ("root", "pi", "euler", "ln")
        self.exact = not any(
            kind in inexact or text.endswith("binom") for kind, text in self.tokens
        )
        self.strict_limits = self.has_euler or "ln" in text

    def take(self, *kinds):
        kind = self.tokens[self.at][0]
        if kind is None or kind not in kinds:
            return None
        self.at += 1
        return kind

    def need(self, kind: str):
        if not self.take(kind):
            raise ValueError("not a number")

    def limited(self, value):
        if self.exact and not (
            math.isfinite(value) if isinstance(value, float) else _bits(value) <= _MAX_BITS
        ):
            raise OverflowError("not a number")
        return value

    def value(self) -> float:
        value = self.sum()
        if self.tokens[self.at][0] is not None:
            raise ValueError("not a number")
        return value

    def sum(self) -> float:
        self.depth += 1
        if self.depth > 8:
            raise (OverflowError if self.strict_limits else ValueError)("not a number")
        value = self.signed_term()
        while sign := self.take("+", "-"):
            value = self.limited(value + (self.term() if sign == "+" else -self.term()))
        self.depth -= 1
        return value

    def signed_term(self) -> float:
        return -self.term() if self.take("+", "-") == "-" else self.term()

    def term(self) -> float:
        value = self.product(False)
        while operator := self.take("times", "/"):
            sign = -1 if self.take("+", "-") == "-" else 1
            factor = sign * self.product(operator == "/")
            value = self.limited(value * factor if operator == "times" else value / factor)
        return value

    def product(self, divisor: bool) -> float:
        """Factors without a sign between them: √3/2π is √3/(2π)."""
        value = self.power()
        while (kind := self.tokens[self.at][0]) in ("root", "pi", "euler", "ln", "("):
            # Two readings: 1/2(√5 + 1). Repeated value: 2√3 (3.46), unlike 1000(1.05)^3.
            if kind == "(" and (
                divisor
                or (self.tokens[self.at + 2][0] == ")" and self.tokens[self.at + 3][0] != "^")
            ):
                raise ValueError("not a number")
            value = self.limited(value * self.power())
        return value

    def power(self) -> float:
        value = self.factor()
        if self.take("^"):
            braced = self.take("{", "(")
            if braced and (value > 0 or self.exact):
                exponent = self.group("}" if braced == "{" else ")")
            elif self.exact:
                exponent = (-1 if self.take("+", "-") == "-" else 1) * self.power()
            else:
                sign = -1 if self.take("-") else 1
                self.need("number")
                exponent = sign * int(self.tokens[self.at - 1][1])
                if braced:
                    self.need("}" if braced == "{" else ")")
            if self.exact:
                return _exact_power(value, exponent)
            powered = math.exp(exponent) if value == math.e else value**exponent
            # e^{-9999} underflows, it is not 0.
            return math.nan if self.has_euler and value and not powered else powered
        return value

    def group(self, close: str) -> float:
        value = self.sum()
        self.need(close)
        return value

    def factor(self) -> float:
        kind, text = self.tokens[self.at]
        self.at += 1
        if kind == "number":
            return Fraction(text) if self.exact else float(text)
        if kind == "euler":
            return math.e
        if kind == "pi":
            return math.pi
        if kind == "ln":
            # The scope of ln 2π is not guessed.
            operand = self.tokens[self.at][0]
            if operand not in ("(", "{", "number", "root", "pi", "euler", "pair"):
                raise ValueError("not a number")
            inside = self.factor()
            following = self.tokens[self.at][0]
            if operand not in ("(", "{") and following not in (None, ")", "}", "+", "-", "times"):
                raise ValueError("not a number")
            if inside <= 0:
                raise OverflowError("not a real logarithm")
            return math.log(inside)
        if kind in ("(", "{"):
            return self.group(")" if kind == "(" else "}")
        if kind == "pair":
            self.need("{")
            top = self.group("}")
            self.need("{")
            bottom = self.group("}")
            return self.limited(top / bottom) if text.endswith("frac") else _binomial(top, bottom)
        if kind != "root":
            raise ValueError("not a number")
        if opened := self.take("(", "{"):
            inside = self.group(")" if opened == "(" else "}")
        else:
            sign = -1 if self.take("-") else 1
            self.need("number")
            inside = sign * float(self.tokens[self.at - 1][1])
            # √2π has two readings.
            if text == "√" and self.tokens[self.at][0] == "pi":
                raise ValueError("not a number")
        index = int(text.partition("[")[2].strip("] ") or 2)
        if inside < 0:
            return -((-inside) ** (1 / index)) if index % 2 else math.nan
        return math.sqrt(inside) if index == 2 else inside ** (1 / index)


# A bare log may mean ln or log10, so it is not read by value.
_LOG_WORD = _re.compile(r"(?<![a-z])(?:ln|ℓn|log(?:arithm)?)(?![a-z])", _re.I)


def _without_math_marks(answer: str) -> str:
    for left, right in (
        ("$$", "$$"),
        ("$", "$"),
        (r"\(", r"\)"),
        (r"\[", r"\]"),
        (r"\boxed{", "}"),
    ):
        if answer.startswith(left) and answer.endswith(right):
            answer = answer[len(left) : -len(right)].strip()
    return answer.replace(r"\,", " ")


_EQUALS = _re.compile(r"[:=]|####|\banswer is\b", _re.I)
_BOLD = _re.compile(r"^(?:\*\*\s+)?\*\*(?=[^\s*])(.+?)(?<=\S)\*\*(?=[\s(])(?!.*\*\*$)")


def _power_expression(text: str):
    """Value, or None if no power or _trailing_power_of_ten reads it, False if unreadable, nan if undefined or huge."""
    if "^" not in text and "**" not in text:
        return None
    lines = reversed(text.replace("\N{MINUS SIGN}", "-").splitlines())
    answer = next((line for line in lines if any(map(str.isdecimal, line))), "")
    answer = _BOLD.sub(r"\1; ", _EQUALS.split(answer)[-1].strip().rstrip("., "))
    answer = answer.lstrip("*` ").rstrip("*` .,")
    if "^" not in answer and "**" not in answer:
        return None
    if len(answer) > 256:
        return False
    answer = _plain_math(answer)
    if "^" not in answer and "**" not in answer:  # It was the power of a unit: 5 cm^2.
        return None
    if _trailing_power_of_ten(answer) is not None:
        return None
    answer = _THOUSANDS.sub(lambda m: m[0].replace(",", ""), _without_math_marks(answer))
    try:
        return _RootExpression(answer.replace("**", "^")).value()
    except (ValueError, IndexError):
        return False
    except ArithmeticError:
        return math.nan


def _root_or_pi_number(
    text: str,
    euler_in_both: bool = False,
    log_in_both: bool = False,
):
    """False for unsupported symbolic expressions, None for invalid real values."""
    markers = ("sqrt", "√", "pi", "π", "binom", "ln")
    if (
        not log_in_both
        and not any(mark in text for mark in markers)
        and not ("e" in text and _EULER.search(text))
    ):
        return parse_number(text)
    # Closing prose or a lone "\]" may follow the answer line.
    text = text.replace("\N{MINUS SIGN}", "-")
    plain = _without_unit_exponents(text)
    lines = plain.splitlines()[::-1]
    answer = next((line for line in lines if _re.search(r"[\dπ]|\bpi\b", line)), "")
    if euler_in_both:
        # "There are 2 steps.\nThe answer is e."
        later = takewhile(lambda line: line is not answer, lines[:32])
        explicit = (line for line in later if _EULER.search(line) and _root_or_pi_number(line))
        answer = next(explicit, answer)
    # "e" is also a word (Portuguese "and"), so such a line counts only when no other has a number.
    answer = answer or next((line for line in lines if _EULER.search(line)), "")
    removed_unit = plain != text
    if removed_unit:
        answer = _re.sub(_UNIT_SPACE, " ", answer)
    answer = answer.strip().rstrip(".,").strip()
    if answer.endswith("</answer>"):
        answer = answer[:-9].rpartition("<answer>")[2].strip()
    answer = _EQUALS.split(answer)[-1].strip().strip("*` ").rstrip(".,")
    has_log = log_in_both and _LOG_WORD.search(answer)
    if not has_log and not any(mark in answer for mark in markers) and not _EULER.search(answer):
        return parse_number(text)
    too_long = len(answer) > 256
    two_answers = not too_long and _EULER_OR_AND.search(answer)
    answer = _without_math_marks(answer)
    if removed_unit:
        # "\pi/cm^2" has lost its divisor.
        answer = _re.sub(r"\{\s*\}$", "{1}", answer.rstrip("/ "))
    try:
        if two_answers:
            raise ValueError("not a number")
        expression = _RootExpression(answer)
        if too_long:
            raise (OverflowError if expression.strict_limits else ValueError)("not a number")
        value = expression.value()
    except (ValueError, IndexError):
        # Plain "pi", "binom" and "e" also occur in prose ("spin", "the binomial theorem", "option e").
        # With a logarithm in both sides, "equals ln 2" is not prose.
        symbols = ("sqrt", "√", r"\pi", "π", r"\ln")
        if not euler_in_both and not has_log and not any(mark in answer for mark in symbols):
            return parse_number(text)
        return False
    except (ZeroDivisionError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _numeric_answer(value: Any, mode: str) -> str:
    text = _completion_text(value)
    if "_" in text:
        text = _join_digit_groups(text.replace("\N{MINUS SIGN}", "-"))
        if r"\boxed{" in text:
            text = _BOXED_BASE.sub(r"\1\2}", text)
    return extract_answer(text, mode)


def _answer_base(text: str) -> Optional[int]:
    last = None
    for last in _BASE_SUBSCRIPT.finditer(_without_unit_exponents(text)):
        pass
    if last and not _NUMBER.search(last.string, last.end()):
        return int(last[2] or last[3])
    return None


# "3^{16}", "(-2)**4" or "2^(-3)". The lookbehinds leave out x3^2, 1.5^2 and 2/3^2.
_INTEGER_POWER = _re.compile(
    r"(?:(?<![\w.,/^)\]}])|(?<=[A-Za-z:]{2}\s\})|(?<=\\[,:;!])(?<![\w)}\]]\\[,:;!]))([+-]?)"
    rf"(?:({_INTEGER})|(?:\\left\s*)?\(\s*([+-]?\d+)\s*(?:\\right\s*)?\)|\{{\s*([+-]?\d+)\s*\}})"
    r"(?:\s*\^\s*|\*\*(?=[+\d-]|[({]\s*[+\d-])|\s\*\*\s)"
    r"(?:\{\s*([+-]?\d+)\s*\}|\(\s*([+-]?\d+)\s*\)|([+-]?\d+))"
)
_TEX_GAP = r"(?:[~\s]|\\[,:;! ]){0,16}"
_TIMES_OR_PLUS = r"(?:[-+*/×·⋅÷{]|\\(?:times|cdot|div)(?![A-Za-z]))"
# "2^{3^2}", "(2^3)!", "2^3 + x": the power is not the whole answer.
_POWER_CONTINUES = _re.compile(
    r"(?:\s*(?:\\right\s*)?\)){0,8}\s*[!^]|(?:[)}~\s]|\\[,:;! ]){0,16}"
    rf"(?:(?:(?:{_TIMES_OR_PLUS}|\(){_TEX_GAP})?(?:π|\\?pi(?![A-Za-z]))"
    # Not the words of "3^{16} - a large number".
    rf"|{_TIMES_OR_PLUS}{_TEX_GAP}(?:\\[A-Za-z]|[A-Za-z](?![A-Za-z]|\s+[A-Za-z]{{2}})))"
)
_MINUS_BEFORE_GROUP = _re.compile(r"-(?:(?:\\left\s*)?[({]\s*)+$")
_FUNCTION_BEFORE_POWER = _re.compile(
    r"(?:[√∛∜]\s*|(?<=[A-Za-z])(?<!\\left)(?=(?:\\left\s*)?\())(?:(?:\\left\s*)?[({]\s*)*$"
)


def _trailing_integer_power(text: str):
    """The value of an integer power that ends the answer, False if it is too large to compute.

    None for no power, a power inside an expression and one that _trailing_power_of_ten reads.
    """
    if "^" not in text and "**" not in text:
        return None
    text, number_end = _plain_math_and_number_end(text)
    # Only the end can match, so a long reply is not searched whole.
    for match in _INTEGER_POWER.finditer(text, max(0, (number_end or 0) - 10000)):
        if match.end(match.lastindex) != number_end:
            continue
        start = match.start()
        before = text[max(0, start - 16) : start]
        if (
            _inside_expression(text, start)
            or _FUNCTION_BEFORE_POWER.search(before)
            or _POWER_CONTINUES.match(text, match.end())
        ):
            return None
        sign, bare, round_group, braced = match.groups()[:4]
        base = (bare or round_group or braced).replace(",", "")
        exponent = match[match.lastindex]
        # A completion chooses these numbers: int() raises above 4300 digits, and the power could be endless.
        if max(len(base), len(exponent)) > 4000:
            return False
        base, exponent = int(base), int(exponent)
        if (base == 10 and not round_group and not match[6]) or (not base and exponent <= 0):
            return None
        if abs(exponent) * base.bit_length() > 65536:
            return False
        value = Fraction(base) ** exponent
        if sign == "-" or (not sign and _minus_before_currency(text, start)):
            value = -value
        return -value if _MINUS_BEFORE_GROUP.search(before) else value
    return None


def _power_values(reference: str, text: str):
    """Both sides as numbers if one is an integer power, so 3^{16} is 43046721 and not its exponent."""
    values = [_trailing_integer_power(side) for side in (reference, text)]
    if all(value is None for value in values) or all(value is False for value in values):
        return None
    if any(value is False for value in values):
        return None, None
    for i, side in enumerate((reference, text)):
        if values[i] is None:
            number = _power_expression(side)
            if number is None or number is False:
                number = _root_or_pi_number(side)
            values[i] = parse_number(side) if number is False else number
    if None in values:
        return None, None
    return _comparable(values)


def _fits_a_float(value) -> bool:
    try:
        return value is not None and math.isfinite(value)
    except OverflowError:
        return False


def _comparable(values):
    if any(value != value for value in values):
        return None, None
    try:
        want, got = map(float, values)
    except OverflowError:
        want = got = 0.0
    # Exact where a float overflows, or would round 2^{-2000} to 0.
    if (values[0] and not want) or (values[1] and not got):
        want, got = map(Fraction, values)
    return want, got


def _numeric_values(reference: str, text: str):
    if "_" in reference and "_" in text:
        expected, actual = _answer_base(reference), _answer_base(text)
        if expected is not None and actual is not None and expected != actual:
            return None, None
    powers = _power_values(reference, text)
    if powers is not None:
        return powers
    # If either side is unsupported, both keep the last-number extraction so equal answers still match.
    both = bool(_EULER.search(reference) and _EULER.search(text))
    logs = bool(_LOG_WORD.search(reference) and _LOG_WORD.search(text))
    want = _root_or_pi_number(reference, both, logs)
    got = _root_or_pi_number(text, both, logs)
    if want is False or got is False:
        return parse_number(reference), parse_number(text)
    expressions = _power_expression(reference), _power_expression(text)
    if expressions == (None, None) or any(value is False for value in expressions):
        return want, got
    if not any(map(_fits_a_float, expressions)):
        if None in expressions:
            other = _plain_math(_without_math_marks((reference, text)[expressions.index(None)]))
            plain = _NUMBER.fullmatch(other) or _FRACTION.fullmatch(other)
            return (None, None) if plain else (want, got)
        if any(value != value for value in expressions):
            return want, got
    values = [number if value is None else value for value, number in zip(expressions, (want, got))]
    return (None, None) if None in values else _comparable(values)


def _minus_before_currency(text: str, start: int) -> bool:
    sign = _MINUS_BEFORE_CURRENCY.search(text[:start])
    return bool(sign) and not text[: sign.start()].rstrip()[-1:].isdigit()


def parse_number(value: Any) -> Optional[float]:
    text = _completion_text(value) if not isinstance(value, (int, float)) else value
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text) if math.isfinite(float(text)) else None
    text = _plain_math(text)
    last = None
    for last in _NUMBER.finditer(text):
        pass
    if last is None:
        return None
    start, number = last.start(), None
    if "^" in text or "**" in text:
        power = _trailing_power_of_ten(text)
        if power is not None:
            start, number = power
            if number is None:
                return None
    # Only a number right after "/" or "{" can be a denominator; skip the scan for the rest.
    if number is None and text[: last.start()].rstrip().rstrip("+").rstrip().endswith(("/", "{")):
        # _NUMBER also consumes punctuation after a denominator, as in "1/2, or half".
        number_end = last.start() + len(last.group().rstrip(","))
        fraction = _trailing_fraction(text, number_end)
        if fraction is not None:
            start, number = fraction
            if number is None:
                return None
    if number is None:
        try:
            number = float(last.group().replace(",", ""))
        except ValueError:
            return None
    if text[start] != "-" and _minus_before_currency(text, start):
        number = -number
    return number if math.isfinite(number) else None


def _answers(kwargs: dict, n: int) -> list:
    answers = kwargs.get("answer")
    if answers is None:
        return [None] * n
    return list(answers)


def _exact_match(spec: dict) -> Callable:
    mode = spec.get("extract") or "auto"
    case_sensitive = bool(spec.get("case_sensitive", False))

    def reward(
        prompts = None,
        completions = None,
        **kwargs,
    ) -> list[float]:
        completions = completions or []
        scores = []
        for completion, answer in zip(completions, _answers(kwargs, len(completions))):
            if answer is None:
                scores.append(0.0)
                continue
            got = _normalize_text(extract_answer(completion, mode), case_sensitive)
            want = _normalize_text(extract_answer(answer, "auto"), case_sensitive)
            scores.append(1.0 if got and got == want else 0.0)
        return scores

    return reward


def _uses_scientific_notation(text: str) -> bool:
    """Only the number being graded counts, not earlier steps in the solution."""
    # The word "e" beside a plain number does not count.
    if _EULER.search(text) and _root_or_pi_number(text) not in (False, parse_number(text)):
        return True
    last = _last_number_text(text.replace("\N{MINUS SIGN}", "-"))
    if last and "e" in last.lower():
        return True
    if "^" not in text and "**" not in text:
        return False
    if _trailing_power_of_ten(text) is not None or _trailing_integer_power(text) is not None:
        return True
    return _power_expression(text) not in (None, False)


_COORDINATE = rf"(?:[+-]\s*)?(?:\d+\s*/\s*\d+|{_DECIMAL}|\\[dt]?frac\s*\{{\s*[+-]?\d+\s*\}}\s*\{{\s*\d+\s*\}})"
_COORDINATES = _re.compile(rf"\s*{_COORDINATE}(?:\s*,\s*{_COORDINATE}){{1,7}}\s*")
_ORDERED_ANSWER = _re.compile(rf"\(({_COORDINATES.pattern})\)")
_THOUSANDS = _re.compile(r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?!\d|,\d)")
_MATH_LAYOUT = _re.compile(
    r"\$|\\(?:[()\[\],;:! ]|q?quad\b|(?:left|right|[bB]igg?[lr]?)(?=\s*[()]))"
)
_ASSIGNED = _re.compile(r"\b[A-Za-z]\s*=")
_AND = _re.compile(r"(?:,\s*)?(?:\\text\s*\{\s*and\s*\}|\band\b)")


def _coordinates(text: str, is_reference: bool) -> Optional[list[float]]:
    """The numbers of an ordered answer such as (2, 3), else None."""
    if "," not in text and "=" not in text:
        return None
    text = _MATH_LAYOUT.sub(" ", _plain_math(text))
    if is_reference:
        found = _ORDERED_ANSWER.fullmatch(text.strip(" ."))
        inner = found[1] if found else ""
    else:
        plain, found = _ASSIGNED.sub("", text), None
        for found in _ORDERED_ANSWER.finditer(plain):
            pass
        if found and not any(map(str.isdecimal, plain[found.end() :])):
            inner = found[1]
        else:
            lines = reversed(text.splitlines())
            line = next((line for line in lines if any(map(str.isdecimal, line))), "")
            inner = _re.split(r":|\banswer is\b", line, flags = _re.I)[-1]
            first = _ASSIGNED.search(inner)
            inner = _ASSIGNED.sub("", inner[first.start() :] if first else inner)
            inner = _AND.sub(",", inner).strip(" .*")
    if not _COORDINATES.fullmatch(inner):
        return None
    # A reference "(1,234)" is one number; a reply "(100,200)" may answer "(100, 200)".
    grouped = _THOUSANDS.sub(lambda m: m[0].replace(",", ""), inner)
    if is_reference and "," not in grouped:
        return None
    if _re.search(r",\s", inner):
        inner = grouped
    values = [parse_number("".join(part.split())) for part in inner.split(",")]
    return None if None in values else values


_NAME = r"(?:\\[A-Za-z]+|[A-Za-z])(?:_(?:\w+|\{\w+\}))?"
# The value must end there: "x = 2y" and "x = 2 + y" do not say that x is 2.
_CONTINUED = (
    r"\s*(?:[-+*/=^!%\d×·⋅÷√π²³¼½¾±<>≤≥≠]|\\(?!(?:text|end)\b)"
    r"|(?:sqrt|pi|i|or|\(?mod|thousand|million|billion)\b)"
)
# Group 1 is an operator or factor: "p + q = 9", "2 q = 9" and "\sin q = 1" give no value to q.
_NAMED = _re.compile(
    r"([-+*/^×·⋅÷√±]\s*|[\d²³¼½¾](?:\s*\\?[!%])?\s*|\\[dt]?frac\s*(?:\{[^{}]*\}\s*){2}"
    r"|\\(?:cdot|times|div|pm|sqrt|sin|cos|tan|log|ln)\s*)?"
    rf"(?:(?<![\w)}}])(?<!\b[A-Za-z]\s)\(\s*({_NAME}(?:\s*,\s*{_NAME}){{1,7}})\s*\)\s*=\s*\(({_COORDINATES.pattern})\)(?!{_CONTINUED})"
    rf"|(?<![\w\\^{{])({_NAME})\s*="
    rf"(?:\s*({_COORDINATE})(?!\.?\w|[({{]|,\d|{_CONTINUED}))?)"
)
_ANY_NAME = _re.compile(rf"(?<![\\\w]){_NAME}(?!\w)")
_BULLET = _re.compile(r"^[ \t]*[-•][ \t]+", _re.M)
_GROUPED_VALUE = _re.compile(rf"=\s*-?{_THOUSANDS.pattern}")


def _name(text: str) -> str:
    return _re.sub(r"\\(?:var(?=[a-z]))?|[_{}\s]", "", text)


def _names_in(line: str) -> list[tuple[str, Optional[float]]]:
    """The names a line assigns; None is a value that is not read, such as \\sqrt{4}."""
    pairs = []
    for operator, names, numbers, name, number in _NAMED.findall(line):
        if _re.search(r",\s", numbers):
            numbers = _THOUSANDS.sub(lambda m: m[0].replace(",", ""), numbers)
        names, numbers = (names or name).split(","), (numbers or number).split(",")
        if not operator and len(names) == len(numbers):
            values = [parse_number("".join(number.split())) for number in numbers]
            pairs += zip(map(_name, names), values)
    return pairs


def _named_values(text: str, is_reference: bool) -> dict[str, float]:
    """{"q": 2, "p": 7} for an answer such as q=2, p=7 or (q, p) = (2, 7), else {}."""
    if "=" not in text or (is_reference and len(text) > 500):
        return {}
    text = _plain_math(text).replace(r"\\", "\n").replace("&", "").replace(r"\boxed{", " ")
    text = _BULLET.sub("", _MATH_LAYOUT.sub(" ", text))
    text = _GROUPED_VALUE.sub(lambda m: m[0].replace(",", ""), text)
    if is_reference:
        pairs = _names_in(text)
        # Prose, "or" and a name with two values are not one named answer.
        rest = _AND.sub("", _NAMED.sub(lambda m: m[1] or "", text)).strip(" \n,;.()")
        named = dict(pairs)
        return (
            named
            if not rest and 1 < len(named) == len(pairs) and None not in named.values()
            else {}
        )
    values = {}
    # Only the last lines give the answer, and not if another number follows the names.
    for line in reversed(text.splitlines()):
        pairs = _names_in(line)
        after = _NAMED.sub(lambda m: m[0] if m[1] else "\n", line).rpartition("\n")[2]
        if pairs and (values or not any(map(str.isdecimal, after))):
            for name, value in reversed(pairs):
                values.setdefault(name, value)
        elif any(map(str.isdecimal, line)) or (values and line.strip(" .*{}")):
            break
    return {name: value for name, value in values.items() if value is not None}


def _all_close(found: list[float], values: list[float], tolerance: float) -> bool:
    return len(found) == len(values) and all(
        abs(got - want) <= tolerance for got, want in zip(found, values)
    )


def _named_match(
    want: dict[str, float], text: str, completion: Any, mode: str, tolerance: float
) -> Optional[bool]:
    """Whether the reply gives each name its value; None if that cannot be told."""
    text = text.rpartition("</think>")[2]
    got = _named_values(text, False)
    whole = _completion_text(completion).rpartition("</think>")[2]
    if mode == "auto" and "<think>" in whole:  # A reply cut inside its reasoning has no answer.
        return False
    boxes = whole.count("\\boxed{") if mode in ("auto", "boxed") else 0
    if boxes and want.keys() - got.keys() and (mode == "boxed" or "</answer>" not in whole):
        # The names may stand outside the box: "x = \boxed{2} and y = \boxed{3}".
        end = whole.find("\n", whole.rfind("\\boxed{"))
        got = _named_values(whole[: end if end >= 0 else None], False) or got
    if want.keys() - got.keys():
        folded = [{name.casefold(): v for name, v in side.items()} for side in (want, got)]
        if [len(side) for side in folded] == [len(want), len(got)]:
            want, got = folded
    if want.keys() & got.keys():
        missing = {name.casefold() for name in want.keys() - got.keys()}
        if missing:
            # The value may be there in a form that is not read, such as "x = \sqrt{4} = 2".
            lines = whole.splitlines() if mode == "last_line" else [text]
            lines += [line for line in whole.splitlines() if "\\boxed{" in line or "####" in line]
            seen = {_name(name).casefold() for name in _ANY_NAME.findall(" ".join(lines))}
            return None if missing & seen else False
        return all(abs(got[name] - value) <= tolerance for name, value in want.items())
    found = _coordinates(text, False)
    if found is None:
        several = len(_NUMBER.findall(text)) >= len(want) or boxes > 1 or mode == "last_line"
        return None if several else False
    # A list without names has the order of the reference or of the alphabet.
    values = list(want.values())
    if any(
        _all_close(found, v, tolerance) for v in (values, [want[name] for name in sorted(want)])
    ):
        return True
    # The same values in another order may be a second solution: "(2, 3, 2) and (3, 2, 2)".
    return None if _all_close(sorted(found), sorted(values), tolerance) else False


_INFINITY = _re.compile(
    r"(?:(?:[a-z']+,?\s+){0,4}(?:answer|limit|value|result|sum|integral)\s*(?:is\b|equals\b|[:=])\s*|\\lim(?![A-Za-z])[^=]*=\s*)?"
    r"(?:([-\N{MINUS SIGN}]|minus\s|negative\s)|\+|(?:plus|positive)\s)?\s*(?:\\infty|∞|infinity)",
    _re.I,
)


def _infinity_sign(text: str, is_reference: bool) -> Optional[int]:
    """1 or -1 if the answer is only an infinity, 0 without any infinity, else None."""
    if "∞" not in text and "inf" not in text.lower():
        return 0
    text = _re.sub(r"[*`]", "", _MATH_LAYOUT.sub(" ", text)).strip(" \r\n\t.")
    earlier, _, line = text.rpartition("\n")
    # An expected answer with several lines may hold several answers.
    if len(line) > 256 or (is_reference and earlier):
        return None
    before, box, inside = line.partition("\\boxed{")
    if box and inside.endswith("}"):
        line = before + inside[:-1]
    found = _INFINITY.fullmatch(line.strip())
    return (-1 if found[1] else 1) if found else None


def _numeric_match(spec: dict) -> Callable:
    mode = spec.get("extract") or "auto"
    tolerance = float(spec.get("tolerance", DEFAULT_TOLERANCE) or 0.0)

    def reward(
        prompts = None,
        completions = None,
        **kwargs,
    ) -> list[float]:
        completions = completions or []
        scores = []
        for completion, answer in zip(completions, _answers(kwargs, len(completions))):
            reference = _numeric_answer(answer, "auto") if answer is not None else ""
            # last_number takes the full text: parse_number needs the context around the number.
            text = _numeric_answer(completion, "full" if mode == "last_number" else mode)
            if mode != "last_number":
                signs = _infinity_sign(reference, True), _infinity_sign(text, False)
                if None not in signs and any(signs):
                    scores.append(1.0 if signs[0] == signs[1] else 0.0)
                    continue
            named = _named_values(reference, True) if mode != "last_number" else None
            same = _named_match(named, text, completion, mode, tolerance) if named else None
            if same is not None:
                scores.append(1.0 if same else 0.0)
                continue
            pair = _coordinates(reference, True) if mode != "last_number" else None
            if pair is not None:
                found = _coordinates(text, False) or []
                scores.append(1.0 if _all_close(found, pair, tolerance) else 0.0)
                continue
            want, got = _numeric_values(reference, text)
            if want is None or got is None:
                scores.append(0.0)
                continue
            limit = tolerance
            # Absolute, the default would accept 0 for 1.6 \times 10^{-19}; a wider tolerance stays absolute.
            if 0 < abs(want) <= tolerance <= DEFAULT_TOLERANCE and (
                _uses_scientific_notation(reference) or _uses_scientific_notation(text)
            ):
                limit = tolerance * abs(want)
            scores.append(1.0 if abs(got - want) <= limit else 0.0)
        return scores

    return reward


def compile_pattern(pattern: str):
    try:
        return _re.compile(pattern, _re.DOTALL | _re.MULTILINE)
    except Exception as exc:
        raise GRPOConfigError(f"Invalid regex_match pattern {pattern!r}: {exc}") from None


def _regex_match(spec: dict) -> Callable:
    compiled = compile_pattern(spec.get("pattern") or "")
    full = bool(spec.get("full_match", False))

    def _matches(text: str) -> bool:
        method = compiled.fullmatch if full else compiled.search
        if _HAS_TIMEOUT:
            try:
                return method(text, timeout = REGEX_TIMEOUT_SECONDS) is not None
            except TimeoutError:
                return False
        return method(text) is not None

    def reward(
        prompts = None,
        completions = None,
        **kwargs,
    ) -> list[float]:
        return [
            1.0 if _matches(_completion_text(c).strip() if full else _completion_text(c)) else 0.0
            for c in (completions or [])
        ]

    return reward


def _length_penalty(spec: dict) -> Callable:
    target = max(1, int(spec.get("target_chars") or 1000))

    def reward(
        prompts = None,
        completions = None,
        **kwargs,
    ) -> list[float]:
        scores = []
        for completion in completions or []:
            over = len(_completion_text(completion)) - target
            scores.append(0.0 if over <= 0 else -min(1.0, over / target))
        return scores

    return reward


def _xml_format(spec: dict) -> Callable:
    think = spec.get("think_tag") or "think"
    # A missing key is the default tag; an explicit None (or "") checks the reasoning tag only.
    answer = spec.get("answer_tag", "answer")
    tags = [think] + ([answer] if answer else [])
    escaped = [_re.escape(t) for t in tags]
    body = r"\s*".join(rf"<{t}>.*?</{t}>" for t in escaped)
    strict = _re.compile(rf"^\s*{body}\s*$", _re.DOTALL)
    # Reasoning templates often open <think> in the prompt, so the completion may start inside it.
    opened = _re.compile(
        rf"^.*?</{escaped[0]}>\s*"
        + (rf"<{escaped[1]}>.*?</{escaped[1]}>" if answer else "")
        + r"\s*$",
        _re.DOTALL,
    )
    # Wildcards can swallow delimiters, so require the marker sequence; only the first opening tag may be absent.
    expected = [marker for tag in tags for marker in (f"<{tag}>", f"</{tag}>")]
    marker_pattern = _re.compile("|".join(_re.escape(marker) for marker in expected))
    per_tag = 0.5 / (2 * len(tags))

    def score(text: str) -> float:
        markers = marker_pattern.findall(text)
        if (markers == expected and strict.match(text)) or (
            markers == expected[1:] and opened.match(text)
        ):
            return 1.0
        partial = 0.0
        for tag in tags:
            partial += per_tag if text.count(f"<{tag}>") == 1 else 0.0
            partial += per_tag if text.count(f"</{tag}>") == 1 else 0.0
        return partial

    def reward(
        prompts = None,
        completions = None,
        **kwargs,
    ) -> list[float]:
        return [score(_completion_text(c)) for c in (completions or [])]

    return reward


_BUILDERS = {
    "exact_match": _exact_match,
    "numeric_match": _numeric_match,
    "regex_match": _regex_match,
    "length_penalty": _length_penalty,
    "xml_format": _xml_format,
}


def validate_rewards(rewards: Iterable[dict]) -> list[dict]:
    rewards = [dict(r) for r in rewards or []]
    if not rewards:
        raise GRPOConfigError(
            "GRPO needs at least one reward: choose from exact_match, numeric_match, regex_match, "
            "length_penalty and xml_format."
        )
    if len(rewards) > MAX_REWARDS:
        raise GRPOConfigError(f"GRPO takes at most {MAX_REWARDS} rewards; got {len(rewards)}.")
    for spec in rewards:
        kind = spec.get("type")
        if kind not in _BUILDERS:
            raise GRPOConfigError(
                f"Unknown GRPO reward type {kind!r}; choose from {', '.join(REWARD_TYPES)}."
            )
        weight = spec.get("weight", 1.0)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
        ):
            raise GRPOConfigError(f"The {kind} reward weight must be a finite number.")
        if kind == "regex_match":
            if not (spec.get("pattern") or "").strip():
                raise GRPOConfigError("The regex_match reward needs a pattern.")
            compile_pattern(spec["pattern"])
    if all(float(spec.get("weight", 1.0)) == 0.0 for spec in rewards):
        raise GRPOConfigError(
            "Every GRPO reward has weight 0, so no completion would ever be preferred."
        )
    return rewards


def reward_names(rewards: Iterable[dict]) -> list[str]:
    names, seen = [], {}
    for spec in rewards:
        kind = spec["type"]
        seen[kind] = seen.get(kind, 0) + 1
        names.append(kind if seen[kind] == 1 else f"{kind}_{seen[kind]}")
    return names


def build_reward_functions(
    rewards: Iterable[dict], tokenizer: Any = None
) -> tuple[list[Callable], list[float]]:
    rewards = validate_rewards(rewards)
    funcs, weights = [], []
    opened = tokenizer is not None and _prompt_opens_reasoning(tokenizer)
    read = _reasoning_reader(tokenizer, opened)
    for spec, name in zip(rewards, reward_names(rewards)):
        func = _BUILDERS[spec["type"]](spec)
        in_answer = spec["type"] in ANSWER_REWARDS and (spec.get("extract") or "auto") == "auto"
        if read is not None:
            func = _on_readable_replies(func, read, opened and in_answer)
        func.__name__ = name
        func.__qualname__ = name
        funcs.append(func)
        weights.append(float(spec.get("weight", 1.0)))
    return funcs, weights


def needs_answer_column(rewards: Iterable[dict]) -> bool:
    return any(spec.get("type") in ANSWER_REWARDS for spec in rewards or [])


def _default_prompt_column(columns: list[str]) -> Optional[str]:
    return next((c for c in (*PROMPT_COLUMN_CANDIDATES, "messages") if c in columns), None)


def resolve_columns(
    column_names: Iterable[str],
    prompt_column: Optional[str],
    answer_column: Optional[str],
    rewards: Iterable[dict],
    first_row: Optional[dict] = None,
) -> tuple[str, Optional[str]]:
    """first_row lets a conversation prompt column supply the answer from its final assistant turn."""
    columns = list(column_names or [])
    if prompt_column:
        if prompt_column not in columns:
            raise GRPOConfigError(
                f"The prompt column {prompt_column!r} is not in the dataset (columns: {', '.join(columns)})."
            )
        prompt = prompt_column
    else:
        prompt = _default_prompt_column(columns)
        if prompt is None:
            raise GRPOConfigError(
                "Could not find a prompt column; set grpo.prompt_column to one of: "
                + ", ".join(columns)
            )
    if answer_column:
        if answer_column not in columns:
            raise GRPOConfigError(
                f"The answer column {answer_column!r} is not in the dataset (columns: {', '.join(columns)})."
            )
        answer = answer_column
    else:
        answer = next((c for c in ANSWER_COLUMN_CANDIDATES if c in columns and c != prompt), None)
    if (
        answer is None
        and first_row is not None
        and _final_assistant(first_row.get(prompt)) is not None
    ):
        return prompt, None
    # Last, so a chat's own final answer still wins.
    if answer is None:
        names = [c for c in ("expected_answer", "answerKey") if c in columns]
        reference = (first_row or {}).get("answers")
        if isinstance(reference, dict) and "text" in reference:
            names.append("answers")
        # Only for rewards that need it: an answer column also adds `context` to the prompt.
        if needs_answer_column(rewards):
            if _single_answer((first_row or {}).get("ground_truth")) is not None:
                names.append(_AutoReference("ground_truth"))
            if _nested_answer((first_row or {}).get("reward_model")) is not None:
                names.append("reward_model")
            spec = (first_row or {}).get("reward_spec")
            if _rule_answer(spec) is not None:
                names.append(_AutoRule("reward_spec"))
            # A rollout next to a grading spec isn't a reference.
            if (
                prompt == "prompt"
                and "completion" in columns
                and not ("ground_truth" in columns or "reward_model" in columns)
                and not (isinstance(spec, dict) and spec.get("method") in ("rule", "reward_model"))
            ):
                names.append(_AutoCompletion("completion"))
            # AQuA-RAT keeps the letter of the right option in "correct".
            if (
                not prompt_column
                and prompt == "question"
                and "correct" in columns
                and any(name in columns for name in _CHOICE_COLUMNS)
                and any(r.get("type") == "exact_match" and r.get("weight", 1) for r in rewards)
            ):
                names.append("correct")
        answer = next((c for c in names if c != prompt), None)
    if answer is None and needs_answer_column(rewards):
        raise GRPOConfigError(
            "exact_match and numeric_match compare completions with an answer column, and none was found; "
            "set grpo.answer_column, or use only regex_match, length_penalty and xml_format."
        )
    return prompt, answer


def _message_text(message: dict) -> str:
    # Arrow fills absent fields with null when a dataset mixes the two schemas.
    content = message.get("content")
    return _content_text(message.get("value") if content is None else content)


_REASONING_KEYS = ("reasoning_content", "thinking", "reasoning")
_TOOL_FIELDS = ("name", "tool_call_id", "tool_calls")


def _reasoning(message: dict, content: str) -> Optional[str]:
    for key in _REASONING_KEYS:
        text = message.get(key)
        if isinstance(text, str) and text.strip():
            return None if "</think>" in content and text.strip() in content else text
    return None


def _iso_text(value: Any) -> str:
    """The JSON loader reads date strings as timestamps; write them back as dates."""
    text = value.isoformat() if hasattr(value, "isoformat") else str(value)
    return text.removesuffix("T00:00:00")


def _tool_calls(calls: Any) -> list[dict]:
    from utils.datasets.chat_templates import _drop_none_values, _json_cell

    # Only a JSON string can hold a null the dataset wrote; Arrow adds nulls to loaded dicts.
    clean = (lambda value: value) if isinstance(calls, str) else _drop_none_values
    calls = _json_cell(calls)
    out = []
    for call in calls if isinstance(calls, list) else ():
        function = (call.get("function") or call) if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(clean(arguments or {}), ensure_ascii = False, default = _iso_text)
        out.append(
            {
                "id": call.get("id"),
                "type": "function",
                "function": {"name": function.get("name"), "arguments": arguments},
            }
        )
    return out


def _messages(value: Any) -> Optional[list[dict]]:
    if not (isinstance(value, (list, tuple)) and value and all(isinstance(m, dict) for m in value)):
        return None
    out = []
    for m in value:
        role = str(m.get("role") or m.get("from") or "user").strip().lower()
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        message = {"role": role, "content": _message_text(m)}
        reasoning = _reasoning(m, message["content"]) if role == "assistant" else None
        if reasoning:
            # gpt-oss templates read only `thinking`, Qwen3 only `reasoning_content`.
            message["reasoning_content"] = message["thinking"] = reasoning
        if role == "assistant" and m.get("tool_calls"):
            tool_calls = _tool_calls(m["tool_calls"])
            if tool_calls:
                message["tool_calls"] = tool_calls
        if role == "tool":
            for key in ("tool_call_id", "name"):
                if m.get(key) not in (None, ""):
                    message[key] = str(m[key])
        out.append(message)
    return out


def _is_empty(message: dict) -> bool:
    return not message["content"].strip() and not message.get("tool_calls")


def _turn_keys(dataset, columns, wanted) -> set:
    features = getattr(dataset, "features", None) or {}
    found: set = set()
    for name in columns:
        column = features.get(name)
        turn = (
            column[0] if isinstance(column, list) and column else getattr(column, "feature", None)
        )
        # datasets 4.7+ reads turns with differing keys as Json, which TRL can't tokenize.
        if "Json" in (type(column).__name__, type(turn).__name__):
            return set(wanted)
        if isinstance(turn, dict):
            found.update(key for key in wanted if key in turn)
    return found


class _Row:
    """A column is decoded only when read, so an unused image column costs nothing."""

    __slots__ = ("batch", "index")

    def __init__(self, batch, index: int):
        self.batch, self.index = batch, index

    def __getitem__(self, name):
        return self.batch[name][self.index]

    def get(
        self,
        name,
        default = None,
    ):
        return self[name] if name in self.batch else default


def map_rows(dataset, rows_of, features: dict, empty: type, desc: str):
    """Examples that raise `empty` are left out; the schema is fixed because a batch can yield no rows."""
    from datasets import Features

    columns = list(dataset.column_names)

    def _batch(batch, indices):
        out = {name: [] for name in features}
        output_columns = tuple(out.items())
        for index in range(len(indices)):
            try:
                rows = rows_of(_Row(batch, index))
            except empty:
                continue
            for row in rows:
                for name, column in output_columns:
                    column.append(row[name])
        return out

    mapped = dataset.map(
        _batch,
        batched = True,
        with_indices = True,
        remove_columns = columns,
        desc = desc,
        features = Features(features),
    )
    if len(dataset) and not len(mapped):
        raise empty("No row is left to train on: the prompt or a response is empty in every row.")
    return mapped


def turn_features(dataset, columns, tool_keys) -> list:
    from datasets import Value

    text = Value("string")
    turn = {"role": text, "content": text}
    if _turn_keys(dataset, columns, _REASONING_KEYS):
        turn.update(reasoning_content = text, thinking = text)
    call = {"id": text, "type": text, "function": {"name": text, "arguments": text}}
    for key in sorted(tool_keys):
        turn[key] = [call] if key == "tool_calls" else text
    return [turn]


def _tool_keys_in_use(dataset, column: str) -> set:
    """Read from the Arrow data, so no row is decoded."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if not _turn_keys(dataset, [column], _TOOL_FIELDS):
        return set()
    lists = (pa.ListArray, pa.LargeListArray)
    for turns in dataset.data.column(column).chunks:
        while isinstance(turns, lists):
            turns = turns.flatten()
        used = []
        if isinstance(turns, pa.StructArray):
            fields = {name: turns.field(name) for name in turns.type.names}
            for name in {"role", "from"} & set(fields):
                used.append(pc.match_substring_regex(fields[name].cast("string"), "(?i)^tool$"))
            calls = fields.get("tool_calls")
            if isinstance(calls, lists):
                used.append(pc.greater(pc.list_value_length(calls), 0))
            elif calls is not None:
                used.append(calls.is_valid())
        else:  # datasets 4.7+ keeps turns with differing keys as JSON text
            tool_turn = r'(?i)"(role|from)"\s*:\s*"tool"|"tool_calls"\s*:\s*("|\[\s*[^\s\]])'
            used.append(pc.match_substring_regex(getattr(turns, "storage", turns), tool_turn))
        if any(pc.any(mask).as_py() for mask in used):
            return set(_TOOL_FIELDS)
    return set()


def tools_cell(example: dict) -> Optional[str]:
    """JSON text, because Arrow would give each function the parameter names of all the others."""
    from utils.datasets.chat_templates import _row_tools

    tools = _row_tools(example["tools"])
    return json.dumps(tools, ensure_ascii = False) if tools else None


def row_tools_kwargs(row: dict) -> dict:
    return {"tools": json.loads(row["tools"])} if row.get("tools") else {}


def _row_system_prompt(example: dict, configured: Optional[str], used_columns) -> Optional[str]:
    if configured:
        return configured
    for name in ("system", "system_prompt", "system_instruction"):
        if name not in used_columns:
            value = example.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def prompt_messages(value: Any, system_prompt: Optional[str]) -> list[dict]:
    """Ends on a user or tool turn, so TRL renders it with the chat template."""
    messages = _messages(value)
    if messages is not None:
        # The final assistant turn is the reference answer, not prompt.
        while messages and messages[-1]["role"] == "assistant":
            messages.pop()
        if not messages:
            raise GRPOConfigError("A prompt row holds only assistant messages.")
        if all(map(_is_empty, messages)):
            raise EmptyPromptError("A prompt row is empty.")
    else:
        text = _content_text(value).strip()
        if not text:
            raise EmptyPromptError("A prompt row is empty.")
        messages = [{"role": "user", "content": text}]
    if system_prompt and messages[0]["role"] != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    return messages


def _final_assistant(value: Any) -> Optional[str]:
    """An earlier assistant reply stays prompt history, not the answer."""
    if isinstance(value, (list, tuple)) and value:
        m = value[-1]
        if isinstance(m, dict):
            role = str(m.get("role") or m.get("from") or "").strip().lower()
            if role in ("assistant", "gpt"):
                return _message_text(m)
    return None


_ALPACA_PROMPT = ("instruction", "input")
_READING_COLUMNS = ("passage", "article", "paragraph")
READING_PROMPTS = ("question", "query", "instruction")
_OPTION_CONTEXTS = ("premise", "goal", "sentence", "startphrase", "context", *_READING_COLUMNS)
_PROMPT_PREFIXES = ("instruction", *_OPTION_CONTEXTS, "document")
_CHOICE_COLUMNS = ("choices", "options")


def _changes_answers(dataset, column: str, asked: str, answers: list[str]) -> bool:
    """Whether most rows ask a question that has other answers beside other texts, as "Double" and "Triple"
    beside "Compute 7": without the text their prompts would be equal and contradict each other."""
    questions: dict = {}
    seen = 0
    for batch in dataset.select_columns(list({column, asked, *answers})).iter(100):
        given = zip(*(batch[name] for name in answers))
        for text, question, answer in zip(batch[column], batch[asked], given):
            # Hashes, since 10,000 long answers would fill the memory.
            texts = questions.setdefault(hash(str(question).strip()), {})
            texts.setdefault(str(text or "").strip(), []).append(hash(str(answer)))
            seen += 1
        if seen >= 10_000:
            break
    changed = 0
    for texts in questions.values():
        found = [set(given) for given in texts.values()]
        kinds, each = len(set().union(*found)), sum(map(len, found))
        # Every text has just one answer, or a few that never come back beside another text. Many say
        # nothing: after "Summarize" each row has its own, whatever its topic.
        if len(found) > 1 and kinds > 1 and (each == len(found) or each == kinds <= 10):
            changed += sum(map(len, texts.values()))
    return 2 * changed > seen


def _holds_texts(dataset, column: str) -> Optional[bool]:
    """Whether a column is for reading, not for topics such as "family" that come back (False) or ids and
    links (None)."""
    topics, rows, ids, seen = set(), 0, 0, 0
    streams = not hasattr(dataset, "__len__")
    for batch in dataset.select_columns([column]).iter(100):
        # Blank rows can lead a file; only a stream pays to read past them.
        seen += len(batch[column]) if streams else sum(map(bool, batch[column]))
        for cell in batch[column]:
            if cell is not None and not isinstance(cell, str):
                return None
            cell = (cell or "").strip()
            words = cell.split()
            if len(words) < 2 and cell.isascii() and not cell.endswith((".", "!", "?")):
                if not cell.isalpha():
                    ids += bool(cell)
                    continue
            elif (
                len(words) > 3 or len(cell) > 40 or _re.search(r"[.!?:;,\u3002\uff01\uff1f]", cell)
            ):
                return True
            topics.add(cell)
            rows += 1
        if seen >= 10_000:
            break
    if 2 * len(topics) > rows:
        return True
    return False if rows > ids else None


def reading_column(
    dataset,
    used: Iterable[Optional[str]],
    columns: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """`used` is the prompt column and then the columns with the answers."""
    asked, *answers = used = list(used)
    answers = [name for name in answers if name]
    by_name = {c.lower(): c for c in columns or dataset.column_names}
    context = by_name.get("context")
    if context is not None and context in used:
        return None
    names = {name for name in by_name if by_name[name] not in used and name != "context"}
    found = [by_name[name] for name in ("passage", "article") if name in names]
    if not any(c in by_name for c in _OPTION_CONTEXTS if c not in ("context", "paragraph")):
        found = [by_name[name] for name in ("paragraph", "document") if name in names][:1]
    topics = []
    for name in ([] if context is None else [context]) + (found if len(found) == 1 else []):
        holds = _holds_texts(dataset, name)
        if holds:
            return name
        if holds is False:
            topics.append(name)
    # A real text, also one of two, explains the answers better than a topic.
    if not answers or len(found) > 1:
        return None
    return next((c for c in topics if _changes_answers(dataset, c, asked, answers)), None)


class _ChoicePrompt(tuple):
    labels = "text"
    width = 1


def _options_cell(row, columns: tuple[str, ...]):
    if len(columns) == 1:
        return row[columns[0]]
    options = [row[name] for name in columns]
    while options and not _content_text(options[-1]).strip():
        options.pop()
    return options


def _choices(value: Any) -> tuple[Optional[list], list[str]]:
    labels = None
    if isinstance(value, dict) and isinstance(value.get("text"), list):
        labels, value = value.get("label"), value["text"]
    elif isinstance(value, dict):
        # Arrow fills the letters a row does not have with null.
        value = {k: v for k, v in value.items() if v is not None}
        labels, value = list(value), list(value.values())
    elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        labels, value = [v.get("label") for v in value], [v.get("text") for v in value]
    if not isinstance(value, list) or len(value) < 2:
        return None, []
    if not all(isinstance(v, (str, int, float)) and str(v).strip() for v in value):
        return None, []
    if labels is not None and (len(labels) != len(value) or None in labels):
        labels = None
    return labels and [str(label).strip() for label in labels], [str(v).strip() for v in value]


def _option_names(kind: str, labels: Optional[list], texts: list[str]) -> Optional[list[str]]:
    if kind == "text":
        return texts
    if kind == "own":
        return labels
    if kind == "letter":
        return [chr(ord("A") + i) for i in range(len(texts))] if len(texts) <= 26 else None
    return [str(i + int(kind)) for i in range(len(texts))]


def _choice_labels(
    dataset, options_in: tuple[str, ...], answer_col: str, prompt_columns: tuple[str, ...]
) -> Optional[str]:
    """How answers name an option: "text", "own" label, "letter", or "0"/"1"-based number; else None."""

    def key(value):
        return _normalize_text(extract_answer(_answer_text(value)), False)

    def rows():
        fields = [*options_in, answer_col, *prompt_columns]
        for batch in dataset.select_columns(fields).iter(1000):
            for index, answer in enumerate(batch[answer_col]):
                row = _Row(batch, index)
                if any(_content_text(row[p]).strip() for p in prompt_columns):
                    yield _options_cell(row, options_in), answer

    class_label = hasattr((getattr(dataset, "features", None) or {}).get(answer_col), "int2str")
    kinds, found = ["text", "own", "letter", "0", "1"], False
    for options, answer in rows():
        (labels, texts), name = _choices(options), key(answer)
        if not name or not texts:
            continue
        if not found and isinstance(answer, int):
            kinds = ["0"] if class_label else ["own", "0", "1", "text"]
        found = True
        kinds = [
            kind
            for kind in kinds
            if any(
                name == (key(option) if kind == "text" else option.casefold())
                for option in _option_names(kind, labels, texts) or ()
            )
        ]
        if not kinds:
            return None
    # An answer 0 rules out "1" and an answer equal to the number of options rules out "0".
    if not found or (kinds[0] == "0" and "1" in kinds):
        return None
    return kinds[0]


def solve_answer(texts: Iterable[Any], answer: Any) -> bool:
    """Whether these columns of one row work out its answer, instead of being the options it names."""
    texts = [text for cell in texts if (text := _answer_text(cell).strip())]
    for text in texts:
        # "... so \\boxed{0}" is a solution; a lone "\\boxed{0}" can be an option.
        mark = max(text.rfind(mark) for mark in ("\\boxed{", "<answer>", "####", "</think>"))
        if mark > 0 and _re.search(r"(?<![\\\w])[^\W\d_]{2,}", text[:mark]):
            return True
    name = _normalize_text(extract_answer(_answer_text(answer)), False)
    if name.isdecimal():
        said = rf"(?<![\w.,-]){name}(?:\.0+)?(?!\w|[.,]\d)"
        wanted, ends = float(name), [parse_number(text[-300:]) for text in texts]
    elif len(name) == 1 and name.isalpha():
        said = rf"(?<!\w){name.upper()}(?!\w)"
        if name == "a":  # "A cat" starts with an article, "it is A because" does not.
            said = rf"{said}(?! +[a-z])|(?<=[a-z] )A(?!\w)"
        last = (_re.search(r"(?<!\w)[A-Z](?=\W*$)", text) for text in texts)
        wanted, ends = name, [match and match[0].casefold() for match in last]
    else:
        return False
    # Options "0 then 1" and "1 then 0" say every label and differ only in their order.
    shapes = {_re.sub(r"\b(?:\d+|[A-Z])\b", "", text) for text in texts}
    reordered = len(shapes) == 1 < len(set(texts))
    if texts and not reordered and all(" " in t and _re.search(said, t) for t in texts):
        return True
    # Options "P = 0.0" and "P = 1.0" end in different numbers, two solutions in the same one.
    same = sum(end == wanted and " " in text for end, text in zip(ends, texts))
    return same > sum(end not in (None, wanted) for end in ends)


def mostly_solved(rows: Iterable[tuple[list, Any]], solved: Callable = solve_answer) -> bool:
    """Options can come back with another answer, so equal columns count once and must fit every time."""
    votes = {}
    for cells, answer in rows:
        votes[str(cells)] = votes.get(str(cells), True) and solved(cells, answer)
    return sum(votes.values()) * 2 > len(votes)


def _are_references(dataset, columns: tuple[str, ...], answer_col: str) -> bool:
    """Whether solution1, solution2, ... mostly work out the answer, so the prompt must not show them."""

    named = _re.match("(?i)ans|sol", columns[0])

    def key(value, mode = "auto"):
        return _normalize_text(extract_answer(_answer_text(value), mode), False)

    def solved(cells, answer):
        name = key(answer)
        if named and any(name in (key(cell), key(cell, "last_number")) for cell in cells):
            return True
        return solve_answer(cells, answer)

    fields = dataset.select_columns([answer_col, *columns])
    known = (([row[c] for c in columns], row[answer_col]) for row in fields if key(row[answer_col]))
    return mostly_solved(islice(known, 1000), solved)


@lru_cache(maxsize = 64)
def _choice_prefix(name: str):
    dot = r"\.(?!\d)" if name.isdecimal() else r"\."
    sep = rf"(?:[ \t]*(?:[)\]][.:]?|:)|{dot}|[ \t]+(?:\.(?!\d)|-(?=[ \t]))|[ \t])"
    return _re.compile(
        r"(?im)^[ \t]*(?:[-*][ \t]+)?(?P<mark>\*{1,3}|_{1,3}|`{1,3}|)"
        rf"(?:option[ \t]+)?[(\[]?{_re.escape(name)}(?:(?P=mark){sep}|{sep}(?P=mark))[ \t]*"
    )


_CHOICE_END = _re.compile(r"(?m)[ \t]*\r?$")


def _lists_choice(prompt: str, name: str, text: str) -> bool:
    return text in prompt and any(
        prompt.startswith(text, m.end()) and _CHOICE_END.match(prompt, m.end() + len(text))
        for m in _choice_prefix(name).finditer(prompt)
    )


def _with_choices(prompt: str, value: Any, kind: str) -> str:
    labels, texts = _choices(value)
    if not texts:
        return prompt
    names = _option_names(kind, labels, texts)
    bullets = kind == "text" or names is None
    if bullets or all(
        _re.match(rf"\(?{_re.escape(name)}(?: *\)|[.:](?!\d))", text)
        for name, text in zip(names, texts)
    ):
        body = prompt + "\n"
        if all(f"{text}\n" in body for text in texts):
            return prompt
        lines = [f"- {text}" for text in texts] if bullets else texts
    else:
        if all(_lists_choice(prompt, name, text) for name, text in zip(names, texts)):
            return prompt
        lines = [f"{name}. {text}" for name, text in zip(names, texts)]
    return "\n".join([f"{prompt.strip()}\n", *lines])


def find_choices(dataset, answer_col: str, prompt_columns: tuple[str, ...]):
    """Yields (option columns, how the answers name one), best first."""
    from utils.datasets.format_detection import option_columns

    columns = dataset.column_names
    for name in _CHOICE_COLUMNS:
        for column in columns:
            if column.lower() == name and column not in (*prompt_columns, answer_col):
                yield (column,), _choice_labels(dataset, (column,), answer_col, prompt_columns)
    options = option_columns(columns)
    if options and answer_col not in options:
        kind = _choice_labels(dataset, options, answer_col, prompt_columns)
        if not _are_references(dataset, options, answer_col):
            yield options, kind


def _shows_inline(prompt: str, label: str, text: str) -> bool:
    label = rf"{_re.escape(label)}[.):\]、．。：）]+"
    text = _re.sub(rf"(?i)^[(\[（]?{label}(?!\d)\s*", "", text)
    word = "[A-Za-z0-9_]"
    end = rf"(?!(?<={word}){word})"
    return bool(_re.search(rf"(?i)(?<!{word}){label}\s*{_re.escape(text)}{end}", prompt))


def show_named_choice(prompt: str, row, columns, kind: Optional[str], answer: str) -> str:
    options = _options_cell(row, columns)
    # Tables saved with pandas name an empty cell "nan".
    while (
        len(columns) > 1 and options and _content_text(options[-1]).strip().lower() in ("", "nan")
    ):
        options.pop()
    labels, texts = _choices(options)
    name = _normalize_text(extract_answer(answer), False).strip("()")
    kind = kind or ("own" if labels else "letter")
    names = _option_names(kind, labels, texts) or ()
    if kind == "text" or name not in (label.casefold() for label in names):
        return prompt
    # Letter-only options ("A", "B") are already in the picture.
    if name.isalpha() and name in (_normalize_text(text, False).strip("()") for text in texts):
        return prompt
    if all(_shows_inline(prompt, label, text) for label, text in zip(names, texts)):
        return prompt
    return _with_choices(prompt, options, kind)


def _first_prompt_row(dataset, column: str) -> Optional[dict]:
    def usable(value):
        if value is None or isinstance(value, str):
            return bool(value and value.strip())
        try:
            prompt_messages(value, None)
        except EmptyPromptError:
            return False
        return True

    if not len(dataset):
        return None
    fields = {column, "answers", "ground_truth", "reward_model", "reward_spec"}
    names = dataset.column_names
    fields.update(c for c in names if c.lower() in _PROMPT_PREFIXES)
    sample = dataset.select_columns([c for c in names if c in fields])
    first = sample[0]
    if usable(first[column]):
        return first
    batches = dataset.select_columns([column]).iter(1000)
    for index, value in enumerate(v for batch in batches for v in batch[column]):
        if usable(value):
            return sample[index]
    return None


def build_prompt_dataset(
    dataset,
    prompt_column: Optional[str | tuple[str, str]] = None,
    answer_column: Optional[str] = None,
    system_prompt: Optional[str] = None,
    rewards: Iterable[dict] = (),
    columns_only: bool = False,
):
    from utils.datasets.format_detection import option_columns

    rewards = list(rewards)
    columns = list(getattr(dataset, "column_names", None) or [])
    # The worker passes the resolved selector back in for a separate eval split.
    choice = prompt_column if isinstance(prompt_column, _ChoicePrompt) else None
    if choice:
        prompt_column = tuple(choice[: -choice.width])
        if len(prompt_column) == 1:
            prompt_column = prompt_column[0]
        for name in choice[-choice.width :]:
            if name not in columns:
                raise GRPOConfigError(f"Expected a {name} column in the eval dataset.")
    pair = prompt_column if isinstance(prompt_column, tuple) else None
    source = pair[1] if pair else prompt_column
    options = () if prompt_column else option_columns(columns)
    if options and _default_prompt_column(columns) is None:
        source = next((name for name in _OPTION_CONTEXTS if name in columns), None)
    column = source or _default_prompt_column(columns)
    first_row = _first_prompt_row(dataset, column) if column in columns else None
    prompt_col, answer_col = resolve_columns(columns, source, answer_column, rewards, first_row)
    if answer_col == prompt_col and _final_assistant((first_row or {}).get(prompt_col)) is not None:
        answer_col = None
    if not prompt_column:
        if prompt_col == "input" and answer_col != "instruction":
            pair = _ALPACA_PROMPT
        elif prompt_col in READING_PROMPTS:
            text = reading_column(dataset, (prompt_col, answer_col))
            pair = (text, prompt_col) if text else None
    if pair and not all(
        key in columns and isinstance((first_row or {}).get(key), (str, type(None))) for key in pair
    ):
        if prompt_column:
            raise GRPOConfigError(
                f"Expected text {pair[0]} and {pair[1]} columns in the eval dataset."
            )
        pair = None
    if (
        not prompt_column
        and answer_col
        and (pair == _ALPACA_PROMPT or isinstance((first_row or {}).get(prompt_col), str))
    ):
        prompt_columns = pair if pair == _ALPACA_PROMPT else (prompt_col,)
        found = (
            (names, kind)
            for names, kind in find_choices(dataset, answer_col, prompt_columns)
            if kind and (names == options or names[0] in _CHOICE_COLUMNS)
        )
        names, kind = next(found, ((), None))
        if names:
            if names == options:
                context = [c for c in _OPTION_CONTEXTS[:4] if c in columns and c != answer_col]
                if pair is None and prompt_col == "question" and len(context) == 1:
                    if isinstance((first_row or {}).get(context[0]), (str, type(None))):
                        pair = (context[0], prompt_col)
            choice = _ChoicePrompt((*(pair or (prompt_col,)), *names))
            choice.labels, choice.width = kind, len(names)
    if source and not prompt_column and not choice:
        # Without options a goal or a sentence is no prompt; this raises unless another column is.
        resolve_columns(columns, None, answer_column, rewards, first_row)
    if answer_col == "correct" and not answer_column:
        # Often a grade (true, 1) of another column, so only strings count.
        column = (getattr(dataset, "features", None) or {}).get(answer_col)
        named = choice and choice.labels in ("letter", "own")
        if not named or getattr(column, "dtype", None) not in ("string", "large_string"):
            raise GRPOConfigError(
                "exact_match compares completions with an answer column, and none was found: 'correct' does not "
                "name one of the options by its letter in every row. Set grpo.answer_column."
            )
    system_prompt = (system_prompt or "").strip() or None
    answer_from_messages = (
        answer_col is None
        and first_row is not None
        and _final_assistant(first_row.get(prompt_col)) is not None
    )
    selected = (
        choice or pair or prompt_col,
        answer_col or (prompt_col if answer_from_messages else None),
    )
    if columns_only:
        return None, *selected

    def _row(example):
        prompt = example[prompt_col]
        if pair == _ALPACA_PROMPT:
            prefix = _content_text(example[pair[0]]).strip()
            prompt = f"{prefix}\n\n{_content_text(prompt).strip()}".strip()
        elif pair and pair[0].lower() == "context":
            prompt = _content_text(prompt).strip()
        if choice and isinstance(prompt, str) and prompt.strip():
            prompt = _with_choices(
                prompt, _options_cell(example, choice[-choice.width :]), choice.labels
            )
        system = _row_system_prompt(example, system_prompt, (prompt_col, answer_col))
        # The context can mention every option without listing its label.
        if pair and pair != _ALPACA_PROMPT and isinstance(prompt, str) and prompt.strip():
            prefix = _content_text(example[pair[0]]).strip()
            if prefix and prefix not in example[prompt_col] and prefix not in (system or ""):
                prompt = f"{prefix}\n\n{prompt.strip()}"
        out = {"prompt": prompt_messages(prompt, system)}
        if answer_col is not None:
            # The keyword invalidates cached maps that dropped answers from null-padded structs.
            out["answer"] = _answer_text(example[answer_col], column = answer_col)
        elif answer_from_messages:
            out["answer"] = _final_assistant(example[prompt_col]) or ""
        if keeps_tools:
            out["tools"] = tools_cell(example)
        return out

    from datasets import Value

    text = Value("string")
    tool_keys = _tool_keys_in_use(dataset, prompt_col)
    features = {"prompt": turn_features(dataset, [prompt_col], tool_keys)}
    if answer_col is not None or answer_from_messages:
        features["answer"] = text
    keeps_tools = "tools" in columns and "tools" not in (prompt_col, answer_col, *(choice or ()))
    if keeps_tools:
        features["tools"] = text
    mapped = map_rows(
        dataset, lambda row: [_row(row)], features, EmptyPromptError, "Building GRPO prompts"
    )
    return mapped, *selected


def unseen_options(dataset, prompt_col, answer_col: Optional[str]) -> Optional[str]:
    from utils.datasets.format_detection import option_columns

    if isinstance(prompt_col, _ChoicePrompt) or answer_col is None or not len(dataset):
        return None
    shown = prompt_col if isinstance(prompt_col, tuple) else (prompt_col,)
    rest = [name for name in dataset.column_names if name not in (answer_col, *shown)]
    rows = dataset.select(range(min(len(dataset), 1000)))
    answers = {_answer_text(row[answer_col]).strip() for row in rows.select_columns([answer_col])}
    answers.discard("")
    if not answers or not all(
        int(name) <= 26 if name.isdecimal() else len(name) == 1 and name.isalpha()
        for name in answers
    ):
        return None

    def is_text(name):
        if getattr(dataset.features.get(name), "dtype", None) not in ("string", "large_string"):
            return False
        cells = [cell.strip() for cell in rows.select_columns([name])[:][name] if cell]
        return min(len(set(cells)), sum(" " in cell for cell in cells)) > len(rows) / 2

    options = option_columns(rest)
    if options and _are_references(dataset, options, answer_col):
        return None
    hidden = options or [name for name in rest if name in _CHOICE_COLUMNS]
    if not hidden and answer_col == "label":
        hidden = [name for name in rest if is_text(name)]
    if not hidden:
        return None
    return (
        f"The answers in column {answer_col!r} are only {', '.join(sorted(answers)[:4])}, but the prompt is only "
        f"{' and '.join(map(repr, shown))}, so the model does not see {', '.join(map(repr, hidden))}. If the answer names something in there, "
        "write it into the prompt column."
    )


def auto_columns_warning(rows) -> Optional[str]:
    """`unseen_options` for the first rows of a dataset, which cannot show how its answers number the options."""
    from utils.datasets.format_detection import option_columns
    try:
        # Mapping the rows would write a cache file next to a local dataset.
        _, prompt_col, answer_col = build_prompt_dataset(rows, columns_only = True)
        return (
            None
            if option_columns(rows.column_names)
            else unseen_options(rows, prompt_col, answer_col)
        )
    except GRPOConfigError:
        return None


def check_answers(
    dataset,
    mapped,
    prompt_col,
    answer_col: Optional[str],
    rewards: Iterable[dict],
    most: float = 0.5,
) -> Optional[str]:
    """Warns when some rows have no answer; raises above the share `most`, as answer rewards would then be 0."""
    import pyarrow.compute as pc

    kinds = {r["type"] for r in rewards if float(r.get("weight", 1.0))} & ANSWER_REWARDS
    if not kinds or "answer" not in mapped.column_names:
        return None
    blank = pc.sum(pc.equal(pc.utf8_trim_whitespace(mapped.data.column("answer")), "")).as_py()
    if not blank:
        return None

    def text(cell):
        if answer_col == prompt_col:
            return _final_assistant(cell) or ""
        return _answer_text(cell, answer_col)

    cells = enumerate(row[answer_col] for row in dataset.select_columns([answer_col]))
    row, cell = next((i, c) for i, c in cells if not text(c).strip())
    cell = repr(cell)
    message = (
        f"{blank:,} of {len(mapped):,} rows have no answer in column {answer_col!r}, so they "
        f"always score 0 on {' and '.join(sorted(kinds))} (for example row {row + 1}: "
        f"{cell if len(cell) <= 120 else cell[:117] + '...'})."
    )
    if blank > most * len(mapped):
        raise GRPOConfigError(
            f"{message} Set another answer column, or remove the rewards that need one."
        )
    return message


def grpo_config_kwargs(settings: dict, max_seq_length: int) -> dict:
    kwargs: dict[str, Any] = {
        "num_generations": int(settings.get("num_generations") or 4),
        "max_completion_length": int(settings.get("max_completion_length") or 256),
        "temperature": float(
            settings.get("temperature") if settings.get("temperature") is not None else 1.0
        ),
        "use_vllm": bool(settings.get("use_vllm", False)),
        "remove_unused_columns": False,
    }
    max_prompt = settings.get("max_prompt_length")
    if max_prompt is None:
        max_prompt = max(8, int(max_seq_length) - kwargs["max_completion_length"])
    kwargs["max_prompt_length"] = int(max_prompt)
    for key in ("beta", "loss_type"):
        if settings.get(key) is not None:
            kwargs[key] = settings[key]
    if settings.get("importance_sampling_correction") is not None:
        kwargs["vllm_importance_sampling_correction"] = bool(
            settings["importance_sampling_correction"]
        )
    return kwargs


def text_token_count(tokenizer, text: str) -> int:
    # A vision model's processor reads its first argument as images: use its inner tokenizer.
    inner = getattr(tokenizer, "tokenizer", None)
    ids = (inner if callable(inner) else tokenizer)(text, add_special_tokens = False)["input_ids"]
    return len(ids[0] if len(ids) and isinstance(ids[0], (list, tuple)) else ids)


def prompt_token_count(tokenizer, messages: list, **template_kwargs) -> int:
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize = False, add_generation_prompt = True, **template_kwargs
        )
    except Exception as exc:
        if not any(m.get("role") == "tool" for m in messages):
            raise
        raise GRPOConfigError(
            "This model's chat template cannot show tool results, which this dataset's prompts hold "
            f"({exc}). Pick a model with tool calling, or a dataset without tool turns."
        ) from exc
    return text_token_count(tokenizer, text)


def drop_overlong_prompts(dataset, tokenizer, max_prompt_length: int):
    """TRL 0.28+ no longer truncates to max_prompt_length, so prompts over it are dropped up front."""
    kept = dataset.filter(
        lambda example: (
            prompt_token_count(tokenizer, example["prompt"], **row_tools_kwargs(example))
            <= max_prompt_length
        ),
        desc = "Dropping GRPO prompts over max_prompt_length",
    )
    dropped = len(dataset) - len(kept)
    if not dropped:
        return dataset, 0
    if not len(kept):
        raise GRPOConfigError(
            f"Every prompt is longer than max_prompt_length ({max_prompt_length} tokens); raise "
            "max_seq_length or grpo.max_prompt_length, or lower grpo.max_completion_length."
        )
    return kept, dropped


def total_grpo_steps(
    num_prompts: int,
    num_generations: int,
    batch_size: int,
    grad_accum: int,
    epochs: float,
    max_steps: int,
) -> int:
    """TRL's sampler drops a last batch smaller than one step, so the epoch length rounds down."""
    if max_steps and max_steps > 0:
        return int(max_steps)
    per_step = max(1, int(batch_size) * int(grad_accum))
    prompts_per_step = max(1, per_step // max(1, int(num_generations)))
    per_epoch = max(1, max(0, int(num_prompts)) // prompts_per_step)
    return max(1, math.ceil(per_epoch * float(epochs or 1)))


_RL_KEYS = {
    "reward": "reward",
    "reward_std": "reward_std",
    "kl": "kl",
    "completions/mean_length": "completion_length",
    "completion_length": "completion_length",
    "completions/clipped_ratio": "clipped_ratio",
    "frac_reward_zero_std": "frac_reward_zero_std",
    "entropy": "entropy",
}


def rl_metrics_from_logs(logs: Optional[dict]) -> Optional[dict]:
    if not logs or ("reward" not in logs and not any(str(k).startswith("rewards/") for k in logs)):
        return None
    out: dict[str, Any] = {}
    for key, name in _RL_KEYS.items():
        value = _finite(logs.get(key))
        if value is not None and name not in out:
            out[name] = value
    per_reward = {}
    for key, value in logs.items():
        key = str(key)
        if key.startswith("rewards/") and key.endswith("/mean"):
            number = _finite(value)
            if number is not None:
                per_reward[key[len("rewards/") : -len("/mean")]] = number
    if per_reward:
        out["rewards"] = per_reward
    return out or None


def eval_rl_metrics_from_logs(logs: Optional[dict]) -> Optional[dict]:
    if not logs:
        return None
    stripped = {str(k)[len("eval_") :]: v for k, v in logs.items() if str(k).startswith("eval_")}
    metrics = rl_metrics_from_logs(stripped)
    if not metrics:
        return None
    return {f"eval_{name}": value for name, value in metrics.items()}


def merged_rl_metrics(logs: Optional[dict]) -> Optional[dict]:
    out = {**(rl_metrics_from_logs(logs) or {}), **(eval_rl_metrics_from_logs(logs) or {})}
    return out or None


# Each evaluation generates num_generations completions for every eval prompt, so prompts are capped.
GRPO_EVAL_MAX_PROMPTS = 64


def _rows_with_text(dataset, texts) -> list:
    """Rows in which some turn is one of these texts, read from Arrow so that no other row is decoded."""
    import pyarrow as pa
    import pyarrow.compute as pc

    texts, rows, start = pa.array(texts, pa.string()), [], 0
    for table in dataset.select_columns(["prompt"]).with_format("arrow").iter(4096):
        turns = table["prompt"].combine_chunks()
        same = pc.is_in(pc.struct_field(pc.list_flatten(turns), "content"), value_set = texts)
        rows += [start + i for i in pc.list_parent_indices(turns).filter(same).unique().to_pylist()]
        start += len(table)
    return rows


def hold_out_problems(
    mapped,
    train,
    held,
    limit = GRPO_EVAL_MAX_PROMPTS,
) -> tuple:
    """The split (train, held) of mapped, without a problem in both.

    One problem can fill many rows, each with its own solution. The other rows of an evaluated problem leave training,
    up to 5% of all rows (or as many as are held out) and half of training; a problem with too many leaves the
    evaluation instead.
    """

    def keys(dataset):
        columns = [name for name in ("prompt", "tools") if name in dataset.column_names]
        return [
            json.dumps([row[name] for name in columns]) for row in dataset.select_columns(columns)
        ]

    texts = {prompt[-1]["content"] for prompt in held["prompt"]}
    # Mapped lies in memory in order, where it reads 30 times faster than its shuffled rows.
    if len(_rows_with_text(mapped, texts)) == len(held):
        return train, held
    rows = _rows_with_text(train, texts)
    repeats = {}
    for row, key in zip(rows, keys(train.select(rows))):
        repeats.setdefault(key, []).append(row)
    most = min(max(len(held), len(mapped) // 20), len(train) // 2)
    kept, left_out = [], set()
    for i, key in enumerate(keys(held)):
        if len(kept) < limit and len(left_out) + len(repeats.get(key, ())) <= most:
            kept.append(i)
            left_out.update(repeats.pop(key, ()))
    if left_out:
        train = train.select([row for row in range(len(train)) if row not in left_out])
    return train, held.select(kept)


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
