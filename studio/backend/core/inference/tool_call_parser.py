# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Lazy annotations keep the standalone python 3.9 import working.
from __future__ import annotations

import ast
import json
import bisect
import os
import re
from typing import Any, Optional

from core import tool_healing as _tool_healing
from core.inference import stream_call_filter as _stream_call_filter
from core.inference.relaxed_json import relaxed_allowed_at, relaxed_json_object, relaxed_object_end

_markerless_promotable = _tool_healing._markerless_promotable
_markerless_blocked_execution = _tool_healing._markerless_blocked_execution
_markerless_execution_class = _tool_healing._markerless_execution_class


TOOL_XML_SIGNALS = (
    "<tool_call>",
    "<seed:tool_call>",
    "<function=",
    '<function name="',
    "<|python_tag|>",
    "[TOOL_CALLS]",
    "<|tool_call>",
    "[ARGS]",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool_calls_begin｜>",
    "<｜tool▁calls｜>",
    "<｜tool calls begin｜>",
    "<｜tool\\_calls\\_begin｜>",
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<|content_invoke_tool_json|>",
    "<minimax:tool_call>",
    "<|tool_call_start|>",
)


_DEEPSEEK_OPEN_ALT = (
    r"tool▁calls▁begin|tool_calls_begin|tool calls begin|tool\\_calls\\_begin|tool▁calls"
)
_DEEPSEEK_OPEN_RE_SRC = r"<｜(?:" + _DEEPSEEK_OPEN_ALT + r")｜>"

# Closed pairs only: mid-stream strips must not eat an unclosed tail.
_TOOL_CLOSED_PATS = [
    re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL),
    # Span to the real ``</function>`` so a literal one inside a value can't truncate the strip
    re.compile(
        r'<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>'
        r'(?:(?!<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>).)*'
        r"</function>",
        re.DOTALL,
    ),
    re.compile(r"<\|tool_call>.*?<tool_call\|>", re.DOTALL),
    re.compile(r"\[TOOL_CALLS\]\s*\[.*?\](?:\s*</s>)?", re.DOTALL),
    re.compile(r"\[TOOL_CALLS\]\s*[\w\.\-]+\s*(?:\[ARGS\])?\s*\{.*?\}", re.DOTALL),
    re.compile(_DEEPSEEK_OPEN_RE_SRC + r".*?<｜tool▁calls▁end｜>", re.DOTALL),
    re.compile(r"<\|tool_calls_section_begin\|>.*?<\|tool_calls_section_end\|>", re.DOTALL),
    # Without this, the catch-all below eats prose after a section-less Kimi call.
    re.compile(r"<\|tool_call_begin\|>.*?<\|tool_call_end\|>", re.DOTALL),
]
_TOOL_ALL_PATS = _TOOL_CLOSED_PATS + [
    re.compile(r"<tool_call>.*$", re.DOTALL),
    re.compile(r'<function(?:=[\w.\-]+|\s+name="[\w.\-]+")>.*$', re.DOTALL),
    # Drop a truncated tail only when a call-shaped start follows, or a bare marker sits at EOF.
    re.compile(r"<\|tool_call>(?=\s*call\s*:|\s*$).*$", re.DOTALL),
    re.compile(
        r"\[TOOL_CALLS\](?=\s*(?:[\[{]|[A-Za-z_][\w.\-]*(?:[\[{]|\s*$))|\s*$).*$",
        re.DOTALL,
    ),
    re.compile(
        r"<\|python_tag\|>(?=\s*(?:\{|[A-Za-z_][\w.]*\()|\s*$).*$",
        re.DOTALL,
    ),
    re.compile(
        _DEEPSEEK_OPEN_RE_SRC + r"(?=\s*(?:<｜tool▁call▁begin｜>|function)|\s*$).*$",
        re.DOTALL,
    ),
    re.compile(r"<｜tool▁call▁begin｜>(?=\s*function|\s*$).*$", re.DOTALL),
    re.compile(
        r"<\|tool_calls_section_begin\|>(?=\s*<\|tool_call_begin\|>|\s*$).*$",
        re.DOTALL,
    ),
    re.compile(
        r"<\|tool_call_begin\|>(?=\s*[A-Za-z_][\w.\-]*:\d|\s*$).*$",
        re.DOTALL,
    ),
]


TOOL_ERROR_PREFIXES = (
    "Error:",
    "Error ",
    "Search failed",
    "Execution error",
    "Blocked:",
    "Exit code",
    "Failed to fetch",
    "Failed to resolve",
    "No query provided",
)

RENDER_HTML_REPEAT_NUDGE = (
    "Error: render_html was already called for this response. Do not call "
    "render_html again in this response unless the user asks for changes. "
    "Provide the final answer now."
)

TOOL_ERROR_NUDGE = (
    "\n\nThe tool call encountered an issue. Please try a different "
    "approach or rephrase your request."
)

BUDGET_EXHAUSTED_NUDGE = (
    "You have used all available tool calls. Based on everything you "
    "have found so far, provide your final answer now. Do not call "
    "any more tools."
)

RAG_SEARCH_TOOLS = frozenset({"search_knowledge_base", "search_conversation"})
RAG_STALE_SEARCH_LIMIT = 3
RAG_STALE_SEARCH_NUDGE = (
    "\n\nYour last few searches found no new passages. Answer the question using "
    "the passages you have; if they do not contain the answer, say so plainly."
)


# Narrow on purpose: "install"/"add"/"open" are advice to the user, not work this turn.
_ACTION_VERB = (
    r"(?:search|check|look|find|fetch|get|call|use|run|query|invoke|analy[sz]e"
    r"|review|inspect|read|gather|examine|retrieve|browse|consult|verify"
    r"|confirm|compute|calculate|determine|identify|render)"
)
# Sign-offs name no work, but "help you" plus an action still reads as a plan.
_SIGN_OFF = r"(?:dig\s+in|help\s+analy[sz]e)\b(?=[^\w]*\Z)"  # \Z not $: a later line is still work
_HELP_OFFER = (
    r"(?:do(?:ing)?\s+my\s+best|try\s+my\s+best|be\s+(?:able|happy|glad)\s+to\b"
    r"|assist\b|help\s+you\b(?!\s+" + _ACTION_VERB + r")|give\s+you\s+accurate\b"
    r"|" + _SIGN_OFF + r")"
)
INTENT_SIGNAL = re.compile(
    r"(?im)("
    r"\b(i['\u2019](ll|m going to|m gonna)|i am (going to|gonna)|i will|i shall)\b"
    r"(?!\s+(?:not|never)\b)(?!\s+" + _HELP_OFFER + r")"
    r"|"
    r"\b(?:let me|allow me)\b(?!\s+(?:not|never|know)\b)"
    r"(?!\s+" + _SIGN_OFF + r")(?!\s+to\s+" + _HELP_OFFER + r")"
    r"|"
    r"(?:^|[.!?]\s+)\s*(?:the\s+)?first\s+step\b"
    r"|(?:^|[.!?]\s+)\s*first\s*[,:–—-]?\s+(?:my|our)\s+(?:plan|approach|step)\b"
    r"|(?:^|[.!?]\s+)\s*first\s*[,:–—-]?\s+(?:i|we|let['’]?s|let us)\b"
    r"|(?:^|[.!?]\s+)\s*first\s*[,:–—-]?\s+" + _ACTION_VERB + r"\b"
    r"|"
    # A bare "Step N" match re-prompts finished answers and re-runs every tool.
    r"\bstep \d+[ \t*_]*(?::[ \t*_\r]*$|(?:[:,.)\u2013\u2014-][ \t*_]*)?(?:\r?\n(?:[ \t]*\r?\n)?[ \t*_#>-]*(?:\d+[.)][ \t*_]*)?)?(?:(?:let['’]?s|let us)\b|"
    + _ACTION_VERB
    + r"\b))"
    r"|"
    r"\bhere['\u2019]?s (?:my |the |a )?(?:plan|approach)"
    r"|"
    # Ending on "Now I have the search results." still counts as intent.
    r"\b(?:now i|next i)\b(?!\s+have\b(?!\s+to\b)(?!\s+(?:enough|sufficient|everything|what|all\s+the"
    r"|a\s+(?:clear|good|full|complete|better)|the\s+(?:\w+\s+)?(?:results?|info(?:rmation)?|data|details|contents?|context|output))"
    r"\b[^.!?\n]*[.!:…\s]*\Z))"
    r")"
)
MAX_ACT_REPROMPTS = 3
REPROMPT_MAX_CHARS = 2000
# Matched exactly by utils/tool-status.ts; keep in sync.
NUDGE_TOOL_CALLS_STATUS = "Nudging tool calls"


# A "?" closed by a quote, backtick or bracket is a query, not a question to the user.
_ENDS_WITH_QUESTION = re.compile(r"[?？](?:[^\w?？.!。！\"'`”’)\]}]|_)*\Z")
_SENTENCE_END = re.compile(r"[.!?。！？\n]")
_LOOKUP_VERB = re.compile(r"(?i)\b(?:search|look(?:ing)?\s+up|google|query|browse|check)\b")
_BEFORE_LAST_SENTENCE = re.compile(r"(?s).*(?:[.!?](?=\s)|[。！？\n](?=[^.!?。！？\n]))")
_YOUR_INPUT = r"your\s+(?:reply|response|answer|input|decision|choice|feedback|instructions?|call|word|go-?ahead|ok(?:ay)?|approval|confirmation)\b"
_HAND_BACK = re.compile(
    r"(?i)\blet me know\s+(?:if|whether|when|once|how)\b.{0,40}?"
    r"\b(?:(?:like|want|prefer)\s+me\s+to|approve|agree|ready|proceed|go ahead|ok(?:ay)?|fine|good)\b(?!-)"
    r"|\b(?:please|kindly)\s+(?:confirm|approve)\b|^\W*confirm\s*(?:[.!,:]|\Z|(?:and|if|when|to\s+(?:proceed|continue|go ahead))\b)"
    r"|\b(?:once|when|if|after|until|as soon as)\s+you(?:['’]ve|\s+have)?\s+"
    r"(?:confirm|approve|agree|say so|say yes|say go|okay|ok|green-?light|sign off|are ready|['’]re ready"
    r"|give\s+(?:me\s+)?(?:the\s+|your\s+|a\s+)?(?:go-?ahead|ok(?:ay)?|green light|nod|approval|permission))\b"
    r"|\b(?:once|when|if|after|until|as soon as)\s+you(?:['’]ve|\s+have)?\s+"
    r"(?:reply|respond|answer|decide|choose|pick|tell me|let me know|review(?:ed)?|had\s+a\s+(?:look|chance))\b"
    r"(?:(?:\s+(?:it|them|this|that|these|those))?\s*(?:[.!,;:)]|\Z)|[^.!?\n]{0,60}?,\s*(?:i['’]ll|i\s+will)\b)"
    r"|(?:^\W*|\b(?:please|just|simply|kindly|you(?:\s+can|\s+could)?)\s+)(?:reply|respond|answer|type|say)\s+(?:with\s+)?[\"'“‘`]?(?:yes|go|ok(?:ay)?|proceed|confirm)\b"
    r"|\bsay the word\b|\bready when you are\b|\bwait(?:ing)?\s+(?:(?:for|on)\s+you\b|(?:until|till)\s+you\b|(?:for|on)\s+"
    + _YOUR_INPUT
    + r")"
    r"|(?:^\W*|(?:[,;:—–]|\s-)\s*|\b(?:please|just|simply|kindly|you(?:\s+can|\s+could)?)\s+)(?:let me know|tell me)\b(?!\s+(?:if|whether)\b)[^.!?\n]{0,60}?\b(?:and|then)\s+(?:i['’]ll|i\s+will)\b"
    r"|^\W*if\s+(?:you(?:['’]d|\s+would)?\s+(?:like|want|prefer)(?:\s+me\s+to|(?=\s*,))|you(?:['’]re|\s+are)\s+(?:ok(?:ay)?|happy|fine|good)"
    r"|(?:that|this|these|those)\s+(?:works\s+for\s+you|looks?\s+(?:good|right|ok(?:ay)?|fine)\s+to\s+you|sounds?\s+(?:good|right|ok(?:ay)?|fine))|(?:that|this)(?:\s+is|['’]s)\s+(?:ok(?:ay)?|fine)\s+(?:with|for|by)\s+you)\b"
    r"(?=[^.!?\n]{0,60}?\b(?:i['’]ll|i\s+will)\b(?!\s+also\b))"
    r"|\b(?:i['’]ll|i\s+will)\b(?!\s+also\b)(?:(?!\b(?:i['’]ll|i\s+will|also)\b)[^.!?\n]){0,120}?\bif\s+you(?:['’]d|\s+would)?\s+(?:like|want|prefer)(?:\s+me\s+to)?\W*\Z"
    r"|\b(?:i['’]ll|i\s+will|i['’]m|i\s+am)\s+(?:hold(?:ing)?\s+off|stand(?:ing)?\s+by)\W*\Z"
    r"|\b(?:hold(?:ing)?\s+off|stand(?:ing)?\s+by)\b(?:[^.!?\n]{0,60}?\b(?:(?:until|till)\s+you\b|(?:for|on)\s+"
    + _YOUR_INPUT
    + r"))"
    r"|\bhear\s+(?:back\s+)?from\s+you\b|(?:^\W*|\bi['’]ll\s+|\bi\s+will\s+)wait\s+to\s+hear(?:\s+back)?\W*\Z"
    r"|\b(?:(?:i['’]ll|i\s+will)\s+wait|(?:i['’]m|i\s+am)\s+waiting)(?:\s+here)?\W*\Z"
    r"|^[^\w\"'“‘`]*(?:approve(?:\s+(?:it|them|this|these|those))?,?\s+(?:and|then)\s+(?:i['’]ll|i\s+will)|give\s+me\s+(?:the\s+|a\s+)?(?:go-?ahead|ok(?:ay)?|green light|nod))\b"
    r"|\b(?:need|require|get|await|awaiting|wait(?:ing)?\s+for|without|until|after|pending|on)\s+your\s+(?:go-?ahead|approval|confirmation|permission|consent|ok(?:ay)?|green light|sign-?off)"
    r"(?=\s*(?:[.!,;:)]|\Z|before\b|first\b|to\b|and\b))"
    r"|\b(?:would you like|do you want)\s+me\s+to\b|^\W*(?:want me to|shall i|should i)\b"
)
_IF_SO = re.compile(r"(?i)\W*if\s+(?:so|yes)\b")
_ASKS_USER = re.compile(
    r"(?i)\byour?\b|^\W*(?:(?:does|do|is|are)\s+)?(?:(?:that|this|these|those)(?:\s+\w+)?\s+)?(?:look|sound|seem)s?\s+(?:good|right|ok(?:ay)?|fine)\b"
    r"|^\W*(?:are\s+we\s+)?(?:ready|good)\s+to\s+(?:go|proceed|continue|apply)\b"
)
# Quoted text is content, not a request; masking at equal length keeps offsets valid.
_QUOTED = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”|`[^`\n]*`|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))*'(?!\w)")


def _mask_quote(match: re.Match) -> str:
    quoted = match.group(0)
    first = re.match(r"[\w'’-]*", quoted[1:-1]).group()
    return (quoted[0] + first).ljust(len(quoted) - 1) + quoted[-1]


_LATER = (
    r"\b(?:from\s+now\s+on|going\s+forward|(?<!the\s)next\s+time"
    r"|in\s+(?:all\s+|any\s+)?future\s+(?:repl(?:y|ies)|answers?|messages?|sessions?|chats?|turns?))\b"
)
_STANDING_PROMISE = re.compile(
    r"(?i)\b(?:i['’]ll|i\s+will)\s+(?:(?:also|always|definitely)\s+)?"
    r"(?:remember\b(?!\s+to\b)|(?:keep|bear)\s+(?:that|this|it|them|these|those)\s+in\s+mind\b)"
    r"(?![^.!?\n]*\b(?:and|then|by|let me|now)\b(?!\s+on\b))"
    r"|(?<![^.!?\n])(?![^.!?\n]*\b(?:let me|now|sav(?:e|ing)|stor(?:e|ing)|memory)\b(?!\s+on\b))"
    # A second "I'll" may be the work itself: "From now on I'll use tabs, and I'll update the file."
    r"(?![^.!?\n]*\bi(?:['’]ll|\s+will)\b[^.!?\n]*\bi(?:['’]ll|\s+will|['’]m|\s+am)\b)"
    r"(?:(?!\bi(?:['’]ll|\s+will|['’]m|\s+am)\b)[^.!?\n\"`“])*"
    r"(?:\bi(?:['’]ll|\s+will)\s+(?:(?:also|always|definitely)\s+)?"
    r"(?:keep(?!\s+an?\b)|be|avoid|stick|follow|do|answer|reply|respond)\b[^.!?\n\"`“]*)?"
    + _LATER
    + r"[^.!?\n]*"
)


_SPEAKER = re.compile(r"(?i)\W*(?:(?:first\W+)?i\b|let me|allow me|now i|next i)")
_STILL_TO_DO = re.compile(
    r"(?im)^(?:[^\S\n]*```(?:bash|sh|shell|console|powershell)\b|(?:[^\S\n]|[\d.)*+#>-]|\[ \])*"
    + _ACTION_VERB
    + r"\b(?!(?: \w+)?[^\w\n]*:[^\w\n]*\d))"
)


def _acted_on(text: str) -> bool:
    *_, last = INTENT_SIGNAL.finditer(text)
    below = text[last.end() :].partition("\n")[2].strip()
    return bool(
        _SPEAKER.match(last[0])
        and len(below) >= 40
        and not has_tool_signal(below)
        and not _STILL_TO_DO.search(below)
    )


def is_short_intent_without_action(text: str, *, shown: bool = True) -> bool:
    stripped = text.strip()
    if not 0 < len(stripped) < REPROMPT_MAX_CHARS:
        return False
    stripped = _STANDING_PROMISE.sub("", stripped).strip()
    if INTENT_SIGNAL.search(stripped) is None or (shown and _acted_on(stripped)):
        return False
    # A nudge would answer a question shown to the user as yes (#21660).
    tail = stripped if shown else ""
    masked = _QUOTED.sub(_mask_quote, tail)
    while tail:
        question = _ENDS_WITH_QUESTION.search(tail)
        if question is not None:
            last = _SENTENCE_END.split(tail[: question.start()])[-1]
            return bool(INTENT_SIGNAL.search(last) and _LOOKUP_VERB.search(last))
        head = _BEFORE_LAST_SENTENCE.match(masked)
        start = head.end() if head else 0
        if _HAND_BACK.search(masked[start:]):
            return False
        # "If so" is a hand-back only when the question before it asks the user.
        if _IF_SO.match(masked[start:]):
            asked = masked[:start].rstrip()
            if asked.endswith(("?", "？")):
                before = _BEFORE_LAST_SENTENCE.match(asked[:-1])
                question = asked[before.end() if before else 0 :]
                if _HAND_BACK.search(question) or _ASKS_USER.search(question):
                    return False
        if INTENT_SIGNAL.search(tail[start:]):
            return True
        tail = tail[:start].rstrip()
        masked = masked[: len(tail)]
    return True


# Their results tell the user nothing, so a reply before them can stand as the answer.
_RECORD_ONLY_TOOLS = frozenset({"edit_file", "update_memory", "update_todos", "create_skill"})
_NARRATION = re.compile(
    r"(?i)(?:^|[.!?\n])\s*(?:now\s+)?[a-z]+ing\b(?:[^.!?\n]|[.!?](?=\w))*[.!?…]*\Z|(?:[:…]|\.\.\.)\Z"
)


def reads_as_answer(text: str) -> bool:
    text = re.sub(r"(?s)<think>.*?(?:</think>|\Z)", "", text).strip()
    return bool(text) and not is_short_intent_without_action(text) and not _NARRATION.search(text)


def answered_before_tools(conversation, reply: str | None = None) -> bool:
    index = len(conversation)
    while index and conversation[index - 1].get("role") == "tool":
        index -= 1
        result = str(conversation[index].get("content") or "").lstrip()
        if result.startswith(TOOL_ERROR_PREFIXES):
            return False
        if result.startswith("Task list updated:") and "All steps are done." not in result:
            return False
    if index in (0, len(conversation)):
        return False
    message = conversation[index - 1]
    names = {(call.get("function") or {}).get("name") for call in message.get("tool_calls") or []}
    if not names or not names <= _RECORD_ONLY_TOOLS:
        return False
    text = message.get("content") if reply is None else reply
    if not isinstance(text, str):
        return False
    return reads_as_answer(text)


# Leading marks are kept unless quotes/brackets, so ".NET", "C++" and "C#" stay distinct.
_REPEAT_TRAIL_PUNCT = ".,;:!?\"'`()[]{}<>‘’“”"
_REPEAT_LEAD_PUNCT = "\"'`([{‘“"


def _normalize_for_repeat(text: str) -> str:
    words = []
    for word in text.lower().split():
        stripped = word.rstrip(_REPEAT_TRAIL_PUNCT).lstrip(_REPEAT_LEAD_PUNCT)
        # Keep marks-only tokens: "value is 5" and "value is < 5" differ.
        words.append(stripped or word)
    return " ".join(words)


# Exact after normalisation: fuzzy matches lost corrections.
def is_reprompt_repeat(text: str, previous: str) -> bool:
    return is_reprompt_restatement(text, previous)


def is_reprompt_restatement(text: str, previous: str) -> bool:
    if not previous:
        return False
    a, b = _normalize_for_repeat(text), _normalize_for_repeat(previous)
    return bool(a) and a == b


_ACT_OPENS = (
    "You have access to enabled tools. If a tool is needed to satisfy "
    "the user's request or complete the action you described, call "
)
_ACT_CLOSES = (
    " now. If no tool is needed, provide the final answer and follow the user's requested format."
)


def reprompt_to_act_message(tool_hint: str) -> str:
    return f"{_ACT_OPENS}{tool_hint}{_ACT_CLOSES}"


_CALL_ENDS = ("</tool_call>", "</function>", "<tool_call|>")
UNREAD_CALL_MESSAGE = (
    "Your last tool call was not run: its tags were damaged, so it could not be read. "
    "If it is still needed, write the whole call again."
)
# In a row; the count starts again after a tool has run.
MAX_UNREAD_CALLS = 3


def unread_call(text: str) -> str:
    """For a reply no call was read from: its words outside the thought if it closes with a call, not an example."""
    text = text.rpartition("</think>")[2].strip()
    if (
        not text.endswith(_CALL_ENDS)
        or "<think>" in text
        or not any(sig in text for sig in ("<tool_call>", "<|tool_call>", "<function"))
        or _tool_healing._in_code(_tool_healing._code_spans(text), len(text) - 1)
    ):
        return ""
    return text


# Only the tail is carried: replaying the whole thought reproduces the same ending.
_LENGTH_PROGRESS_TAIL_CHARS = 600


def unfinished_thought_progress(reasoning: str) -> str:
    tail = reasoning.strip()[-_LENGTH_PROGRESS_TAIL_CHARS:].lstrip()
    return f"Where I had got to:\n{tail}"


def starved_result_message(tool_name: str, result: str) -> str:
    return (
        f"{result}\n\n"
        f"[No room in the window for this result, so {tool_name} returned nothing usable. "
        "Re-reading will not help. Continue from what you have, and deliver the work in "
        "parts if it will not fit at once.]"
    )


def repeated_result_message(tool_name: str, times: int, last_result: str) -> str:
    return (
        f"{last_result}\n\n"
        f"[{tool_name} returned exactly this {times} times; it will not change. Continue "
        "from what you have, in parts if needed, and finish the task.]"
    )


def thinking_exhausted_message(context_length: Optional[int] = None) -> str:
    window = f"{context_length}-token " if context_length else ""
    return (
        f"The model spent the whole of its {window}window on reasoning and had none "
        "left for an answer.\n\n"
        "To get past this:\n"
        "- Lower the reasoning effort, or turn thinking off\n"
        "- Or raise the context length, so a thought and an answer both fit\n"
        "- Or ask for a smaller piece of the task at a time"
    )


def reasoning_cap_spent_message(max_tokens: Optional[int] = None) -> str:
    allowance = f" of {max_tokens} tokens" if max_tokens else ""
    return (
        f"The model used its whole output allowance{allowance} on reasoning and had none "
        "left for an answer.\n\n"
        "To get past this:\n"
        "- Raise Max Tokens, so a thought and an answer both fit\n"
        "- Or lower the reasoning effort, or turn thinking off\n"
        "- Or ask for a smaller piece of the task at a time"
    )


def no_answer_message(*, limit_reached: bool, stopped: bool) -> str:
    """The last answer was another tool call; stopped: the loop ended the tool use itself."""
    if limit_reached:
        return (
            "The model asked for another tool after its tools ran out, so it gave no answer. "
            "It had reached Max Tool Calls Per Message: ask again, or raise that limit."
        )
    if stopped:
        return (
            "The model asked for another tool after Unsloth had ended its tool use, so it gave no "
            "answer. Its last calls failed, were declined or brought nothing new. "
            "Ask again, or say what it should do differently."
        )
    return (
        "The model asked for another tool when it could call no more, so it gave no answer. "
        "Ask again."
    )


def continue_after_length_message() -> str:
    return (
        "The previous turn reached the context limit during reasoning. Continue the user's "
        "task from the progress above. Check existing results before repeating any work."
    )


_NOTICE = re.compile(
    rf"(?:\A|\n\n)(?:{re.escape(_ACT_OPENS)}(?:an available tool|\S+(?:(?: or|,) \S+)*){re.escape(_ACT_CLOSES)}"
    rf"|{re.escape(BUDGET_EXHAUSTED_NUDGE)}|{re.escape(UNREAD_CALL_MESSAGE)}|{re.escape(continue_after_length_message())})\s*\Z"
    r"|\A\d+ more tool call\(s\) in this batch were not executed because [^\n]* you did not receive\.\Z",
)


_NOTICE_ENDS = (
    _ACT_CLOSES,
    BUDGET_EXHAUSTED_NUDGE,
    UNREAD_CALL_MESSAGE,
    continue_after_length_message(),
    " you did not receive.",
)


def without_loop_notice(text: str) -> str:
    return _NOTICE.sub("", text) if text.rstrip().endswith(_NOTICE_ENDS) else text


_TC_JSON_START_RE = re.compile(r"<tool_call>\s*\{")
_TC_FUNC_START_RE = re.compile(r'<function(?:=([\w\.\-]+)|\s+name="([\w\.\-]+)")>\s*')
# Stop at the close tag even when prose follows, else prose leaks into args.
_TC_END_TAG_RE = re.compile(r"</(?:tool_call|function)>")
_TC_FUNC_CLOSE_RE = _tool_healing._TC_FUNC_CLOSE_RE
# Horizontal whitespace only so the wrapping newline and code indentation survive.
_TC_PARAM_START_RE = re.compile(
    r'<(?:parameter|param)(?:=([\w\.\-]+)|\s+name="([\w\.\-]+)")>[^\S\n]*'
)

_LLAMA3_PYTHON_TAG = "<|python_tag|>"
_LLAMA3_PY_CALL_RE = re.compile(
    r"<\|python_tag\|>\s*([\w\.\-]+)\s*\.\s*call\s*\(",
)
# Anchored at a fixed offset so ``.call(`` inside JSON args is ignored.
_LLAMA3_PY_CALL_HEAD_RE = re.compile(r"\s*([\w\.\-]+)\s*\.\s*call\s*\(")
_LLAMA3_CALL_CHAIN_RE = re.compile(r"\s*;\s*([\w\.\-]+)\s*\.\s*call\s*\(")
# Hand-scanned, not finditer, to stay linear on a truncated body (ReDoS).
_LLAMA3_KEY_RE = re.compile(r"\w+")
_LLAMA3_WS_RE = re.compile(r"\s*")
# ``(?![\w.])`` stops ``1.2.3`` being truncated to ``1.2``.
_LLAMA3_NUM_RE = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])")
_LLAMA3_LIT_RE = re.compile(r"true|false|null")

_MISTRAL_TRIGGER = "[TOOL_CALLS]"
_MISTRAL_ARGS_MARKER = "[ARGS]"
_MISTRAL_CALL_ID_MARKER = "[CALL_ID]"
# A ``[TOOL_CALLS]`` inside Magistral's ``[THINK]`` block is chain-of-thought, not a call.
_MISTRAL_THINK_OPEN = "[THINK]"
_MISTRAL_THINK_CLOSE = "[/THINK]"
_MISTRAL_V11_NAME_RE = re.compile(r"\s*([\w\.\-]+)\s*")

_DEEPSEEK_BEGIN_RE = re.compile(_DEEPSEEK_OPEN_RE_SRC)
_DEEPSEEK_END = "<｜tool▁calls▁end｜>"
_DEEPSEEK_CALL_BEGIN = "<｜tool▁call▁begin｜>"
_DEEPSEEK_SEP = "<｜tool▁sep｜>"
_DEEPSEEK_CALL_END = "<｜tool▁call▁end｜>"
# The R1 fence is found with str.find: regex forms are O(N^2) on truncated input.
_DEEPSEEK_R1_FUNC_MARKER = "function" + _DEEPSEEK_SEP
_DEEPSEEK_R1_FENCE = "\n```json\n"
_DEEPSEEK_R1_CLOSE_RE = re.compile(r"```[\s\r\n]*" + re.escape(_DEEPSEEK_CALL_END))

# The name class keeps prose like <tool_call>not a call</tool_call> unparsed.
_GLM_TC_OPEN_RE = re.compile(r"<tool_call>\s*([\w.\-]+)\s*(?=\n|<arg_key>|</tool_call>)")
_GLM_TC_CLOSE = "</tool_call>"
_GLM_ARG_KEY_OPEN = "<arg_key>"
_GLM_ARG_KEY_CLOSE = "</arg_key>"
_GLM_ARG_VAL_OPEN = "<arg_value>"
_GLM_ARG_VAL_CLOSE = "</arg_value>"
_GLM_JSON_NUMERIC_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

_KIMI_SECTION_BEGIN = "<|tool_calls_section_begin|>"
_KIMI_SECTION_END = "<|tool_calls_section_end|>"
_KIMI_CALL_BEGIN = "<|tool_call_begin|>"
_KIMI_ARG_BEGIN = "<|tool_call_argument_begin|>"
_KIMI_CALL_END = "<|tool_call_end|>"
_KIMI_ID_RE = re.compile(r"^(?:functions\.)?([\w\.\-]+)(?::(\d+))?$")

# MiniMax-M2/M2.1: <minimax:tool_call><invoke name="N"><parameter name="K">V</parameter></invoke>, then close.
_MINIMAX_BLOCK_OPEN = "<minimax:tool_call>"
_MINIMAX_BLOCK_CLOSE = "</minimax:tool_call>"
_MINIMAX_INVOKE_OPEN_RE = re.compile(r'<invoke\s+name="([\w\.\-]+)">')
_MINIMAX_INVOKE_CLOSE = "</invoke>"

_LFM_CALL_START = "<|tool_call_start|>"
_LFM_CALL_END = "<|tool_call_end|>"

_GEMMA_TC_RE = re.compile(r"<\|tool_call>\s*call\s*:\s*([\w\.\-]+)\s*\{")
_GEMMA_STR_BEGIN = '<|"|>'
_GEMMA_STR_END = '<|"|>'
_GEMMA_TC_END = "<tool_call|>"

# skip_special_tokens strips the wrapper, so streamed Gemma calls arrive bare.
_GEMMA_QUOTED_VALUE_RE = re.compile(r'(?:^|[{,\[])\s*[A-Za-z_][\w.\-]*\s*:\s*<\|"\|>')
# A leading lookbehind would stop sre's literal-prefix scan, so it sits after the literal.
_GEMMA_BARE_TC_RE = re.compile(r"call(?<!\wcall)\s*:\s*([\w\.\-]+)\s*\{")
_GEMMA_BARE_TC_PREFIX_RE = re.compile(r"call(?<!\wcall)\s*(?::\s*[\w\.\-]*)?$")
# Keys start with a letter/underscore so ``10:00, 11:00`` in a value isn't misread as a new key
_GEMMA_KEY_RE = re.compile(r"\s*([A-Za-z_][\w.\-]*)\s*:")
# JSON number literals only: int()/float() would take "007", "+1" and "nan".
_GEMMA_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?", re.ASCII)


def leading_bare_gemma_call_is_promotable(stripped: str, enabled_tool_names) -> bool:
    """Must agree with the parser, or the turn is held to EOS."""
    m = _GEMMA_BARE_TC_RE.match(stripped)
    return m is not None and _markerless_promotable(m.group(1), enabled_tool_names)


# Brackets-only depth: a stray ``}`` must not end the span early.
def _balanced_bracket_end(src: str, start: int) -> "int | None":
    return _tool_healing._balanced_bracket_end(src, start, braces_count = False)


def _skip_mistral_call_id(text: str, pos: int) -> int:
    n = len(text)
    i = pos
    while i < n and text[i] in " \t\n\r":
        i += 1
    if not text.startswith(_MISTRAL_CALL_ID_MARKER, i):
        return pos
    i += len(_MISTRAL_CALL_ID_MARKER)
    while i < n and text[i] in " \t\n\r":
        i += 1
    while i < n and text[i] not in " \t\n\r[{":
        i += 1
    while i < n and text[i] in " \t\n\r":
        i += 1
    return i


def _strip_mistral_reasoning(content: str) -> str:
    i = 0
    n = len(content)
    while i < n and content[i] in " \t\n\r":
        i += 1
    if not content.startswith(_MISTRAL_THINK_OPEN, i):
        return content
    close = content.find(_MISTRAL_THINK_CLOSE, i + len(_MISTRAL_THINK_OPEN))
    if close == -1:
        return content[:i]
    return content[:i] + content[close + len(_MISTRAL_THINK_CLOSE) :]


def _strip_mistral_closed_calls(text: str) -> str:
    """Balanced scanning: a non-greedy regex would stop at the first ``}`` in nested JSON."""
    n = len(text)
    out = []
    cursor = 0
    while cursor < n:
        idx = text.find(_MISTRAL_TRIGGER, cursor)
        if idx == -1:
            out.append(text[cursor:])
            break
        out.append(text[cursor:idx])
        body_start = idx + len(_MISTRAL_TRIGGER)
        i = body_start
        while i < n and text[i] in " \t\n\r":
            i += 1
        if i < n and text[i] == "[":
            end = _balanced_bracket_end(text, i)
            if end is None:
                out.append(text[idx:])
                break
            cursor = end + 1
            if text.startswith("</s>", cursor):
                cursor += len("</s>")
            continue
        if i < n and text[i] == "{":
            end = _balanced_brace_end(text, i)
            if end is None:
                out.append(text[idx:])
                break
            cursor = end + 1
            if text.startswith("</s>", cursor):
                cursor += len("</s>")
            continue
        name_match = _MISTRAL_V11_NAME_RE.match(text, i)
        if not name_match:
            out.append(text[idx:body_start])
            cursor = body_start
            continue
        i = name_match.end()
        while i < n and text[i] in " \t\n\r":
            i += 1
        i = _skip_mistral_call_id(text, i)
        if text.startswith(_MISTRAL_ARGS_MARKER, i):
            i += len(_MISTRAL_ARGS_MARKER)
            while i < n and text[i] in " \t\n\r":
                i += 1
        if i >= n or text[i] != "{":
            out.append(text[idx:i])
            cursor = i
            continue
        end = _balanced_brace_end(text, i)
        if end is None:
            out.append(text[idx:])
            break
        cursor = end + 1
        if text.startswith("</s>", cursor):
            cursor += len("</s>")
    return "".join(out)


_GEMMA_ANCHOR_CLOSERS = ("</think>", "[/THINK]", "</thinking>")


def _gemma_call_is_anchored(text: str, start: int, floor: int) -> bool:
    """An unanchored markerless call stays visible as prose; the parser is not gated this way."""
    i = start - 1
    while i >= floor and text[i] in " \t\r":
        i -= 1
    if i < floor or text[i] == "\n":
        return True
    return any(text.endswith(closer, floor, i + 1) for closer in _GEMMA_ANCHOR_CLOSERS)


def blocked_markerless_prefix_end(text: str, start: int, enabled_tool_names) -> int:
    cursor = start
    while True:
        probe = text[cursor:]
        lead = strip_llama3_leading_sentinels(probe.lstrip(" \t\n\r;"))
        stripped = lead
        offset = cursor + (len(probe) - len(lead))
        gem = _GEMMA_BARE_TC_RE.match(text, offset)
        if gem is not None and _markerless_blocked_execution(gem.group(1), enabled_tool_names):
            end = _gemma_body_brace_end(text, gem.end() - 1)
            if end is None:
                return cursor
            cursor = end + 1
            continue
        reh = _tool_healing._REHEARSAL_RE.match(text, offset)
        if reh is not None and _markerless_blocked_execution(reh.group(1), enabled_tool_names):
            end = _tool_healing._balanced_json_span(text, reh.end())
            if end is None:
                return cursor
            cursor = end + 1
            continue
        if stripped.startswith("{"):
            end = _balanced_brace_end(text, offset)
            name = _top_level_bare_json_name(text[offset : (end + 1) if end else len(text)])
            if end is not None and _markerless_blocked_execution(name, enabled_tool_names):
                cursor = end + 1
                continue
        # Consume the ``;`` too, or the peer call behind it is unanchored and its raw text survives.
        return cursor + len(text[cursor:]) - len(text[cursor:].lstrip(" \t\n\r;"))


# The equal-length mask keeps offsets exact; the private-use char is valid in JSON.
_BLOCKED_BODY_MASK = ""
_BLOCKED_BODY_MASK_RUN_RE = re.compile("+")
# Argument-object aliases ``_parse_bare_json_call`` accepts.
_BARE_JSON_ARGS_KEYS = ("arguments", "parameters", "args")


def _decoded_key(literal: str) -> "str | None":
    """Decodes escapes, or an escaped spelling of ``arguments`` would leave the body unmasked."""
    if "\\" not in literal:
        return literal[1:-1] if len(literal) >= 2 else None
    try:
        value = json.loads(literal)
    except ValueError:
        return None
    return value if isinstance(value, str) else None


_BARE_JSON_CLASSIFY_KEYS = ("name", "function")


def _top_level_maskable_values(
    text: str,
    start: int,
    end: int,
    keep: str = None,
) -> list:
    spans: list = []
    skip = _BARE_JSON_ARGS_KEYS
    depth = 0
    i = start
    while i < end:
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < end and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            key = _decoded_key(text[i : j + 1]) if depth == 1 else None
            if depth == 1 and key not in skip:
                k = j + 1
                while k < end and text[k].isspace():
                    k += 1
                if k < end and text[k] == ":":
                    # A key is data too: a wrapper spelled in it must not be promoted.
                    if key not in _BARE_JSON_CLASSIFY_KEYS:
                        spans.append((i + 1, min(j, end)))
                    k += 1
                    while k < end and text[k].isspace():
                        k += 1
                    if k < end and text[k] in "{[":
                        closer = _balanced_brace_end if text[k] == "{" else _balanced_bracket_end
                        stop = closer(text, k)
                        if stop is None:
                            spans.extend(_string_content_spans(text, k + 1, end))
                            return spans
                        spans.extend(_string_content_spans(text, k + 1, stop))
                        i = stop + 1
                        continue
                    if k < end and text[k] == '"':
                        stop = k + 1
                        while stop < end and text[stop] != '"':
                            stop += 2 if text[stop] == "\\" else 1
                        in_use = (
                            key in _BARE_JSON_CLASSIFY_KEYS
                            and keep is not None
                            and _decoded_key(text[k : min(stop, end) + 1]) == keep
                        )
                        if not in_use:
                            spans.append((k + 1, min(stop, end)))
                        if stop >= end:
                            return spans
                        i = stop + 1
                        continue
                    i = k
                    continue
            i = j + 1
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return spans
        i += 1
    return spans


def _top_level_args_values(text: str, start: int, end: int) -> list:
    """Every value, not the first match: json.loads keeps the last duplicate key."""
    values: list = []
    depth = 0
    i = start
    while i < end:
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < end and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            if depth == 1 and _decoded_key(text[i : j + 1]) in _BARE_JSON_ARGS_KEYS:
                k = j + 1
                while k < end and text[k].isspace():
                    k += 1
                if k < end and text[k] == ":":
                    k += 1
                    while k < end and text[k].isspace():
                        k += 1
                    # Arrays too: the healer still reads markup inside one.
                    if k < end and text[k] in "{[":
                        closer = _balanced_brace_end if text[k] == "{" else _balanced_bracket_end
                        stop = closer(text, k)
                        if stop is None:
                            # Truncated mid-stream: the healer still scans this body, so mask to ``end``.
                            values.append((k + 1, end, False))
                            return values
                        values.append((k + 1, stop, False))
                        i = stop + 1
                        continue
                    if k < end and text[k] == '"':
                        stop = k + 1
                        while stop < end and text[stop] != '"':
                            stop += 2 if text[stop] == "\\" else 1
                        if stop >= end:
                            values.append((k + 1, end, True))
                            return values
                        values.append((k + 1, stop, True))
                        i = stop + 1
                        continue
                    # A malformed scalar body still holds raw wrapper syntax the healer reads.
                    boundary = _next_top_level_comma(text, k, end)
                    values.append((k, end if boundary is None else boundary, False))
                    return values
            i = j + 1
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return values
        i += 1
    return values


def _string_content_spans(text: str, start: int, end: int) -> list:
    """Gemma's <|"|> counts as a quote, or masking runs past the delimiter."""
    spans: list = []
    i = start
    while i < end:
        if text.startswith(_tool_healing._GEMMA_QUOTE, i):
            close = text.find(_tool_healing._GEMMA_QUOTE, i + len(_tool_healing._GEMMA_QUOTE), end)
            if close < 0:
                break
            spans.append((i + len(_tool_healing._GEMMA_QUOTE), close))
            i = close + len(_tool_healing._GEMMA_QUOTE)
            continue
        if text[i] == '"':
            j = i + 1
            while j < end:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    break
                j += 1
            if j >= end:
                break
            spans.append((i + 1, j))
            i = j + 1
            continue
        i += 1
    return spans


def _escaped_string_content_spans(text: str, start: int, end: int) -> list:
    """A delimiter quote has one backslash, inner ones three."""
    spans: list = []
    open_at = -1
    i = start
    while i < end:
        if text[i] == '"':
            run = 0
            k = i - 1
            while k >= start and text[k] == "\\":
                run += 1
                k -= 1
            if run == 1:
                if open_at < 0:
                    open_at = i + 1
                else:
                    # Stop before the closing ``\``, so the delimiter survives intact.
                    spans.append((open_at, i - 1))
                    open_at = -1
        i += 1
    return spans


# A wrapper right before the call makes it trusted; bare [CALL_ID] must not.
_MARKERLESS_TRUSTED_PREFIXES = (
    "<|tool_call>",
    "[TOOL_CALLS]",
    "<tool_call>",
    "<|python_tag|>",
)


def _merge_spans(spans: list) -> list:
    """Adjacent spans stay apart, as their boundary opens the next call."""
    merged: list = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            continue
        merged.append((start, end))
    return merged


def _strictly_inside(spans: list, pos: int) -> bool:
    i = bisect.bisect_right(spans, (pos, pos)) - 1
    return i >= 0 and spans[i][0] < pos < spans[i][1]


# Wrappers tool_healing does not parse: a blocked candidate in their arguments is call data.
_INFERENCE_WRAPPER_OPENERS = (
    _LLAMA3_PYTHON_TAG,
    "<|content_invoke_tool_json|>",
    _DEEPSEEK_CALL_BEGIN,
    _DEEPSEEK_SEP,
    _KIMI_CALL_BEGIN,
    "<|tool_call_argument_begin|>",
)


# Openers whose body can hold a markerless call as ARGUMENT text.
_CONTAINING_WRAPPERS = (
    "<tool_call>",
    "<|tool_call>",
    "<function=",
    '<function name="',
    "[TOOL_CALLS]",
    "<minimax:tool_call>",
    _LFM_CALL_START,
) + _INFERENCE_WRAPPER_OPENERS


def _balanced_paren_end(text: str, paren_start: int) -> "int | None":
    if paren_start >= len(text) or text[paren_start] != "(":
        return None
    depth = 0
    quote = ""
    i = paren_start
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _only_a_code_fence(between: str) -> bool:
    """DeepSeek-R1 fences its arguments, so whitespace alone is too strict."""
    stripped = between.strip()
    return not stripped or _FENCE_ONLY_RE.fullmatch(stripped) is not None


_FENCE_ONLY_RE = re.compile(r"[\w.\-]*[ \t]*\n?[ \t]*`{3,}[a-zA-Z0-9_+-]*")


_MAX_FENCE_CHARS = 4096


def _inference_wrapper_spans(text: str) -> list:
    spans: list = []
    for opener in _INFERENCE_WRAPPER_OPENERS:
        pos = text.find(opener)
        brace = -2  # Not yet sought. Distinct from -1, which means there is none left.
        core_end = 0
        core_start = -1
        while pos != -1:
            after = pos + len(opener)
            # Seeking the next ``{`` per opener would be quadratic.
            if brace != -1 and brace < after:
                brace = text.find("{", after)
                core_end = brace
                while core_end > 0 and text[core_end - 1].isspace():
                    core_end -= 1
                core_start = -1
            if brace == -1:
                break
            if core_end <= after:
                trusted = True
            else:
                if core_start < after:
                    core_start = after
                    while core_start < core_end and text[core_start].isspace():
                        core_start += 1
                trusted = core_end - core_start <= _MAX_FENCE_CHARS and _only_a_code_fence(
                    text[core_start:core_end]
                )
            if trusted:
                end = _balanced_brace_end(text, brace)
                if end is not None:
                    spans.append((pos, end + 1))
            pos = text.find(opener, pos + 1)
    # A span that reaches the paren merges with others and stops masking, so cover only the interior.
    for m in _LLAMA3_PY_CALL_RE.finditer(text):
        end = _balanced_paren_end(text, m.end() - 1)
        spans.append((m.end(), len(text) if end is None else end))
    close = -2
    for m in _ATTR_FUNC_OPEN_RE.finditer(text):
        # Re-seek only once the close falls behind this opener; seeking per opener is quadratic.
        if close != -1 and close < m.end():
            close = text.find("</function>", m.end())
        spans.append((m.end(), len(text) if close < 0 else close))
    # An unclosed Mistral array is still parsed, so trust the envelope through EOS.
    pos = text.find(_MISTRAL_TRIGGER)
    while pos != -1:
        i = pos + len(_MISTRAL_TRIGGER)
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] == "[" and _balanced_bracket_end(text, i) is None:
            spans.append((i + 1, len(text)))
        pos = text.find(_MISTRAL_TRIGGER, pos + 1)
    return spans


_GEMMA_BARE_TRIGGER_RE = re.compile(r"call\s*:")


def _has_gemma_bare_trigger(text: str) -> bool:
    return _GEMMA_BARE_TRIGGER_RE.search(text) is not None


# A fenced json block is a real call for some templates.
_LEADING_JSON_FENCE_RE = re.compile(r"^`{3,}[a-zA-Z0-9_+-]*[ \t]*\r?\n")


def _strip_leading_code_fence(text: str) -> str:
    m = _LEADING_JSON_FENCE_RE.match(text)
    return text[m.end() :] if m else text


_EXECUTION_CLASS_HINTS = tuple(_tool_healing.EXECUTION_CLASS_TOOL_NAMES) + (
    _tool_healing._MCP_TOOL_PREFIX,
)


_MARKUP_OPENERS = _CONTAINING_WRAPPERS + ("[ARGS]", "call:")


def _has_execution_class_hint(text: str) -> bool:
    """Any backslash counts: a JSON escape can spell a blocked name."""
    return "\\" in text or any(hint in text for hint in _EXECUTION_CLASS_HINTS)


@_tool_healing._remember_last
def _blocked_markerless_body_spans(text: str, enabled_tool_names) -> list:
    spans: list = []
    protected: list = []
    execution_hint = _has_execution_class_hint(text)
    cursor = 0
    while cursor < len(text):
        rest = text[cursor:]
        probe = _strip_leading_code_fence(strip_llama3_leading_sentinels(rest.lstrip(" \t\r\n;")))
        shift = cursor + len(rest) - len(probe)
        lead = _leading_json_value_end(probe)
        if not lead:
            # An unclosed leading object still parses, so an execution body stays opaque through EOF.
            truncated_name = _top_level_bare_json_name(probe)
            if probe.startswith("{") and _markerless_execution_class(truncated_name):
                spans.extend(
                    (a + shift, b + shift)
                    for a, b in _top_level_maskable_values(probe, 0, len(probe), truncated_name)
                )
                # Raw syntax outside strings would otherwise be promoted.
                spans.extend(
                    (begin + shift, stop + shift)
                    for begin, stop, _ in _top_level_args_values(probe, 0, len(probe))
                )
            if probe[:1] in ("{", "["):
                break
            # Resume only when a blocked name may be present; every brace resolves or breaks, so this stays linear.
            nxt = text.find("{", shift) if execution_hint else -1
            if nxt < 0:
                break
            # Markup in the gap owns the object behind it.
            if any(opener in text[cursor:nxt] for opener in _MARKUP_OPENERS):
                break
            cursor = nxt
            continue
        obj = probe.find("{", 0, lead)
        if obj < 0:
            cursor = shift + lead
            continue
        name = _top_level_bare_json_name(probe[:lead])
        values = _top_level_args_values(probe, obj, lead)
        # Not gated on enabled: a disabled execution name must still hide its body.
        if _markerless_execution_class(name):
            # Scans read only the name, so every other data field can stay opaque.
            spans.extend(
                (a + shift, b + shift)
                for a, b in _top_level_maskable_values(probe, obj, lead, name)
            )
            for begin, stop, is_string in values:
                inner = (
                    _escaped_string_content_spans(probe, begin, stop)
                    if is_string
                    else _string_content_spans(probe, begin, stop)
                )
                spans.extend((a + shift, b + shift) for a, b in inner)
        elif _markerless_promotable(name, enabled_tool_names):
            protected.extend((begin + shift, stop + shift) for begin, stop, _ in values)
        cursor = shift + lead
    candidates: list = []
    if _has_gemma_bare_trigger(text):
        candidates += [("gemma", m) for m in _GEMMA_BARE_TC_RE.finditer(text)]
    if "[ARGS]" in text:
        candidates += [("rehearsal", m) for m in _tool_healing._REHEARSAL_RE.finditer(text)]
    if candidates:
        candidates.sort(key = lambda c: c[1].start())
        # The bare rehearsal literal is excluded: a span never excludes its own candidate.
        trusted = _merge_spans(
            (
                _tool_healing._tool_call_markup_spans(text) + _inference_wrapper_spans(text)
                if any(opener in text for opener in _CONTAINING_WRAPPERS)
                else []
            )
            + protected
        )
        covered = 0
        for kind, m in candidates:
            head = text[: m.start()].rstrip()
            if (
                m.start() < covered
                # A rehearsal's own span starts where it does, so ``<=`` would exclude it.
                or _strictly_inside(trusted, m.start())
                or any(head.endswith(prefix) for prefix in _MARKERLESS_TRUSTED_PREFIXES)
                or not _markerless_execution_class(m.group(1))
            ):
                continue
            # ``find`` settles an open body in C; walking from the brace per snapshot is quadratic.
            body_start = m.end() if kind == "gemma" else m.end() + 1
            if text.find("}", body_start) < 0:
                end = None
            elif kind == "gemma":
                end = _gemma_body_brace_end(text, m.end() - 1)
            else:
                end = _tool_healing._balanced_json_span(text, m.end())
            if end is None:
                spans.append((body_start, len(text)))
                break
            spans.append((body_start, end))
            covered = end
    spans = [(start, end) for start, end in spans if end > start]
    spans.sort()
    # Disjoint spans let mask runs map one-to-one to restored bodies.
    merged: list = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            continue
        merged.append((start, end))
    return merged


def _mask_blocked_bodies(
    text: str,
    enabled_tool_names,
    *,
    think: bool = False,
    mentions: bool = False,
) -> tuple:
    spans = _blocked_markerless_body_spans(text, enabled_tool_names)
    if mentions:
        mention_spans = _tool_healing.tag_mention_spans(text)
        if mention_spans:
            spans = _merge_spans(spans + mention_spans)
    if think:
        # Merge, not just sort: overlapping spans would move the masking cursor backward.
        think_spans = _tool_healing._think_spans_outside_tool_markup(text)
        # A literal think tag in an inference-only wrapper's arguments is data.
        inference_spans = _inference_wrapper_spans(text)
        if inference_spans:
            think_spans = [
                (s, e)
                for (s, e) in think_spans
                if not any(ws <= s < we for ws, we in inference_spans)
            ]
        spans = _merge_spans(spans + think_spans)
    if not spans:
        return text, []
    out: list = []
    bodies: list = []
    prev = 0
    for start, end in spans:
        out.append(text[prev:start])
        bodies.append(text[start:end])
        out.append(_BLOCKED_BODY_MASK * (end - start))
        prev = end
    out.append(text[prev:])
    return "".join(out), bodies


def _unmask_blocked_bodies(text: str, bodies: list) -> Optional[str]:
    """Returns None if a pass disturbed the runs; callers then use the unmasked text."""
    if not bodies:
        return text
    restored = iter(bodies)
    count = 0

    def _put(_m):
        nonlocal count
        count += 1
        return next(restored, "")

    result = _BLOCKED_BODY_MASK_RUN_RE.sub(_put, text)
    return result if count == len(bodies) else None


def _search_from_literal(pattern: re.Pattern, literal: str, text: str, pos: int):
    """Every match of ``pattern`` must start with ``literal``."""
    at = text.find(literal, pos)
    while at >= 0:
        m = pattern.match(text, at)
        if m:
            return m
        at = text.find(literal, at + 1)
    return None


def _strip_gemma_wrapperless_calls(text: str, enabled_tool_names: Optional[set] = None) -> str:
    if _whole_content_is_json_value(text):
        return text
    n = len(text)
    out = []
    cursor = _leading_json_value_end(text) or 0
    if cursor:
        out.append(text[:cursor])
    # A blocked prefix in either format anchors the floor, else its peer is promoted and replays.
    floor = blocked_markerless_prefix_end(text, cursor, enabled_tool_names)
    code_spans, code_from = None, 0
    while cursor < n:
        m = _search_from_literal(_GEMMA_BARE_TC_RE, "call", text, cursor)
        if not m:
            out.append(text[cursor:])
            break
        blocked = _markerless_blocked_execution(m.group(1), enabled_tool_names)
        promotable = _markerless_promotable(m.group(1), enabled_tool_names)
        quoted = False
        if promotable:
            if code_spans is None:
                code_spans = _tool_healing._code_spans(text, code_from)
            quoted = _tool_healing._in_code(code_spans, m.start())
        parsed_as_call = promotable and not quoted
        keep_as_prose = not parsed_as_call or not _gemma_call_is_anchored(text, m.start(), floor)
        brace = m.end() - 1
        # Same boundary scanner as the parser: strip exactly what it consumed.
        end = _gemma_body_brace_end(text, brace)
        closed = end is not None
        next_index = (end + 1) if closed else len(text)
        if not closed:
            out.append(text[cursor:] if keep_as_prose else text[cursor : m.start()])
            break
        if keep_as_prose:
            out.append(text[cursor:next_index])
            if blocked:
                floor = blocked_markerless_prefix_end(text, next_index, enabled_tool_names)
        else:
            out.append(text[cursor : m.start()])
            floor = blocked_markerless_prefix_end(text, next_index, enabled_tool_names)
        # Rescan past every call the parser promotes, as the parser does.
        if parsed_as_call and _tool_healing._in_code(code_spans, next_index):
            code_spans, code_from = None, next_index
        cursor = next_index
    return "".join(out)


_FUNC_CLOSE_TAG_RE = re.compile(r"</function>")


def _strip_function_xml_calls(text: str, *, final: bool) -> str:
    """An opener inside an open ``<parameter>`` is data, as in the parser."""
    inside = _tool_healing._OpenParameterIndex(text, **_OPEN_PARAMETER_TAGS).inside
    starts = [m for m in _TC_FUNC_START_RE.finditer(text) if not inside(m.start())]
    if not starts:
        return text
    out: list[str] = []
    pos = 0
    for idx, m in enumerate(starts):
        if m.start() < pos:
            continue
        out.append(text[pos : m.start()])
        next_start = starts[idx + 1].start() if idx + 1 < len(starts) else len(text)
        close = None
        for cm in _FUNC_CLOSE_TAG_RE.finditer(text, m.end(), next_start):
            if not inside(cm.start()):
                close = cm
                break
        if close is not None:
            pos = close.end()
        elif final:
            pos = len(text)
        else:
            out.append(text[m.start() :])
            pos = len(text)
            break
    out.append(text[pos:])
    return "".join(out)


def _glm_value_close(
    text: str,
    vs: int,
    *,
    strict: bool = False,
) -> int:
    """``strict`` refuses the in-quote fallback so truncated arguments never run."""
    n = len(text)
    search = vs
    first_candidate = -1
    quote = ""
    prev = ":"
    prev_raw = ":"
    qpos = vs
    while True:
        ve = text.find(_GLM_ARG_VAL_CLOSE, search)
        if ve < 0:
            return -1 if strict else first_candidate
        j = ve + len(_GLM_ARG_VAL_CLOSE)
        while j < n and text[j] in " \t\r\n":
            j += 1
        if j >= n or text.startswith(_GLM_ARG_KEY_OPEN, j) or text.startswith(_GLM_TC_CLOSE, j):
            while qpos < ve:
                ch = text[qpos]
                if quote:
                    if ch == "\\" and qpos + 1 < ve:
                        qpos += 2
                        continue
                    if ch == quote:
                        quote = ""
                elif ch in "\"'" and (prev in ":{[(,=" or (ch == '"' and prev_raw.isspace())):
                    quote = ch
                if not ch.isspace():
                    prev = ch
                prev_raw = ch
                qpos += 1
            if not quote:
                return ve
            if first_candidate < 0:
                first_candidate = ve
        search = ve + len(_GLM_ARG_VAL_CLOSE)


def _strip_glm_calls(text: str, *, final: bool) -> str:
    """A literal </tool_call> inside a value is data; Qwen JSON is left to the regex arms."""
    out: list[str] = []
    cursor = 0
    n = len(text)
    while True:
        m = _GLM_TC_OPEN_RE.search(text, cursor)
        if not m:
            break
        apos = m.end()
        close = -1
        while True:
            ks = text.find(_GLM_ARG_KEY_OPEN, apos)
            tc = text.find(_GLM_TC_CLOSE, apos)
            if tc >= 0 and (ks < 0 or tc < ks):
                close = tc
                break
            if ks < 0:
                break
            ke = text.find(_GLM_ARG_KEY_CLOSE, ks + len(_GLM_ARG_KEY_OPEN))
            if ke < 0:
                break
            vstart = ke + len(_GLM_ARG_KEY_CLOSE)
            while vstart < n and text[vstart] in " \t\r\n":
                vstart += 1
            if not text.startswith(_GLM_ARG_VAL_OPEN, vstart):
                apos = ke + len(_GLM_ARG_KEY_CLOSE)
                continue
            vs = vstart + len(_GLM_ARG_VAL_OPEN)
            ve = _glm_value_close(text, vs)
            if ve < 0:
                break
            apos = ve + len(_GLM_ARG_VAL_CLOSE)
        if close >= 0:
            out.append(text[cursor : m.start()])
            cursor = close + len(_GLM_TC_CLOSE)
            continue
        if final:
            out.append(text[cursor : m.start()])
            cursor = n
        break
    out.append(text[cursor:])
    return "".join(out)


def _strip_lfm_calls(text: str, *, final: bool) -> str:
    if _LFM_CALL_START not in text:
        return text
    out: list[str] = []
    pos = 0
    for start, end, closed in _lfm_block_spans(text):
        body = text[start + len(_LFM_CALL_START) : end - len(_LFM_CALL_END) if closed else end]
        if closed:
            if not _LFM_CALL_SHAPE_RE.match(body):
                continue
        elif not (final and (_LFM_CALL_SHAPE_RE.match(body) or not body.strip())):
            break
        out.append(text[pos:start])
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _strip_minimax_calls(text: str, *, final: bool) -> str:
    if _MINIMAX_BLOCK_OPEN not in text:
        return text
    out: list[str] = []
    pos = 0
    for start, end, closed in _minimax_block_spans(text):
        if not (closed or final):
            break
        out.append(text[pos:start])
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _strip_seed_calls(text: str, *, final: bool) -> str:
    out, pos = [], 0
    while (start := text.find("<seed:tool_call>", pos)) >= 0:
        end = text.find("</seed:tool_call>", start)
        if end < 0:
            out.append(text[pos:start] if final else text[pos:])
            return "".join(out)
        out.append(text[pos:start])
        pos = end + len("</seed:tool_call>")
    out.append(text[pos:])
    return "".join(out)


def strip_segment(
    segment: str,
    *,
    seg_final: bool,
    enabled_tool_names: Optional[set] = None,
) -> str:
    """The strip in routes/inference.py differs from this one; tests/test_route_strip_drift.py pins the difference."""
    seg = _strip_mistral_closed_calls(segment)
    seg = _strip_minimax_calls(seg, final = seg_final)
    seg = _strip_lfm_calls(seg, final = seg_final)
    # Name-gated: an inactive ``foo[ARGS]{..}`` is prose and is kept.
    seg = _tool_healing._strip_bracket_tag_calls(seg, enabled_tool_names = enabled_tool_names)
    if seg_final:
        seg = _strip_gemma_wrapperless_calls(seg, enabled_tool_names)
    seg = _strip_function_xml_calls(seg, final = seg_final)
    seg = _strip_glm_calls(seg, final = seg_final)
    seg = _strip_seed_calls(seg, final = seg_final)
    pats = _TOOL_ALL_PATS if seg_final else _TOOL_CLOSED_PATS
    required_pairs = (
        ("</tool_call>", "<tool_call>"),
        ("</function>", "<function"),
        ("<tool_call|>", "<|tool_call>"),
        ("]", "[TOOL_CALLS]"),
        ("}", "[TOOL_CALLS]"),
        ("<｜tool▁calls▁end｜>", "<｜"),
        ("<|tool_calls_section_end|>", "<|tool_calls_section_begin|>"),
        ("<|tool_call_end|>", "<|tool_call_begin|>"),
    )
    for pat_idx, pat in enumerate(pats):
        if pat_idx < len(required_pairs):
            token, opener = required_pairs[pat_idx]
            first_opener = seg.find(opener)
            if first_opener < 0:
                continue
            last_close = seg.rfind(token)
            if last_close < 0:
                continue
            scan_end = last_close + len(token)
            if pat_idx == 3:
                # The Mistral arm also consumes an optional ``\s*</s>`` past the ``]``.
                eos = scan_end
                while eos < len(seg) and seg[eos].isspace():
                    eos += 1
                if seg.startswith("</s>", eos):
                    scan_end = eos + 4
            if scan_end == len(seg):
                seg = pat.sub("", seg)
            else:
                seg = pat.sub("", seg[:scan_end]) + seg[scan_end:]
        else:
            seg = pat.sub("", seg)
    if seg_final:
        # Strips a trailing partial rehearsal; gated so prose ``foo[ARGS] ...`` survives.
        seg = _tool_healing.apply_tool_strip_patterns(
            seg,
            [_tool_healing._REHEARSAL_TAIL_STRIP_RE],
            enabled_tool_names = enabled_tool_names,
        )
    return seg


def strip_tool_markup(
    text: str,
    *,
    final: bool = False,
    enabled_tool_names: Optional[set] = None,
) -> str:
    if final:
        # Magistral ``[THINK]`` is not the ``<think>`` the reasoning channel renders.
        text = _strip_mistral_reasoning(text)

    def _strip_segment(segment: str, is_last: bool) -> str:
        return strip_segment(
            segment,
            seg_final = final and is_last,
            enabled_tool_names = enabled_tool_names,
        )

    masked, bodies = _mask_blocked_bodies(text, enabled_tool_names, mentions = True)
    result = _tool_healing.strip_outside_think(masked, _strip_segment)
    if bodies:
        restored = _unmask_blocked_bodies(result, bodies)
        result = (
            restored
            if restored is not None
            else _tool_healing.strip_outside_think(text, _strip_segment)
        )
    return result.strip() if final else result


# StreamingMarkupStripper skips the scan without these literals; add each new strip arm's literal here.
_STRIP_SENTINELS = (
    "<tool_call",
    "<|tool_call",
    "<function",
    "[TOOL_CALLS]",
    "[ARGS]",
    "<|python_tag|>",
    "<|content_invoke_tool_json|>",
    "<minimax:tool_call>",
    "<seed:tool_call>",
    "<｜",  # DeepSeek's full-width pipe opens every one of its markers
    "<think",
    "</think",
    "[THINK",
    "[/THINK",
    "call",  # markerless Gemma; ``call\s*:`` tolerates whitespace before the colon
)
_GEMMA_BARE_SENTINEL = "call"
_SENTINEL_MAX_LEN = max(len(sentinel) for sentinel in _STRIP_SENTINELS)
_EXTENSION_SAMPLE = 64

_OPEN_CALL_OPENER = "<tool_call>"
_OPEN_CALL_TRIGGERS = (
    "<tool_call",
    "</tool_call",
    "<|tool_call",
    "<function",
    "[TOOL_CALLS]",
    "[ARGS]",
    "<minimax:tool_call>",
    "<seed:tool_call>",
    "<｜",
    "<think",
    "</think",
    "[THINK",
    "[/THINK",
)
_OPEN_CALL_TRIGGER_MAX_LEN = max(len(trigger) for trigger in _OPEN_CALL_TRIGGERS)
_OPEN_CALL_WS_RE = re.compile(r"\s*")
_OPEN_BODY_TRIGGERS = _OPEN_CALL_TRIGGERS + ("</function",)
_OPEN_BODY_TRIGGER_MAX_LEN = max(len(trigger) for trigger in _OPEN_BODY_TRIGGERS)
_OPEN_FUNCTION_OPENER_RE = re.compile(r'<function(?:=[\w\.\-]+|\s+name="[\w\.\-]+")>')


def _promotable_gemma_call_pos(text: str, start: int, enabled_tool_names) -> int:
    m = _search_from_literal(_GEMMA_BARE_TC_RE, _GEMMA_BARE_SENTINEL, text, start)
    while m is not None:
        if _markerless_promotable(m.group(1), enabled_tool_names):
            return m.start()
        m = _search_from_literal(_GEMMA_BARE_TC_RE, _GEMMA_BARE_SENTINEL, text, m.end())
    return -1


# Skips literals that cannot start a call, such as ``#include <functional>``; read once at import.
_STREAM_SCAN_FAST = os.environ.get("UNSLOTH_STUDIO_STREAM_SCAN_FAST", "1").strip() != "0"
# A word continuation as in #include <functional> cannot open an XML call.
_STREAM_FUNCTION_MARKER = re.compile(r"<function(?=\W)")
_STREAM_XML_PREFIX = (
    _STREAM_SCAN_FAST and os.environ.get("UNSLOTH_STUDIO_STREAM_XML_PREFIX", "1").strip() != "0"
)
_STREAM_XML_FUNCTION = re.compile(r"<function(?=[=\s])")
# Reprs like <function f at 0x...> are not calls. Decisions span ≤16 chars, within scanner overlap.
_STREAM_FUNCTION_REPR = os.environ.get("UNSLOTH_STUDIO_STREAM_FUNCTION_REPR", "1").strip() != "0"
_STREAM_XML_FUNCTION_REPR = re.compile(r'<function(?==|\s(?:\s|name="))')
_STREAM_XML_TOOL_CALL = re.compile(r"<tool_call(?=>|\|>)")


_STREAM_PLAIN_ARGS = os.environ.get("UNSLOTH_STUDIO_STREAM_PLAIN_ARGS", "1").strip() != "0"
_JSON_NAME_OFFSETS = os.environ.get("UNSLOTH_STUDIO_STREAM_JSON_OFFSET", "1").strip() != "0"
_STREAM_NAMED_CALL = os.environ.get("UNSLOTH_STUDIO_STREAM_NAMED_CALL", "1").strip() != "0"
_PLAIN_ARGS_OTHER = tuple(s for s in _STRIP_SENTINELS if s not in ("[ARGS]", "call")) + (
    "</tool_call",
    "</function",
    "[/TOOL_CALLS]",
    "</param",
    _BLOCKED_BODY_MASK,
)
_PLAIN_ARGS_OVERLAP = max(map(len, _PLAIN_ARGS_OTHER)) - 1
# A name before [ARGS], or a bare "call" (its colon may follow any whitespace), can open a call.
_PLAIN_ARGS_AMBIGUOUS = re.compile(r"(?<=[\w-])\[ARGS\]|call(?<!\wcall)")


def _stream_plain_args_until(checked: int, text: str) -> int:
    if not checked and "[ARGS]" not in text:
        return -1
    start = max(0, checked - _PLAIN_ARGS_OVERLAP)
    if any(text.find(other, start) >= 0 for other in _PLAIN_ARGS_OTHER):
        return -1
    # Search on the original string so the lookbehind can see before start.
    if _PLAIN_ARGS_AMBIGUOUS.search(text, start) is not None:
        return -1
    return len(text)


_STREAM_NONCALL_MARKERS = (
    _STREAM_SCAN_FAST
    and os.environ.get("UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS", "1").strip() != "0"
)
_THINK_PREFIX_TO_EXACT = {
    "<think": "<think>",
    "</think": "</think>",
    "[THINK": "[THINK]",
    "[/THINK": "[/THINK]",
}
_DEEPSEEK_TOOL_PREFIX = "<｜tool"
_NONCALL_ARGS_OTHER = tuple(
    _DEEPSEEK_TOOL_PREFIX if s == "<｜" else _THINK_PREFIX_TO_EXACT.get(s, s)
    for s in _PLAIN_ARGS_OTHER
    if s != "<function"
)
_PLAIN_ARGS_WORD_PREFIX_RE = re.compile(r"(?<=[\w-])\[ARGS\]")
_SENTINEL_FINDS = tuple(s for s in _STRIP_SENTINELS if s != _GEMMA_BARE_SENTINEL)
_SENTINEL_FINDS_NARROW = tuple(
    _DEEPSEEK_TOOL_PREFIX if s == "<｜" else _THINK_PREFIX_TO_EXACT.get(s, s)
    for s in _SENTINEL_FINDS
)


def _args_prefix_may_promote(start_idx: int, text: str, enabled_tool_names) -> bool:
    """``text[:start_idx]`` is immutable once ``[ARGS]`` arrives, so an unpromotable name stays so."""
    i = start_idx
    while i > 0 and (text[i - 1].isalnum() or text[i - 1] in "_-"):
        i -= 1
    if i >= 9 and text[i - 9 : i] == "[CALL_ID]":
        return True
    raw = text[i:start_idx].lstrip("-")
    if not raw:
        return False
    if _tool_healing._markerless_promotable(raw, enabled_tool_names):
        return True
    if "-" in raw:
        idx = raw.find("-")
        while idx >= 0:
            cand = raw[idx + 1 :].lstrip("-")
            if cand and _tool_healing._markerless_promotable(cand, enabled_tool_names):
                return True
            idx = raw.find("-", idx + 1)
    return False


def _stream_args_until(
    checked: int,
    text: str,
    enabled_tool_names = None,
) -> int:
    if not (_STREAM_SCAN_FAST and _STREAM_NONCALL_MARKERS):
        return _stream_plain_args_until(checked, text)
    if not checked and "[ARGS]" not in text:
        return -1
    start = max(0, checked - _PLAIN_ARGS_OVERLAP)
    if _stream_function_pos(text, start) >= 0:
        return -1
    if any(text.find(other, start) >= 0 for other in _NONCALL_ARGS_OTHER):
        return -1
    call = _MENTION_CALL.search(text, start)
    if call is not None and call.end() < len(text):
        return -1
    for match in _PLAIN_ARGS_WORD_PREFIX_RE.finditer(text, start):
        if _args_prefix_may_promote(match.start(), text, enabled_tool_names):
            return -1
    if call is not None:
        return min(len(text), call.start() + _PLAIN_ARGS_OVERLAP)
    return len(text)


_STREAM_TAG_MENTIONS = (
    _STREAM_SCAN_FAST and os.environ.get("UNSLOTH_STUDIO_STREAM_TAG_MENTIONS", "1").strip() != "0"
)
_MENTION_TRIGGERS = _PLAIN_ARGS_OTHER + ("[ARGS]",)
_MENTION_CALL = re.compile(r"call(?<!\wcall)\s*(?=:|\Z)")


class _StreamTagMentions:
    """Unchanged only while all triggers sit inside completed mentions."""

    __slots__ = ("seen", "resume", "checks", "misses", "hits", "names", "local")

    def __init__(self):
        self.seen = self.checks = self.misses = self.hits = 0
        self.resume = -1
        self.names = None
        self.local = (
            _stream_call_filter.MentionFloor() if _stream_call_filter.STREAM_CALL_NAME else None
        )

    def _clean(self, text: str, start: int) -> bool:
        if _stream_call_filter.STREAM_CALL_NAME:
            ok, resume = _stream_call_filter.mention_clean_fast(
                text,
                start,
                self.names,
                overlap = _PLAIN_ARGS_OVERLAP,
                function_pos = _stream_function_pos,
            )
            if not ok:
                return False
        else:
            if any(text.find(s, start) >= 0 for s in _MENTION_TRIGGERS):
                return False
            # A Gemma colon can follow any amount of whitespace, so keep a pending ``call`` in range.
            call = _MENTION_CALL.search(text, start)
            if call is not None and call.end() < len(text):
                return False
            resume = max(start, len(text) - _PLAIN_ARGS_OVERLAP)
            if call is not None:
                resume = min(resume, call.start())
        self.resume = resume
        self.hits += 1
        if self.hits == 1:
            import logging
            logging.getLogger(__name__).debug("Studio stream tag mentions: incremental hits=1")
        return True

    def unchanged(self, text: str) -> bool:
        old, self.seen = self.seen, len(text)
        if self.resume >= 0 and self._clean(text, self.resume):
            return True
        local = self.local
        if local is not None and self.resume >= 0:
            local.advance(text, self.resume)
        self.resume = -1
        # 16 misses in a row stop all checks; a new mention needs a new backtick.
        if self.misses >= 16 or text.find("`", old) < 0:
            return False
        self.checks += 1
        self.misses += 1
        if local is not None and local.usable:
            return self._unchanged_from_floor(text, local)
        spans = _tool_healing.tag_mention_spans(text)
        if not spans or _BLOCKED_BODY_MASK in text:
            return False
        parts = []
        prev = 0
        for lo, hi in spans:
            parts.append(text[prev:lo])
            parts.append(" " * (hi - lo))
            prev = hi
        parts.append(text[prev:])
        if not self._clean("".join(parts), 0):
            return False
        self.resume = max(prev, self.resume)
        self.misses = 0
        return True

    def _unchanged_from_floor(self, text: str, local) -> bool:
        floor = local.floor
        sub = text[floor:]
        spans = [(lo + floor, hi + floor) for lo, hi in _tool_healing.tag_mention_spans(sub)]
        local.spans = spans
        if not (spans or local.settled_spans) or _BLOCKED_BODY_MASK in text:
            return False
        parts = [text[:floor]]
        prev = floor
        for lo, hi in spans:
            parts.append(text[prev:lo])
            parts.append(" " * (hi - lo))
            prev = hi
        parts.append(text[prev:])
        if not self._clean("".join(parts), floor):
            return False
        last = spans[-1][1] if spans else local.settled_end
        self.resume = max(last, self.resume)
        self.misses = 0
        return True


def _stream_function_pos(text: str, start: int) -> int:
    if not _STREAM_SCAN_FAST:
        return text.find("<function", start)
    if _STREAM_XML_PREFIX:
        marker = _STREAM_XML_FUNCTION_REPR if _STREAM_FUNCTION_REPR else _STREAM_XML_FUNCTION
    else:
        marker = _STREAM_FUNCTION_MARKER
    match = marker.search(text, start)
    return match.start() if match else -1


def _first_sentinel(
    text: str,
    start: int,
    enabled_tool_names = None,
) -> int:
    """A bare call counts if its name is removable or still partial, else prose forces a full strip per token."""
    best = -1
    literals = (
        _SENTINEL_FINDS_NARROW if _STREAM_SCAN_FAST and _STREAM_NONCALL_MARKERS else _SENTINEL_FINDS
    )
    for sentinel in literals:
        if sentinel == "<function":
            found = _stream_function_pos(text, start)
        elif sentinel == "<tool_call" and _STREAM_SCAN_FAST and _STREAM_XML_PREFIX:
            match = _STREAM_XML_TOOL_CALL.search(text, start)
            found = match.start() if match else -1
        else:
            found = text.find(sentinel, start)
        if found >= 0 and (best < 0 or found < best):
            best = found
    at = start
    while True:
        found = text.find(_GEMMA_BARE_SENTINEL, at)
        if found < 0 or (0 <= best <= found):
            return best
        if _GEMMA_BARE_TC_PREFIX_RE.match(text, found):
            return found
        m = _GEMMA_BARE_TC_RE.match(text, found)
        if m is not None and _markerless_promotable(m.group(1), enabled_tool_names):
            return found
        at = found + len(_GEMMA_BARE_SENTINEL)


def _is_provisional_call(text: str, found: int) -> bool:
    """A bare call qualifies only while it ends the buffer; otherwise it would pin the strip."""
    return text.startswith(_GEMMA_BARE_SENTINEL, found) and not _GEMMA_BARE_TC_RE.match(text, found)


def _unmatched_think_closer(text: str, start: int = 0) -> int:
    """A stray closer makes strip_outside_think span from offset 0, so that offset must not shift."""
    best = -1
    for opener, closer in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        close_at = text.find(closer, start)
        if close_at < 0:
            continue
        open_at = text.find(opener, start)
        if 0 <= open_at < close_at:
            continue
        if best < 0 or close_at < best:
            best = close_at
    return best


def _safe_cut(text: str, first: int) -> int:
    """Snaps to line start for the ^ fence anchor; rehearsal reaches back to its name."""
    if first <= 0:
        return 0
    if len(text) > _tool_healing._MAX_BRACKET_SCAN_CHARS:
        return 0
    cut = first
    if text.startswith("[ARGS]", first):
        while cut > 0 and not text[cut - 1].isspace():
            cut -= 1
    cut = text.rfind("\n", 0, cut) + 1
    head = text[:cut]
    if "`" in head or "~" in head:
        return 0
    close_at = _unmatched_think_closer(text)
    if 0 <= close_at and first < close_at:
        return 0
    # Cutting inside an open <parameter> would turn a literal nested <function> into an opener.
    if "<param" in head and _inside_open_parameter(text, cut):
        return 0
    return cut


class StreamingMarkupStripper:
    """Append-only: use one instance per buffer and call ``reset()`` before a new one."""

    __slots__ = (
        "_enabled_tool_names",
        "_seg_final",
        "_scanned_upto",
        "_first",
        "_floor",
        "_floor_out",
        "_floor_identity",
        "_degenerate",
        "_open_at",
        "_open_scanned",
        "_seen_len",
        "_seen_head",
        "_seen_mid",
        "_seen_tail",
        "_mentions",
        "_args_checked",
        "_pipe_checked",
        "_gate_on",
        "_gate_out",
        "_gate_dead",
        "_gate_from",
        "_gate_triggers",
        "_gate_scanned",
        "_gate_call_ws",
    )

    def __init__(
        self,
        enabled_tool_names: Optional[set] = None,
        *,
        seg_final: bool = True,
    ):
        self._enabled_tool_names = enabled_tool_names
        # End-of-turn strip arms: on for tool loops, where partial markup must never render; off for the final answer.
        self._seg_final = seg_final
        self._reset()

    def _reset(self):
        self._scanned_upto = 0
        self._first = -1
        # Settled prefix: text below ``_floor`` is final, and ``_floor_out`` is its output.
        self._floor = 0
        self._floor_out = ""
        self._floor_identity = True
        self._degenerate = False
        self._open_at = -1
        self._open_scanned = 0
        self._mentions = _StreamTagMentions() if _STREAM_TAG_MENTIONS else None
        if self._mentions is not None:
            self._mentions.names = self._enabled_tool_names
        self._args_checked = 0 if _STREAM_SCAN_FAST and _STREAM_PLAIN_ARGS else -1
        self._pipe_checked = (
            0
            if _STREAM_NONCALL_MARKERS
            and _STREAM_SCAN_FAST
            and _stream_call_filter.STREAM_PIPE_CALLS
            else -1
        )
        self._seen_len = -1
        self._seen_head = ""
        self._seen_mid = ""
        self._seen_tail = ""
        self._gate_on = False
        self._gate_out = ""
        # (floor, first) the gate can never arm for; append-only growth cannot undo its reason.
        self._gate_dead = None
        self._gate_from = 0
        self._gate_triggers = _OPEN_CALL_TRIGGERS
        self._gate_scanned = 0
        # Where a ``call`` followed only by whitespace so far resumes its colon check, else -1.
        self._gate_call_ws = -1

    def _gate_clean(self, text: str) -> bool:
        n = len(text)
        triggers = self._gate_triggers
        overlap = (
            _OPEN_CALL_TRIGGER_MAX_LEN
            if triggers is _OPEN_CALL_TRIGGERS
            else _OPEN_BODY_TRIGGER_MAX_LEN
        )
        lo = self._gate_scanned - overlap + 1
        if lo < self._gate_from:
            lo = self._gate_from
        for trigger in triggers:
            if text.find(trigger, lo) >= 0:
                return False
        at = self._gate_call_ws
        if at >= 0:
            at = _OPEN_CALL_WS_RE.match(text, at).end()
            if at < n:
                if text[at] == ":":
                    return False
                at = -1
            self._gate_call_ws = at
        lo = self._gate_scanned - len(_GEMMA_BARE_SENTINEL) + 1
        found = text.find(_GEMMA_BARE_SENTINEL, lo if lo > self._gate_from else self._gate_from)
        while found >= 0:
            at = _OPEN_CALL_WS_RE.match(text, found + len(_GEMMA_BARE_SENTINEL)).end()
            if at == n:
                self._gate_call_ws = at
                break
            if text[at] == ":":
                return False
            found = text.find(_GEMMA_BARE_SENTINEL, found + 1)
        self._gate_scanned = n
        return True

    def _gate_try_arm(self, text: str, seg_start: int, out: str, seg_out: str):
        """Arms only when the segment strips to its prefix (``seg_final``) or itself until a trigger arrives."""
        key = (self._floor, self._first)
        if self._gate_dead == key:
            return
        start = self._floor + self._first
        prefix = text[seg_start:start]
        if (
            # ``<param`` in the kept head makes the cut depend on later text (``_inside_open_parameter``).
            text.find("<param", self._floor, seg_start) >= 0
            or "<" in prefix
            or "[" in prefix
            or "{" in prefix
            or _has_gemma_bare_trigger(prefix)
            or len(text) - self._floor > _tool_healing._MAX_BRACKET_SCAN_CHARS
            # Holding the caller's buffer would make each of its appends a copy.
            or (self._seg_final and out is text)
        ):
            self._gate_dead = key
            return
        triggers = _OPEN_BODY_TRIGGERS
        if text.startswith(_OPEN_CALL_OPENER, start):
            body = start + len(_OPEN_CALL_OPENER)
            nxt = _OPEN_CALL_WS_RE.match(text, body).end()
            if nxt == len(text):
                return
            if text[nxt] == "{":
                triggers = _OPEN_CALL_TRIGGERS
            elif text[nxt] == "<":
                fn = _OPEN_FUNCTION_OPENER_RE.match(text, nxt)
                if fn is not None:
                    body = fn.end()
                elif text.find(">", nxt) < 0:
                    return
        else:
            fn = _OPEN_FUNCTION_OPENER_RE.match(text, start)
            if fn is None:
                rest = len(text) - start
                if text.find(">", start) < 0 and (
                    (rest < len(_OPEN_CALL_OPENER) and _OPEN_CALL_OPENER.startswith(text[start:]))
                    or text.startswith("<function", start)
                ):
                    return
                self._gate_dead = key
                return
            body = fn.end()
        # Fail closed if the full strip just run disagrees with the reasoning above.
        if seg_out != (prefix if self._seg_final else text[seg_start:]):
            self._gate_dead = key
            return
        self._gate_from = body
        self._gate_triggers = triggers
        self._gate_scanned = body
        self._gate_call_ws = -1
        if not self._gate_clean(text):
            self._gate_dead = key
            return
        self._gate_on = True
        self._gate_out = out if self._seg_final else ""

    def _gate_hold(self, text: str):
        if len(text) - self._floor > _tool_healing._MAX_BRACKET_SCAN_CHARS or not self._gate_clean(
            text
        ):
            self._gate_on = False
            self._gate_out = ""
            self._gate_dead = (self._floor, self._first)
            return None
        if self._seg_final:
            return self._gate_out
        return text if self._floor_identity else self._floor_out + text[self._floor :]

    def _think_block(self, text: str, first: int) -> str:
        """Fires only if the opener is the first sentinel and the body has no other markup; a closer in args is data."""
        for opener, closer in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
            if text.startswith(opener, first):
                break
        else:
            return ""
        body_start = first + len(opener)
        # Overlap so a closer or sentinel split across two appends is still seen.
        resume = body_start
        if self._open_at == first and self._open_scanned > body_start:
            resume = max(body_start, self._open_scanned - _SENTINEL_MAX_LEN + 1)
        end = text.find(closer, resume)
        if end < 0:
            # Scan from ``resume``: restarting at the opener each token is quadratic on reasoning bodies.
            if _first_sentinel(text, resume, self._enabled_tool_names) >= 0:
                self._open_at = -1
                return ""
            self._open_at = first
            self._open_scanned = len(text)
            return "open"
        self._open_at = -1
        end += len(closer)
        body = text[self._floor : end]
        if (
            _first_sentinel(
                body.replace(opener, "").replace(closer, ""), 0, self._enabled_tool_names
            )
            >= 0
        ):
            return ""
        settled = self._full_strip(body)
        self._floor_out += settled
        self._floor_identity = self._floor_identity and settled == body
        self._floor = end
        self._first = -1
        self._scanned_upto = end
        return "settled"

    def _needs_whole_buffer(self, text: str) -> bool:
        """Splitting could cut answer text when a Gemma call or stray closer is present."""
        return _promotable_gemma_call_pos(text, self._floor, self._enabled_tool_names) >= 0 or (
            self._floor > 0 and _unmatched_think_closer(text, self._floor) >= 0
        )

    def _full_strip(self, text: str) -> str:
        def _seg(segment: str, is_last: bool) -> str:
            return strip_segment(
                segment,
                seg_final = is_last and self._seg_final,
                enabled_tool_names = self._enabled_tool_names,
            )

        # Mask like strip_tool_markup; emitted snapshots are append-only and can't be repaired.
        masked, bodies = _mask_blocked_bodies(text, self._enabled_tool_names, mentions = True)
        result = _tool_healing.strip_outside_think(masked, _seg)
        if not bodies:
            return result
        restored = _unmask_blocked_bodies(result, bodies)
        return restored if restored is not None else _tool_healing.strip_outside_think(text, _seg)

    def reset(self):
        """Call before new buffers: _is_extension samples the ends, so another buffer can pass."""
        self._reset()

    def _note(self, text: str):
        """Keep samples, not the buffer: a held reference makes CPython copy on every += append."""
        self._seen_len = len(text)
        self._seen_head = text[:_EXTENSION_SAMPLE]
        self._seen_tail = text[-_EXTENSION_SAMPLE:]
        mid = len(text) // 2
        self._seen_mid = text[mid : mid + _EXTENSION_SAMPLE]

    def _is_extension(self, text: str) -> bool:
        end = self._seen_len
        if end < 0:
            return True
        if len(text) < end:
            return False
        sample = _EXTENSION_SAMPLE
        if text[:sample] != self._seen_head:
            return False
        if text[end - sample : end] != self._seen_tail:
            return False
        mid = end // 2
        return text[mid : mid + sample] == self._seen_mid

    def strip(self, text: str) -> str:
        if not self._is_extension(text):
            self._reset()

        if self._gate_on:
            out = self._gate_hold(text)
            if out is not None:
                self._note(text)
                return out

        if self._degenerate:
            # Keep the first sentinel and settled prefix: a later mention or partial opener must see the same history.
            if not self._floor and self._pipe_checked >= 0:
                self._pipe_checked = _stream_call_filter.pipe_text_until(self._pipe_checked, text)
                if self._pipe_checked == len(text):
                    return self._unchanged(text)
            if self._floor and not self._needs_whole_buffer(text):
                seg = self._full_strip(text[self._floor :])
                out = self._floor_out + seg
                self._gate_try_arm(text, self._floor, out, seg)
            else:
                out = self._full_strip(text)
                if not self._floor:
                    self._gate_try_arm(text, 0, out, out)
            self._note(text)
            return out

        while True:
            if self._first < 0:
                resume = self._scanned_upto - _SENTINEL_MAX_LEN + 1
                found = _first_sentinel(
                    text,
                    resume if resume > self._floor else self._floor,
                    self._enabled_tool_names,
                )
                if found < 0:
                    self._scanned_upto = len(text)
                    return self._unchanged(text)
                if _is_provisional_call(text, found):
                    # A call at buffer end may be provisional: commit nothing and resume here.
                    self._scanned_upto = found
                    return self._unchanged(text)
                self._first = found - self._floor
            if self._args_checked >= 0 and not self._floor:
                self._args_checked = _stream_args_until(
                    self._args_checked, text, self._enabled_tool_names
                )
                if self._args_checked >= 0:
                    return self._unchanged(text)
            if self._mentions is not None and not self._floor and self._mentions.unchanged(text):
                return self._unchanged(text)
            state = self._think_block(text, self._floor + self._first)
            if state == "open":
                return self._unchanged(text)
            if state != "settled":
                break

        tail = text[self._floor :]
        self._degenerate = self._first == 0
        # Not cached: the run before the sentinel may still have been streaming.
        cut = _safe_cut(tail, self._first)
        if (cut or self._floor) and self._needs_whole_buffer(text):
            out = self._full_strip(text)
            self._note(text)
            return out
        seg = self._full_strip(tail[cut:]) if cut else self._full_strip(tail)
        stripped = tail[:cut] + seg if cut else seg
        out = self._floor_out + stripped if self._floor else stripped
        self._gate_try_arm(text, self._floor + cut, out, seg)
        self._note(text)
        return out

    def _unchanged(self, text: str) -> str:
        self._note(text)
        # With nothing removed, return the passed string, keeping no reference so the caller can grow it in place.
        return text if self._floor_identity else self._floor_out + text[self._floor :]


def has_tool_signal(text: str) -> bool:
    return any(s in text for s in TOOL_XML_SIGNALS)


# A Qwen/Hermes envelope whose args carry DeepSeek/Kimi markers must parse as the outer call.
_EMBEDDED_MARKER_RE = re.compile(
    _DEEPSEEK_OPEN_RE_SRC
    + "|"
    + re.escape(_KIMI_SECTION_BEGIN)
    + "|"
    + re.escape(_KIMI_CALL_BEGIN)
    + "|"
    + re.escape(_MINIMAX_BLOCK_OPEN)
    + "|"
    + re.escape(_LFM_CALL_START)
)
# The lookahead mirrors the ``_TOOL_ALL_PATS`` python_tag arm so a prose mention is not one.
_OUTER_ENVELOPE_OPEN_RE = re.compile(
    r'<tool_call>|<function(?:=|\s+name=")|<\|tool_call>'
    r"|<\|python_tag\|>(?=\s*(?:\{|[A-Za-z_][\w.]*\())"
)
# Each spans to its real final close so a literal close tag inside a value is data.
_OUTER_ENVELOPE_CLOSED_PATS = (
    re.compile(r"<tool_call>(?:(?!<tool_call>).)*</tool_call>", re.DOTALL),
    _TOOL_CLOSED_PATS[1],
    re.compile(r"<\|tool_call>.*?<tool_call\|>", re.DOTALL),
)


def _marker_inside_leading_envelope(content: str, enabled_tool_names: Optional[set] = None) -> bool:
    first_marker = _EMBEDDED_MARKER_RE.search(content)
    if first_marker is None:
        return False
    # A leading bare-JSON or Mistral call is an outer envelope too: markers in its arguments are data.
    i = 0
    n = len(content)
    while i < n and content[i] in " \t\n\r":
        i += 1
    if content.startswith("{", i):
        end = _balanced_brace_end(content, i)
        if end is not None and i < first_marker.start():
            name = _top_level_bare_json_name(content[i : end + 1])
            if name is not None and (enabled_tool_names is None or name in enabled_tool_names):
                return True
            if name is not None and first_marker.start() <= end:
                # Disabled-name leading objects are prose: markers inside stay data; later ones go to the pre-pass.
                return True
    elif content.startswith(_MISTRAL_TRIGGER, i):
        end = _mistral_region_end(content, i)
        if end is not None and i < first_marker.start():
            return True
    required_pairs = (
        ("</tool_call>", "<tool_call>"),
        ("</function>", "<function"),
        ("<tool_call|>", "<|tool_call>"),
    )
    for _pat, (token, opener) in zip(_OUTER_ENVELOPE_CLOSED_PATS, required_pairs):
        first_opener = content.find(opener)
        if first_opener < 0:
            continue
        last_close = content.rfind(token)
        if last_close < 0:
            continue
        m = _pat.search(content, 0, last_close + len(token))
        if m is not None and m.start() < first_marker.start():
            return True
    residue = content
    for _pat, (token, opener) in zip(_OUTER_ENVELOPE_CLOSED_PATS, required_pairs):
        first_opener = residue.find(opener)
        if first_opener < 0:
            continue
        last_close = residue.rfind(token)
        if last_close < 0:
            continue
        scan_end = last_close + len(token)
        if scan_end == len(residue):
            residue = _pat.sub("", residue)
        else:
            residue = _pat.sub("", residue[:scan_end]) + residue[scan_end:]
    marker = _EMBEDDED_MARKER_RE.search(residue)
    if marker is None:
        return True
    opener = _OUTER_ENVELOPE_OPEN_RE.search(residue)
    return opener is not None and opener.start() < marker.start()


def _mistral_region_end(
    text: str,
    idx: int,
    *,
    open_envelope_runs_to_eof: bool = False,
) -> int | None:
    """A streaming open envelope counts as reaching EOF; refusing it runs a wrapper quoted inside."""
    n = len(text)
    i = idx + len(_MISTRAL_TRIGGER)
    while i < n and text[i] in " \t\n\r":
        i += 1
    if i < n and text[i] == "[":
        end = _balanced_bracket_end(text, i)
        if end is None:
            return n if open_envelope_runs_to_eof else None
        return end + 1
    if i < n and text[i] == "{":
        end = _balanced_brace_end(text, i)
        if end is None:
            return n if open_envelope_runs_to_eof else None
        return end + 1
    name_match = _MISTRAL_V11_NAME_RE.match(text, i)
    if not name_match:
        return None
    i = name_match.end()
    while i < n and text[i] in " \t\n\r":
        i += 1
    i = _skip_mistral_call_id(text, i)
    if text.startswith(_MISTRAL_ARGS_MARKER, i):
        i += len(_MISTRAL_ARGS_MARKER)
        while i < n and text[i] in " \t\n\r":
            i += 1
    if i >= n or text[i] != "{":
        return None
    end = _balanced_brace_end(text, i)
    return None if end is None else end + 1


def _xml_signal_inside_leading_mistral(content: str) -> bool:
    """A Mistral call that comes first owns the turn: later XML is not promoted over it."""
    trig = content.find(_MISTRAL_TRIGGER)
    if trig < 0:
        return False
    first_xml = _first_foreign_tool_signal(content)
    if first_xml is not None and first_xml < trig:
        return False
    return _mistral_region_end(content, trig, open_envelope_runs_to_eof = True) is not None


def _parse_bare_rehearsals(
    content: str,
    *,
    id_offset: int = 0,
    enabled_tool_names: Optional[set] = None,
) -> list[dict]:
    out: list[dict] = []
    think_spans = _tool_healing._think_spans_outside_tool_markup(content)
    for start, end, kind, m in _tool_healing._iter_bracket_spans(
        content, enabled_tool_names = enabled_tool_names
    ):
        if kind != "rehearsal":
            continue
        if any(s <= start < e for s, e in think_spans):
            continue
        try:
            payload = json.loads(content[m.end() : end])
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": m.group(1), "arguments": json.dumps(payload)},
            }
        )
    return out


_ATTR_FUNC_OPEN_RE = re.compile(r'<function\s+name="')


def _first_foreign_tool_signal(content: str) -> int | None:
    first = None
    for sig in ("<tool_call>", "<|tool_call>", "<function=", "<|python_tag|>"):
        p = content.find(sig, 0, len(content) if first is None else first + len(sig) - 1)
        if p >= 0 and (first is None or p < first):
            first = p
    if first is not None and content.find("<", 0, first) < 0:
        return first
    attr = _ATTR_FUNC_OPEN_RE.search(content)
    if attr is not None and (first is None or attr.start() < first):
        first = attr.start()
    marker = _EMBEDDED_MARKER_RE.search(content)
    if marker is not None and (first is None or marker.start() < first):
        first = marker.start()
    return first


def _xml_signal_inside_leading_bare_json(content: str) -> bool:
    """A signal quoted inside a leading bare-JSON call or answer is data, not a call."""
    i = 0
    n = len(content)
    while i < n and content[i] in " \t\n\r":
        i += 1
    if i >= n or content[i] not in "{[":
        return False
    if content[i] == "[":
        end = _balanced_bracket_end(content, i)
        if end is None:
            return False
        try:
            json.loads(content[i : end + 1])
        except ValueError:
            return False
        first_xml = _first_foreign_tool_signal(content)
        trig = content.find(_MISTRAL_TRIGGER)
        if trig >= 0 and (first_xml is None or trig < first_xml):
            first_xml = trig
        return first_xml is not None and i < first_xml < end
    end = _balanced_brace_end(content, i)
    if end is None:
        return False
    if _top_level_bare_json_name(content[i : end + 1]) is None:
        try:
            json.loads(content[i : end + 1])
        except ValueError:
            return False
    first_xml = _first_foreign_tool_signal(content)
    trig = content.find(_MISTRAL_TRIGGER)
    if trig >= 0 and (first_xml is None or trig < first_xml):
        first_xml = trig
    return first_xml is not None and i < first_xml


def _signal_inside_leading_wrapperless_gemma(
    content: str, enabled_tool_names: Optional[set]
) -> bool:
    first = _first_foreign_tool_signal(content)
    trig = content.find(_MISTRAL_TRIGGER)
    if trig >= 0 and (first is None or trig < first):
        first = trig
    if first is None:
        return False
    cursor = 0
    while True:
        m = _GEMMA_BARE_TC_RE.search(content, cursor)
        if m is None or m.start() > first:
            return False
        if not _markerless_promotable(m.group(1), enabled_tool_names):
            cursor = m.end()
            continue
        end = _gemma_body_brace_end(content, m.end() - 1)
        if end is None:
            return False
        if m.end() - 1 < first <= end:
            return True
        # A call that closes before the signal still owns the turn; name-agnostic mode keeps inside-only.
        return enabled_tool_names is not None and end < first


def _inside_leading_markerless_body(
    content: str, signal: int, enabled_tool_names: Optional[set]
) -> bool:
    """Inside the body only; a call closed before the signal leaves a real call that must still run."""
    cursor = 0
    while True:
        gem = _GEMMA_BARE_TC_RE.search(content, cursor)
        reh = (
            _tool_healing._REHEARSAL_RE.search(content, cursor)
            if content.find("[ARGS]", cursor) >= 0
            else None
        )
        m = min((x for x in (gem, reh) if x is not None), key = lambda x: x.start(), default = None)
        if m is None or m.start() > signal:
            return False
        if not _markerless_promotable(m.group(1), enabled_tool_names):
            cursor = m.end()
            continue
        if m is gem:
            body, end = m.end() - 1, _gemma_body_brace_end(content, m.end() - 1)
        else:
            body, end = m.end(), _tool_healing._balanced_json_span(content, m.end())
        return end is not None and body < signal <= end


def _disabled_gemma_call_end_containing_signal(
    content: str, enabled_tool_names: Optional[set]
) -> int | None:
    """End of the first non-promotable Gemma call holding the first foreign signal, else None; the caller drops it."""
    first = _first_foreign_tool_signal(content)
    trig = content.find(_MISTRAL_TRIGGER)
    if trig >= 0 and (first is None or trig < first):
        first = trig
    if first is None:
        return None
    cursor = 0
    while True:
        m = _GEMMA_BARE_TC_RE.search(content, cursor)
        if m is None or m.start() > first:
            return None
        if _markerless_promotable(m.group(1), enabled_tool_names):
            return None
        end = _gemma_body_brace_end(content, m.end() - 1)
        if end is None:
            cursor = m.end()
            continue
        if m.end() - 1 < first <= end:
            return end + 1
        cursor = end + 1


def parse_tool_calls_from_text(
    content: str,
    *,
    id_offset: int = 0,
    allow_incomplete: bool = True,
    enabled_tool_names: Optional[set] = None,
) -> list[dict]:
    """First match wins. allow_incomplete heals truncated calls; enabled_tool_names gates markerless forms."""
    # Loop, not recurse: one level per JSONL line hit RecursionError.
    while True:
        # Drop [THINK] before dispatch: a rehearsed call inside it must never be promoted.
        content = _strip_mistral_reasoning(content)

        # Equal-length mask keeps spans valid; wrapped calls nested in blocked args stay data.
        content, _blocked_bodies = _mask_blocked_bodies(content, enabled_tool_names, think = True)

        skipped = False
        while _xml_signal_inside_leading_bare_json(content):
            calls = _parse_llama3_bare_json(
                content, id_offset = id_offset, enabled_tool_names = enabled_tool_names
            )
            if calls:
                return calls
            i = 0
            while i < len(content) and content[i] in " \t\n\r":
                i += 1
            end = (_balanced_brace_end if content[i] == "{" else _balanced_bracket_end)(content, i)
            content = content[end + 1 :]
            skipped = True
        if skipped:
            continue

        # Runs before the Mistral guard, or a quoted [TOOL_CALLS] in its body steals the turn.
        if _signal_inside_leading_wrapperless_gemma(content, enabled_tool_names):
            calls = _parse_gemma_tool_calls(
                content,
                id_offset = id_offset,
                allow_incomplete = allow_incomplete,
                enabled_tool_names = enabled_tool_names,
            )
            if calls:
                return calls

        # Drop disabled bare Gemma calls before the Mistral guard parses a quoted trigger.
        _prose_end = _disabled_gemma_call_end_containing_signal(content, enabled_tool_names)
        if _prose_end is None:
            break
        content = content[_prose_end:]

    if _xml_signal_inside_leading_mistral(content):
        calls = _parse_mistral_tool_calls(
            content, id_offset = id_offset, allow_incomplete = allow_incomplete
        )
        if calls:
            # A bare rehearsal after the Mistral call is a peer call; promote it too.
            calls.extend(
                _parse_bare_rehearsals(
                    content,
                    id_offset = id_offset + len(calls),
                    enabled_tool_names = enabled_tool_names,
                )
            )
            return calls

    if not _marker_inside_leading_envelope(content, enabled_tool_names):
        # Dispatch by earliest opener so a quoted example inside the other format cannot hijack the turn.
        _ds = _DEEPSEEK_BEGIN_RE.search(content)
        _ds_pos = _ds.start() if _ds else len(content)
        _km_section = content.find(_KIMI_SECTION_BEGIN)
        _km_bare = content.find(_KIMI_CALL_BEGIN)
        _km_pos = min(p for p in (_km_section, _km_bare, len(content)) if p >= 0)
        _mm_pos = content.find(_MINIMAX_BLOCK_OPEN)
        _lfm_pos = content.find(_LFM_CALL_START)
        pre_pass = [
            (_ds_pos, _parse_deepseek_tool_calls),
            (_km_pos, _parse_kimi_tool_calls),
            (_mm_pos if _mm_pos >= 0 else len(content), _parse_minimax_tool_calls),
            (_lfm_pos if _lfm_pos >= 0 else len(content), _parse_lfm_tool_calls),
        ]
        pre_pass.sort(key = lambda pair: pair[0])
        for _pos, parser in pre_pass:
            calls = parser(content, id_offset = id_offset, allow_incomplete = allow_incomplete)
            if calls:
                return calls

    # tool_healing does not know the attribute form, so a quoted <tool_call> would beat it.
    attr = _ATTR_FUNC_OPEN_RE.search(content)
    if attr is not None:
        first_other = None
        for sig in (
            "<tool_call>",
            "<|tool_call>",
            "<function=",
            "<|python_tag|>",
            _MISTRAL_TRIGGER,
        ):
            p = content.find(sig)
            if p >= 0 and (first_other is None or p < first_other):
                first_other = p
        if first_other is None or attr.start() < first_other:
            calls = _parse_function_xml(
                content, id_offset = id_offset, allow_incomplete = allow_incomplete
            )
            if calls:
                return calls

    py_tag = content.find(_LLAMA3_PYTHON_TAG)
    if py_tag >= 0:
        first_other = None
        for sig in ("<tool_call>", "<|tool_call>", "<function=", _MISTRAL_TRIGGER):
            p = content.find(sig)
            if p >= 0 and (first_other is None or p < first_other):
                first_other = p
        attr = _ATTR_FUNC_OPEN_RE.search(content)
        if attr is not None and (first_other is None or attr.start() < first_other):
            first_other = attr.start()
        if first_other is None or py_tag < first_other:
            calls = _parse_llama3_python_tag(
                content, id_offset = id_offset, allow_incomplete = allow_incomplete
            )
            if calls:
                return calls

    # tool_healing dispatches by opener, so a wrapper quoted in a rehearsal's args would win.
    _reh_signal = _first_foreign_tool_signal(content)
    if _reh_signal is not None and _inside_leading_markerless_body(
        content, _reh_signal, enabled_tool_names
    ):
        calls = _parse_bare_rehearsals(
            content, id_offset = id_offset, enabled_tool_names = enabled_tool_names
        )
        if calls:
            return calls

    calls = _tool_healing.parse_tool_calls_from_text(
        content,
        id_offset = id_offset,
        allow_incomplete = allow_incomplete,
        enabled_tool_names = enabled_tool_names,
    )
    if calls:
        return calls

    # Only when tool_healing found nothing, so a strict-rejected call is not re-healed.
    fallback_content = content
    coverage = _tool_healing.marker_coverage(content)
    if allow_incomplete:
        # An unreadable call must not run in another reading either, up to its close tag.
        _mended, moved, unread = _tool_healing._mend_call_tags(content)
        end = 0
        for start in sorted(_tool_healing._unmoved(moved, pos) for pos in unread):
            if start >= end:
                wrapped = content[:start].rstrip().endswith("<tool_call>")
                close = content.find("</tool_call>" if wrapped else "</function>", start)
                end = close if close >= 0 else len(content)
                coverage.append((start, end))
    if coverage:
        chars = list(content)
        for cov_start, cov_end in coverage:
            for i in range(cov_start, min(cov_end, len(chars))):
                chars[i] = " "
        fallback_content = "".join(chars)
    for parser in (
        _parse_glm_tool_calls,
        _parse_function_xml,
        _parse_llama3_python_tag,
        _parse_mistral_tool_calls,
    ):
        calls = parser(fallback_content, id_offset = id_offset, allow_incomplete = allow_incomplete)
        if calls:
            return calls

    # Only a leading call object matches, so ``call:NAME{...}`` in its args stays data.
    calls = _parse_llama3_bare_json(
        fallback_content, id_offset = id_offset, enabled_tool_names = enabled_tool_names
    )
    if calls:
        return calls

    calls = _parse_gemma_tool_calls(
        fallback_content,
        id_offset = id_offset,
        allow_incomplete = allow_incomplete,
        enabled_tool_names = enabled_tool_names,
    )
    if calls or not allow_incomplete:
        return calls
    return _parse_closed_call_unescaped_quotes(content, id_offset = id_offset)


_ONE_STRING_ARG_CALL_RE = re.compile(
    r'\A\s*\{\s*"name"\s*:\s*"([\w.\-]+)"\s*,\s*"(?:arguments|parameters)"\s*:\s*'
    r'\{\s*"([A-Za-z_][\w\-]*)"\s*:\s*"(.*)"\s*\}\s*\}\s*\Z',
    re.DOTALL,
)
# A lost second argument or outer key leaves the value's end unknowable, so it is refused.
_SECOND_KEY_RE = re.compile(
    r'"[\s}\]]*,\s*(?:"[A-Za-z_][\w\-]*"|\'[A-Za-z_][\w\-]*\'|[A-Za-z_][\w\-]*)\s*:'
)


def _escape_bare_quotes(raw: str) -> str:
    """If bare quotes: backslash-quote is the code's escape, other escapes JSON; else all JSON."""
    tokens: list[str] = []
    bare = False
    i, n = 0, len(raw)
    while i < n:
        if raw[i] == "\\" and i + 1 < n:
            tokens.append(raw[i : i + 2])
            i += 2
            continue
        bare = bare or raw[i] == '"'
        tokens.append(raw[i])
        i += 1
    if not bare:
        return raw
    return "".join('\\"' if tok == '"' else '\\\\\\"' if tok == '\\"' else tok for tok in tokens)


def _parse_closed_call_unescaped_quotes(content: str, *, id_offset: int) -> list[dict]:
    """Recovers only single-argument calls with unescaped quotes, outside reasoning and code fences."""
    out: list[dict] = []
    if _TC_JSON_START_RE.search(content) is None:
        return out
    think_spans = _tool_healing._think_spans_outside_tool_markup(content)
    code_spans = _tool_healing._code_spans(content)
    # Inside another marker's span (an unclosed call before it) the opener is that call's argument data.
    coverage = _tool_healing.marker_coverage(content)
    pos = 0
    while True:
        start = content.find(_OPEN_CALL_OPENER, pos)
        if start < 0:
            return out
        body_start = start + len(_OPEN_CALL_OPENER)
        end = content.find("</tool_call>", body_start)
        if end < 0:
            return out
        pos = end + len("</tool_call>")
        if (
            any(a <= start < b for a, b in think_spans)
            or any(a < start < b for a, b in coverage)
            or _tool_healing._in_code(code_spans, start)
        ):
            continue
        body = content[body_start:end]
        if _OPEN_CALL_OPENER in body:
            continue
        m = _ONE_STRING_ARG_CALL_RE.match(body)
        if m is None or _SECOND_KEY_RE.search(m.group(3)):
            continue
        try:
            value = json.loads('"' + _escape_bare_quotes(m.group(3)) + '"', strict = False)
        except (json.JSONDecodeError, ValueError):
            continue
        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": m.group(1), "arguments": json.dumps({m.group(2): value})},
            }
        )


def _loads_call_object(text: str, *, relaxed: bool = True):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return relaxed_json_object(text) if relaxed else None


def _call_object_end(
    text: str,
    start: int,
    relaxed: bool = True,
) -> "tuple[int | None, bool]":
    """A relaxed read also matches single-quoted strings, so a brace in one never ends the call."""
    if relaxed and relaxed_allowed_at(text, start):
        end = relaxed_object_end(text, start)
        if end is not None:
            return end, True
    return _balanced_brace_end(text, start), False


def _parse_tool_call_json(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    out: list[dict] = []
    relaxed = allow_incomplete
    for m in _TC_JSON_START_RE.finditer(content):
        brace_start = m.end() - 1
        end, relaxed = _call_object_end(content, brace_start, relaxed)
        if end is None:
            continue
        if not allow_incomplete and not content[end + 1 :].lstrip().startswith("</tool_call>"):
            continue
        obj = _loads_call_object(content[brace_start : end + 1], relaxed = relaxed)
        if not isinstance(obj, dict):
            continue
        name = obj.get("name", "")
        args = obj.get("arguments")
        if args is None:
            args = obj.get("parameters", {})
        if isinstance(args, dict):
            args_str = json.dumps(args)
        elif isinstance(args, str):
            args_str = args
        else:
            args_str = json.dumps({"value": args})
        if not name:
            continue
        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


_trim_param_value = _tool_healing._trim_param_value
_strip_param_close = _tool_healing._strip_param_close
_PARAM_CLOSE_TAGS = ("</parameter>", "</param>")
_json_object_body = _tool_healing._json_object_body


# Shared with _tool_healing._OpenParameterIndex so the two cannot drift.
_OPEN_PARAMETER_TAGS = {
    "param_start_re": _TC_PARAM_START_RE,
    "param_closers": ("</parameter>", "</param>"),
    "func_closers": ("</function>", "</tool_call>"),
}


def _inside_open_parameter(text: str, pos: int) -> bool:
    return _tool_healing._inside_open_parameter(text, pos, **_OPEN_PARAMETER_TAGS)


def _parse_function_xml(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    out: list[dict] = []
    mention_spans = _tool_healing.tag_mention_spans(content)
    # An opener inside an open parameter value is literal text, not a second call.
    inside = _tool_healing._OpenParameterIndex(content, **_OPEN_PARAMETER_TAGS).inside
    func_starts = [
        fm
        for fm in _TC_FUNC_START_RE.finditer(content)
        if not inside(fm.start()) and not _tool_healing.in_tag_mention(mention_spans, fm.start())
    ]
    for idx, fm in enumerate(func_starts):
        func_name = fm.group(1) or fm.group(2)
        body_start = fm.end()
        next_func = func_starts[idx + 1].start() if idx + 1 < len(func_starts) else len(content)
        # The first close outside an open parameter ends the call (mirrors _strip_function_xml_calls).
        close_match = None
        for cm in _TC_END_TAG_RE.finditer(content, body_start, next_func):
            if not inside(cm.start()):
                close_match = cm
                break
        has_close = close_match is not None
        if has_close:
            body_end = close_match.start()
        else:
            body_end = min(len(content), next_func)
        if not allow_incomplete and not has_close:
            continue
        body = content[body_start:body_end]
        if body.rstrip().endswith("</function>"):
            body = _TC_FUNC_CLOSE_RE.sub("", body)

        args: dict = {}
        param_unclosed = False
        body_inside = _tool_healing._OpenParameterIndex(body, **_OPEN_PARAMETER_TAGS).inside
        param_starts = [
            pm for pm in _TC_PARAM_START_RE.finditer(body) if not body_inside(pm.start())
        ]
        if len(param_starts) == 1:
            pm = param_starts[0]
            raw_val = body[pm.end() :]
            param_closed = raw_val.rstrip().endswith(_PARAM_CLOSE_TAGS)
            if not param_closed:
                param_unclosed = True
            val = _strip_param_close(raw_val, _PARAM_CLOSE_TAGS) if param_closed else raw_val
            args[pm.group(1) or pm.group(2)] = _trim_param_value(val)
        else:
            for pidx, pm in enumerate(param_starts):
                val_start = pm.end()
                next_param = (
                    param_starts[pidx + 1].start() if pidx + 1 < len(param_starts) else len(body)
                )
                raw_val = body[val_start:next_param]
                param_closed = raw_val.rstrip().endswith(_PARAM_CLOSE_TAGS)
                if not param_closed:
                    param_unclosed = True
                val = _strip_param_close(raw_val, _PARAM_CLOSE_TAGS) if param_closed else raw_val
                args[pm.group(1) or pm.group(2)] = _trim_param_value(val)

        # Strict mode: a dangling parameter was cut off; a closed zero-parameter call stays valid.
        if not allow_incomplete and param_unclosed:
            continue
        if allow_incomplete and not param_starts:
            args = _json_object_body(body) or args

        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": func_name, "arguments": json.dumps(args)},
            }
        )
    return out


def _llama3_kv_value(body: str, p: int, n: int) -> tuple[Any, int | None]:
    if p >= n:
        return None, None
    if body[p] == '"':
        # Scanned by hand so an unterminated quote is O(n), not O(n^2).
        j = p + 1
        while j < n:
            c = body[j]
            if c == "\\":
                if j + 1 >= n or body[j + 1] == "\n":
                    return None, None
                j += 2
                continue
            if c == '"':
                raw = body[p + 1 : j]
                try:
                    return json.loads('"' + raw + '"'), j + 1 - p
                except (json.JSONDecodeError, ValueError):
                    return raw, j + 1 - p
            j += 1
        return None, None
    nm = _LLAMA3_NUM_RE.match(body, p)
    if nm:
        v = nm.group(0)
        return (float(v) if any(c in v for c in ".eE") else int(v)), nm.end() - p
    lm = _LLAMA3_LIT_RE.match(body, p)
    if lm:
        return {"true": True, "false": False, "null": None}[lm.group(0)], lm.end() - p
    return None, None


def _parse_llama3_kv_args(body: str) -> dict[str, Any]:
    """Later keys win. Linear hand-scan: a regex finditer walk is quadratic."""
    args: dict[str, Any] = {}
    n = len(body)
    i = 0
    while i < n:
        km = _LLAMA3_KEY_RE.match(body, i)
        if km is None:
            i += 1
            continue
        p = _LLAMA3_WS_RE.match(body, km.end()).end()
        if p >= n or body[p] != "=":
            i = km.end()
            continue
        p = _LLAMA3_WS_RE.match(body, p + 1).end()
        val, length = _llama3_kv_value(body, p, n)
        if length is None:
            i = km.end()
            continue
        args[km.group(0)] = val
        i = p + length
    return args


def _parse_llama3_python_tag(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    out: list[dict] = []
    if _LLAMA3_PYTHON_TAG not in content:
        return out

    # Anchored to the tag so a NAME.call(...) quoted inside JSON args is not a call.
    pos = content.find(_LLAMA3_PYTHON_TAG)
    truncated = False
    while pos >= 0 and not truncated:
        head = _LLAMA3_PY_CALL_HEAD_RE.match(content, pos + len(_LLAMA3_PYTHON_TAG))
        if head is None:
            break
        name = head.group(1)
        open_idx = head.end()
        i = open_idx
        while True:
            i = open_idx
            depth = 1
            in_string = False
            esc = False
            while i < len(content) and depth > 0:
                ch = content[i]
                if in_string:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_string = False
                else:
                    if ch == '"':
                        in_string = True
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            break
                i += 1
            if not allow_incomplete and depth > 0:
                truncated = True
                break
            body = content[open_idx:i]
            out.append(
                {
                    "id": f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(_parse_llama3_kv_args(body)),
                    },
                }
            )
            chain = _LLAMA3_CALL_CHAIN_RE.match(content, i + 1)
            if chain is None:
                break
            name = chain.group(1)
            open_idx = chain.end()
        pos = content.find(_LLAMA3_PYTHON_TAG, i + 1)

    if not out:
        decoder = json.JSONDecoder()
        # Relaxed spans already tried never overlap, so brace matching stays linear.
        relaxed_from = 0 if allow_incomplete else len(content)
        idx = content.find(_LLAMA3_PYTHON_TAG)
        while idx >= 0:
            search_from = idx + len(_LLAMA3_PYTHON_TAG)
            cursor = search_from
            while cursor < len(content):
                brace = content.find("{", cursor)
                if brace < 0:
                    break
                next_tag = content.find(_LLAMA3_PYTHON_TAG, search_from, brace)
                if next_tag >= 0:
                    break
                try:
                    obj, end_offset = decoder.raw_decode(content[brace:])
                except (json.JSONDecodeError, ValueError):
                    obj = None
                    if brace >= relaxed_from and relaxed_allowed_at(content, brace):
                        close = relaxed_object_end(content, brace)
                        relaxed_from = len(content) if close is None else close + 1
                        if close is not None:
                            obj = relaxed_json_object(content[brace : close + 1])
                    if obj is None:
                        cursor = brace + 1
                        continue
                    end_offset = close + 1 - brace
                if not isinstance(obj, dict):
                    cursor = brace + end_offset
                    continue
                name = obj.get("name") or obj.get("function") or ""
                args = obj.get("parameters") if "parameters" in obj else obj.get("arguments", {})
                if isinstance(args, dict):
                    args_str = json.dumps(args)
                elif isinstance(args, str):
                    args_str = args
                else:
                    cursor = brace + end_offset
                    continue
                if name:
                    out.append(
                        {
                            "id": f"call_{id_offset + len(out)}",
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
                cursor = brace + end_offset
            idx = content.find(_LLAMA3_PYTHON_TAG, cursor)
    return out


_LLAMA3_BARE_JSON_SENTINELS = (
    "<|begin_of_text|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eom_id|>",
)
_LLAMA3_HEADER_ROLES = ("assistant", "user", "system", "tool", "ipython")


def strip_llama3_leading_sentinels(content: str) -> str:
    stripped = content.lstrip()
    while True:
        stripped = stripped.lstrip()
        matched = False
        for sentinel in _LLAMA3_BARE_JSON_SENTINELS:
            if stripped.startswith(sentinel):
                stripped = stripped[len(sentinel) :]
                if sentinel == "<|start_header_id|>":
                    for role in _LLAMA3_HEADER_ROLES:
                        if stripped.startswith(role):
                            stripped = stripped[len(role) :]
                            break
                matched = True
                break
        if not matched:
            return stripped


def _parse_llama3_bare_json(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
    enabled_tool_names: Optional[set] = None,
) -> list[dict]:
    """A set enabled_tool_names keeps ordinary JSON answers from being read as calls; None accepts any name."""
    out: list[dict] = []
    stripped = strip_llama3_leading_sentinels(content)
    if not stripped.startswith("{"):
        return out

    decoder = json.JSONDecoder()
    cursor = 0
    n = len(stripped)
    while cursor < n:
        while cursor < n and stripped[cursor] in " \t\n\r;":
            cursor += 1
        if cursor >= n or stripped[cursor] != "{":
            break
        try:
            obj, end_offset = decoder.raw_decode(stripped[cursor:])
        except (json.JSONDecodeError, ValueError):
            break
        if not isinstance(obj, dict):
            break
        name = obj.get("name") or obj.get("function") or ""
        if not isinstance(name, str) or not name:
            break
        blocked = _markerless_blocked_execution(name, enabled_tool_names)
        if not blocked and not _markerless_promotable(name, enabled_tool_names):
            # An unlisted name means a JSON answer: stop rather than promote nested objects.
            break
        if "parameters" in obj:
            args = obj.get("parameters")
            if not isinstance(args, dict):
                break
            args_str = json.dumps(args)
        elif "arguments" in obj:
            args = obj.get("arguments")
            if isinstance(args, dict):
                args_str = json.dumps(args)
            elif isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except (json.JSONDecodeError, ValueError):
                    break
                if not isinstance(parsed, dict):
                    break
                args_str = args
            else:
                break
        else:
            break
        if blocked:
            # Blocked call: keep decoding, or a benign call behind it is dropped.
            cursor += end_offset
            continue
        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
        cursor += end_offset
    return out


def _parse_mistral_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    out: list[dict] = []
    content = _strip_mistral_reasoning(content)
    idx = content.find(_MISTRAL_TRIGGER)
    if idx < 0:
        return out

    j = idx + len(_MISTRAL_TRIGGER)
    k = j
    while k < len(content) and content[k] in " \t\n\r":
        k += 1
    if k >= len(content):
        return out

    if content[k] == "[":
        return _parse_mistral_array(content, k, id_offset, allow_incomplete = allow_incomplete)

    relaxed = allow_incomplete
    if content[k] == "{":
        # Fall through without a name so v11+ parsing still runs.
        end, relaxed = _call_object_end(content, k, relaxed)
        if end is not None:
            try:
                obj = _loads_call_object(content[k : end + 1], relaxed = relaxed)
                if isinstance(obj, dict) and obj.get("name"):
                    _consume_mistral_call(content[k : end + 1], out, id_offset, relaxed = relaxed)
                    return out
            except (json.JSONDecodeError, ValueError):
                pass

    pos = idx
    while pos >= 0:
        cur = pos + len(_MISTRAL_TRIGGER)
        nm = _MISTRAL_V11_NAME_RE.match(content, cur)
        if not nm:
            pos = content.find(_MISTRAL_TRIGGER, cur)
            continue
        name = nm.group(1)
        after_name = nm.end()
        after_name = _skip_mistral_call_id(content, after_name)
        if content.startswith(_MISTRAL_ARGS_MARKER, after_name):
            after_name += len(_MISTRAL_ARGS_MARKER)
        while after_name < len(content) and content[after_name] in " \t\n\r":
            after_name += 1
        if after_name >= len(content) or content[after_name] != "{":
            pos = content.find(_MISTRAL_TRIGGER, cur)
            continue
        end, relaxed = _call_object_end(content, after_name, relaxed)
        if end is None:
            break
        args = _loads_call_object(content[after_name : end + 1], relaxed = relaxed)
        if not isinstance(args, dict):
            pos = content.find(_MISTRAL_TRIGGER, end + 1)
            continue
        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args),
                },
            }
        )
        pos = content.find(_MISTRAL_TRIGGER, end + 1)
    return out


def _parse_mistral_array(
    content: str,
    start: int,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    """Pre-v11 ``[TOOL_CALLS] [{...}, ...]`` array form."""
    out: list[dict] = []
    j = start
    depth = 0
    in_string = False
    esc = False
    while j < len(content):
        ch = content[j]
        if in_string:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    break
        j += 1
    if not allow_incomplete and depth != 0:
        return out
    body = content[start : j + 1] if depth == 0 else content[start:]

    try:
        arr = json.loads(body)
        if isinstance(arr, list):
            for obj in arr:
                if isinstance(obj, dict):
                    _consume_mistral_call(json.dumps(obj), out, id_offset)
        return out
    except (json.JSONDecodeError, ValueError):
        if not allow_incomplete:
            return out

    # Advance past each balanced object instead of rescanning from every ``{`` (ReDoS).
    pos = 0
    blen = len(body)
    relaxed = allow_incomplete
    while pos < blen:
        brace = body.find("{", pos)
        if brace < 0:
            break
        end, relaxed = _call_object_end(body, brace, relaxed)
        if end is None:
            break
        _consume_mistral_call(body[brace : end + 1], out, id_offset, relaxed = relaxed)
        pos = end + 1
    return out


def _consume_mistral_call(
    obj_text: str,
    out: list[dict],
    id_offset: int,
    *,
    relaxed: bool = True,
) -> None:
    obj = _loads_call_object(obj_text, relaxed = relaxed)
    if not isinstance(obj, dict):
        return
    name = obj.get("name") or ""
    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", {})
    if isinstance(args, dict):
        args_str = json.dumps(args)
    elif isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps({"value": args})
    if name:
        out.append(
            {
                "id": obj.get("id") or f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )


def _whole_content_is_json_value(text: str) -> bool:
    """A JSON-only answer is data: a tool example quoted in it must neither run nor be stripped."""
    t = text.strip()
    if t[:1] not in "{[":
        return False
    try:
        json.loads(t)
    except ValueError:
        return False
    return True


def _leading_json_value_end(text: str) -> int | None:
    i = 0
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] not in "{[":
        return None
    end = (_balanced_brace_end if text[i] == "{" else _balanced_bracket_end)(text, i)
    if end is None:
        return None
    try:
        json.loads(text[i : end + 1])
    except ValueError:
        return None
    return end + 1


def _parse_gemma_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
    enabled_tool_names: Optional[set] = None,
) -> list[dict]:
    """Execution and MCP names never promote bare: a bare call may be attacker-quoted prose."""
    out: list[dict] = []
    # Defer only a real wrapped opener to tool_healing; a bare marker mention would lose the call.
    _wrapped = _GEMMA_TC_RE.search(content)
    # Not inside a leading promotable call's body: that is quoted argument text.
    if _wrapped is not None and not _inside_leading_markerless_body(
        content, _wrapped.start(), enabled_tool_names
    ):
        return out
    if _whole_content_is_json_value(content):
        return out
    # Resume after each consumed body so a nested ``call:OTHER{...}`` is never re-matched.
    cursor = _leading_json_value_end(content) or 0
    # A blocked rehearsal's body is argument text too. One forward pass; restarting is quadratic.
    blocked_spans = []
    _reh_cursor = 0
    _reh_last_close = content.rfind("}") if "[ARGS]" in content else -1
    while _reh_last_close >= 0:
        _reh = _tool_healing._REHEARSAL_RE.search(content, _reh_cursor)
        if _reh is None or _reh.end() > _reh_last_close:
            break
        _reh_cursor = _reh.end()
        if not _markerless_blocked_execution(_reh.group(1), enabled_tool_names):
            continue
        _reh_end = _tool_healing._balanced_json_span(content, _reh.end())
        if _reh_end is None:
            break
        blocked_spans.append((_reh.start(), _reh_end + 1))
        _reh_cursor = _reh_end + 1
    # Monotonic index into the sorted spans: re-testing every span per match is quadratic.
    blocked_i = 0
    code_spans, code_from = None, 0
    while True:
        m = _GEMMA_BARE_TC_RE.search(content, cursor)
        if m is None:
            break
        while blocked_i < len(blocked_spans) and blocked_spans[blocked_i][1] <= m.start():
            blocked_i += 1
        if blocked_i < len(blocked_spans) and blocked_spans[blocked_i][0] <= m.start():
            cursor = m.end()
            continue
        name = m.group(1)
        body_start = m.end() - 1
        end = _gemma_body_brace_end(content, body_start)
        if end is None:
            # Unclosed call: scanning on would promote quoted argument text.
            break
        cursor = end + 1
        if not _markerless_promotable(name, enabled_tool_names):
            continue
        if code_spans is None:
            code_spans = _tool_healing._code_spans(content, code_from)
        if _tool_healing._in_code(code_spans, m.start()):
            continue
        # Its arguments are data: a code span they open must not hide the sibling call behind it.
        if _tool_healing._in_code(code_spans, cursor):
            code_spans, code_from = None, cursor
        body = content[body_start + 1 : end]
        try:
            args = _gemma_bare_body_arguments(body)
        except Exception:
            args = {}
        out.append(
            {
                "id": f"call_{id_offset + len(out)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return out


# Shared with the healer; its Gemma quoting sits behind a flag this module never sets.
_balanced_brace_end = _tool_healing._balanced_brace_end


# Streaming rescans one growing body per token: saved walks resume at their old end.
_GEMMA_BODY_SCAN_SLOTS = 8
_GEMMA_BODY_SCAN_MIN = 256
_gemma_body_scans: list = [None] * _GEMMA_BODY_SCAN_SLOTS
_gemma_body_scan_next = 0


def _gemma_body_brace_end(text: str, brace_pos: int) -> int | None:
    """Quotes hide braces; a single quote opens only at value start, so apostrophes in prose do not."""
    global _gemma_body_scan_next
    if brace_pos >= len(text) or text[brace_pos] != "{":
        return None
    n = len(text)
    depth = 0
    quote = ""
    prev = ""
    prev_raw = ""
    i = brace_pos
    hit = -1
    for k, entry in enumerate(tuple(_gemma_body_scans)):
        if (
            entry is not None
            and entry[1] == brace_pos
            and entry[2] > i
            and len(entry[0]) <= n
            and text.startswith(entry[0])
        ):
            if entry[3] is not None:
                return entry[3]
            i, depth, quote, prev, prev_raw = entry[2], entry[4], entry[5], entry[6], entry[7]
            hit = k
            break
    start = i
    end = None
    while i < n:
        ch = text[i]
        if quote:
            if ch == "\\":
                if i + 1 < n:
                    i += 2
                    continue
                # A trailing backslash escapes whatever arrives next: stop before it.
                break
            if ch == quote:
                quote = ""
        elif ch in "\"'" and (prev in ":{[(,=" or (ch == '"' and prev_raw.isspace())):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
        if not ch.isspace():
            prev = ch
        prev_raw = ch
        i += 1
    if i > start and (hit >= 0 or i - start >= _GEMMA_BODY_SCAN_MIN):
        prefix = text if end is None and i == n else text[: (end + 1 if end is not None else i)]
        slot = hit
        if slot < 0:
            slot = _gemma_body_scan_next % _GEMMA_BODY_SCAN_SLOTS
            _gemma_body_scan_next = slot + 1
        _gemma_body_scans[slot] = (prefix, brace_pos, i, end, depth, quote, prev, prev_raw)
    return end


_BARE_JSON_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
# Behind another object: one inside the arguments of a call is none.
_BARE_JSON_CALL_BEGINS_RE = re.compile(r'(?:\A|\})[\s;]*(\{)\s*"(?:name|function)"\s*:\s*"([^"]+)"')


_STREAM_JSON_ARRAY = os.environ.get("UNSLOTH_STUDIO_STREAM_JSON_ARRAY", "1").strip() != "0"


def _top_level_bare_json_name(probe: str) -> Optional[str]:
    if not probe.startswith("{"):
        return None
    decoder = json.JSONDecoder()
    function_value = None
    name_value = None
    i = 1
    n = len(probe)
    while i < n:
        while i < n and probe[i] in " \t\r\n,":
            i += 1
        if i >= n or probe[i] == "}":
            return name_value or function_value
        if probe[i] != '"':
            return name_value or function_value
        try:
            if _JSON_NAME_OFFSETS:
                key, i = decoder.raw_decode(probe, i)
            else:
                key, consumed = decoder.raw_decode(probe[i:])
                i += consumed
        except (json.JSONDecodeError, ValueError):
            return name_value or function_value
        if not isinstance(key, str):
            return name_value or function_value
        while i < n and probe[i] in " \t\r\n":
            i += 1
        if i >= n or probe[i] != ":":
            return name_value or function_value
        i += 1
        while i < n and probe[i] in " \t\r\n":
            i += 1
        if key == "name" and i < n:
            try:
                if _JSON_NAME_OFFSETS:
                    value, i = decoder.raw_decode(probe, i)
                else:
                    value, consumed = decoder.raw_decode(probe[i:])
                    i += consumed
            except (json.JSONDecodeError, ValueError):
                return name_value or function_value
            # json.loads keeps the last duplicate, so record it, even when falsey, and do not return yet.
            name_value = value if isinstance(value, str) else ""
            continue
        if key == "function" and i < n:
            try:
                if _JSON_NAME_OFFSETS:
                    value, i = decoder.raw_decode(probe, i)
                else:
                    value, consumed = decoder.raw_decode(probe[i:])
                    i += consumed
            except (json.JSONDecodeError, ValueError):
                return name_value or function_value
            function_value = value if isinstance(value, str) else ""
            continue
        if i < n and probe[i] == "{":
            end = _balanced_brace_end(probe, i)
            if end is None:
                return name_value or function_value
            i = end + 1
        elif i < n and probe[i] == "[":
            if _STREAM_JSON_ARRAY and probe.find("]", i + 1) < 0:
                return name_value or function_value
            end = _balanced_bracket_end(probe, i)
            if end is None:
                return name_value or function_value
            i = end + 1
        else:
            try:
                if _JSON_NAME_OFFSETS:
                    _value, i = decoder.raw_decode(probe, i)
                else:
                    _value, consumed = decoder.raw_decode(probe[i:])
                    i += consumed
            except (json.JSONDecodeError, ValueError):
                # Resync instead of giving up: junk before the name key hid a blocked call.
                nxt = _next_top_level_comma(probe, i, n)
                if nxt is None:
                    return name_value or function_value
                i = nxt + 1
                continue
    return name_value or function_value


def _next_top_level_comma(text: str, start: int, end: int) -> "int | None":
    depth = 0
    i = start
    while i < end:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < end and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            if depth == 0:
                return None
            depth -= 1
        elif ch == "," and depth == 0:
            return i
        i += 1
    return None


def strip_leading_bare_json_call(
    text: str,
    enabled_tool_names: Optional[set] = None,
    *,
    blocked_too: bool = False,
) -> str:
    """Consume the whole ;-chain, or a leftover executed call is replayed beside tool_calls."""
    remainder = text
    stripped_any = False
    kept: list[str] = []

    def _out(tail: str) -> str:
        if not (stripped_any or kept):
            return text
        return ("".join(kept) + tail).lstrip()

    while True:
        probe = strip_llama3_leading_sentinels(remainder.lstrip())
        if stripped_any or kept:
            probe = probe.lstrip(" \t\n\r;")
        sep = remainder[: len(remainder) - len(probe)] if kept else ""
        if not (probe.startswith("{") and ('"name"' in probe or '"function"' in probe)):
            return _out(sep + probe)
        name = _top_level_bare_json_name(probe)
        blocked = _markerless_blocked_execution(name, enabled_tool_names)
        if not blocked and not _markerless_promotable(name, enabled_tool_names):
            return _out(sep + probe)
        end = _balanced_brace_end(probe, 0)
        if end is None:
            is_call = not blocked or (
                blocked_too and ('"parameters"' in probe or '"arguments"' in probe)
            )
            return "" if is_call else _out(sep + probe)
        # A closed object must have the call shape, or it is content and stays visible.
        try:
            obj = json.loads(probe[: end + 1])
        except (json.JSONDecodeError, ValueError):
            return _out(sep + probe)
        if not _bare_json_call_shaped(obj):
            return _out(sep + probe)
        if blocked and not blocked_too:
            kept.append(sep + probe[: end + 1])
        else:
            stripped_any = True
        remainder = probe[end + 1 :]


def bare_calls_alone(text: str, enabled_tool_names: Optional[set]) -> Optional[list[str]]:
    """The calls of a text that is only bare-JSON calls, also those that never run from one, without the one the end cuts.
    None for any other text."""

    def _offered(name: Optional[str]) -> bool:
        return _markerless_blocked_execution(name, enabled_tool_names) or _markerless_promotable(
            name, enabled_tool_names
        )

    def _call_begins(probe: str) -> bool:
        return probe.startswith("{") and _offered(_top_level_bare_json_name(probe))

    rest, calls = strip_llama3_leading_sentinels(text.lstrip()), []
    if not enabled_tool_names or not _call_begins(rest):
        return None
    while _call_begins(rest) and (end := _balanced_brace_end(rest, 0)) is not None:
        calls.append(rest[: end + 1])
        rest = rest[end + 1 :].lstrip(" \t\n\r;")
    if rest and not _call_begins(rest):
        # Only an object that is cut ahead of its name may still be a call.
        if not rest.startswith("{") or _top_level_bare_json_name(rest):
            return None
        if _balanced_brace_end(rest, 0) is not None:
            return None
    if any(
        '"parameters"' not in call and '"arguments"' not in call or '"properties"' in call
        for call in calls
    ):
        # No arguments, or the schema of the tool.
        return None
    # A call that is spelled too badly to end hides the ones behind it.
    begins = [
        call.start(1)
        for call in _BARE_JSON_CALL_BEGINS_RE.finditer(rest)
        if _offered(call.group(2))
    ]
    return calls + [rest[at:end].rstrip(" \t\n\r;") for at, end in zip(begins, begins[1:])]


def _bare_json_call_shaped(obj) -> bool:
    """Must match the shape gate in _parse_llama3_bare_json."""
    if not isinstance(obj, dict):
        return False
    name = obj.get("name") or obj.get("function") or ""
    if not isinstance(name, str) or not name:
        return False
    if "parameters" in obj:
        return isinstance(obj.get("parameters"), dict)
    args = obj.get("arguments")
    if isinstance(args, dict):
        return True
    if isinstance(args, str):
        try:
            return isinstance(json.loads(args), dict)
        except (json.JSONDecodeError, ValueError):
            return False
    return False


def _once(pairs: list) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("a key stands twice")
    return dict(pairs)


def plain_json_calls(
    text: str,
    *,
    id_offset: int = 0,
    enabled_tool_names: Optional[set] = None,
) -> list[dict]:
    """Only for a model whose own call has this form, and only if the reply is nothing else."""
    from core.inference.quoted_calls import QUOTABLE_TOOLS

    rest, calls = strip_llama3_leading_sentinels(text).strip(" \t\n\r;"), []
    while rest:
        end = _balanced_brace_end(rest, 0)
        if end is None:
            return []
        try:
            call = json.loads(rest[: end + 1], object_pairs_hook = _once)
        except (ValueError, RecursionError):
            return []
        kind = call.pop("type", "function")
        name = call.pop("name" if "name" in call else "function", None)
        arguments = call.pop("parameters" if "parameters" in call else "arguments", None)
        if (
            call
            or kind != "function"
            or not (isinstance(name, str) and isinstance(arguments, dict))
            or name not in (enabled_tool_names or ())
        ):
            return []
        # A copy is asked about only for these; the other tools that need a marker keep needing it.
        asks = name in QUOTABLE_TOOLS or name.startswith(_tool_healing._MCP_TOOL_PREFIX)
        if not asks and not _markerless_promotable(name, enabled_tool_names):
            return []
        calls.append(
            {
                "id": f"call_{id_offset + len(calls)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        )
        rest = rest[end + 1 :].lstrip(" \t\n\r;")
    return calls


def blocked_bare_json_chain_may_continue(text: str, enabled_tool_names: Optional[set]) -> bool:
    """Holds only while a ;-peer can still follow; a cancel before EOS loses held text."""
    probe = strip_llama3_leading_sentinels(text.lstrip())
    if not probe.startswith("{"):
        return False
    # No } means no closed object; a brace count is wrong when a peer follows.
    if "}" not in probe:
        return False
    end = _balanced_brace_end(probe, 0)
    if end is None:
        return False
    try:
        obj = json.loads(probe[: end + 1])
    except (json.JSONDecodeError, ValueError):
        return False
    if not isinstance(obj, dict):
        return False
    name = obj.get("name") or obj.get("function") or ""
    if not _markerless_blocked_execution(name, enabled_tool_names):
        return False
    if not _bare_json_call_shaped(obj):
        return False
    suffix = probe[end + 1 :].lstrip(" \t\n\r;")
    while True:
        if not suffix:
            return True
        if not suffix.startswith("{"):
            # The parser scans the whole turn, so a Gemma peer behind the blocked object must not stream.
            return gemma_tail_may_hide_a_call(suffix, enabled_tool_names)
        peer_end = _balanced_brace_end(suffix, 0)
        if peer_end is None:
            return True
        try:
            peer = json.loads(suffix[: peer_end + 1])
        except (json.JSONDecodeError, ValueError):
            return False
        if not isinstance(peer, dict) or not _bare_json_call_shaped(peer):
            return False
        peer_name = peer.get("name") or peer.get("function") or ""
        if _markerless_promotable(peer_name, enabled_tool_names):
            return True  # this peer WILL be promoted; it must not stream first
        if not _markerless_blocked_execution(peer_name, enabled_tool_names):
            return False
        suffix = suffix[peer_end + 1 :].lstrip(" \t\n\r;")


def promotable_gemma_call_pos(
    text: str,
    enabled_tool_names,
    start: int = 0,
    *,
    floor: int = 0,
    streaming: bool = False,
) -> int:
    """Bare Gemma has no TOOL_XML_SIGNALS entry, so streaming must find it here."""
    # Widened because a ``call`` may straddle the resume boundary.
    start = text.find(_GEMMA_BARE_SENTINEL, max(0, start - _MAX_GEMMA_PREFIX_TAIL))
    if start < 0:
        return -1
    names = enabled_tool_names() if callable(enabled_tool_names) else enabled_tool_names
    code_spans = None
    for m in _GEMMA_BARE_TC_RE.finditer(text, start):
        # Keep scanning: returning early would hide a real call after a skipped one.
        if m.start() < floor or not _markerless_promotable(m.group(1), names):
            continue
        if code_spans is None:
            code_spans = _tool_healing._code_spans(text)
        if _tool_healing._in_code(code_spans, m.start()):
            continue
        if streaming and "\n" not in text[m.start() :] and _open_inline_code_run(text, m.start()):
            continue
        return m.start()
    return -1


_BACKTICK_RUN_RE = re.compile(r"`+")


def _open_inline_code_run(text: str, pos: int) -> bool:
    open_len = 0
    for run in _BACKTICK_RUN_RE.finditer(text, text.rfind("\n", 0, pos) + 1, pos):
        n = len(run.group())
        if not open_len:
            open_len = n
        elif n == open_len:
            open_len = 0
    return open_len > 0


# Longest trailing partial call, separators and name included, worth holding.
_MAX_GEMMA_PREFIX_TAIL = 256


def _last_bare_call_word(text: str) -> int:
    idx = text.rfind("call")
    while idx > 0 and (text[idx - 1].isalnum() or text[idx - 1] == "_"):
        idx = text.rfind("call", 0, idx)
    return idx


def _partial_call_word_len(text: str) -> int:
    for n in (3, 2, 1):
        start = len(text) - n
        if start >= 0 and text[start:] == "call"[:n]:
            if start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_"):
                return n
    return 0


def gemma_tail_may_hide_a_call(tail: str, enabled_tool_names: Optional[set]) -> bool:
    for nxt in _GEMMA_BARE_TC_RE.finditer(tail):
        if _markerless_promotable(nxt.group(1), enabled_tool_names):
            return True
    trailing = tail.rstrip()
    idx = _last_bare_call_word(trailing)
    if idx >= 0:
        rest = trailing[idx:]
        if "call:".startswith(rest) or _GEMMA_BARE_TC_PREFIX_RE.match(rest) is not None:
            return True
    if _partial_call_word_len(trailing):
        return True
    return not tail  # an empty tail may still grow a peer


def held_bare_gemma_tail_len(text: str, enabled_tool_names: Optional[set]) -> int:
    # ``pos`` not a slice, so ``(?<!\w)`` still sees the preceding char.
    partial = _GEMMA_BARE_TC_PREFIX_RE.search(text, max(0, len(text) - _MAX_GEMMA_PREFIX_TAIL))
    if partial is not None:
        return len(text) - partial.start()
    if text.rfind("{") > text.rfind("}"):
        idx = _last_bare_call_word(text)
        m = _GEMMA_BARE_TC_RE.match(text, idx) if idx >= 0 else None
        if m is not None and _gemma_body_brace_end(text, m.end() - 1) is None:
            names = enabled_tool_names() if callable(enabled_tool_names) else enabled_tool_names
            if _markerless_promotable(m.group(1), names):
                return len(text) - idx
    return _partial_call_word_len(text)


def blocked_gemma_chain_may_continue(text: str, enabled_tool_names: Optional[set]) -> bool:
    probe = text.lstrip()
    m = _GEMMA_BARE_TC_RE.match(probe)
    if m is None or not _markerless_blocked_execution(m.group(1), enabled_tool_names):
        return False
    if probe.find("}", m.end() - 1) < 0:
        return True
    end = _gemma_body_brace_end(probe, m.end() - 1)
    if end is None:
        return True
    # Separators count as an empty tail, else the peer after them streams before promotion.
    return gemma_tail_may_hide_a_call(probe[end + 1 :].lstrip(" \t\n\r;"), enabled_tool_names)


def _gemma_balanced_brace_end(text: str, brace_pos: int, hard_stop: int) -> int | None:
    if brace_pos >= len(text) or text[brace_pos] != "{":
        return None
    depth = 0
    i = brace_pos
    while i < hard_stop:
        if text.startswith(_GEMMA_STR_BEGIN, i):
            close = text.find(_GEMMA_STR_END, i + len(_GEMMA_STR_BEGIN))
            if close < 0:
                return None
            i = close + len(_GEMMA_STR_END)
            continue
        ch = text[i]
        if ch == "{" or ch == "[":
            depth += 1
        elif ch == "}" or ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _gemma_parse_value(
    text: str,
    i: int,
    *,
    in_mapping: bool = False,
):
    """Returns (value, next, closed); closed is False when input ends early."""
    if text.startswith(_GEMMA_STR_BEGIN, i):
        close = text.find(_GEMMA_STR_END, i + len(_GEMMA_STR_BEGIN))
        if close < 0:
            return text[i + len(_GEMMA_STR_BEGIN) :], len(text), False
        return text[i + len(_GEMMA_STR_BEGIN) : close], close + len(_GEMMA_STR_END), True
    if text[i] == "{":
        return _gemma_parse_mapping(text, i)
    if text[i] == "[":
        return _gemma_parse_array(text, i)
    if text[i] in "\"'":
        quote = text[i]
        j = i + 1
        n = len(text)
        while j < n:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == quote:
                return text[i + 1 : j], j + 1, True
            j += 1
        return text[i + 1 :], n, False
    end = i
    n = len(text)
    depth = 0
    quote = ""
    prev = ":"
    prev_raw = ":"
    while end < n and not text.startswith(_GEMMA_STR_BEGIN, end):
        ch = text[end]
        if quote:
            if ch == "\\" and end + 1 < n:
                end += 2
                continue
            if ch == quote:
                quote = ""
        elif ch in "\"'" and (prev in ":{[(,=" or (ch == '"' and prev_raw.isspace())):
            quote = ch
        elif ch in "{[(":
            depth += 1
        elif ch in "}])":
            if depth == 0:
                break
            depth -= 1
        elif ch == "," and depth == 0:
            if not in_mapping or _GEMMA_KEY_RE.match(text, end + 1):
                break
        if not ch.isspace():
            prev = ch
        prev_raw = ch
        end += 1
    if end == i:
        # Consume one char so callers always advance on malformed input.
        return "", i + 1, True
    return _gemma_coerce_scalar(text[i:end]), end, True


def _gemma_parse_array(text: str, start: int):
    items: list[Any] = []
    i, n = start + 1, len(text)
    while i < n:
        while i < n and text[i] in " \t\n\r,":
            i += 1
        if i < n and text[i] == "]":
            return items, i + 1, True
        if i >= n:
            break
        v, i, _closed = _gemma_parse_value(text, i)
        items.append(v)
    return items, i, False


def _gemma_coerce_scalar(raw: str) -> Any:
    raw = raw.strip()
    if not raw:
        return raw
    first = raw[0]
    if first in "-0123456789":
        # isascii(): int() also accepts non-ASCII digits.
        digits = raw[1:] if first == "-" else raw
        if digits.isdigit() and digits.isascii() and (digits[0] != "0" or len(digits) == 1):
            try:
                return int(raw)
            except ValueError:
                # Past sys.get_int_max_str_digits(); json.loads refuses it too.
                return raw
        if _GEMMA_JSON_NUMBER_RE.fullmatch(raw) is None:
            return raw
        value = float(raw)
        # "1e999" -> inf, which json.dumps writes as invalid bare Infinity.
        return raw if abs(value) == float("inf") else value
    if len(raw) >= 2 and first == raw[-1] and first in "\"'":
        return raw[1:-1]
    if raw == "true":
        return True
    if raw == "false":
        return False
    if raw == "null":
        return None
    return raw


def _gemma_strip_quoted_leaves(value: Any) -> Any:
    if isinstance(value, str):
        v = value.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            return v[1:-1]
        return value
    if isinstance(value, dict):
        return {k: _gemma_strip_quoted_leaves(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_gemma_strip_quoted_leaves(v) for v in value]
    return value


_GEMMA_SLOT = "\ue000"
_GEMMA_SLOT_RE = re.compile(_GEMMA_SLOT + r"(\d+)" + _GEMMA_SLOT)


def _slot_gemma_values(body: str) -> "tuple[str, list[str]]":
    out: list[str] = []
    raw: list[str] = []
    quote = ""
    prev = ":"
    i, n = 0, len(body)
    while i < n:
        ch = body[i]
        if quote:
            if ch == "\\" and i + 1 < n:
                out.append(body[i : i + 2])
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif prev in ":{[," and body.startswith(_GEMMA_STR_END, i):
            end = body.find(_GEMMA_STR_END, i + len(_GEMMA_STR_END))
            if end < 0:
                out.append(body[i:])
                break
            raw.append(body[i + len(_GEMMA_STR_END) : end])
            out.append(f'"{_GEMMA_SLOT}{len(raw) - 1}{_GEMMA_SLOT}"')
            i = end + len(_GEMMA_STR_END)
            prev = '"'
            continue
        elif ch in "\"'" and prev in ":{[(,=":
            quote = ch
        out.append(ch)
        if not ch.isspace():
            prev = ch
        i += 1
    return "".join(out), raw


def _gemma_bare_body_arguments(body: str) -> dict[str, Any]:
    """A Gemma delimiter not ending a whole value makes the whole body quote-less."""
    if _GEMMA_QUOTED_VALUE_RE.search(body) is None or _GEMMA_SLOT in body:
        return _gemma_parse_stripped_body(body)
    slotted, raw = _slot_gemma_values(body)
    used: list[int] = []

    def fill(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: fill(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fill(x) for x in v]
        if isinstance(v, str) and _GEMMA_SLOT in v:
            m = _GEMMA_SLOT_RE.fullmatch(v)
            if m is None:
                raise ValueError("delimiter inside a value")
            used.append(int(m.group(1)))
            return raw[used[-1]]
        return v

    try:
        args = fill(_gemma_parse_stripped_body(slotted))
    except ValueError:
        args = None
    if args is None or sorted(used) != list(range(len(raw))):
        return _gemma_parse_stripped_body(body)
    return args


def _gemma_parse_stripped_body(body: str) -> dict[str, Any]:
    """Values end at the next top-level ', key:' boundary, so commas in code survive."""
    out: dict[str, Any] = {}
    i, n = 0, len(body)
    while i < n:
        m = _GEMMA_KEY_RE.match(body, i)
        if not m:
            break
        key = m.group(1)
        i = m.end()
        vstart = i
        depth = 0
        quote = ""
        prev = ":"
        prev_raw = ":"
        while i < n:
            ch = body[i]
            if quote:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = ""
            elif ch in "\"'" and (prev in ":{[(,=" or (ch == '"' and prev_raw.isspace())):
                quote = ch
            elif ch in "{[(":
                depth += 1
            elif ch in "}])":
                if depth > 0:
                    depth -= 1
            elif ch == "," and depth == 0 and _GEMMA_KEY_RE.match(body, i + 1):
                break
            if not ch.isspace():
                prev = ch
            prev_raw = ch
            i += 1
        raw_val = body[vstart:i].strip()
        if raw_val[:1] in "{[":
            parsed, end, closed = _gemma_parse_value(raw_val, 0)
            out[key] = (
                _gemma_strip_quoted_leaves(parsed)
                if (closed and end == len(raw_val))
                else _gemma_coerce_scalar(raw_val)
            )
        else:
            out[key] = _gemma_coerce_scalar(raw_val)
        if i < n and body[i] == ",":
            i += 1
    return out


def _gemma_parse_mapping(text: str, start: int):
    out: dict[str, Any] = {}
    i, n = start + 1, len(text)
    while i < n:
        while i < n and text[i] in " \t\n\r,":
            i += 1
        if i < n and text[i] == "}":
            return out, i + 1, True
        if i >= n:
            break
        if text.startswith(_GEMMA_STR_BEGIN, i):
            close = text.find(_GEMMA_STR_END, i + len(_GEMMA_STR_BEGIN))
            if close < 0:
                break
            key = text[i + len(_GEMMA_STR_BEGIN) : close]
            i = close + len(_GEMMA_STR_END)
        else:
            kstart = i
            while i < n and text[i] not in ":}":
                i += 1
            key = text[kstart:i].strip()
        while i < n and text[i] in " \t\n\r":
            i += 1
        if i < n and text[i] == ":":
            i += 1
        while i < n and text[i] in " \t\n\r":
            i += 1
        if i >= n:
            out[key] = None
            break
        if text[i] == "}":
            out[key] = None
            return out, i + 1, True
        v, i, _closed = _gemma_parse_value(text, i, in_mapping = True)
        out[key] = v
    return out, i, False


def _find_outside_json_strings(text: str, needle: str, start: int) -> int:
    i = start
    n = len(text)
    in_string = False
    esc = False
    while i < n:
        ch = text[i]
        if in_string:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if text.startswith(needle, i):
            return i
        i += 1
    return -1


def _parse_deepseek_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    """R1 wraps arguments in a json fence, V3.x does not; opener variants follow llama.cpp."""
    begin = _DEEPSEEK_BEGIN_RE.search(content)
    if not begin:
        return []
    out, end_pos = _parse_deepseek_envelope(
        content, begin, id_offset = id_offset, allow_incomplete = allow_incomplete
    )
    # Auto-Heal only: a later envelope needs the prior one closed and strictly parsed.
    if (
        out
        and allow_incomplete
        and end_pos >= 0
        and _DEEPSEEK_BEGIN_RE.search(content, end_pos + len(_DEEPSEEK_END)) is not None
        and _parse_deepseek_envelope(content, begin, id_offset = 0, allow_incomplete = False)[0]
    ):
        out.extend(
            _parse_glued_deepseek_envelopes(
                content, end_pos + len(_DEEPSEEK_END), id_offset = id_offset + len(out)
            )
        )
    return out


# Code, think tags or markup between two envelopes mean the later one is quoted, not a call.
_DEEPSEEK_GLUE_GAP_STOP_RE = re.compile(r"[`<>\[\]{}]")


def _parse_glued_deepseek_envelopes(content: str, pos: int, *, id_offset: int) -> list[dict]:
    out: list[dict] = []
    while True:
        nxt = _DEEPSEEK_BEGIN_RE.search(content, pos)
        if nxt is None or _DEEPSEEK_GLUE_GAP_STOP_RE.search(content, pos, nxt.start()):
            return out
        calls, end_pos = _parse_deepseek_envelope(
            content, nxt, id_offset = id_offset + len(out), allow_incomplete = False
        )
        if not calls:
            return out
        out.extend(calls)
        pos = end_pos + len(_DEEPSEEK_END)


def _parse_deepseek_envelope(
    content: str, begin: "re.Match", *, id_offset: int, allow_incomplete: bool
) -> "tuple[list[dict], int]":
    out: list[dict] = []
    scan_start = begin.end()
    # Search outside JSON strings: an argument may contain the literal end token.
    end_pos = _find_outside_json_strings(content, _DEEPSEEK_END, scan_start)
    if not allow_incomplete and end_pos < 0:
        return out, end_pos
    scan_end = end_pos if end_pos >= 0 else len(content)
    body = content[scan_start:scan_end]
    relaxed = allow_incomplete

    pos = 0
    while pos < len(body):
        fpos = body.find(_DEEPSEEK_R1_FUNC_MARKER, pos)
        if fpos < 0:
            break
        name_start = fpos + len(_DEEPSEEK_R1_FUNC_MARKER)
        nl = body.find("\n", name_start)
        if nl < 0:
            break
        if not body.startswith(_DEEPSEEK_R1_FENCE, nl):
            pos = name_start
            continue
        name = body[name_start:nl].strip()
        json_start = nl + len(_DEEPSEEK_R1_FENCE)
        if json_start >= len(body) or body[json_start] != "{":
            pos = json_start
            continue
        brace_end, relaxed = _call_object_end(body, json_start, relaxed)
        if brace_end is None:
            break
        args = _loads_call_object(body[json_start : brace_end + 1], relaxed = relaxed)
        if not isinstance(args, dict):
            pos = brace_end + 1
            continue
        # The close must directly follow the JSON, else a later call's terminator matches.
        after = brace_end + 1
        while after < len(body) and body[after] in " \t\r\n":
            after += 1
        close_m = _DEEPSEEK_R1_CLOSE_RE.match(body, after)
        if not allow_incomplete and close_m is None:
            pos = brace_end + 1
            continue
        if name:
            out.append(
                {
                    "id": f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args),
                    },
                }
            )
        pos = close_m.end() if close_m else brace_end + 1
    if out:
        return out, end_pos

    pos = 0
    while pos < len(body):
        sep_pos = body.find(_DEEPSEEK_SEP, pos)
        if sep_pos < 0:
            break
        name_start = sep_pos
        while name_start > pos and body[name_start - 1] not in "\n<>":
            name_start -= 1
        name = body[name_start:sep_pos].strip()
        json_start = sep_pos + len(_DEEPSEEK_SEP)
        while json_start < len(body) and body[json_start] in " \t\n\r":
            json_start += 1
        if json_start >= len(body) or body[json_start] != "{":
            pos = sep_pos + len(_DEEPSEEK_SEP)
            continue
        brace_end, relaxed = _call_object_end(body, json_start, relaxed)
        if brace_end is None:
            break
        if not allow_incomplete:
            after = brace_end + 1
            while after < len(body) and body[after] in " \t\r\n":
                after += 1
            if not body.startswith(_DEEPSEEK_CALL_END, after):
                pos = brace_end + 1
                continue
        args = _loads_call_object(body[json_start : brace_end + 1], relaxed = relaxed)
        if not isinstance(args, dict):
            pos = brace_end + 1
            continue
        if name:
            out.append(
                {
                    "id": f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args),
                    },
                }
            )
        # Seeking the end marker could land on a later call's and skip the one between.
        pos = brace_end + 1
    return out, end_pos


def _parse_glm_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
    raw_values: bool = False,
) -> list[dict]:
    """raw_values leaves every value a string, for a caller that types them by the tool's schema."""
    out: list[dict] = []
    pos = 0
    while pos < len(content):
        m = _GLM_TC_OPEN_RE.search(content, pos)
        if not m:
            break
        name = m.group(1).strip()
        apos = m.end()

        args: dict[str, Any] = {}
        valid = True
        close = -1
        # A value may contain a literal </tool_call>; the real close precedes the next <arg_key>.
        while True:
            ks = content.find(_GLM_ARG_KEY_OPEN, apos)
            tc = content.find(_GLM_TC_CLOSE, apos)
            if tc >= 0 and (ks < 0 or tc < ks):
                close = tc
                break
            if ks < 0:
                break
            ke = content.find(_GLM_ARG_KEY_CLOSE, ks + len(_GLM_ARG_KEY_OPEN))
            if ke < 0:
                break
            vstart = ke + len(_GLM_ARG_KEY_CLOSE)
            while vstart < len(content) and content[vstart] in " \t\r\n":
                vstart += 1
            if not content.startswith(_GLM_ARG_VAL_OPEN, vstart):
                if not allow_incomplete:
                    valid = False
                apos = ke + len(_GLM_ARG_KEY_CLOSE)
                continue
            vs = vstart + len(_GLM_ARG_VAL_OPEN)
            ve = _glm_value_close(content, vs, strict = not allow_incomplete)
            key = content[ks + len(_GLM_ARG_KEY_OPEN) : ke].strip()
            if ve < 0:
                # Auto-Heal keeps the partial value: a truncated query is not a no-arg call.
                if not allow_incomplete:
                    valid = False
                    break
                # Bound at the next tag, not EOF, so a missing close tag cannot swallow later markup.
                nk = content.find(_GLM_ARG_KEY_OPEN, vs)
                tc = content.find(_GLM_TC_CLOSE, vs)
                bounds = [b for b in (nk, tc) if b >= 0]
                if not bounds:
                    args[key] = content[vs:].rstrip()
                    break
                bound = min(bounds)
                args[key] = content[vs:bound].rstrip()
                apos = bound
                continue
            raw_val = content[vs:ve]
            apos = ve + len(_GLM_ARG_VAL_CLOSE)
            # Keep the value raw so string whitespace survives (matches vLLM glm4_moe).
            probe = raw_val.strip()
            if not raw_values and (
                probe[:1] in "{["
                or probe in ("true", "false", "null")
                or _GLM_JSON_NUMERIC_RE.fullmatch(probe)
            ):
                try:
                    args[key] = json.loads(probe)
                    continue
                except (json.JSONDecodeError, ValueError):
                    pass
            args[key] = raw_val

        if not allow_incomplete and close < 0:
            valid = False

        if name and valid:
            out.append(
                {
                    "id": f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args),
                    },
                }
            )
        pos = close + len(_GLM_TC_CLOSE) if close >= 0 else len(content)
    return out


def _parse_kimi_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    """The full functions.NAME:IDX id is kept so the chat template round-trips it."""
    out: list[dict] = []
    outer_pos = 0
    while True:
        section_start = content.find(_KIMI_SECTION_BEGIN, outer_pos)
        if section_start < 0:
            break
        scan_start = section_start + len(_KIMI_SECTION_BEGIN)
        section_end = _find_outside_json_strings(content, _KIMI_SECTION_END, scan_start)
        scan_end = section_end if section_end >= 0 else len(content)
        body = content[scan_start:scan_end]
        if section_end < 0:
            if allow_incomplete:
                out.extend(
                    _parse_kimi_section_body(
                        body, id_offset = id_offset + len(out), allow_incomplete = True
                    )
                )
            return out
        outer_pos = section_end + len(_KIMI_SECTION_END)
        out.extend(
            _parse_kimi_section_body(
                body, id_offset = id_offset + len(out), allow_incomplete = allow_incomplete
            )
        )

    if not out and _KIMI_CALL_BEGIN in content:
        out.extend(
            _parse_kimi_section_body(
                content, id_offset = id_offset, allow_incomplete = allow_incomplete
            )
        )
    return out


def _parse_kimi_section_body(
    body: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    out: list[dict] = []
    pos = 0
    relaxed = allow_incomplete
    while pos < len(body):
        call_start = body.find(_KIMI_CALL_BEGIN, pos)
        if call_start < 0:
            break
        id_start = call_start + len(_KIMI_CALL_BEGIN)
        arg_begin = body.find(_KIMI_ARG_BEGIN, id_start)
        if arg_begin < 0:
            break
        full_id = body[id_start:arg_begin].strip()
        m = _KIMI_ID_RE.match(full_id)
        if m:
            name = m.group(1)
        else:
            base = full_id.split(":")[0]
            name = base[len("functions.") :] if base.startswith("functions.") else base
        # Drop bare-counter ids, as vLLM does; we have no schema to infer the name from.
        if name.isdigit():
            json_start = arg_begin + len(_KIMI_ARG_BEGIN)
            brace_end = (
                _balanced_brace_end(body, json_start)
                if (json_start < len(body) and body[json_start] == "{")
                else None
            )
            if brace_end is None:
                pos = arg_begin + len(_KIMI_ARG_BEGIN)
            else:
                pos = brace_end + 1
            continue
        json_start = arg_begin + len(_KIMI_ARG_BEGIN)
        while json_start < len(body) and body[json_start] in " \t\n\r":
            json_start += 1
        if json_start >= len(body) or body[json_start] != "{":
            pos = arg_begin + len(_KIMI_ARG_BEGIN)
            continue
        brace_end, relaxed = _call_object_end(body, json_start, relaxed)
        if brace_end is None:
            # Skip a malformed call but keep parsing later ones (vLLM recovers them).
            nxt = body.find(_KIMI_CALL_BEGIN, json_start)
            if nxt < 0:
                break
            pos = nxt
            continue
        args = _loads_call_object(body[json_start : brace_end + 1], relaxed = relaxed)
        if not isinstance(args, dict):
            pos = brace_end + 1
            continue
        if not allow_incomplete:
            end_marker = body.find(_KIMI_CALL_END, brace_end + 1)
            next_call = body.find(_KIMI_CALL_BEGIN, brace_end + 1)
            if end_marker < 0 or (next_call >= 0 and end_marker > next_call):
                pos = brace_end + 1
                continue
        if name:
            out.append(
                {
                    "id": full_id or f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args),
                    },
                }
            )
        # Seeking <|tool_call_end|> could skip the next call when this one's marker is missing.
        pos = brace_end + 1
    return out


class _MinimaxValueIndex:
    __slots__ = ("_param_starts", "_param_ends", "_param_closers", "_func_closers")

    def __init__(self, text: str):
        starts: list[int] = []
        ends: list[int] = []
        for m in _TC_PARAM_START_RE.finditer(text):
            starts.append(m.start())
            ends.append(text.index(">", m.start()) + 1)
        self._param_starts = starts
        self._param_ends = ends
        self._param_closers = self._positions(text, ("</parameter>", "</param>"))
        self._func_closers = self._positions(text, (_MINIMAX_INVOKE_CLOSE, _MINIMAX_BLOCK_CLOSE))

    @staticmethod
    def _positions(text: str, tags) -> list[int]:
        found: list[int] = []
        for tag in tags:
            at = text.find(tag)
            while at >= 0:
                found.append(at)
                at = text.find(tag, at + len(tag))
        return sorted(found)

    @staticmethod
    def _any_in(positions: list[int], lo: int, hi: int) -> bool:
        i = bisect.bisect_left(positions, lo)
        return i < len(positions) and positions[i] <= hi

    def inside(self, pos: int) -> bool:
        idx = bisect.bisect_right(self._param_ends, pos) - 1
        if idx < 0:
            return False
        last = self._param_starts[idx]
        if self._any_in(self._param_closers, last, pos):
            return False
        if self._param_closers and self._param_closers[-1] >= pos + 1:
            return True
        return not self._any_in(self._func_closers, last, pos)


def _minimax_block_spans(text: str) -> list[tuple[int, int, bool]]:
    spans: list[tuple[int, int, bool]] = []
    if _MINIMAX_BLOCK_OPEN not in text:
        return spans
    inside = _MinimaxValueIndex(text).inside
    pos = 0
    while True:
        start = text.find(_MINIMAX_BLOCK_OPEN, pos)
        if start < 0:
            return spans
        if inside(start):
            pos = start + len(_MINIMAX_BLOCK_OPEN)
            continue
        close = text.find(_MINIMAX_BLOCK_CLOSE, start + len(_MINIMAX_BLOCK_OPEN))
        while close >= 0 and inside(close):
            close = text.find(_MINIMAX_BLOCK_CLOSE, close + 1)
        if close < 0:
            spans.append((start, len(text), False))
            return spans
        pos = close + len(_MINIMAX_BLOCK_CLOSE)
        spans.append((start, pos, True))


def _parse_minimax_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    """Values stay strings (the tool loop coerces them by schema); blocks inside reasoning are skipped."""
    out: list[dict] = []
    if _MINIMAX_BLOCK_OPEN not in content:
        return out
    # Tool-aware, so a think tag in another block's arguments neither hides nor opens reasoning.
    think_spans = _merge_spans(_tool_healing._think_spans_outside_tool_markup(content))
    think_starts = [s for s, _ in think_spans]
    inside = _MinimaxValueIndex(content).inside
    for start, end, closed in _minimax_block_spans(content):
        think_idx = bisect.bisect_right(think_starts, start) - 1
        if think_idx >= 0 and start < think_spans[think_idx][1]:
            continue
        body_end = end - len(_MINIMAX_BLOCK_CLOSE) if closed else end
        invokes = [
            m
            for m in _MINIMAX_INVOKE_OPEN_RE.finditer(content, start, body_end)
            if not inside(m.start())
        ]
        for idx, im in enumerate(invokes):
            next_invoke = invokes[idx + 1].start() if idx + 1 < len(invokes) else body_end
            close = content.find(_MINIMAX_INVOKE_CLOSE, im.end(), next_invoke)
            while close >= 0 and inside(close):
                close = content.find(_MINIMAX_INVOKE_CLOSE, close + 1, next_invoke)
            if close < 0 and not allow_incomplete:
                continue
            body = content[im.end() : close if close >= 0 else next_invoke]
            args: dict = {}
            param_unclosed = False
            body_inside = _MinimaxValueIndex(body).inside
            params = [pm for pm in _TC_PARAM_START_RE.finditer(body) if not body_inside(pm.start())]
            for pidx, pm in enumerate(params):
                next_param = params[pidx + 1].start() if pidx + 1 < len(params) else len(body)
                raw_val = body[pm.end() : next_param]
                param_closed = raw_val.rstrip().endswith(_PARAM_CLOSE_TAGS)
                if not param_closed:
                    param_unclosed = True
                val = _strip_param_close(raw_val, _PARAM_CLOSE_TAGS) if param_closed else raw_val
                args[pm.group(1) or pm.group(2)] = _trim_param_value(val)
            if param_unclosed and not allow_incomplete:
                continue
            out.append(
                {
                    "id": f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {"name": im.group(1), "arguments": json.dumps(args)},
                }
            )
    return out


# A bare [ or [name is a call still streaming.
_LFM_CALL_SHAPE_RE = re.compile(
    r"\s*(?:\[\s*(?:[A-Za-z_][\w.\-]*\s*(?:\(|\Z)|\{|\Z)|\{|[A-Za-z_][\w.\-]*\s*\()"
)
# Auto-Heal: one keyword whose quoted string holds the same quote unescaped.
_LFM_ONE_STRING_CALL_RE = re.compile(
    r"\A\s*(\[)?\s*([A-Za-z_][\w.\-]*)\s*\(\s*([A-Za-z_][\w\-]*)\s*=\s*(['\"])(.*)\4\s*,?\s*\)\s*(\])?\s*\Z",
    re.DOTALL,
)
# A second key= inside that string makes the value's end unknowable, so it is refused.
_LFM_SECOND_KEY_RE = re.compile(r",\s*[A-Za-z_][\w\-]*\s*=")
_LFM_ESCAPE_RE = re.compile(r"\\(['\"\\nrt])")
_LFM_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
_LFM_NAME_RE = re.compile(r"[A-Za-z_][\w.\-]*")
_LFM_KEY_RE = re.compile(r"[A-Za-z_][\w\-]*")
_LFM_WS_RE = re.compile(r"\s*")
_LFM_LITERAL_NAMES = {
    "true": True,
    "false": False,
    "null": None,
    "True": True,
    "False": False,
    "None": None,
}
_LFM_MAX_DEPTH = 64


class _LfmFail:
    """A fixed repr keeps the refactor guard's golden digests stable."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<not a value>"


_LFM_FAIL = _LfmFail()


def _lfm_string_end(text: str, pos: int, n: int) -> int:
    quote = text[pos]
    j = pos + 1
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == quote:
            return j + 1
        j += 1
    return -1


def _lfm_block_close(
    text: str,
    body_start: int,
    state: dict | None = None,
) -> int:
    """Past a linear scan budget each block takes its first closer, so malformed output stays linear."""
    first = text.find(_LFM_CALL_END, body_start)
    if first < 0:
        return -1
    n = len(text)
    if state is not None and state.get("scanned", 0) > 4 * n + 4096:
        return first
    j = body_start
    found = first
    while j < n:
        c = text[j]
        if c in "'\"":
            if state is not None and c in state and state[c] < j:
                break
            end = _lfm_string_end(text, j, n)
            if end < 0:
                if state is not None:
                    state[c] = j
                break
            j = end
            continue
        if text.startswith(_LFM_CALL_END, j):
            found = j
            break
        j += 1
    if state is not None:
        state["scanned"] = state.get("scanned", 0) + (j - body_start)
    return found


def _lfm_block_spans(text: str) -> list[tuple[int, int, bool]]:
    spans: list[tuple[int, int, bool]] = []
    state: dict = {}
    pos = 0
    while True:
        start = text.find(_LFM_CALL_START, pos)
        if start < 0:
            return spans
        body_start = start + len(_LFM_CALL_START)
        close = _lfm_block_close(text, body_start, state)
        if close < 0:
            spans.append((start, len(text), False))
            return spans
        pos = close + len(_LFM_CALL_END)
        spans.append((start, pos, True))


def _lfm_value(node: ast.AST, depth: int = 0) -> Any:
    if depth > _LFM_MAX_DEPTH:
        return _LFM_FAIL
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        return _LFM_FAIL
    if isinstance(node, ast.Name):
        return _LFM_LITERAL_NAMES.get(node.id, _LFM_FAIL)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_lfm_value(item, depth + 1) for item in node.elts]
        return _LFM_FAIL if any(item is _LFM_FAIL for item in items) else items
    if isinstance(node, ast.Dict):
        out: dict = {}
        for key_node, value_node in zip(node.keys, node.values):
            key = _lfm_value(key_node, depth + 1) if key_node is not None else _LFM_FAIL
            if not isinstance(key, str):
                return _LFM_FAIL
            value = _lfm_value(value_node, depth + 1)
            if value is _LFM_FAIL:
                return _LFM_FAIL
            out[key] = value
        return out
    return _LFM_FAIL


def _lfm_argument_value(src: str) -> Any:
    src = src.strip()
    try:
        tree = ast.parse(src, mode = "eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        # A sampled string may hold raw line breaks the template would have escaped.
        if (
            len(src) < 2
            or src[0] not in "'\""
            or src[-1] != src[0]
            or "\n" not in src
            and "\r" not in src
        ):
            return _LFM_FAIL
        try:
            tree = ast.parse(src.replace("\r", "\\r").replace("\n", "\\n"), mode = "eval")
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            return _LFM_FAIL
    try:
        return _lfm_value(tree.body)
    except RecursionError:
        return _LFM_FAIL


def _lfm_value_end(body: str, pos: int) -> int:
    depth = 0
    n = len(body)
    j = pos
    while j < n:
        c = body[j]
        if c in "'\"":
            end = _lfm_string_end(body, j, n)
            if end < 0:
                return -1
            j = end
            continue
        if c in "([{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth < 0:
                return -1
        elif c == ")":
            if depth == 0:
                return j
            depth -= 1
        elif c == "," and depth == 0:
            return j
        j += 1
    return -1


def _lfm_pythonic_calls(body: str) -> "list[tuple[str, dict]] | None":
    n = len(body)
    pos = _LFM_WS_RE.match(body, 0).end()
    bracketed = pos < n and body[pos] == "["
    if bracketed:
        pos = _LFM_WS_RE.match(body, pos + 1).end()
        if pos < n and body[pos] == "]":
            return None
    calls: list[tuple[str, dict]] = []
    while True:
        name_m = _LFM_NAME_RE.match(body, pos)
        if name_m is None:
            return None
        pos = _LFM_WS_RE.match(body, name_m.end()).end()
        if pos >= n or body[pos] != "(":
            return None
        pos = _LFM_WS_RE.match(body, pos + 1).end()
        args: dict = {}
        if pos < n and body[pos] == ")":
            pos += 1
        else:
            while True:
                key_m = _LFM_KEY_RE.match(body, pos)
                if key_m is None:
                    return None
                pos = _LFM_WS_RE.match(body, key_m.end()).end()
                if pos >= n or body[pos] != "=":
                    return None
                value_start = pos + 1
                value_end = _lfm_value_end(body, value_start)
                if value_end < 0:
                    return None
                value = _lfm_argument_value(body[value_start:value_end])
                if value is _LFM_FAIL:
                    return None
                args[key_m.group(0)] = value
                pos = value_end + 1
                if body[value_end] == ")":
                    break
                pos = _LFM_WS_RE.match(body, pos).end()
                if pos < n and body[pos] == ")":
                    pos += 1
                    break
        calls.append((name_m.group(0), args))
        pos = _LFM_WS_RE.match(body, pos).end()
        if pos < n and body[pos] == ",":
            pos = _LFM_WS_RE.match(body, pos + 1).end()
            continue
        if bracketed:
            if pos >= n or body[pos] != "]":
                return None
            pos = _LFM_WS_RE.match(body, pos + 1).end()
        return calls if pos == n else None


def _lfm_json_calls(body: str) -> "list[tuple[str, dict]] | None":
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return None
    items = value if isinstance(value, list) else [value]
    calls: list[tuple[str, dict]] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            return None
        args = item.get("arguments", item.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except (ValueError, RecursionError):
                return None
        if not isinstance(args, dict):
            return None
        calls.append((item["name"], args))
    return calls or None


def _lfm_one_string_call(body: str) -> "list[tuple[str, dict]] | None":
    m = _LFM_ONE_STRING_CALL_RE.match(body)
    if m is None or bool(m.group(1)) != bool(m.group(6)):
        return None
    raw = m.group(5)
    if _LFM_SECOND_KEY_RE.search(raw):
        return None
    value = _LFM_ESCAPE_RE.sub(lambda e: _LFM_ESCAPES.get(e.group(1), e.group(1)), raw)
    return [(m.group(2), {m.group(3): value})]


def _lfm_call_list(body: str, *, heal: bool = False) -> "list[tuple[str, dict]] | None":
    stripped = body.strip()
    if not stripped:
        return None
    if stripped[0] in "[{":
        calls = _lfm_json_calls(stripped)
        if calls is not None:
            return calls
    calls = _lfm_pythonic_calls(stripped)
    if calls is None and heal:
        calls = _lfm_one_string_call(stripped)
    return calls


def _parse_lfm_tool_calls(
    content: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list[dict]:
    out: list[dict] = []
    if _LFM_CALL_START not in content:
        return out
    think_spans = _merge_spans(_tool_healing._think_spans_outside_tool_markup(content))
    think_starts = [s for s, _ in think_spans]
    for start, end, closed in _lfm_block_spans(content):
        think_idx = bisect.bisect_right(think_starts, start) - 1
        if think_idx >= 0 and start < think_spans[think_idx][1]:
            continue
        if not closed and not allow_incomplete:
            continue
        body = content[start + len(_LFM_CALL_START) : end - len(_LFM_CALL_END) if closed else end]
        calls = _lfm_call_list(body, heal = allow_incomplete)
        if calls is None:
            continue
        for name, args in calls:
            out.append(
                {
                    "id": f"call_{id_offset + len(out)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            )
    return out
