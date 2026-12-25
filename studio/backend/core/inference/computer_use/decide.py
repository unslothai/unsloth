# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ask the Decision API which listed control fits the current step.

The chat model still plans. When System One is on and its model is already here,
this asks it a multiple-choice question over the controls on the screenshot, so
a named click has to be the control it picks. A missing model, a failed call, or
a multi-step request with no current step leaves computer use as it was.
"""

from __future__ import annotations

import asyncio
import re
import threading
from dataclasses import dataclass
from typing import Any, Optional

from loggers import get_logger

from .controls import Control, clean

logger = get_logger(__name__)

NONE = "none of these controls helps"
ASK = "stop and ask the user"
# Enough options for a busy window, and short enough for a small decision model's context.
MOST = 24
_CLEAR = 0.5
_STEP_BREAK = re.compile(r"\b(and|then|after that)\b|,", re.I)
_TASK_CHARS = 500
_WHY_CHARS = 200


@dataclass(frozen = True)
class Choice:
    """`number` is the screenshot control, and is set only when kind is "act"."""

    kind: str
    number: Optional[int] = None
    confidence: float = 0.0
    name: str = ""


def step_of(why: str, task: str) -> str:
    """The current step. `why` wins. A request with several steps is not itself a step."""
    said = clean(why, _WHY_CHARS)
    if said:
        return said
    asked = clean(task, _TASK_CHARS)
    if asked and not _STEP_BREAK.search(asked):
        return asked
    return ""


def label(control: Control) -> str:
    role = "password field" if control.password else control.role
    text = f"#{control.number} {role}"
    if control.name and not control.password:
        text += f' "{control.name}"'
    if not control.enabled:
        text += " (disabled)"
    return text


def shortlist(task: str, controls: list[Control]) -> list[Control]:
    """Enabled controls, preferring ones whose names share words with the step."""
    usable = [control for control in controls if control.enabled]
    if len(usable) <= MOST:
        return usable
    words = set(re.findall(r"\w{3,}", task.casefold()))

    def shared(control: Control) -> int:
        return len(words & set(re.findall(r"\w{3,}", control.name.casefold())))

    ranked = sorted(usable, key = lambda control: (-shared(control), control.number))
    kept = {control.number for control in ranked[:MOST]}
    return [control for control in usable if control.number in kept]


def questions(options: list[str]) -> dict[str, dict[str, Any]]:
    criteria = {option: option for option in options}
    criteria[NONE] = NONE
    criteria[ASK] = ASK
    return {
        "clear": {
            "type": "noul",
            "instructions": (
                "Does the task say exactly which item, person or file it is about, "
                "so that nothing has to be guessed?"
            ),
            "criteria": {
                "true": "the task is specific",
                "false": "the task is vague, for example it says 'it' or 'the old one'",
            },
        },
        "present": {
            "type": "noul",
            "instructions": "Can the next step of this task be done with one of the controls on this screen?",
            "criteria": {
                "true": "a control on this screen fits the task",
                "false": "this is the wrong app or page, or the item the task names is not on this screen",
            },
        },
        "which": {
            "type": "choice",
            "instructions": (
                "Which control should be used next to carry out the task? "
                "Choose a control only if it clearly moves this exact task forward."
            ),
            "criteria": criteria,
        },
    }


def read(answers: Any, offered: list[Control]) -> Optional[Choice]:
    """Turn a System One answer into a choice. None when the answer cannot be used."""
    if not isinstance(answers, dict):
        return None
    clear = _noul(answers.get("clear"))
    present = _noul(answers.get("present"))
    which = answers.get("which")
    if clear is None or present is None or not isinstance(which, dict):
        return None
    if clear < _CLEAR:
        return Choice("ask", confidence = 1 - clear)
    picked = which.get("choice")
    confidence = _confidence(which, picked)
    if present < _CLEAR or picked == NONE:
        return Choice("absent", confidence = confidence if picked == NONE else 1 - present)
    if picked == ASK:
        return Choice("ask", confidence = confidence)
    by_label = {label(control): control for control in offered}
    control = by_label.get(picked) if isinstance(picked, str) else None
    if control is None:
        return None
    return Choice("act", control.number, confidence, control.name)


def note(choice: Choice, *, overall: bool = False) -> str:
    """One line for the screenshot. `overall` means the request has more than this step."""
    lead = "For the request as a whole, the decision model" if overall else "The decision model"
    if choice.kind == "ask":
        return f"{lead} could not tell which control is meant. Ask the user."
    if choice.kind == "absent":
        return f"{lead} found no listed control for this. Ask the user, or use x and y if it is only on the picture."
    name = f' "{choice.name}"' if choice.name else ""
    return f"{lead} picks control {choice.number}{name}."


def consult(task: str, window: str, controls: list[Control]) -> Optional[Choice]:
    """The decision model's choice, or None when it should not be asked."""
    step = clean(task, _TASK_CHARS)
    offered = shortlist(step, controls)
    if not step or not offered:
        return None
    state = {
        "task": step,
        "window": clean(window, 120),
        "controls on this screen": [label(control) for control in offered],
    }
    try:
        answers = ask_model(state, questions([label(control) for control in offered]))
    except Exception:  # noqa: BLE001 - a decision failure must not stop the click path
        logger.info("computer use decision model was not asked", exc_info = True)
        return None
    return read(answers, offered)


def ask_model(state: dict, questions: dict) -> Optional[dict]:
    """Answers from the configured Decision API, or None when it is off or not ready."""
    from core.systemone import catalog, laya_runtime
    from utils import systemone_settings

    if not systemone_settings.get_enabled():
        return None
    checkpoint = catalog.default_checkpoint()
    if isinstance(checkpoint, catalog.Connection):
        result = _connection(checkpoint, state, questions)
    elif laya_runtime.is_cached(checkpoint):
        result = laya_runtime.decide(checkpoint, state, questions)
    else:
        return None
    if not isinstance(result, dict) or result.get("truncated"):
        return None
    answers = result.get("answers")
    return answers if isinstance(answers, dict) else None


def _noul(answer: Any) -> Optional[float]:
    if not isinstance(answer, dict) or "noul" not in answer:
        return None
    try:
        value = float(answer["noul"])
    except (TypeError, ValueError):
        return None
    if value != value or value < 0 or value > 1:
        return None
    return value


def _confidence(answer: dict, picked: Any) -> float:
    probabilities = answer.get("probabilities")
    if isinstance(probabilities, dict) and picked in probabilities:
        try:
            return float(probabilities[picked])
        except (TypeError, ValueError):
            return 0.0
    try:
        return float(answer.get("confidence") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _connection(connection: Any, state: dict, questions: dict) -> Optional[dict]:
    """A saved Decision API connection. The owner's key, same as POST /v1/systemone."""
    from core.inference.external_provider import ExternalProviderClient
    from core.inference.providers import validate_provider_base_url
    from core.systemone import catalog
    from routes.provider_credentials import resolve_provider_api_key_or_400
    from storage import providers_db
    from utils.account_context import OWNER, run_as

    config = run_as(OWNER, providers_db.get_provider, connection.provider_id)
    if config is None or catalog.decision_models(config) is None or not config.get("is_enabled"):
        return None
    base_url = validate_provider_base_url(config["base_url"])
    api_key = run_as(
        OWNER,
        lambda: resolve_provider_api_key_or_400(
            connection.provider_id, None, prefer_saved_key = True
        ),
    )
    client = ExternalProviderClient(
        config["provider_type"],
        base_url,
        api_key,
        **({"extra_headers": config["extra_headers"]} if config.get("extra_headers") else {}),
    )
    return _wait(client.create_decision(connection.model, state, questions))


def _wait(pending: Any) -> Any:
    """Run one coroutine from the computer tool, which is synchronous."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(pending)
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = asyncio.run(pending)
        except Exception as exc:  # noqa: BLE001 - handed back to the caller
            box["error"] = exc

    thread = threading.Thread(target = run, daemon = True)
    thread.start()
    thread.join(35)
    if thread.is_alive():
        raise TimeoutError("the decision model did not answer")
    if "error" in box:
        raise box["error"]
    return box.get("value")
