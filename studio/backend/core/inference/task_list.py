# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The model's checklist for a multi-step task. The chat shows the latest call's list, so the
tool only checks it and stores nothing."""

TOOL_NAME = "update_todos"
STATUSES = ("pending", "in_progress", "completed")
MAX_ITEMS = 20
MAX_STEP_CHARS = 200

TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Show the user a checklist of the steps of a task that takes three or more distinct "
            "steps. Call it once you have planned the steps, then again each time a step starts "
            "or finishes, always sending the whole list. Keep at most one step in_progress. Do "
            "not use it for simple questions or single actions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "maxItems": MAX_ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": {
                                "type": "string",
                                "description": "What the step does, in a few words.",
                            },
                            "status": {"type": "string", "enum": list(STATUSES)},
                        },
                        "required": ["step", "status"],
                    },
                }
            },
            "required": ["todos"],
        },
    },
}


def execute(arguments: dict) -> str:
    todos = arguments.get("todos") if isinstance(arguments, dict) else None
    if not isinstance(todos, list) or not todos:
        return "Error: update_todos needs a non-empty todos list."
    if len(todos) > MAX_ITEMS:
        return f"Error: keep the list to {MAX_ITEMS} steps or fewer."
    steps: list[tuple[str, str]] = []
    for item in todos:
        step = item.get("step") if isinstance(item, dict) else None
        status = item.get("status") if isinstance(item, dict) else None
        if not isinstance(step, str) or not step.strip():
            return "Error: every todo needs a non-empty step."
        if status not in STATUSES:
            return f"Error: status must be one of {', '.join(STATUSES)}."
        steps.append((step.strip()[:MAX_STEP_CHARS], status))
    active = [step for step, status in steps if status == "in_progress"]
    if len(active) > 1:
        return "Error: keep at most one step in_progress."
    done = sum(status == "completed" for _, status in steps)
    summary = f"Task list updated: {done} of {len(steps)} done."
    if active:
        summary += f" Working on: {active[0]}."
    elif done == len(steps):
        summary += " All steps are done."
    return summary
