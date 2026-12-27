# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The seed does no sampling at temperature 0; it makes Studio send cache_prompt=False."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import urllib.request

SEED = 3407
MAX_TOKENS = 80
ATTEMPTS = 3


class Nondeterministic(AssertionError):
    """Subclasses AssertionError for pytest.raises; main() retries only this one."""


PROMPTS = [
    "What is 58+27?",
    "What was the answer to my previous question?",
    "What is the capital of France?",
    "Repeat the city name",
]


def _server() -> tuple[str, str]:
    return os.environ["BASE_URL"], os.environ["TOKEN"]


def _studio(path: str, body: dict | None = None) -> dict:
    """GET, or PUT when there is a body."""
    base, token = _server()
    request = urllib.request.Request(
        f"{base}{path}",
        data = None if body is None else json.dumps(body).encode(),
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method = "GET" if body is None else "PUT",
    )
    with urllib.request.urlopen(request, timeout = 30) as response:
        return json.load(response)


def _read_backend_status() -> dict:
    return _studio("/api/inference/status")


@contextlib.contextmanager
def without_the_date():
    """Studio tells the model today's date, so the prompt, and a 270M model's answers, change daily."""
    path = "/api/settings/current-date-prompt"
    before = _studio(path)["enabled"]
    assert _studio(path, {"enabled": False})["enabled"] is False, "the date setting stayed on"
    try:
        yield
    finally:
        _studio(path, {"enabled": before})


def assert_reproducible_backend() -> None:
    status = _read_backend_status()
    speculative, slots = status.get("speculative_type"), status.get("parallel_slots")
    assert speculative in ("off", "none"), (
        f"this probe needs speculative decoding off and the server reports "
        f'{speculative!r}. Load with "speculative_type": "off": a drafted batch '
        f"replacing sequential decode is not bit-identical, so the greedy output "
        f"below would not be reproducible however many times it is retried."
    )
    assert slots == 1, (
        f"this probe needs one decode slot and the server reports "
        f'parallel_slots={slots!r}. Load with "n_parallel": 1: more slots bring '
        f"--kv-unified, whose shared-pool occupancy is another input to the batch."
    )


def run_openai() -> list[str]:
    from openai import OpenAI

    BASE, KEY = _server()
    client = OpenAI(base_url = f"{BASE}/v1", api_key = KEY)
    history: list[dict] = []
    replies = []
    for prompt in PROMPTS:
        history.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model = "default",
            messages = history,
            temperature = 0.0,
            max_tokens = MAX_TOKENS,
            seed = SEED,
            extra_body = {"enable_thinking": False},
        )
        text = resp.choices[0].message.content or ""
        replies.append(text)
        history.append({"role": "assistant", "content": text})
    return replies


def run_anthropic() -> list[str]:
    from anthropic import Anthropic

    BASE, KEY = _server()
    # base_url omits /v1 (SDK appends it); Unsloth accepts only Bearer auth.
    client = Anthropic(
        base_url = BASE,
        api_key = "unused",
        default_headers = {"Authorization": f"Bearer {KEY}"},
    )
    history: list[dict] = []
    replies = []
    for prompt in PROMPTS:
        history.append({"role": "user", "content": prompt})
        msg = client.messages.create(
            model = "default",
            max_tokens = MAX_TOKENS,
            messages = history,
            # anthropic 1.x rejects a top-level temperature.
            extra_body = {"temperature": 0.0, "seed": SEED, "enable_thinking": False},
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        replies.append(text)
        history.append({"role": "assistant", "content": text})
    return replies


def check(label: str, first: list[str], second: list[str]) -> None:
    for i, (a, b) in enumerate(zip(first, second), start = 1):
        print(f"[{label} turn {i}] {a!r}")
        assert a, f"{label}: empty turn {i} response in the first run"
        assert b, f"{label}: empty turn {i} response in the second run"
        # llama-server varies trailing whitespace between identical greedy runs.
        if a.strip() != b.strip():
            raise Nondeterministic(
                f"{label} non-deterministic at turn {i} with temperature=0.0:\n"
                f"  run1: {a!r}\n  run2: {b!r}"
            )
    numbers = re.findall(r"\d+", first[0])
    assert numbers, f"{label}: turn-1 answer should contain a number, got {first[0]!r}"

    assert len(first) == len(PROMPTS), f"{label}: expected {len(PROMPTS)} replies, got {len(first)}"
    assert "paris" in first[-1].lower(), (
        f"{label}: the last turn must name the city from turn 3, so history reached the "
        f"model. Its own prompt contains no city name. Got {first[-1]!r}"
    )
    print(f"[{label}] OK -- 4 turns, run1 == run2, history grounded on the last turn")


def main() -> int:
    assert_reproducible_backend()
    with without_the_date():
        for label, runner in (("openai", run_openai), ("anthropic", run_anthropic)):
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    check(label, runner(), runner())
                    break
                except Nondeterministic as divergence:
                    if attempt == ATTEMPTS:
                        print(f"[{label}] divergent on all {ATTEMPTS} attempts", file = sys.stderr)
                        raise
                    print(
                        f"[{label}] attempt {attempt}/{ATTEMPTS} disagreed between replays, "
                        f"retrying:\n{divergence}"
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
