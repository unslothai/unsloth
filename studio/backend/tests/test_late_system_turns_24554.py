# SPDX-License-Identifier: AGPL-3.0-only
import jinja2
import pytest

import routes.inference as inference_route
from core.inference import llama_cpp as llama_cpp_mod
from core.inference.llama_cpp import LlamaCppBackend

# In-place rendering (Qwen3 / Qwen4 / Gemma 4 / Llama 3) versus Qwen3.5 / gpt-oss, which skip later system turns.
KEEPS = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
DROPS = (
    "{% for m in messages %}{% if loop.first or m.role != 'system' %}"
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}"
)


class _Response:
    def __init__(
        self,
        status_code,
        prompt = None,
    ):
        self.status_code = status_code
        self._prompt = prompt

    def json(self):
        return {"prompt": self._prompt}


def _backend(monkeypatch, answer):
    calls = []

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, json):
            calls.append(json)
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, int):
                return _Response(answer)
            return _Response(200, jinja2.Template(answer).render(messages = json["messages"]))

    monkeypatch.setattr(llama_cpp_mod.httpx, "Client", _Client)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._port = 1
    backend._api_key = None
    return backend, calls


@pytest.mark.parametrize(
    ("answer", "expected", "cached"),
    [(KEEPS, True, True), (DROPS, False, True), (500, False, True), (503, False, False)],
)
def test_probe_reports_whether_the_template_renders_late_system_turns(
    monkeypatch, answer, expected, cached
):
    backend, calls = _backend(monkeypatch, answer)
    assert backend.renders_late_system_turns() is expected
    assert backend.renders_late_system_turns() is expected
    assert len(calls) == (1 if cached else 2)


def test_probe_failure_is_not_cached(monkeypatch):
    backend, calls = _backend(monkeypatch, OSError("down"))
    assert backend.renders_late_system_turns() is False
    assert backend.renders_late_system_turns() is False
    assert len(calls) == 2


def test_place_system_prompt_keeps_only_leading_turns_merged():
    messages = [
        {"role": "system", "content": "a"},
        {"role": "developer", "content": "b", "name": "x"},
        {"role": "user", "content": "q"},
        {"role": "developer", "content": "late"},
        {"role": "user", "content": "q2"},
    ]
    assert inference_route._place_system_prompt(messages, "a\n\nb", 2) == [
        {"role": "system", "content": "a\n\nb"},
        {"role": "user", "content": "q"},
        {"role": "system", "content": "late"},
        {"role": "user", "content": "q2"},
    ]
    assert inference_route._place_system_prompt(messages, "all", None) == [
        {"role": "system", "content": "all"},
        {"role": "user", "content": "q"},
        {"role": "user", "content": "q2"},
    ]


def test_a_late_turn_made_adjacent_by_normalization_is_kept():
    # The client sent [system A, assistant "", system B, user q]; the empty assistant is dropped before placement.
    normalized = [
        {"role": "system", "content": "A"},
        {"role": "system", "content": "B"},
        {"role": "user", "content": "q"},
    ]
    assert inference_route._place_system_prompt(normalized, "A", 1) == normalized


def test_late_system_turn_detection():
    lead_only = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    late = [*lead_only, {"role": "system", "content": "late"}]
    assert not inference_route._has_late_system_turn(lead_only)
    assert inference_route._has_late_system_turn(late)
    no_probe = object()
    assert inference_route._late_system_lead(late, no_probe) is None


def test_nudge_appends_to_the_leading_system_turn_only():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "late"},
    ]
    assert inference_route._append_to_system_message(messages, "nudge") == [
        {"role": "system", "content": "nudge"},
        *messages,
    ]


@pytest.mark.parametrize(
    ("lead", "first", "second"),
    [(2, "A\n\nC", "A\n\nC\n\ntools"), (0, "date", "date\n\ntools")],
)
def test_a_second_placement_replaces_the_merged_prefix(lead, first, second):
    # The tool path places the prompt again after the standard placement.
    late = [{"role": "system", "content": "B"}, {"role": "user", "content": "q"}]
    head = [{"role": "system", "content": "A"}, {"role": "system", "content": "C"}][:lead]
    placed = inference_route._place_system_prompt([*head, *late], first, lead)
    lead = inference_route._placed_lead(lead, first)
    placed = inference_route._place_system_prompt(placed, second, lead)
    assert placed == [{"role": "system", "content": second}, *late]
