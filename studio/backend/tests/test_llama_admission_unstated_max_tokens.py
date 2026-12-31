# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

import routes.inference as inference
from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.llama_server_preempt import full_cache_replays
from core.inference.mcp_images import SENTINEL
from routes.inference import (
    _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS,
    _openai_llama_admission_output_allowance,
    _openai_llama_admission_recost,
    _openai_llama_admission_tokens,
)


class _Payload:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __getattr__(self, _name):
        return None


def _chat(**fields):
    return _Payload(messages = [{"role": "user", "content": "hi"}], **fields)


class TestWhatCountsAsUnstated:
    def test_a_real_cap_is_charged_as_asked(self):
        assert _openai_llama_admission_output_allowance(512, budget = 32768, prompt_tokens = 100) == 512

    def test_no_cap_is_unstated(self):
        assert (
            _openai_llama_admission_output_allowance(None, budget = 32768, prompt_tokens = 100)
            == _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
        )

    def test_a_cap_of_the_whole_window_is_unstated(self):
        """The "Max" setting, which is the default."""
        assert (
            _openai_llama_admission_output_allowance(32768, budget = 32768, prompt_tokens = 100)
            == _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
        )

    def test_a_cap_above_the_window_is_unstated(self):
        assert (
            _openai_llama_admission_output_allowance(99999, budget = 32768, prompt_tokens = 100)
            == _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
        )

    def test_a_cap_just_under_the_window_is_still_a_cap(self):
        assert (
            _openai_llama_admission_output_allowance(32767, budget = 32768, prompt_tokens = 100)
            == 32767
        )

    def test_it_never_exceeds_what_is_left(self):
        assert (
            _openai_llama_admission_output_allowance(None, budget = 2048, prompt_tokens = 1800) == 248
        )
        assert _openai_llama_admission_output_allowance(None, budget = 2048, prompt_tokens = 4000) == 0


class TestTheDefaultChatNoLongerTakesTheWholeCache:
    BUDGET = 32768
    CAPACITY = 4

    def _cost(self, payload):
        return _openai_llama_admission_tokens(payload, budget = self.BUDGET, capacity = self.CAPACITY)

    def test_max_tokens_max_does_not_reserve_the_budget(self):
        cost = self._cost(_chat(max_tokens = self.BUDGET))
        assert cost < self.BUDGET, "Max Tokens = Max still reserves the whole cache"
        assert cost <= _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS + 100

    def test_four_default_chats_fit_at_once(self):
        cost = self._cost(_chat(max_tokens = self.BUDGET))
        assert cost * 4 <= self.BUDGET, (
            f"four default chats cost {cost * 4} against a {self.BUDGET} cache, so they "
            f"cannot decode together"
        )

    def test_an_uncapped_chat_fits_too(self):
        cost = self._cost(_chat())
        assert cost * 4 <= self.BUDGET

    def test_a_named_cap_is_unaffected(self):
        small = self._cost(_chat(max_tokens = 512))
        assert small < self._cost(_chat(max_tokens = 8192))

    def test_max_completion_tokens_spelling_counts_too(self):
        assert self._cost(_chat(max_completion_tokens = self.BUDGET)) < self.BUDGET


class TestNothingChangesWhereThereIsNoBudget:
    def test_an_unknown_budget_still_declines_to_price(self):
        assert (
            _openai_llama_admission_tokens(_chat(max_tokens = 4096), budget = None, capacity = 4) is None
        )


class TestMaxIsPerRequestNotPerCache:
    """Under --no-kv-unified, Max is one slot's window, not the aggregate budget."""

    # per slot, and what "Max" sends
    WINDOW = 4096
    BUDGET = WINDOW * 4

    def test_max_is_unstated_against_the_per_request_window(self):
        assert (
            _openai_llama_admission_output_allowance(
                self.WINDOW,
                budget = self.BUDGET,
                prompt_tokens = 100,
                context_window = self.WINDOW,
            )
            == _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
        )

    def test_four_default_chats_fit_four_private_caches(self):
        cost = _openai_llama_admission_tokens(
            _chat(max_tokens = self.WINDOW),
            budget = self.BUDGET,
            capacity = 4,
            context_window = self.WINDOW,
        )
        assert (
            cost * 4 <= self.BUDGET
        ), f"four default chats cost {cost * 4} against {self.BUDGET}, so the fourth waits"

    def test_a_real_cap_under_the_window_is_still_a_cap(self):
        assert (
            _openai_llama_admission_output_allowance(
                512, budget = self.BUDGET, prompt_tokens = 100, context_window = self.WINDOW
            )
            == 512
        )

    def test_an_unknown_window_falls_back_to_the_budget(self):
        assert (
            _openai_llama_admission_output_allowance(
                self.BUDGET, budget = self.BUDGET, prompt_tokens = 100, context_window = None
            )
            == _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
        )

    def test_the_window_is_read_off_the_backend(self):
        from types import SimpleNamespace

        from routes.inference import _openai_llama_admission_context_window

        backend = SimpleNamespace(context_length = self.WINDOW, _kv_cache_context_total = self.BUDGET)
        assert _openai_llama_admission_context_window(backend) == self.WINDOW

    def test_an_unreadable_window_is_none(self):
        from types import SimpleNamespace

        from routes.inference import _openai_llama_admission_context_window
        for value in (None, 0, -1, "nonsense"):
            assert (
                _openai_llama_admission_context_window(SimpleNamespace(context_length = value))
                is None
            )


class TestTheAllowanceFitsTheAdvertisedSlots:
    """A flat allowance above a share lets fewer than capacity chats fit a small cache."""

    def _cost(self, budget, capacity):
        return _openai_llama_admission_tokens(
            _chat(max_tokens = budget),
            budget = budget,
            capacity = capacity,
            context_window = budget,
        )

    def test_capacity_default_chats_fit_at_every_cache_size(self):
        for budget in (2048, 4096, 8192, 32768, 262144):
            cost = self._cost(budget, 4)
            assert cost * 4 <= budget, f"{budget} cache admits only {budget // cost} of 4"

    def test_a_large_cache_is_unchanged(self):
        assert self._cost(32768, 4) == self._cost(262144, 4)

    def test_the_share_only_ever_lowers_the_allowance(self):
        base = _openai_llama_admission_output_allowance(
            None, budget = 4096, prompt_tokens = 100, context_window = 4096
        )
        assert (
            _openai_llama_admission_output_allowance(
                None, budget = 4096, prompt_tokens = 100, context_window = 4096, share = 1024
            )
            < base
        )

    def test_a_prompt_past_its_share_keeps_the_flat_allowance(self):
        """Zeroing it would admit a request with no room to generate at all."""
        assert (
            _openai_llama_admission_output_allowance(
                None, budget = 8192, prompt_tokens = 3000, context_window = 8192, share = 2048
            )
            == _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
        )

    def test_a_named_cap_inside_the_share_is_charged_as_asked(self):
        assert (
            _openai_llama_admission_output_allowance(
                256, budget = 2048, prompt_tokens = 10, context_window = 2048, share = 512
            )
            == 256
        )


class TestTheAllowanceCannotExceedOneSlot:
    """Clamp to one slot's window, not the aggregate budget, which a slot cannot exceed."""

    WINDOW = 4096
    BUDGET = WINDOW * 4

    def test_a_long_prompt_shrinks_the_allowance_to_fit_its_slot(self):
        allowance = _openai_llama_admission_output_allowance(
            self.WINDOW,
            budget = self.BUDGET,
            prompt_tokens = 3500,
            context_window = self.WINDOW,
        )
        assert allowance == self.WINDOW - 3500
        assert 3500 + allowance == self.WINDOW, "a request may not exceed one slot"

    def test_four_long_prompt_chats_still_fit(self):
        prompt = 3500
        allowance = _openai_llama_admission_output_allowance(
            self.WINDOW,
            budget = self.BUDGET,
            prompt_tokens = prompt,
            context_window = self.WINDOW,
        )
        assert (prompt + allowance) * 4 <= self.BUDGET

    def test_a_prompt_that_fills_the_slot_gets_nothing(self):
        assert (
            _openai_llama_admission_output_allowance(
                self.WINDOW,
                budget = self.BUDGET,
                prompt_tokens = self.WINDOW,
                context_window = self.WINDOW,
            )
            == 0
        )

    def test_unified_is_unchanged(self):
        assert (
            _openai_llama_admission_output_allowance(
                2048, budget = 2048, prompt_tokens = 1800, context_window = 2048
            )
            == 248
        )


class TestAClientDefaultCapDoesNotHoldTheOtherSlots:
    """Claude Code sends max_tokens 32000 on every request; charged in full, one ran at a time (#28668)."""

    # The issue's cache: 2 slots under --kv-unified.
    BUDGET = 154624
    CAPACITY = 2
    SHARE = BUDGET // CAPACITY

    def _cost(self, max_tokens, prompt, **kwargs):
        return _openai_llama_admission_tokens(
            _chat(max_tokens = max_tokens),
            budget = self.BUDGET,
            capacity = self.CAPACITY,
            context_window = self.BUDGET,
            counted_prompt_tokens = prompt,
            **kwargs,
        )

    def _reserve(self, queue, tokens):
        return queue.reserve(
            capacity = self.CAPACITY,
            config = LlamaAdmissionConfig(),
            tokens = tokens,
            budget = self.BUDGET,
        )

    def test_the_queue_admits_the_issue_s_two_prompts_together(self):
        async def scenario():
            queue = LlamaAdmissionQueue("issue-28668")
            for prompt in (60000, 38000):
                self._reserve(queue, self._cost(32000, prompt))
            return queue.snapshot()

        snapshot = asyncio.run(scenario())
        assert (snapshot.active, snapshot.queued) == (2, 0)

    def test_only_the_part_of_a_cap_past_the_share_is_dropped(self):
        prompt = 60000
        room = self.SHARE - prompt
        for cap, charged in ((room - 1, room - 1), (room, room), (room + 1, room), (32000, room)):
            assert self._cost(cap, prompt) == prompt + charged, cap

    def test_a_prompt_near_or_past_its_share_keeps_the_flat_allowance(self):
        for prompt in (self.SHARE - 100, 100000):
            assert (
                self._cost(32000, prompt) == prompt + _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS
            )
            assert self._cost(256, prompt) == prompt + 256

    @pytest.mark.parametrize("replays", [True, False])
    def test_a_tool_loop_opens_and_re_costs_at_the_same_charge(self, replays):
        payload = _chat(max_tokens = 100000)
        backend = SimpleNamespace(
            context_length = self.BUDGET,
            effective_parallel_slots = self.CAPACITY,
            full_cache_replay_active = replays,
        )

        async def scenario():
            queue = LlamaAdmissionQueue("issue-28668")
            opened = self._cost(100000, 100, tool_loop = True, server_replays = replays)
            _openai_llama_admission_recost(
                self._reserve(queue, opened),
                payload.messages,
                request = None,
                llama_backend = backend,
                payload = payload,
                output_tokens = 100000,
            )
            return opened, queue.snapshot().committed

        opened, committed = asyncio.run(scenario())
        if replays:
            assert (opened, committed) == (self.SHARE, self.SHARE)
        else:
            assert opened > 100000 and committed > 100000


class TestWhereAFullCacheEndsARequest:
    PROMPT, CAP, SHARE = 4228, 6200, 5632
    PNG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}

    def _cost(
        self,
        messages = None,
        *,
        replays = True,
        parks = False,
        cap = CAP,
        **fields,
    ):
        return _openai_llama_admission_tokens(
            _chat(max_tokens = cap, **fields),
            messages_override = messages,
            budget = 2 * self.SHARE,
            capacity = 2,
            counted_prompt_tokens = self.PROMPT,
            server_replays = replays,
            server_parks = parks,
        )

    def test_plain_text_is_still_held_at_the_share(self):
        assert self._cost() == self.SHARE

    @pytest.mark.parametrize(
        "message",
        [
            {"role": "user", "content": [{"type": "text", "text": "hi"}, PNG]},
            {"role": "user", "content": [{"type": "image", "source": {"data": "AA=="}}]},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA=="}}]},
            {"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]},
            {"role": "tool", "content": [PNG]},
            {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "image"}]}]},
        ],
    )
    def test_media_anywhere_in_the_chat_is_charged_in_full(self, message):
        older = [
            message,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "go on"},
        ]
        assert self._cost(older) == self.PROMPT + self.CAP

    def test_a_picture_a_tool_returned_counts(self):
        content = f"done\n{SENTINEL}" + json.dumps(
            [{"data": "iVBORw0KGgo=", "mimeType": "image/png"}]
        )
        assert self._cost([{"role": "tool", "content": content}]) == self.PROMPT + self.CAP
        assert self._cost([{"role": "tool", "content": "done"}]) == self.SHARE

    def test_a_tool_picture_is_not_parsed_on_the_event_loop(self, monkeypatch):
        def parsed(_content):
            raise AssertionError("parsed")

        monkeypatch.setattr(inference, "split_mcp_images", parsed)
        content = f"done\n{SENTINEL}" + json.dumps([{"data": "AA==", "mimeType": "image/png"}])
        assert self._cost([{"role": "tool", "content": content}]) == self.PROMPT + self.CAP

    @pytest.mark.parametrize(
        "fields", [{"image_base64": "AA=="}, {"audio_base64": "AA=="}, {"n": 2}]
    )
    def test_request_fields_count(self, fields):
        assert self._cost(**fields) == self.PROMPT + self.CAP

    def test_a_server_without_the_replay_is_charged_in_full(self):
        assert self._cost(replays = False) == self.PROMPT + self.CAP

    def test_a_cap_that_fits_and_a_parking_server_are_unchanged(self):
        picture = [{"role": "user", "content": [self.PNG]}]
        assert self._cost(picture, cap = 800) == self.PROMPT + 800
        assert self._cost(picture, parks = True) is None

    def test_the_switch_restores_the_share(self, monkeypatch):
        monkeypatch.setattr(inference, "_ADMISSION_REPLAY_GUARD", False)
        assert self._cost([{"role": "user", "content": [self.PNG]}]) == self.SHARE

    def test_an_unknown_server_counts_as_one_without_it(self):
        replays = inference._openai_llama_admission_server_replays
        assert replays(SimpleNamespace(full_cache_replay_active = True)) is True
        assert replays(SimpleNamespace(full_cache_replay_active = False)) is False
        assert replays(SimpleNamespace()) is False


class TestWhetherTheServerReplays:
    ARGS = ["llama-server", "--parallel", "2", "--kv-unified", "--no-context-shift"]

    @pytest.mark.parametrize(
        "extra, env, replays",
        [
            ([], {}, True),
            (["--no-kv-unified-preempt"], {}, False),
            (["--no_kv_unified_preempt"], {}, False),
            (["--context-shift"], {}, False),
            (["--context-shift", "--kv-unified-preempt"], {}, True),
            (["--no-kv-unified-preempt", "--preempt-ram", "4096"], {}, True),
            (["--preempt-ram", "0"], {}, True),
            ([], {"LLAMA_ARG_KV_UNIFIED_PREEMPT": "0"}, False),
            (["--kv-unified-preempt"], {"LLAMA_ARG_KV_UNIFIED_PREEMPT": "0"}, True),
            (
                [],
                {"LLAMA_ARG_NO_KV_UNIFIED_PREEMPT": "", "LLAMA_ARG_KV_UNIFIED_PREEMPT": "1"},
                False,
            ),
            (["--kv-unified-preempt"], {"LLAMA_ARG_NO_KV_UNIFIED_PREEMPT": ""}, True),
            ([], {"LLAMA_ARG_CONTEXT_SHIFT": "1"}, True),
        ],
    )
    def test_the_last_word_on_the_command_line_wins(self, extra, env, replays):
        assert full_cache_replays(self.ARGS + extra, supported = True, env = env) is replays

    def test_a_build_without_the_flag_ends_a_request(self):
        assert full_cache_replays(self.ARGS, supported = False, env = {}) is False
        assert (
            full_cache_replays(self.ARGS, supported = False, env = {"LLAMA_ARG_PREEMPT_RAM": "4096"})
            is False
        )

    def test_slots_with_cells_of_their_own_cannot_fill_each_other(self):
        args = ["llama-server", "--parallel", "2", "--no-kv-unified"]
        assert full_cache_replays(args, supported = False, env = {}) is True
        assert full_cache_replays(args[:3], supported = True, env = {}) is False

    @pytest.mark.skipif(sys.platform == "win32", reason = "shell script stands in for llama-server")
    @pytest.mark.parametrize("known", [True, False])
    def test_the_flag_is_read_from_the_help_text(self, tmp_path, monkeypatch, known):
        monkeypatch.setattr(LlamaCppBackend, "_capability_cache", {})
        binary = tmp_path / "llama-server"
        line = (
            "--kv-unified-preempt, --no-kv-unified-preempt   pause the newest request"
            if known
            else ""
        )
        binary.write_text(
            f"#!/bin/sh\ncat <<'EOF'\n-kvu,  --kv-unified   shared cache\n{line}\nEOF\n"
        )
        binary.chmod(0o755)
        caps = LlamaCppBackend.probe_server_capabilities(str(binary))
        assert caps["supports_kv_unified"] is True
        assert caps["supports_kv_unified_preempt"] is known


class TestAPictureThatAToolReturnsLater:
    """Two text chats started at the share; a screenshot then needs more room than a held lease can get."""

    PROMPT, CAP, SHARE = 5, 6200, 5632

    def _charges(
        self,
        monkeypatch,
        name,
        *,
        clears = False,
        vision = True,
    ):
        backend = SimpleNamespace(
            context_length = 2 * self.SHARE,
            effective_parallel_slots = 2,
            is_vision = vision,
            idle_slot_clearing_active = clears,
            full_cache_replay_active = True,
        )
        payload = _chat(max_tokens = self.CAP)
        tools = [{"type": "function", "function": {"name": name}}]

        async def scenario():
            queue = LlamaAdmissionQueue("tool-picture")
            monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _key: queue)
            monkeypatch.setattr(
                inference, "_count_gguf_admission_prompt", lambda *_a, **_k: self.PROMPT
            )
            reservation, _ = inference._openai_llama_admission_reserve(
                request = None,
                llama_backend = backend,
                payload = payload,
                tool_loop = True,
                injected_tools = tools,
                counted_prompt_tokens = self.PROMPT,
            )
            opened = queue.snapshot().committed
            _openai_llama_admission_recost(
                reservation,
                payload.messages,
                request = None,
                llama_backend = backend,
                payload = payload,
                output_tokens = self.CAP,
                injected_tools = tools,
                count_prepared_prompt = True,
            )
            return opened, queue.snapshot().committed

        return asyncio.run(scenario())

    @pytest.mark.parametrize("name", ["view_image", "mcp__files__read_media_file"])
    def test_the_room_is_taken_at_the_start(self, monkeypatch, name):
        assert self._charges(monkeypatch, name) == (self.PROMPT + self.CAP,) * 2

    @pytest.mark.parametrize(
        "name, options",
        [
            ("view_image", {"clears": True}),
            ("view_image", {"vision": False}),
            ("web_search", {}),
        ],
    )
    def test_the_share_stays_where_no_picture_can_strand_the_chat(self, monkeypatch, name, options):
        assert self._charges(monkeypatch, name, **options) == (self.SHARE,) * 2
