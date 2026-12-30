# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

from routes.inference import (
    _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS,
    _openai_llama_admission_output_allowance,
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

    def test_a_named_cap_ignores_the_share(self):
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

    # The issue's numbers: a 154,624 cache with 2 slots under --kv-unified, a 38k prompt.
    BUDGET = 154624
    CAPACITY = 2
    PROMPT = 38000

    def _cost(
        self,
        max_tokens,
        prompt = PROMPT,
    ):
        return _openai_llama_admission_tokens(
            _chat(max_tokens = max_tokens),
            budget = self.BUDGET,
            capacity = self.CAPACITY,
            context_window = self.BUDGET,
            counted_prompt_tokens = prompt,
        )

    def test_two_claude_code_requests_fit_the_cache_at_once(self):
        for max_tokens in (32000, 64000):
            cost = self._cost(max_tokens)
            assert cost * self.CAPACITY <= self.BUDGET, f"max_tokens {max_tokens} costs {cost}"

    def test_the_charge_stops_at_the_fair_share(self):
        assert self._cost(64000) == self.BUDGET // self.CAPACITY

    def test_a_cap_inside_the_share_is_charged_as_asked(self):
        assert self._cost(8000) == self.PROMPT + 8000

    def test_a_prompt_past_its_share_keeps_the_flat_allowance(self):
        prompt = 100000
        assert self._cost(32000, prompt) == prompt + _OPENAI_LLAMA_ADMISSION_UNSTATED_OUTPUT_TOKENS

    def test_a_cap_below_the_flat_allowance_is_still_honoured(self):
        assert (
            _openai_llama_admission_output_allowance(
                256, budget = 2048, prompt_tokens = 1900, context_window = 2048, share = 1024
            )
            == 256
        )

    def test_without_a_share_the_cap_is_charged_as_asked(self):
        assert (
            _openai_llama_admission_output_allowance(
                32000, budget = self.BUDGET, prompt_tokens = self.PROMPT
            )
            == 32000
        )

    def test_the_queue_admits_both_requests(self):
        from core.inference.llama_admission import LlamaAdmissionConfig, LlamaAdmissionQueue

        async def scenario():
            queue = LlamaAdmissionQueue("issue-28668")
            leases = []
            for _ in range(self.CAPACITY):
                reservation = queue.reserve(
                    capacity = self.CAPACITY,
                    config = LlamaAdmissionConfig(),
                    tokens = self._cost(32000),
                    budget = self.BUDGET,
                )
                leases.append(reservation.lease_nowait())
            return queue.snapshot(), leases

        snapshot, leases = asyncio.run(scenario())
        assert all(lease is not None for lease in leases)
        assert (snapshot.active, snapshot.queued) == (self.CAPACITY, 0)
