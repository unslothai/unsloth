# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Under --kv-unified, idle slots clear only with --cache-idle-slots, which --cache-ram 0 disables."""

from __future__ import annotations

import pytest

from core.inference.llama_cpp import _idle_slot_clearing_active as active
from routes.inference import _openai_llama_admission_can_yield as can_yield


BASE = ["llama-server", "-m", "model.gguf", "--parallel", "4", "--kv-unified"]


class TestTheArgvIsWhatDecides:
    def test_a_modern_binary_clears_by_default(self):
        """An absent --cache-ram flag is the common case, and it means ON since the default is 8192 MiB."""
        assert active(BASE, supports_cache_ram = True) is True

    def test_a_binary_without_cache_ram_never_clears(self):
        """It predates the feature, and Studio skips the flag rather than failing the
        launch, so the argv looks identical to the default case."""
        assert active(BASE, supports_cache_ram = False) is False

    def test_windows_full_offload_does_not_clear(self):
        """The #5692 path: --cache-ram 0 force-disables --cache-idle-slots."""
        assert active(BASE + ["--cache-ram", "0"], supports_cache_ram = True) is False

    def test_an_explicit_cache_ram_clears(self):
        assert active(BASE + ["--cache-ram", "4096"], supports_cache_ram = True) is True

    def test_the_flag_can_be_turned_off_by_name(self):
        assert (
            active(
                BASE + ["--cache-ram", "4096", "--no-cache-idle-slots"],
                supports_cache_ram = True,
            )
            is False
        )

    @pytest.mark.parametrize(
        "extras, clears",
        [
            (["--cache-idle-slots"], True),
            (["--no-cache-idle-slots", "--cache-idle-slots"], True),
            (["--cache-ram", "0", "--cache-idle-slots"], False),
            (["--no-cache-idle-slots", "--cache-ram", "4096"], False),
        ],
    )
    def test_size_zero_and_the_switch_each_turn_it_off_in_any_order(self, extras, clears):
        """llama-server: "--cache-idle-slots requires --cache-ram, disabling"."""
        assert active(BASE + extras, supports_cache_ram = True) is clears

    def test_last_wins_like_llama_cpp(self):
        assert (
            active(BASE + ["--cache-ram", "4096", "--cache-ram", "0"], supports_cache_ram = True)
            is False
        )
        assert (
            active(BASE + ["--cache-ram", "0", "--cache-ram", "4096"], supports_cache_ram = True)
            is True
        )

    @pytest.mark.parametrize("flag", ["-cram", "--cache_ram"])
    def test_every_spelling_of_the_flag_counts(self, flag):
        assert active(BASE + [flag, "0"], supports_cache_ram = True) is False
        assert active(BASE + ["--cache-ram", "0", flag, "4096"], supports_cache_ram = True) is True

    def test_the_underscore_switch_turns_it_off(self):
        assert active(BASE + ["--no_cache_idle_slots"], supports_cache_ram = True) is False

    @pytest.mark.parametrize("flag", ["--cache-ram", "-cram"])
    def test_no_limit_still_clears(self, flag):
        assert active(BASE + [flag, "-1"], supports_cache_ram = True) is True
        assert active(BASE + [f"{flag}=-1"], supports_cache_ram = True) is True

    @pytest.mark.parametrize("flag", ["--cache-ram", "-cram"])
    @pytest.mark.parametrize("bad", ["", "abc", "auto", None])
    def test_an_unreadable_value_is_treated_as_no_clearing(self, bad, flag):
        cmd = BASE + [flag] + ([] if bad is None else [bad])
        assert active(cmd, supports_cache_ram = True) is False

    def test_a_trailing_flag_does_not_raise(self):
        assert active(BASE + ["--cache-ram"], supports_cache_ram = True) is False


class _Backend:
    def __init__(self, value):
        if value is not None:
            self.idle_slot_clearing_active = value


class TestTheRouteAsksTheBackend:
    def test_it_yields_when_the_server_clears(self):
        assert can_yield(_Backend(True)) is True

    def test_it_does_not_yield_when_the_server_does_not(self):
        assert can_yield(_Backend(False)) is False

    def test_a_backend_that_cannot_say_does_not_yield(self):
        """Unknown backend state: declining is safe, promising the same cells twice is not."""
        assert can_yield(_Backend(None)) is False
        assert can_yield(None) is False
