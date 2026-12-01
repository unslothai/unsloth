# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""_widen_pin_ids_for_companion_devices (#11810): --mmproj-device / --spec-draft-device
naming a card the pin hides was "invalid device"; the mask now widens to cover it."""

import pytest

import core.inference.llama_cpp as llama_cpp


def _widen(
    pin_ids,
    cmd,
    inherited = None,
    allowed_ids = None,
):
    cmd = list(cmd)
    widened, note = llama_cpp._widen_pin_ids_for_companion_devices(
        cmd, pin_ids, inherited, allowed_ids = allowed_ids
    )
    return cmd, widened, note


def _value(cmd, flag):
    return cmd[len(cmd) - 1 - cmd[::-1].index(flag) + 1]


def test_a_hidden_companion_device_widens_the_mask():
    cmd, pin, note = _widen(
        [0],
        ["--mmproj-offload", "--mmproj-device", "CUDA1", "--spec-draft-device", "CUDA1"],
    )
    assert pin == [0, 1]
    assert _value(cmd, "--device") == "CUDA0", "the main model keeps GPU 0 after the widening"
    assert _value(cmd, "--mmproj-device") == "CUDA1"
    assert note


def test_a_companion_on_a_lower_card_is_renumbered_not_left_on_the_main_card():
    cmd, pin, _ = _widen([1], ["--mmproj-device", "CUDA0"])
    assert pin == [1, 0]
    assert _value(cmd, "--mmproj-device") == "CUDA1"
    assert _value(cmd, "--device") == "CUDA0"


def test_a_companion_on_the_pinned_card_is_renumbered_to_the_childs_first_device():
    cmd, pin, note = _widen([1], ["--mmproj-device", "CUDA1"])
    assert pin == [1]
    assert _value(cmd, "--mmproj-device") == "CUDA0"
    assert "--device" not in cmd, "nothing was added to the mask"
    assert note


def test_the_remap_matches_the_visible_order():
    """With an inherited non-ascending main order, CUDA<n> means n in the WIDENED set."""
    cmd, pin, note = _widen([1, 0], ["--mmproj-device", "CUDA2"])
    assert pin == [1, 0, 2]
    assert _value(cmd, "--device") == "CUDA0,CUDA1"
    assert _value(cmd, "--mmproj-device") == "CUDA2"
    assert "2" in note


def test_tokens_are_read_through_the_inherited_mask():
    cmd, pin, _ = _widen([3], ["--mmproj-device", "CUDA0"], inherited = [2, 3])
    assert pin == [3, 2]
    assert _value(cmd, "--mmproj-device") == "CUDA1"


def test_a_token_past_the_inherited_mask_never_widens_it():
    cmd, pin, note = _widen([3], ["--mmproj-device", "CUDA5"], inherited = [2, 3])
    assert pin == [3]
    assert cmd == ["--mmproj-device", "CUDA5"]
    assert note == ""


def test_no_device_flag_is_emitted_when_the_user_named_one():
    cmd, pin, note = _widen([0], ["--mmproj-device", "CUDA1", "--device", "CUDA0"])
    assert pin == [0, 1]
    assert cmd.count("--device") == 1, "the user's own --device survives untouched"
    assert note


def test_a_main_device_past_the_pin_is_not_moved_onto_a_companion_card():
    cmd, pin, note = _widen([0], ["--device", "CUDA1", "--mmproj-device", "CUDA2"])
    assert pin == [0]
    assert cmd == ["--device", "CUDA1", "--mmproj-device", "CUDA2"]
    assert note == ""


def test_a_flag_already_on_the_childs_numbering_changes_nothing():
    cmd, pin, note = _widen([0, 1], ["--mmproj-device", "CUDA1"])
    assert pin == [0, 1]
    assert cmd == ["--mmproj-device", "CUDA1"]
    assert note == ""


def test_non_gpu_device_tokens_are_ignored():
    cmd, pin, note = _widen([0], ["--mmproj-device", "CPU", "--spec-draft-device", "none"])
    assert pin == [0]
    assert cmd == ["--mmproj-device", "CPU", "--spec-draft-device", "none"]
    assert note == ""


def test_a_stripped_flag_is_not_acted_on():
    cmd, pin, note = _widen([0], ["--ctx-size", "4096"])
    assert pin == [0]
    assert cmd == ["--ctx-size", "4096"]
    assert note == ""


@pytest.mark.parametrize("prefix", ["CUDA", "ROCm"])
def test_value_forms_the_parser_reads(prefix):
    """--flag=value inline spelling and comma lists both reach the helper."""
    cmd, pin, _ = _widen([0], [f"--mmproj-device={prefix}1"])
    assert pin == [0, 1]
    assert f"--mmproj-device={prefix}1" in cmd
    assert _value(cmd, "--device") == f"{prefix}0"

    cmd, pin, _ = _widen([1], ["--spec-draft-device", f"{prefix}0,{prefix}1"])
    assert pin == [1, 0]
    assert _value(cmd, "--spec-draft-device") == f"{prefix}1,{prefix}0"


def test_every_parsed_device_flag_remains_resolvable():
    # An overridden value must still parse; one off the pin is cleared, not widened onto.
    cmd, pin, _ = _widen([0], ["--mmproj-device", "CUDA7", "-mmdev", "CUDA2"])
    assert pin == [0, 2]
    assert cmd[:2] == ["--mmproj-device", "none"]
    assert _value(cmd, "-mmdev") == "CUDA1"
    assert cmd.count("--device") == 1


@pytest.mark.parametrize(
    "flags",
    [
        ["--mmproj-device", "CUDA1", "--mmproj-device", "none"],
        ["-mmdev=CUDA1", "--mmproj-device", "none"],
        ["--spec-draft-device", "CUDA1", "-devd", "none"],
    ],
)
def test_a_device_overridden_by_none_is_cleared_not_widened(flags):
    cmd, pin, note = _widen([0], flags, inherited = [0, 1])
    assert pin == [0]
    assert "cleared" in note
    assert "--device" not in cmd
    head = flags[0].partition("=")
    assert cmd[0] == (head[0] + "=none" if head[1] else flags[0])
    if not head[1]:
        assert cmd[1] == "none"
    assert cmd[-2:] == flags[-2:], "the winning none is left alone"


@pytest.mark.parametrize("prefix", ["CUDA", "ROCm"])
def test_an_overridden_companion_on_the_pin_does_not_widen(prefix):
    # GPU 0 is arch-excluded: an overridden CUDA0 must not widen the pin onto it.
    for flags in (
        ["--mmproj-device", f"{prefix}0", "--mmproj-device", "none"],
        ["--spec-draft-device", f"{prefix}0", "-devd", "none"],
    ):
        cmd, pin, note = _widen([1], flags, inherited = [0, 1])
        assert (pin, note, cmd) == ([1], "", flags)


def test_an_overridden_companion_off_the_pin_is_cleared_without_gpu_ids():
    flags = ["--no-mmproj-offload", "--mmproj-device", "ROCm0", "--mmproj-device", "ROCm1"]
    cmd, pin, note = _widen([1], flags, inherited = [0, 1])
    assert pin == [1] and note
    assert cmd == ["--no-mmproj-offload", "--mmproj-device", "ROCm0", "--mmproj-device", "ROCm0"]


def test_an_overridden_companion_needing_an_unpinned_card_is_cleared_without_gpu_ids():
    flags = ["--mmproj-device", "ROCm2", "--mmproj-device", "ROCm1"]
    cmd, pin, note = _widen([1], flags, inherited = [0, 1, 2])
    assert pin == [1] and "cleared" in note
    assert cmd == ["--mmproj-device", "none", "--mmproj-device", "ROCm0"]


def test_an_overridden_device_the_parent_cannot_see_is_left_alone():
    cmd, pin, note = _widen([0], ["--mmproj-device", "CUDA5", "--mmproj-device", "none"], [0, 1])
    assert (pin, note) == ([0], "")
    assert "--device" not in cmd


def test_load_model_uses_the_argv_and_skips_an_unmappable_mask():
    import inspect

    src = inspect.getsource(llama_cpp.LlamaCppBackend.load_model)
    at = src.index("_widen_pin_ids_for_companion_devices(")
    window = src[at - 400 : at + 200]
    assert "_visibility_mask_is_unmappable()" in window
    assert 'env.get("LLAMA_ARG_DEVICE", "")' not in window
    assert "allowed_ids = gpu_ids or [i for i, _f in _detected_gpus] or None" in src[at : at + 400]
    assert "env = env" in src[at : at + 400]
    retry = src.index("_widen_pin_ids_for_companion_devices(", at + 1)
    assert "env = env" in src[retry : retry + 300]


def test_a_widened_explicit_pin_is_what_status_and_dedupe_see():
    import inspect

    src = inspect.getsource(llama_cpp.LlamaCppBackend.load_model)
    at = src.index("_widen_pin_ids_for_companion_devices(")
    window = src[at : at + 1100]
    assert "if gpu_ids:" in window
    assert "self._adopt_widened_pin(_pin_ids)" in window

    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    backend._is_diffusion = False
    backend._requested_gpu_ids, backend._gpu_ids = [0, 1], [0]
    backend._adopt_widened_pin([0, 1])
    assert backend._gpu_ids == [0, 1]
    assert backend.matches_gpu_ids([0, 1]) is True
    assert backend.matches_gpu_ids([0]) is False

    backend._gpu_ids = None
    backend._adopt_widened_pin([0, 1])
    assert backend._gpu_ids is None


def test_explicit_gpu_ids_never_widen_onto_an_unselected_card():
    cmd, pin, note = _widen([0], ["--mmproj-device", "CUDA1"], allowed_ids = [0])
    assert pin == [0]
    assert cmd == ["--mmproj-device", "CUDA1"]
    assert note == ""


def test_explicit_gpu_ids_widen_onto_a_selected_card_the_fit_left_out():
    cmd, pin, note = _widen([0], ["--mmproj-device", "CUDA1"], allowed_ids = [0, 1])
    assert pin == [0, 1]
    assert _value(cmd, "--mmproj-device") == "CUDA1"
    assert cmd[-2:] == ["--device", "CUDA0"]
    assert note


def test_an_explicit_pin_still_renumbers_a_companion_on_one_of_its_cards():
    cmd, pin, _ = _widen([2, 3], ["--mmproj-device", "CUDA3"], allowed_ids = [2, 3])
    assert pin == [2, 3]
    assert _value(cmd, "--mmproj-device") == "CUDA1"
    assert "--device" not in cmd


def test_an_arch_crash_retry_refits_the_companion_to_the_new_mask():
    cmd, first, _ = _widen([0], ["--mmproj-device", "CUDA1"])
    assert first == [0, 1] and cmd[-2:] == ["--device", "CUDA0"]
    del cmd[-2:]
    retry, note = llama_cpp._widen_pin_ids_for_companion_devices(cmd, [2], first)
    assert retry == [2, 1]
    assert _value(cmd, "--mmproj-device") == "CUDA1"
    assert _value(cmd, "--device") == "CUDA0"
    assert note


def test_the_arch_crash_retry_refits_companions_in_source():
    import inspect

    src = inspect.getsource(llama_cpp.LlamaCppBackend.load_model)
    retry = src.index("_arch_crash_retry_gpu_ids(")
    window = src[retry : retry + 12000]
    assert "_companion_fit_mask" in window
    assert "list(_companion_fit_mask)" in window
    assert "_refit_companion_devices_for_retry(" in window
    assert '",".join(str(i) for i in _retry_mask)' in window


# --- Every device name the child parses: env twins and overridden occurrences ---

_DEVICE_OPTION_NAMES = {
    "--device": "LLAMA_ARG_DEVICE",
    "-dev": "LLAMA_ARG_DEVICE",
    "--mmproj-device": "MTMD_BACKEND_DEVICE",
    "-mmdev": "MTMD_BACKEND_DEVICE",
    "--spec-draft-device": None,
    "-devd": None,
    "--device-draft": None,
}


def _unresolvable(cmd, env, mask_len):
    """Names llama.cpp rejects in a child with ``mask_len`` cards; "none" is skipped."""
    values = [env[name] for name in ("LLAMA_ARG_DEVICE", "MTMD_BACKEND_DEVICE") if name in env]
    for i, raw in enumerate(cmd):
        head, eq, inline = raw.partition("=")
        if head in _DEVICE_OPTION_NAMES:
            values.append(inline if eq else cmd[i + 1])
    bad = []
    for value in values:
        if value == "none":
            continue
        for name in value.split(","):
            match = llama_cpp._GPU_DEVICE_TOKEN_RE.match(name.strip())
            if not match or int(match.group(2)) >= mask_len:
                bad.append(name)
    return bad


def _widen_env(
    pin_ids,
    cmd,
    env,
    inherited = None,
    allowed_ids = None,
):
    cmd, env = list(cmd), dict(env)
    widened, note = llama_cpp._widen_pin_ids_for_companion_devices(
        cmd, pin_ids, inherited, allowed_ids = allowed_ids, env = env
    )
    return cmd, env, widened, note


_OVERRIDDEN_HIDDEN_CARD = [
    pytest.param(
        ["--mmproj-device", "none"], {"MTMD_BACKEND_DEVICE": "CUDA1"}, id = "env_mtmd-mmproj_none"
    ),
    pytest.param(["-mmdev", "none"], {"MTMD_BACKEND_DEVICE": "CUDA1"}, id = "env_mtmd-mmdev_none"),
    pytest.param(
        ["-mmdev=none"], {"MTMD_BACKEND_DEVICE": "ROCm1"}, id = "env_mtmd_rocm-mmdev_inline_none"
    ),
    pytest.param(
        ["--mmproj-device", "CUDA0"], {"MTMD_BACKEND_DEVICE": "CUDA1"}, id = "env_mtmd-mmproj_gpu"
    ),
    pytest.param(["--device", "CUDA0"], {"LLAMA_ARG_DEVICE": "CUDA1"}, id = "env_device-device"),
    pytest.param(["-dev", "CUDA0"], {"LLAMA_ARG_DEVICE": "CUDA1"}, id = "env_device-dev"),
    pytest.param(["--device", "CUDA1", "--device", "CUDA0"], {}, id = "device-device"),
    pytest.param(["-dev", "CUDA1", "--device=CUDA0"], {}, id = "dev-device_inline"),
    pytest.param(["--device=CUDA0,CUDA1", "-dev", "CUDA0"], {}, id = "device_list-dev"),
    pytest.param(["--device", "CUDA1", "--device", "none"], {}, id = "device-device_none"),
    pytest.param(["--mmproj-device", "CUDA1", "-mmdev", "none"], {}, id = "mmproj-mmdev_none"),
    pytest.param(["--spec-draft-device", "CUDA1", "-devd", "none"], {}, id = "draft-devd_none"),
    pytest.param(
        ["--device-draft", "CUDA1", "--spec-draft-device", "none"], {}, id = "device_draft-draft_none"
    ),
]


@pytest.mark.parametrize(("argv", "env"), _OVERRIDDEN_HIDDEN_CARD)
def test_every_parsed_device_name_stays_resolvable_under_the_pin(argv, env):
    cmd, child_env, pin, note = _widen_env([0], argv, env, inherited = [0, 1])
    assert pin == [0], "an overridden value never widens the mask"
    assert "cleared" in note
    assert _unresolvable(cmd, child_env, len(pin)) == []
    assert llama_cpp._extra_args_main_device(cmd) in (None, "CUDA0", "none", "ROCm0") or (
        child_env.get("LLAMA_ARG_DEVICE") is not None
    )
    final_main = llama_cpp._extra_args_main_device(cmd)
    if final_main is None:
        final_main = child_env.get("LLAMA_ARG_DEVICE")
    assert final_main in (None, "CUDA0", "ROCm0", "none")


@pytest.mark.parametrize(("argv", "env"), _OVERRIDDEN_HIDDEN_CARD)
def test_the_arch_crash_retry_refits_every_parsed_device_name(argv, env):
    # Respawn on GPU 2 after GPU 0 crashed: each name must resolve again without widening.
    cmd, child_env, first, _ = _widen_env([0], argv, env, inherited = [0, 1, 2])
    assert first == [0]
    retry, _ = llama_cpp._widen_pin_ids_for_companion_devices(cmd, [2], first, env = child_env)
    assert retry[0] == 2 and 1 not in retry, "nothing still parsed needs GPU 1"
    assert _unresolvable(cmd, child_env, len(retry)) == []


def test_an_inherited_final_main_device_keeps_control_and_the_companion_card_widens():
    # The projector card still widens the mask; no --device is appended over the env twin.
    cmd, env, pin, note = _widen_env(
        [0], ["--mmproj-device", "CUDA1"], {"LLAMA_ARG_DEVICE": "CUDA0"}
    )
    assert pin == [0, 1] and note
    assert "--device" not in cmd
    assert env["LLAMA_ARG_DEVICE"] == "CUDA0"
    assert _unresolvable(cmd, env, len(pin)) == []


def test_an_inherited_main_device_past_the_pin_is_not_moved():
    cmd, env, pin, note = _widen_env(
        [0], ["--mmproj-device", "CUDA2"], {"LLAMA_ARG_DEVICE": "CUDA1"}
    )
    assert (pin, note) == ([0], "")
    assert cmd == ["--mmproj-device", "CUDA2"] and env == {"LLAMA_ARG_DEVICE": "CUDA1"}


def test_an_inherited_projector_device_is_renumbered_in_the_env():
    cmd, env, pin, _ = _widen_env(
        [1], ["--mmproj-device", "none"], {"MTMD_BACKEND_DEVICE": "CUDA1"}
    )
    assert pin == [1]
    assert env["MTMD_BACKEND_DEVICE"] == "CUDA0", "physical 1 is the child's CUDA0"
    assert "--device" not in cmd


@pytest.mark.parametrize(
    ("argv", "env"),
    [
        pytest.param(
            ["--mmproj-device", "none"], {"MTMD_BACKEND_DEVICE": "CUDA1"}, id = "env_mtmd-mmproj_none"
        ),
        pytest.param(
            ["--mmproj-device", "CUDA0"], {"MTMD_BACKEND_DEVICE": "CUDA1"}, id = "env_mtmd-mmproj_gpu"
        ),
        pytest.param(["--mmproj-device", "CUDA1", "-mmdev", "none"], {}, id = "mmproj-mmdev_none"),
        pytest.param(["-mmdev=CUDA1", "-mmdev", "CUDA0"], {}, id = "mmdev_inline-mmdev_gpu"),
        pytest.param(
            ["--spec-draft-device", "CUDA0,CUDA1", "-devd", "none"], {}, id = "draft_list-devd_none"
        ),
    ],
)
def test_explicit_gpu_ids_clear_an_overridden_name_they_exclude(argv, env):
    # gpu_ids [0]: an overridden value naming excluded GPU 1 is cleared, not left to fail.
    cmd, child_env, pin, note = _widen_env([0], argv, env, inherited = [0, 1], allowed_ids = [0])
    assert pin == [0]
    assert note
    assert _unresolvable(cmd, child_env, 1) == []
    assert cmd[-2:] == argv[-2:] or cmd[-1] == argv[-1], "the value that places is untouched"


def test_explicit_gpu_ids_leave_a_final_excluded_name_alone():
    cmd, env, pin, note = _widen_env([0], ["-mmdev", "none"], {}, allowed_ids = [0])
    assert (pin, note, cmd) == ([0], "", ["-mmdev", "none"])
    cmd, env, pin, note = _widen_env([0], [], {"MTMD_BACKEND_DEVICE": "CUDA1"}, [0, 1], [0])
    assert (pin, note, env) == ([0], "", {"MTMD_BACKEND_DEVICE": "CUDA1"})


@pytest.mark.parametrize(
    ("argv", "env", "mmproj", "main_or_draft"),
    [
        ([], {"MTMD_BACKEND_DEVICE": "CUDA0"}, True, False),
        (["--mmproj-device", "none"], {"MTMD_BACKEND_DEVICE": "CUDA0"}, True, False),
        (["-mmdev", "CUDA0", "--mmproj-device", "none"], {}, True, False),
        ([], {"LLAMA_ARG_DEVICE": "CUDA0"}, False, True),
        (["--device", "none"], {"LLAMA_ARG_DEVICE": "CUDA0"}, False, True),
        (["-dev", "CUDA0", "--device", "none"], {}, False, True),
        (["--device-draft", "CUDA0", "-devd", "none"], {}, False, True),
        (["--device", "none", "-mmdev", "none", "-devd", "none"], {}, False, False),
        ([], {"MTMD_BACKEND_DEVICE": "none", "LLAMA_ARG_DEVICE": "none"}, False, False),
    ],
)
def test_the_zero_offload_mask_reads_every_parsed_device_name(argv, env, mmproj, main_or_draft):
    cmd = ["llama-server", "-m", "model.gguf", "--gpu-layers", "0", *argv]
    backend = llama_cpp.LlamaCppBackend
    assert backend._cmd_names_mmproj_device(cmd, env) is mmproj
    assert backend._cmd_has_gpu_device_pin(cmd, env) is main_or_draft
    assert backend._zero_offload_keeps_gpu_visible(cmd, env) is (mmproj or main_or_draft)


def test_device_list_sites_follow_the_parsers_order():
    sites = llama_cpp._device_list_sites(
        ["-mmdev", "CUDA1", "--device=CUDA0", "-devd", "none", "--mmproj-device", "none", "-dev"],
        {"MTMD_BACKEND_DEVICE": "CUDA2", "LLAMA_ARG_DEVICE": "CUDA3"},
    )
    assert [(s.group, s.env_name, s.value, s.final) for s in sites] == [
        ("main", "LLAMA_ARG_DEVICE", "CUDA3", False),
        ("mmproj", "MTMD_BACKEND_DEVICE", "CUDA2", False),
        ("mmproj", None, "CUDA1", False),
        ("main", None, "CUDA0", False),
        ("draft", None, "none", True),
        ("mmproj", None, "none", True),
        ("main", None, "", True),
    ]
    for flag, twin in _DEVICE_OPTION_NAMES.items():
        (site,) = llama_cpp._device_list_sites([flag, "CUDA0"])
        assert site.value == "CUDA0"
        owner = next(o for o in llama_cpp._DEVICE_LIST_OPTIONS if flag in o[1])
        assert owner[2] == twin


# Overridden values parse against the child's numbering: CUDA0 is already the pinned card.

_OVERRIDDEN_MAIN_ON_THE_PIN = [
    pytest.param(["--device", "CUDA0"], {"LLAMA_ARG_DEVICE": "CUDA0"}, id = "env_device-device"),
    pytest.param(["--device", "CUDA0", "--device", "CUDA0"], {}, id = "device-device"),
    pytest.param(["-dev", "CUDA0", "--device=CUDA0"], {}, id = "dev-device_inline"),
    pytest.param(["-dev", "ROCm0"], {"LLAMA_ARG_DEVICE": "ROCm0"}, id = "env_rocm-dev"),
]


@pytest.mark.parametrize(("argv", "env"), _OVERRIDDEN_MAIN_ON_THE_PIN)
def test_an_overridden_main_device_on_the_pin_does_not_widen(argv, env):
    for inherited in (None, [0, 1]):
        cmd, child_env, pin, note = _widen_env([1], argv, env, inherited = inherited)
        assert (pin, note) == ([1], ""), "CUDA0 is the child's GPU 1 already"
        assert cmd == argv and child_env == env
        assert _unresolvable(cmd, child_env, len(pin)) == []


@pytest.mark.parametrize(("argv", "env"), _OVERRIDDEN_MAIN_ON_THE_PIN)
def test_an_overridden_main_device_on_the_pin_survives_explicit_gpu_ids(argv, env):
    cmd, child_env, pin, note = _widen_env([1], argv, env, inherited = [0, 1], allowed_ids = [1])
    assert (pin, note) == ([1], "")
    assert cmd == argv and child_env == env


@pytest.mark.parametrize(("argv", "env"), _OVERRIDDEN_MAIN_ON_THE_PIN)
def test_the_arch_crash_retry_does_not_widen_back_onto_the_crashed_card(argv, env):
    cmd, child_env, pin, note = _widen_env([2], argv, env, inherited = [0])
    assert (pin, note) == ([2], "")
    assert cmd == argv and child_env == env


def test_an_overridden_main_device_past_the_pin_is_cleared():
    cmd, env, pin, note = _widen_env(
        [1], ["--device", "CUDA0"], {"LLAMA_ARG_DEVICE": "CUDA1,CUDA0"}, inherited = [0, 1, 2]
    )
    assert pin == [1], "parent CUDA1 is physical 1, already pinned"
    assert env["LLAMA_ARG_DEVICE"] == "CUDA0,CUDA0"
    cmd, env, pin, note = _widen_env([0], ["--device", "CUDA2", "--device", "CUDA0"], {}, [0, 1, 2])
    assert pin == [0] and "cleared" in note
    assert cmd == ["--device", "none", "--device", "CUDA0"]


def test_the_arch_gate_survivor_mask_renumbers_companion_names():
    # The survivor mask makes physical 1 the child's ROCm0, so the projector follows it.
    flags = ["--no-mmproj-offload", "--mmproj-device", "ROCm1"]
    cmd, pin, note = _widen([1], flags, inherited = [0, 1], allowed_ids = [1])
    assert pin == [1] and note
    assert cmd == ["--no-mmproj-offload", "--mmproj-device", "ROCm0"]
    flags = ["--mmproj-device", "ROCm0"]
    cmd, pin, note = _widen([1], flags, inherited = [0, 1], allowed_ids = [1])
    assert (pin, note, cmd) == ([1], "", flags)


def test_load_model_fits_device_names_to_the_arch_gate_survivor_mask():
    import inspect

    src = inspect.getsource(llama_cpp.LlamaCppBackend.load_model)
    emit = src.index('",".join(str(i) for i in _survivors), prefer_rocr = True')
    window = src[emit - 900 : emit]
    assert "_widen_pin_ids_for_companion_devices(" in window
    assert "allowed_ids = _survivors" in window
    assert "_visibility_mask_is_unmappable()" in window


@pytest.mark.parametrize(
    ("argv", "env"),
    [
        pytest.param(["-ot", r"blk\.1\..*=CUDA1"], {}, id = "ot"),
        pytest.param(["--override-tensor=exps=CUDA1,norm=CPU"], {}, id = "ot_inline_list"),
        pytest.param(["-otd", ".*=CUDA1"], {}, id = "otd"),
        pytest.param([], {"LLAMA_ARG_OVERRIDE_TENSOR": ".*=CUDA1"}, id = "env"),
    ],
)
def test_a_tensor_override_buffer_off_the_pin_widens_the_mask(argv, env):
    # A hidden CUDA1 throws "unknown buffer type", so each override here widens the mask.
    cmd, child_env, pin, note = _widen_env([0], argv, env, inherited = [0, 1])
    assert pin == [0, 1] and note
    assert _value(cmd, "--device") == "CUDA0", "the main model stays on the pinned card"
    values = [child_env.get("LLAMA_ARG_OVERRIDE_TENSOR", "")] + [
        a.partition("=")[2] if a.startswith("--override-tensor=") else a for a in cmd
    ]
    assert any("=CUDA1" in v for v in values)
    assert not any("=CUDA2" in v for v in values)


def test_a_tensor_override_buffer_is_renumbered_to_the_pin():
    cmd, pin, note = _widen([1], ["-ot", "exps=CUDA1,attn=CPU"], inherited = [0, 1])
    assert pin == [1] and note
    assert cmd == ["-ot", "exps=CUDA0,attn=CPU"]


def test_tensor_override_buffers_that_are_not_cards_are_left_alone():
    flags = ["-ot", "exps=CPU,x=CUDA_Host,y=CUDA0_Split"]
    cmd, pin, note = _widen([1], flags, inherited = [0, 1])
    assert (pin, note, cmd) == ([1], "", flags)


def test_load_model_records_the_fit_mask_even_when_nothing_changed():
    import inspect

    src = inspect.getsource(llama_cpp.LlamaCppBackend.load_model)
    at = src.index("_pin_ids, _companion_widen = _widen_pin_ids_for_companion_devices(")
    window = src[at : at + 900]
    rec = window.index("_companion_fit_mask = list(_pin_ids)")
    assert rec < window.index("if _companion_widen:"), "recorded before the changed-only branch"


@pytest.mark.parametrize(("value", "want"), [("3", 3), ("2 tokens", 2), ("32.0", 32), ("x", None)])
def test_the_argv_draft_depth_is_read_like_stoi(value, want):
    assert llama_cpp._extra_args_spec_draft_n_max(["--spec-draft-n-max", value]) == want


def _retry_refit(
    cmd,
    remaining,
    crashed_mask,
    env = None,
):
    cmd, env = list(cmd), dict(env or {})
    mask, note = llama_cpp._refit_companion_devices_for_retry(
        cmd, list(remaining), list(crashed_mask), env = env
    )
    return cmd, env, mask, note


@pytest.mark.parametrize(
    ("argv", "env"),
    [
        pytest.param(["--mmproj-device", "CUDA0"], {}, id = "mmproj"),
        pytest.param(["--spec-draft-device", "CUDA0"], {}, id = "draft"),
        pytest.param(["-ot", "exps=CUDA0"], {}, id = "tensor"),
        pytest.param([], {"MTMD_BACKEND_DEVICE": "CUDA0"}, id = "env"),
    ],
)
def test_the_arch_crash_retry_never_exposes_the_failed_card(argv, env):
    cmd, child_env, first, _ = _widen_env([0], argv, env, inherited = [0, 1])
    assert first == [0]
    cmd, child_env, retry, _ = _retry_refit(cmd, [1], first, child_env)
    assert retry == [1], "the failed GPU 0 stays hidden"
    assert _unresolvable(cmd, child_env, len(retry)) == []


def test_the_arch_crash_retry_maps_a_higher_failed_index_onto_a_survivor():
    cmd, env, retry, _ = _retry_refit(["--mmproj-device", "CUDA1"], [0], [0, 1])
    assert retry == [0]
    assert cmd == ["--mmproj-device", "CUDA0"]


def test_the_arch_crash_retry_keeps_a_healthy_companion_card():
    cmd, env, retry, _ = _retry_refit(["--spec-draft-device", "CUDA2"], [1, 2], [0, 1, 2])
    assert retry == [1, 2]
    assert cmd == ["--spec-draft-device", "CUDA1"]


def test_load_model_limits_the_retry_refit_to_the_survivors():
    import inspect

    src = inspect.getsource(llama_cpp.LlamaCppBackend.load_model)
    at = src.index("_retry_mask, _refit = ")
    assert "_refit_companion_devices_for_retry(" in src[at : at + 200]


def test_the_unrestricted_refit_would_expose_the_failed_card():
    cmd = ["--mmproj-device", "CUDA0"]
    mask, _ = llama_cpp._widen_pin_ids_for_companion_devices(list(cmd), [1], [0])
    assert mask == [1, 0]
    assert _retry_refit(cmd, [1], [0])[2] == [1]


@pytest.mark.parametrize(
    ("argv", "env", "pin", "want_cmd", "want_env"),
    [
        pytest.param(
            ["--mmproj-device", "CUDA1", "--no-mmproj-offload"],
            {},
            [0],
            ["--mmproj-device", "none", "--no-mmproj-offload"],
            {},
            id = "off_pin_cleared",
        ),
        pytest.param(
            ["--no-mmproj-offload"],
            {"MTMD_BACKEND_DEVICE": "CUDA1"},
            [0],
            ["--no-mmproj-offload"],
            {},
            id = "env_twin_dropped",
        ),
        pytest.param(
            ["--mmproj-device", "CUDA0", "--no-mmproj-offload"],
            {},
            [1],
            ["--mmproj-device", "CUDA0", "--no-mmproj-offload"],
            {},
            id = "on_pin_kept",
        ),
    ],
)
def test_a_host_projector_never_widens_the_pin(argv, env, pin, want_cmd, want_env):
    # The final --no-mmproj-offload keeps the projector in host RAM: its names place nothing.
    cmd, child_env, mask, _ = _widen_env(pin, argv, env, inherited = [0, 1])
    assert mask == pin
    assert (cmd, child_env) == (want_cmd, want_env)


def test_a_gpu_projector_after_no_offload_still_widens():
    # --mmproj-offload last: the named device places again.
    cmd, mask, note = _widen(
        [0], ["--no-mmproj-offload", "--mmproj-device", "CUDA1"], inherited = [0, 1]
    )
    assert mask == [0, 1] and note


@pytest.mark.parametrize("argv", [["-ot", "exps=ROCm0"], ["--mmproj-device", "ROCm0"]])
def test_auto_widening_never_reaches_an_arch_excluded_card(argv):
    # Survivors cap the widening: a name on arch-excluded GPU 0 never re-exposes it.
    cmd, pin, note = _widen([1], argv, inherited = [0, 1], allowed_ids = [1])
    assert pin == [1]
    assert cmd == argv


@pytest.mark.parametrize(
    "argv",
    [["-ot", ".*=CUDA0"], ["-ot", ".*=CUDA0", "--device", "CUDA0"], ["-otd", "exps=CUDA0"]],
)
def test_a_tensor_override_on_the_pin_keeps_the_child_numbering(argv):
    cmd, pin, note = _widen([1], argv, inherited = [0, 1])
    assert (pin, note, cmd) == ([1], "", argv)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--spec-draft-device", "CUDA0", "-ot", "ffn.*=CUDA1"], id = "ot"),
        pytest.param(["-ot", "ffn.*=CUDA1", "--spec-draft-device", "CUDA0"], id = "ot_first"),
        pytest.param(["--spec-draft-device", "ROCm0", "-otd", "ffn.*=ROCm1"], id = "otd_rocm"),
        pytest.param(
            ["--mmproj-offload", "--mmproj-device", "CUDA0", "-ot", "ffn.*=CUDA1"], id = "mmproj"
        ),
    ],
)
def test_a_tensor_override_on_a_companion_card_keeps_the_widened_numbering(argv):
    # Companions widen the child to [1, 0]: the override's CUDA1 must stay on physical GPU 0.
    cmd, pin, note = _widen([1], argv, inherited = [0, 1])
    assert pin == [1, 0] and note
    buffers = [a.rpartition("=")[2] for a in cmd if "=" in a]
    assert [pin[int(b[-1])] for b in buffers] == [0]


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(
            ["-ot", "a=CUDA3", "-ot", "b=CUDA1", "--spec-draft-device", "CUDA0"], id = "split"
        ),
        pytest.param(["-ot", "a=CUDA3,b=CUDA1", "--spec-draft-device", "CUDA0"], id = "one_list"),
        pytest.param(
            ["--spec-draft-device", "CUDA0", "-ot", "b=CUDA1", "-ot", "a=CUDA3"], id = "draft_first"
        ),
    ],
)
def test_a_companion_numbered_override_survives_an_excluded_inherited_card(argv):
    # With GPU 1 arch-excluded, b=CUDA1 names physical GPU 0 however its -ot is split.
    cmd, pin, note = _widen([2], argv, inherited = [0, 1, 2, 3], allowed_ids = [0, 2, 3])
    placed = {}
    for a in cmd:
        for t in a.split(","):
            if "=" in t:
                placed[t.partition("=")[0]] = pin[int(t.rpartition("=")[2][-1])]
    assert placed == {"a": 3, "b": 0}
    assert pin[int(_value(cmd, "--spec-draft-device")[-1])] == 0


@pytest.mark.parametrize(
    "offload", [[], ["--no-mmproj-offload"]], ids = ["gpu_projector", "host_projector"]
)
def test_a_host_projector_keeps_the_tensor_numbering_a_gpu_one_gives(offload):
    # --no-mmproj-offload moves only the projector; the override's CUDA1 still names GPU 0.
    argv = ["--mmproj-device", "CUDA0", *offload, "-ot", ".*=CUDA1"]
    cmd, pin, note = _widen([1], argv, inherited = [0, 1])
    buffer = next(a for a in cmd if a.startswith(".*="))
    assert pin[int(buffer[-1])] == 0
    assert pin[int(_value(cmd, "--device")[-1])] == 1


def test_a_host_projector_alone_still_never_widens_the_pin():
    flags = ["--mmproj-device", "CUDA0", "--no-mmproj-offload", "-ot", ".*=CPU"]
    cmd, pin, note = _widen([1], flags, inherited = [0, 1])
    assert pin == [1] and cmd == flags
