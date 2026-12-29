# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF image model's own sd.cpp arguments, typed on the Images page."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from core.inference.sd_cpp_args import (
    MAX_USER_ARG_TOKENS,
    MAX_USER_ARGS_BYTES,
    SdCppGenParams,
    SdCppModelFiles,
    build_sd_cpp_command,
    build_sd_cpp_server_command,
    validate_user_sd_cpp_args,
    with_user_sd_cpp_args,
)

# The issue's own example for FLUX.2 Klein 4B on an Intel Iris Xe.
IRIS_XE = (
    "--backend",
    "diffusion=vulkan0,te=cpu,vae=cpu",
    "--params-backend",
    "diffusion=vulkan0,te=cpu,vae=cpu",
    "--max-vram",
    "vulkan0=4",
)
FILES = SdCppModelFiles(diffusion_model = "/m/flux-2-klein-4b-Q4_K_M.gguf", vae = "/m/ae.safetensors")


def _values(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i, token in enumerate(cmd[:-1]) if token == flag]


def test_the_issue_example_and_plain_runtime_flags_pass_as_given():
    assert validate_user_sd_cpp_args(IRIS_XE) == IRIS_XE
    given = ["--backend", "cpu", "--threads", "8", "--offload-to-cpu", "--max-vram", "-2", "-v"]
    assert validate_user_sd_cpp_args(given) == tuple(given)
    assert validate_user_sd_cpp_args(None) == ()
    assert validate_user_sd_cpp_args([]) == ()


@pytest.mark.parametrize(
    "args, says",
    [
        (["--diffusion-model", "/x.gguf"], "set by Unsloth Studio"),
        (["-m", "/x.gguf"], "set by Unsloth Studio"),
        (["--lora-model-dir", "/tmp"], "set by Unsloth Studio"),
        (["--listen-ip", "0.0.0.0"], "set by Unsloth Studio"),
        (["--listen-port", "80"], "set by Unsloth Studio"),
        (["--rpc-servers", "10.0.0.2:50052"], "set by Unsloth Studio"),
        (["--log-level", "error"], "set by Unsloth Studio"),
        (["-o", "/x.png"], "set by Unsloth Studio"),
        (["--steps", "4"], "set for each picture"),
        (["--seed", "1"], "set for each picture"),
        (["-W", "512"], "set for each picture"),
        (["--help"], "print and exit"),
        (["--list-devices"], "print and exit"),
        (["--backend=cpu"], "as two arguments"),
        (["cpu"], "must start with a flag"),
        (["--threads", "4\n--vae"], "control characters"),
        (["--threads", " "], "empty"),
        (["--threads", 4], "must be text"),
    ],
)
def test_flags_studio_owns_and_malformed_tokens_are_refused(args, says):
    with pytest.raises(ValueError, match = says):
        validate_user_sd_cpp_args(args)


def test_the_size_limits_hold():
    validate_user_sd_cpp_args(["--threads", "1"] * (MAX_USER_ARG_TOKENS // 2))
    with pytest.raises(ValueError, match = "too many"):
        validate_user_sd_cpp_args(["--threads", "1"] * (MAX_USER_ARG_TOKENS // 2 + 1))
    with pytest.raises(ValueError, match = "too long"):
        validate_user_sd_cpp_args(["--tensor-type-rules", "a" * MAX_USER_ARGS_BYTES])


def test_a_user_flag_replaces_studios_copy_with_its_value():
    studio = [
        "sd-server",
        "--diffusion-model",
        "/m/x.gguf",
        "--backend",
        "cuda0",
        "--offload-to-cpu",
        "--max-vram",
        "-2",
        "--threads",
        "12",
        "-v",
        "--max-vram",
        "5.5",
    ]
    merged = with_user_sd_cpp_args(studio, ["--backend", "diffusion=cpu", "--max-vram", "cuda0=3"])
    assert merged == [
        "sd-server",
        "--diffusion-model",
        "/m/x.gguf",
        "--offload-to-cpu",
        "--threads",
        "12",
        "-v",
        "--backend",
        "diffusion=cpu",
        "--max-vram",
        "cuda0=3",
    ]
    # A boolean flag the user repeats goes too, and the value after it stays.
    assert with_user_sd_cpp_args(
        ["sd", "--offload-to-cpu", "--threads", "4"], ["--offload-to-cpu"]
    ) == [
        "sd",
        "--threads",
        "4",
        "--offload-to-cpu",
    ]
    assert with_user_sd_cpp_args(studio, ()) == studio


def test_the_server_command_ends_with_the_users_placement_only():
    cmd = build_sd_cpp_server_command(
        "sd-server",
        FILES,
        host = "127.0.0.1",
        port = 4321,
        offload = ["--backend", "cuda0", "--offload-to-cpu"],
        threads = 6,
        extra_args = ["--max-vram", "3"],
        user_args = IRIS_XE,
    )
    assert cmd[-len(IRIS_XE) :] == list(IRIS_XE)
    # sd.cpp joins repeated --backend values with commas, so Studio's copy must not stay.
    assert _values(cmd, "--backend") == ["diffusion=vulkan0,te=cpu,vae=cpu"]
    assert _values(cmd, "--params-backend") == ["diffusion=vulkan0,te=cpu,vae=cpu"]
    assert _values(cmd, "--max-vram") == ["vulkan0=4"]
    assert _values(cmd, "--diffusion-model") == [FILES.diffusion_model]
    assert _values(cmd, "--listen-port") == ["4321"]
    assert "--offload-to-cpu" in cmd and _values(cmd, "--threads") == ["6"]


def test_without_user_args_the_server_command_is_unchanged():
    kwargs = dict(
        host = "127.0.0.1",
        port = 4321,
        offload = ["--backend", "cuda0", "--offload-to-cpu"],
        threads = 6,
        extra_args = ["--max-vram", "3"],
    )
    assert build_sd_cpp_server_command("sd-server", FILES, **kwargs) == build_sd_cpp_server_command(
        "sd-server", FILES, **kwargs, user_args = ()
    )


def test_the_sd_cli_command_takes_them_last_too():
    cmd = build_sd_cpp_command(
        "sd-cli",
        FILES,
        SdCppGenParams(prompt = "a fox", width = 512, height = 512, steps = 4, seed = 7),
        output_path = "/o/x.png",
        offload = ["--backend", "cuda0"],
        threads = 6,
        user_args = ["--backend", "cpu", "--threads", "2"],
    )
    assert cmd[-4:] == ["--backend", "cpu", "--threads", "2"]
    assert _values(cmd, "--backend") == ["cpu"]
    assert _values(cmd, "--threads") == ["2"]
    assert _values(cmd, "--output") == ["/o/x.png"]
    assert _values(cmd, "--steps") == ["4"]


def test_the_load_request_validates_them():
    from models.inference import DiffusionLoadRequest

    request = DiffusionLoadRequest(
        model_path = "unsloth/FLUX.2-klein-4B-GGUF", sd_cpp_args = list(IRIS_XE)
    )
    assert request.sd_cpp_args == list(IRIS_XE)
    assert DiffusionLoadRequest(model_path = "x/y", sd_cpp_args = []).sd_cpp_args is None
    with pytest.raises(ValidationError, match = "set by Unsloth Studio"):
        DiffusionLoadRequest(model_path = "x/y", sd_cpp_args = ["--listen-ip", "0.0.0.0"])


def test_other_arguments_load_again_instead_of_reusing_the_resident_model():
    from core.inference.same_media_load import _NOT_COMPARED
    from models.inference import DiffusionLoadRequest

    assert "sd_cpp_args" not in _NOT_COMPARED
    plain = DiffusionLoadRequest(model_path = "x/y", gguf_filename = "m.gguf")
    custom = plain.model_copy(update = {"sd_cpp_args": ["--backend", "cpu"]})
    assert plain.model_dump_json(exclude_none = True) != custom.model_dump_json(exclude_none = True)


def test_the_native_engine_refuses_bad_args_before_its_load_starts():
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend

    backend = SdCppDiffusionBackend(engine = None)
    with pytest.raises(ValueError, match = "set by Unsloth Studio"):
        backend.begin_load(
            "unsloth/FLUX.2-klein-4B-GGUF",
            gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf",
            sd_cpp_args = ["--listen-port", "80"],
        )
    assert backend._loading is None


def test_every_server_start_of_a_load_gets_them():
    """The first start and each restart (lost device, card full, stopped render) start the same way."""
    from core.inference import sd_cpp_backend as module

    state_fields = {f for f in module._SdState.__dataclass_fields__}
    assert "user_args" in state_fields
    assert module._SdState.__dataclass_fields__["user_args"].default == ()
    replacement = inspect.getsource(module.SdCppDiffusionBackend._start_replacement)
    # Passed only when set, so a model without its own args starts exactly as before.
    passed = '**({"user_args": state.user_args} if state.user_args else {})'
    assert passed in replacement
    load = inspect.getsource(module.SdCppDiffusionBackend._run_load)
    assert '**({"user_args": user_args} if user_args else {})' in load
    assert "user_args = user_args," in load
    whole = inspect.getsource(module.SdCppDiffusionBackend)
    # The restart above and the one-shot sd-cli fallback.
    assert whole.count(passed) == 2
    # Replicas on other cards would ignore the user's placement.
    assert "if user_args:" in load


def test_the_other_engines_accept_and_ignore_them():
    from core.inference.mlx_diffusion_backend import MlxDiffusionBackend
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend

    assert "sd_cpp_args" in inspect.signature(SdCppDiffusionBackend.begin_load).parameters
    assert "sd_cpp_args" in inspect.signature(MlxDiffusionBackend.begin_load).parameters
    import routes.inference as route_module

    source = inspect.getsource(route_module.load_diffusion_model_gated)
    assert "if request.sd_cpp_args and activated == ENGINE_SD_CPP" in source
