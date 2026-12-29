# SPDX-License-Identifier: AGPL-3.0-only
"""The isolated managed test gate must not create production authority."""

import pytest
from pathlib import Path
from types import SimpleNamespace

from test_prismml_candidate_review import _candidate
from utils import llama_runtime_profiles as profiles
from utils.prebuilt import runtime_install


@pytest.fixture
def gate(tmp_path, monkeypatch):
    from utils.prebuilt import prismml_managed_isolated as q

    # Only the gate's platform reference is synthetic, never process-wide sys.
    monkeypatch.setattr(q, "sys", SimpleNamespace(platform = "win32"))
    root = tmp_path / "isolated"
    app = tmp_path / "checkout" / "studio"
    (root / "studio").mkdir(parents = True)
    (root / "llama.cpp").mkdir()
    app.mkdir(parents = True)
    monkeypatch.setattr(q, "ROOT", root)
    monkeypatch.setattr(q, "CODE_ROOT", app)
    source = app / "backend" / "utils" / "prebuilt" / "prismml_managed_isolated.py"
    source.parent.mkdir(parents = True)
    source.touch()
    monkeypatch.setattr(q, "__file__", str(source))
    monkeypatch.setattr(q, "_ARMED", False)
    monkeypatch.setattr(
        q,
        "probe_candidate_host",
        lambda: q.HostCandidate(0x1002, 0x747E, "gfx1101", "32.0.32031.5009", "2.0.416"),
    )
    monkeypatch.setenv(q.OPT_IN_ENV, q.OPT_IN_VALUE)
    monkeypatch.setenv("UNSLOTH_HOME", str(root))
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(root / "studio"))
    monkeypatch.setenv("UNSLOTH_STUDIO_APP", str(app))
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_PATH", str(root / "llama.cpp"))
    return q


def arm(q, **changes):
    args = dict(
        host = "127.0.0.1",
        port = 8917,
        cloudflare = False,
        secure = False,
        enable_tools = False,
        api_only = False,
        parallel = 1,
    )
    q.arm_if_requested(**{**args, **changes})


@pytest.mark.parametrize(
    "shape",
    [
        {"host": "0.0.0.0"},
        {"port": 8916},
        {"cloudflare": True},
        {"secure": True},
        {"enable_tools": True},
        {"parallel": 2},
        {"api_only": True},
    ],
)
def test_managed_fixture_cannot_arm_other_server(gate, shape):
    with pytest.raises(RuntimeError, match = "isolated"):
        arm(gate, **shape)
    assert not gate.active()


def test_opt_in_and_exact_host_required(gate, monkeypatch):
    monkeypatch.delenv(gate.OPT_IN_ENV)
    arm(gate)
    assert not gate.active()
    monkeypatch.setenv(gate.OPT_IN_ENV, gate.OPT_IN_VALUE)
    monkeypatch.setattr(gate, "probe_candidate_host", lambda: None)
    with pytest.raises(RuntimeError, match = "isolated"):
        arm(gate)
    assert not gate.active()


def test_managed_fixture_requires_fresh_single_device_proof(gate, monkeypatch):
    arm(gate)
    assert gate.active()
    _, release = _candidate()
    observed = profiles.ProbeEvidence(
        "ready", 12220, 1, (("Vulkan0", "AMD Radeon RX 7800 XT (16368 MiB, 15404 MiB free)"),)
    )
    runtime_install._require_managed_device_evidence(release, observed)
    for rows in (
        (),
        (("Vulkan1", "AMD Radeon RX 7800 XT"),),
        (("ROCm0", "AMD Radeon RX 7800 XT"),),
        (("Vulkan0", "AMD Radeon RX 7800 XT"), ("Vulkan1", "another card")),
    ):
        with pytest.raises(RuntimeError):
            runtime_install._require_managed_device_evidence(
                release, profiles.ProbeEvidence("ready", 12220, len(rows), rows)
            )
    monkeypatch.setattr(gate, "probe_candidate_host", lambda: None)
    with pytest.raises(RuntimeError):
        runtime_install._require_managed_device_evidence(release, observed)


def test_native_version_probe_must_match_exact_package(gate):
    arm(gate)
    gate.require_version("version: 0.7.0-dev (build 12220, commit 41c86f7d6)", 12220)
    for text, build in (
        ("version: 0.7.0-dev (build 12220, commit 000000000)", 12220),
        ("version: 0.7.0-dev (build 12397, commit 30256a2)", 12397),
    ):
        with pytest.raises(RuntimeError):
            gate.require_version(text, build)


def test_managed_launch_needs_separate_opt_in_exact_profile_and_model(gate, monkeypatch):
    arm(gate)
    assert not gate.launch_active()
    monkeypatch.setenv(gate.LAUNCH_OPT_IN_ENV, gate.OPT_IN_VALUE)
    assert gate.launch_active()
    model = gate.ROOT / "known.gguf"
    model.write_bytes(b"exact model")
    projector = gate.ROOT / "projector.gguf"
    projector.write_bytes(b"known projector")
    import hashlib

    monkeypatch.setattr(gate, "MODEL_FILE", model)
    monkeypatch.setattr(gate, "MODEL_SIZE", len(b"exact model"))
    monkeypatch.setattr(gate, "MODEL_SHA", hashlib.sha256(b"exact model").hexdigest())
    monkeypatch.setattr(gate, "PROJECTOR_FILE", projector)
    monkeypatch.setattr(gate, "PROJECTOR_SIZE", len(b"known projector"))
    monkeypatch.setattr(gate, "PROJECTOR_SHA", hashlib.sha256(b"known projector").hexdigest())
    key = SimpleNamespace(
        profile_id = "exact", canonical_root = str(gate.ROOT), relative_executable = "llama-server.exe"
    )
    (gate.ROOT / "llama-server.exe").write_bytes(b"test fixture, never executed")
    runtime = SimpleNamespace(
        key = SimpleNamespace(approved_key = key), executable = str(gate.ROOT / "llama-server.exe")
    )
    monkeypatch.setattr(gate, "require_profile", lambda id: key if id == "exact" else gate._fail())
    intent = SimpleNamespace(
        gguf_path = str(model),
        mmproj_path = None,
        n_ctx = 2048,
        n_parallel = 1,
        gpu_layers = 25,
        gpu_ids = (0,),
        expected_gpu_index_kind = "vulkan",
        gpu_ids_are_vulkan_ordinals = True,
        tensor_split = None,
        extra_args = None,
        speculative_type = "off",
    )
    gate.require_launch(runtime, intent)
    gate.require_launch(runtime, SimpleNamespace(**{**vars(intent), "mmproj_path": str(projector)}))
    for changes in (
        {"n_ctx": 4096},
        {"n_parallel": 2},
        {"gpu_layers": 0},
        {"gpu_ids": (1,)},
        {"expected_gpu_index_kind": "physical"},
        {"speculative_type": "mtp"},
        {"extra_args": ("--device", "none")},
        {"gguf_path": str(projector)},
        {"mmproj_path": str(model)},
        {"cpu_fallback": True},
    ):
        with pytest.raises(RuntimeError):
            gate.require_launch(runtime, SimpleNamespace(**{**vars(intent), **changes}))
    model.write_bytes(b"changed data")
    with pytest.raises(RuntimeError):
        gate.require_launch(runtime, intent)
    monkeypatch.delenv(gate.LAUNCH_OPT_IN_ENV)
    assert not gate.launch_active()
    with pytest.raises(RuntimeError):
        gate.require_launch(runtime, intent)


def test_other_executing_source_cannot_arm_with_correct_config(gate, monkeypatch, tmp_path):
    arm(gate)
    assert gate.active()
    other = (
        tmp_path
        / "alternate"
        / "studio"
        / "backend"
        / "utils"
        / "prebuilt"
        / "prismml_managed_isolated.py"
    )
    other.parent.mkdir(parents = True)
    other.touch()
    monkeypatch.setattr(gate, "__file__", str(other))
    assert not gate.active()
    with pytest.raises(RuntimeError, match = "isolated"):
        arm(gate)


def test_final_spawn_projector_checks_placement_and_environment(gate, monkeypatch):
    import hashlib

    arm(gate)
    monkeypatch.setenv(gate.LAUNCH_OPT_IN_ENV, gate.OPT_IN_VALUE)
    projector = gate.ROOT / "mmproj-Q8_0.gguf"
    projector.write_bytes(b"exact Q8")
    smaller = gate.ROOT / "mmproj-Q4_K_M.gguf"
    smaller.write_bytes(b"smaller")
    monkeypatch.setattr(gate, "PROJECTOR_FILE", projector)
    monkeypatch.setattr(gate, "PROJECTOR_SIZE", len(b"exact Q8"))
    monkeypatch.setattr(gate, "PROJECTOR_SHA", hashlib.sha256(b"exact Q8").hexdigest())
    vision = SimpleNamespace(mmproj_path = str(projector), disable_vision = False)
    text = SimpleNamespace(mmproj_path = str(projector), disable_vision = True)
    argv = ["llama-server.exe", "-m", "model.gguf"]
    gate.require_spawn(vision, [*argv, "--mmproj", str(projector)], {})
    gate.require_spawn(vision, [*argv, "-mm=" + str(projector)], {})
    gate.require_spawn(text, [*argv, "--no-mmproj-auto"], {})
    for bad_args in (
        [*argv, "--mmproj", str(smaller)],
        argv,
        [*argv, "--mmproj", str(projector), "--mmproj", str(smaller)],
        [*argv, "--mmproj", str(projector), "--mmproj-url", "https://example.invalid/file.gguf"],
        [*argv, "--mmproj", str(projector), "--mmproj-auto"],
        [*argv, "--mmproj", str(projector), "--no-mmproj"],
        [*argv, "--mmproj"],
        [*argv, "--mmproj="],
        [*argv, "--mmproj", str(projector), "-mmu=https://example.invalid/proj.gguf"],
    ):
        with pytest.raises(RuntimeError, match = "isolated"):
            gate.require_spawn(vision, bad_args, {})
    for name in (
        "LLAMA_ARG_MMPROJ",
        "LLAMA_ARG_MMPROJ_URL",
        "llama_arg_mmproj",
        "LLAMA_ARG_MMPROJ_AUTO",
    ):
        with pytest.raises(RuntimeError, match = "isolated"):
            gate.require_spawn(vision, [*argv, "--mmproj", str(projector)], {name: str(smaller)})
        with pytest.raises(RuntimeError, match = "isolated"):
            gate.require_spawn(text, [*argv, "--no-mmproj-auto"], {name: str(smaller)})
    with pytest.raises(RuntimeError):
        gate.require_spawn(text, [*argv, "--mmproj", str(projector)], {})
    with pytest.raises(RuntimeError):
        gate.require_spawn(text, argv, {})
    projector.write_bytes(b"tampered")
    with pytest.raises(RuntimeError):
        gate.require_spawn(vision, [*argv, "--mmproj", str(projector)], {})


def test_final_guard_is_after_selected_environment_and_before_popen():
    source = (
        Path(__file__).resolve().parents[1] / "core" / "inference" / "llama_cpp.py"
    ).read_text(encoding = "utf-8")
    # The project formatter can wrap calls and change their indentation.
    compact = "".join(source.split())
    selected = compact.index(
        "_spawn_argv,_attempt_env=self._prepare_selected_spawn(selected_runtime"
    )
    check = compact.index("managed_test.require_spawn(intent,_spawn_argv,_attempt_env)", selected)
    popen = compact.index("lambda:subprocess.Popen(", selected)
    assert selected < check < popen
    assert "assert_current_authority(selected_runtime)" in compact[selected:check]
    assert "qualification.require_spawn(" in compact[check:popen]
    # Both named-runtime guards must directly precede the stock-only fallback.
    fallback = compact.index("ifnotself._start_llama_process(", popen)
    assert compact[:fallback].endswith(
        "ifselected_namedandnotself._NAMED_RUNTIME_LAUNCH_READY:"
        'raiseRuntimeError("Qualifiedruntimecannotretrywithoutitsverifiedprojector")'
        "ifselected_namedandqualified_profileisnotNone:"
        'raiseRuntimeError("Qualifiedruntimecannotusestock-onlyprojectorrecovery")'
    )


def test_fixture_catalog_accepts_exact_git_lf_and_rejects_tamper(gate, monkeypatch, tmp_path):
    raw = gate._FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    exact = tmp_path / "exact-lf.json"
    exact.write_bytes(raw)
    monkeypatch.setattr(gate, "_FIXTURE", exact)
    arm(gate)
    assert gate.active()
    exact.write_bytes(raw + b" ")
    with pytest.raises(RuntimeError, match = "isolated"):
        gate.load_catalog()


def test_synthetic_gate_fixture_is_win32_without_mutating_process(gate):
    import sys

    assert gate.sys is not sys
    assert gate.sys.platform == "win32"
    arm(gate)
    assert gate.active()


def test_platform_guard_rejects_non_windows_even_with_matching_paths(gate, monkeypatch):
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform = "linux"))
    with pytest.raises(RuntimeError, match = "isolated"):
        arm(gate)
    assert not gate.active()


def test_isolated_model_hash_without_python311_file_digest(gate, monkeypatch):
    import hashlib

    model = gate.ROOT / "fixture.gguf"
    data = b"synthetic model" * 10000
    model.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    monkeypatch.delattr(hashlib, "file_digest", raising = False)
    gate._verify_model(model, model, len(data), expected)
    with pytest.raises(RuntimeError, match = "isolated"):
        gate._verify_model(model, model, len(data), "0" * 64)
