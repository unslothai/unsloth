# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A projector this llama.cpp build cannot read is not a memory or drafter problem: the
load goes text-only once with the drafter and the fit it planned, while a projector that
runs out of GPU memory still takes the existing ladder."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _sidecar_fit_helpers as h  # noqa: E402

# clip.cpp aborts like this on a projector type the build predates (exit 134, SIGABRT).
PROJECTOR_REFUSED = (
    "srv    load_model: loading model 'model.gguf'",
    "clip_model_loader: model name:   muse-glimmer",
    "clip.cpp:4391: Unknown projector type",
)
PROJECTOR_OOM = (
    "srv    load_model: loading model 'model.gguf'",
    "clip_model_loader: loading vision model",
    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 926.00 MiB on device 0: "
    "cudaMalloc failed: out of memory",
    "alloc_tensor_range: failed to allocate CUDA0 buffer of size 971014144",
)


def _vision_drafter_spawns(tmp_path, kind, *, stdout, crash):
    """Spawns of a vision load with a ``kind`` sidecar; every --mmproj spawn fails as ``stdout`` says."""
    backend, gguf = h.cuda_backend(tmp_path, draft_key = kind)
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: 926 * h.MIB
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: "--mmproj" not in cmd,
        crash = lambda i, cmd: crash if "--mmproj" in cmd else None,
        stdout = lambda i, cmd: stdout if "--mmproj" in cmd else (),
        is_vision = True,
        speculative_type = kind,
        **{f"{kind}_draft_path": h.sidecar(tmp_path, kind)},
    )
    return backend, cmds


def _fit_flags(cmd):
    return (h.last(cmd, "--fit"), h.fit_targets(cmd), h.last(cmd, "-c"), h.last(cmd, "-ngl"))


@pytest.mark.parametrize("kind", ["dflash", "dspark"])
@pytest.mark.parametrize("rc", [1, -6], ids = ["exit1", "sigabrt"])
def test_incompatible_projector_goes_text_only_once_keeping_drafter_and_fit(tmp_path, kind, rc):
    backend, cmds = _vision_drafter_spawns(tmp_path, kind, stdout = PROJECTOR_REFUSED, crash = rc)

    assert cmds.loaded, cmds
    assert len(cmds) == 2, [c[-12:] for c in cmds]
    first, text_only = cmds
    assert "--mmproj" in first and "--mmproj" not in text_only
    assert h.last(text_only, "--spec-type") == f"draft-{kind}", text_only
    assert h.last(text_only, "--spec-type") == h.last(first, "--spec-type")
    assert "--spec-default" not in text_only
    assert _fit_flags(text_only) == _fit_flags(first)
    assert h.last(text_only, "--flash-attn") == h.last(first, "--flash-attn")
    assert backend._mmproj_fallback_reason == "projector_incompatible"
    assert backend._spec_fallback_reason is None
    assert backend.spec_drafter_kind == kind


# A GPU allocation failure that does not name the projector, with one loaded.
GENERIC_OOM = (
    "srv    load_model: loading model 'model.gguf'",
    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9001.00 MiB on device 0: "
    "cudaMalloc failed: out of memory",
    "llama_init_from_model: failed to create context with model 'dflash-model-Q8_0.gguf'",
)


def _ladder(cmds):
    return [
        (
            "--mmproj" in c,
            h.last(c, "--spec-type") or ("default" if "--spec-default" in c else None),
            h.last(c, "--flash-attn"),
        )
        for c in cmds
    ]


@pytest.mark.parametrize("rc", [1, -6], ids = ["exit1", "sigabrt"])
def test_projector_oom_keeps_its_ladder(tmp_path, rc):
    """An mmproj OOM is not an incompatible projector: same spawns and reasons as before."""
    backend, cmds = _vision_drafter_spawns(tmp_path, "dflash", stdout = PROJECTOR_OOM, crash = rc)

    assert cmds.loaded, cmds
    assert _ladder(cmds) == [(True, "draft-dflash", "on"), (False, "draft-dflash", "on")]
    assert backend._mmproj_fallback_reason == "projector_startup_failure"


def test_generic_oom_with_a_projector_still_drops_the_drafter_first(tmp_path):
    """An OOM the projector is not named in still tries without the drafter before text-only."""
    backend, cmds = _vision_drafter_spawns(tmp_path, "dflash", stdout = GENERIC_OOM, crash = 1)

    assert _ladder(cmds)[:2] == [(True, "draft-dflash", "on"), (True, "default", "on")], _ladder(
        cmds
    )
    assert backend._mmproj_fallback_reason != "projector_incompatible"


def test_projector_oom_never_reads_as_incompatible(tmp_path):
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "dflash")
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: 926 * h.MIB
    seen = []
    real = backend._is_projector_incompatibility

    def spy(out):
        verdict = real(out)
        seen.append(verdict)
        return verdict

    backend._is_projector_incompatibility = spy
    h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: "--mmproj" not in cmd,
        crash = lambda i, cmd: 1 if "--mmproj" in cmd else None,
        stdout = lambda i, cmd: PROJECTOR_OOM if "--mmproj" in cmd else (),
        is_vision = True,
        speculative_type = "dflash",
        dflash_draft_path = h.sidecar(tmp_path, "dflash"),
    )
    assert seen and not any(seen), seen


def test_drafterless_vision_load_still_goes_text_only(tmp_path):
    backend, gguf = h.cuda_backend(tmp_path)
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: 926 * h.MIB
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: "--mmproj" not in cmd,
        crash = lambda i, cmd: 1 if "--mmproj" in cmd else None,
        stdout = lambda i, cmd: PROJECTOR_REFUSED if "--mmproj" in cmd else (),
        is_vision = True,
        speculative_type = "off",
    )
    assert cmds.loaded and len(cmds) == 2, cmds
    assert "--mmproj" not in cmds[-1]
    assert backend._mmproj_fallback_reason == "projector_incompatible"


@pytest.mark.parametrize(
    "speculative_type, extra, kind",
    [
        ("ngram", {}, "ngram"),
        # Auto on a model with no drafter launches --spec-default, which is ngram-mod.
        ("auto", {}, "ngram"),
        ("mtp", {"mtp_draft_path": "SIDECAR:mtp"}, "mtp"),
        ("dflash", {"dflash_draft_path": "SIDECAR:dflash"}, "dflash"),
        ("dspark", {"dspark_draft_path": "SIDECAR:dspark"}, "dspark"),
    ],
)
def test_drafter_kind_names_what_launched(tmp_path, speculative_type, extra, kind):
    backend, gguf = h.cuda_backend(tmp_path, draft_key = kind)
    backend.probe_server_capabilities = lambda _binary = None: dict(
        h.CAPS, supports_ngram_mod = True, mtp_token = "draft-mtp", supports_mtp = True
    )
    intent = {
        k: (h.sidecar(tmp_path, v.split(":", 1)[1]) if str(v).startswith("SIDECAR:") else v)
        for k, v in extra.items()
    }
    cmds = h.spawns(
        backend, gguf, healthy = lambda i, cmd: True, speculative_type = speculative_type, **intent
    )
    assert cmds.loaded, cmds
    assert backend._spec_fallback_reason is None, backend._spec_fallback_reason
    launched = cmds[-1]
    if kind == "ngram":
        assert "--model-draft" not in launched
        assert "--spec-default" in launched or h.last(launched, "--spec-type") == "ngram-mod"
    else:
        assert h.last(launched, "--spec-type") == f"draft-{kind}", launched[-12:]
    assert backend.spec_drafter_kind == kind, (backend._speculative_type, launched[-12:])


def test_a_drafter_fallback_to_ngram_keeps_the_drafter_kind(tmp_path):
    """The UI names the drafter to fix from this, so a fallback must not relabel it."""
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "mtp")
    backend.probe_server_capabilities = lambda _binary = None: dict(
        h.CAPS, supports_ngram_mod = True, mtp_token = "draft-mtp", supports_mtp = True
    )
    backend._speculative_type = "ngram-mod"
    backend._spec_fallback_reason = "drafter_not_found"
    backend._spec_drafter_kind = "mtp"
    backend._settle_spec_drafter_kind()
    assert backend.spec_drafter_kind == "mtp"


# The drafter's own context fails to allocate on the text-only launch.
DRAFTER_OOM = (
    "srv    load_model: loading model 'model.gguf'",
    "srv    load_model: loading draft model 'dflash-model-Q8_0.gguf'",
    "llama_init_from_model: failed to create context with model 'dflash-model-Q8_0.gguf'",
)


@pytest.mark.parametrize("kind", ["dflash", "dspark"])
@pytest.mark.parametrize("rc", [1, -6], ids = ["exit1", "sigabrt"])
def test_text_only_drafter_failure_retries_without_the_drafter(tmp_path, kind, rc):
    """A refused projector keeps the drafter; if the drafter then breaks the text-only launch,
    the load still ends text-only without it, as it did before."""
    backend, gguf = h.cuda_backend(tmp_path, draft_key = kind)
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: 926 * h.MIB

    def drafterless(cmd):
        return "--spec-default" in cmd and "--model-draft" not in cmd

    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: "--mmproj" not in cmd and drafterless(cmd),
        crash = lambda i, cmd: None if "--mmproj" not in cmd and drafterless(cmd) else rc,
        stdout = lambda i, cmd: PROJECTOR_REFUSED if "--mmproj" in cmd else DRAFTER_OOM,
        is_vision = True,
        speculative_type = kind,
        **{f"{kind}_draft_path": h.sidecar(tmp_path, kind)},
    )

    assert cmds.loaded, [c[-12:] for c in cmds]
    assert _ladder(cmds) == [
        (True, f"draft-{kind}", "on"),
        (False, f"draft-{kind}", "on"),
        (False, "default", "on"),
    ], _ladder(cmds)
    assert backend._mmproj_fallback_reason == "projector_incompatible"
    assert backend._spec_fallback_reason == "runtime_error"
    assert backend.spec_drafter_kind == kind
    assert h.fit_targets(cmds[-1]) != h.fit_targets(cmds[1]), "drafter reserve kept"


@pytest.mark.parametrize("rc", [1, -6], ids = ["exit1", "sigabrt"])
def test_extras_owned_drafter_also_retries_text_only_without_it(tmp_path, rc):
    """A drafter set through extra args leaves Studio's spec block empty; it still gets the
    drafterless text-only retry, with the spec extras stripped."""
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "dflash")
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: 926 * h.MIB
    drafter = h.sidecar(tmp_path, "dflash")

    def drafterless(cmd):
        return "--model-draft" not in cmd and "draft-dflash" not in cmd

    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: "--mmproj" not in cmd and drafterless(cmd),
        crash = lambda i, cmd: None if "--mmproj" not in cmd and drafterless(cmd) else rc,
        stdout = lambda i, cmd: PROJECTOR_REFUSED if "--mmproj" in cmd else DRAFTER_OOM,
        is_vision = True,
        speculative_type = "off",
        extra_args = ["--spec-type", "draft-dflash", "--model-draft", str(drafter)],
    )

    assert cmds.loaded, [c[-12:] for c in cmds]
    assert [("--mmproj" in c, drafterless(c)) for c in cmds] == [
        (True, False),
        (False, False),
        (False, True),
    ], [c[-12:] for c in cmds]
    assert backend._mmproj_fallback_reason == "projector_incompatible"
    assert backend._spec_fallback_reason == "runtime_error"
