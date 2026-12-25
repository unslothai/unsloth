# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for diffusion LoRA support: the shared helpers, request-model validation, the
native prompt-tag/dir wiring, and the diffusers set_adapters manager."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest

from core.inference import diffusion_lora as dl


def test_sanitize_alias_strips_path_ext_and_unsafe_chars():
    assert dl.sanitize_alias("My Cool/LoRA v2.safetensors") == "LoRA_v2"
    assert dl.sanitize_alias("owner/repo-name") == "repo-name"
    assert dl.sanitize_alias("weird:<>chars.gguf") == "weird_chars"
    assert dl.sanitize_alias("") == "lora"
    # The alias becomes a PEFT adapter name and PEFT rejects ".".
    assert (
        dl.sanitize_alias("Qwen-Image-2512-Lightning-8steps-V1.0-bf16")
        == "Qwen-Image-2512-Lightning-8steps-V1_0-bf16"
    )
    assert "." not in dl.sanitize_alias("model.v1.0.safetensors")


def test_inject_prompt_tags_appends_with_spacing():
    r = dl.ResolvedLora("id", "style", "/p.safetensors", "safetensors", 0.8)
    assert dl.inject_prompt_tags("a cat", [r]) == "a cat <lora:style:0.8>"
    r1 = dl.ResolvedLora("id", "s", "/p", "safetensors", 1.0)
    assert dl.inject_prompt_tags("x", [r1]) == "x <lora:s:1>"


def test_inject_prompt_tags_validated_weight_overrides_user_typed():
    r = dl.ResolvedLora("id", "style", "/p", "safetensors", 0.8)
    assert dl.inject_prompt_tags("a cat <lora:style:1>", [r]) == "a cat <lora:style:0.8>"


def test_inject_prompt_tags_strips_unselected_user_tags():
    r = dl.ResolvedLora("id", "style", "/p", "safetensors", 0.8)
    # Only selected adapters are materialized, so sd-cli would drop an unselected tag anyway.
    out = dl.inject_prompt_tags("a cat <lora:other:0.5>", [r])
    assert "<lora:other:0.5>" not in out
    assert out == "a cat <lora:style:0.8>"


def test_inject_prompt_tags_empty_returns_prompt():
    assert dl.inject_prompt_tags("hello", []) == "hello"


def test_supports_lora_matrix():
    assert dl.supports_lora(
        engine = "sd_cpp", family = "flux.1", model_kind = "gguf", transformer_quant = None
    )
    assert dl.supports_lora(
        engine = "sd_cpp", family = "z-image", model_kind = "gguf", transformer_quant = None
    )
    assert not dl.supports_lora(
        engine = "sd_cpp", family = "qwen-image-layered", model_kind = "gguf", transformer_quant = None
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "pipeline", transformer_quant = None
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "single_file", transformer_quant = None
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "single_file", transformer_quant = "fp8"
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "single_file", transformer_quant = "int8"
    )
    # The picker kind stays "gguf" on the quant fast path, so the quant check must run before the gguf check;
    # the bake precedes compilation, so compiled does not gate quant builds.
    assert dl.supports_lora(
        engine = "diffusers",
        family = "z-image",
        model_kind = "gguf",
        transformer_quant = "int8",
        compiled = True,
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "single_file", transformer_quant = "nvfp4"
    )
    assert not dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "single_file", transformer_quant = "mxfp8"
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "gguf", transformer_quant = None
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "z-image", model_kind = "gguf", transformer_quant = None
    )
    assert not dl.supports_lora(
        engine = "diffusers", family = "sdxl", model_kind = "gguf", transformer_quant = None
    )
    assert dl.supports_lora(
        engine = "diffusers", family = "sdxl", model_kind = "single_file", transformer_quant = None
    )
    assert not dl.supports_lora(
        engine = "diffusers",
        family = "z-image",
        model_kind = "gguf",
        transformer_quant = None,
        compiled = True,
    )
    # diffusers needs a non-hotswap adapter loaded before compilation.
    assert not dl.supports_lora(
        engine = "diffusers",
        family = "flux.1",
        model_kind = "pipeline",
        transformer_quant = None,
        compiled = True,
    )
    assert dl.supports_lora(
        engine = "sd_cpp",
        family = "flux.1",
        model_kind = "gguf",
        transformer_quant = None,
        compiled = True,
    )


@pytest.mark.parametrize("engine", ["diffusers", "sd_cpp", "mlx"])
@pytest.mark.parametrize(
    "family", ["flux.1", "z-image", "qwen-image", "lumina-2", "sdxl", "moss-image", None]
)
@pytest.mark.parametrize("model_kind", ["gguf", "pipeline", "single_file"])
@pytest.mark.parametrize("quant", [None, "int8", "fp8", "nvfp4", "mxfp8"])
@pytest.mark.parametrize("compiled", [False, True])
def test_every_build_without_lora_names_a_reason(engine, family, model_kind, quant, compiled):
    # The Images page shows this reason in place of the picker, so a False gate must never come without one.
    gate = dict(
        engine = engine,
        family = family,
        model_kind = model_kind,
        transformer_quant = quant,
        compiled = compiled,
    )
    reason = dl.lora_unavailable_reason(**gate)
    assert dl.supports_lora(**gate) is (reason is None)
    assert reason is None or reason.strip()


def test_lora_unavailable_reason_names_the_cause():
    gguf = dict(model_kind = "gguf", transformer_quant = None)
    assert dl.lora_unavailable_reason(engine = "mlx", family = "z-image", **gguf) is None
    assert "MLX" in dl.lora_unavailable_reason(engine = "mlx", family = "flux.1", **gguf)
    layered = dl.lora_unavailable_reason(engine = "sd_cpp", family = "qwen-image-layered", **gguf)
    assert "qwen-image-layered" in layered
    assert dl.lora_unavailable_reason(engine = "diffusers", family = "lumina-2", **gguf) is None
    sdxl = dl.lora_unavailable_reason(engine = "diffusers", family = "sdxl", **gguf)
    assert "whole-pipeline" in sdxl and ".safetensors" in sdxl
    assert "MXFP8" in dl.lora_unavailable_reason(
        engine = "diffusers", family = "flux.1", model_kind = "pipeline", transformer_quant = "mxfp8"
    )
    assert (
        dl.lora_unavailable_reason(
            engine = "diffusers", family = "moss-image", model_kind = "pipeline", transformer_quant = None
        )
        is None
    )
    assert "Speed" in dl.lora_unavailable_reason(
        engine = "diffusers",
        family = "flux.1",
        model_kind = "pipeline",
        transformer_quant = None,
        compiled = True,
    )


def test_nvfp4_bakes_loras_like_int8_and_fp8_policy_bases_included():
    pipeline = dict(engine = "diffusers", model_kind = "pipeline", transformer_quant = "nvfp4")
    for family, base in (
        ("flux.2-klein", None),
        ("flux.2-klein", "black-forest-labs/FLUX.2-klein-4B"),
        ("z-image", "Tongyi-MAI/Z-Image-Turbo"),
        ("flux.1", "black-forest-labs/FLUX.1-schnell"),
        ("qwen-image-2.1", "Qwen/Qwen-Image-2.1"),
        ("qwen-image", None),
    ):
        assert dl.lora_unavailable_reason(family = family, base_repo = base, **pipeline) is None, (
            family,
            base,
        )
        assert dl.supports_lora(family = family, base_repo = base, compiled = True, **pipeline)
    assert "MXFP8" in dl.lora_unavailable_reason(
        engine = "diffusers", family = "flux.2-klein", model_kind = "pipeline", transformer_quant = "mxfp8"
    )


def test_generate_on_an_nvfp4_build_without_adapters_asks_for_the_reload():
    import threading

    from core.inference import diffusion as D

    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    for family, base in (
        ("flux.1", "black-forest-labs/FLUX.1-schnell"),
        ("flux.2-klein", "black-forest-labs/FLUX.2-klein-4B"),
    ):
        state = types.SimpleNamespace(
            pipe = types.SimpleNamespace(),
            family = types.SimpleNamespace(name = family),
            kind = "pipeline",
            transformer_quant = "nvfp4",
            base_repo = base,
        )
        with pytest.raises(dl.LoraReloadRequiredError):
            backend._apply_loras(state, [("adapter", 1.0)], threading.Event())


def test_resolve_specs_maps_cancelled_to_diffusion_sentinel(tmp_path, monkeypatch):
    # A cancelled Hub download raises RuntimeError("Cancelled"); it maps to the sentinel so the route returns 409.
    def _boom(spec_id, weight, **kw):
        raise RuntimeError("Cancelled")

    monkeypatch.setattr(dl, "resolve_one", _boom)
    with pytest.raises(RuntimeError) as ei:
        dl.resolve_specs([("a", 1.0)])
    assert str(ei.value) == dl.DIFFUSION_CANCELLED_MSG

    def _other(spec_id, weight, **kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(dl, "resolve_one", _other)
    with pytest.raises(RuntimeError) as ei2:
        dl.resolve_specs([("a", 1.0)])
    assert str(ei2.value) == "disk full"


def test_materialize_native_dir_symlinks_and_breaks_collisions(tmp_path):
    a = tmp_path / "a.safetensors"
    a.write_bytes(b"x")
    b = tmp_path / "sub"
    b.mkdir()
    b2 = b / "a.safetensors"  # same stem as `a` -> alias collision
    b2.write_bytes(b"y")
    resolved = [
        dl.ResolvedLora("a", "a", str(a), "safetensors", 1.0),
        dl.ResolvedLora("a2", "a", str(b2), "safetensors", 0.5),
    ]
    dest = tmp_path / "managed"
    out = dl.materialize_native_dir(resolved, dest)
    aliases = [r.alias for r in out]
    assert aliases == ["a", "a_2"]
    for r in out:
        assert os.path.exists(r.path)
        assert Path(r.path).parent == dest


def test_materialize_native_dir_real_files_hardlinks_inside_dest(tmp_path):
    # sd-server rejects a staged LoRA whose canonical path leaves --lora-model-dir, so server staging needs a real file.
    src = tmp_path / "cache" / "a.safetensors"
    src.parent.mkdir()
    src.write_bytes(b"x")
    dest = tmp_path / "managed"
    out = dl.materialize_native_dir(
        [dl.ResolvedLora("a", "a", str(src), "safetensors", 1.0)], dest, real_files = True
    )
    staged = Path(out[0].path)
    assert not staged.is_symlink() and staged.is_file()
    assert Path(os.path.realpath(staged)).parent == Path(os.path.realpath(dest))
    assert os.path.samefile(staged, src)  # a hard link, not a copy
    staged.unlink()
    assert src.read_bytes() == b"x"


def test_materialize_native_dir_real_files_copies_when_hardlink_fails(tmp_path, monkeypatch):
    src = tmp_path / "a.safetensors"
    src.write_bytes(b"x")

    def _no_link(*a, **k):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(dl.os, "link", _no_link)
    out = dl.materialize_native_dir(
        [dl.ResolvedLora("a", "a", str(src), "safetensors", 1.0)],
        tmp_path / "managed",
        real_files = True,
    )
    staged = Path(out[0].path)
    assert not staged.is_symlink() and staged.read_bytes() == b"x"
    assert not os.path.samefile(staged, src)


def test_list_loras_scans_local(tmp_path, monkeypatch):
    d = tmp_path / "loras"
    d.mkdir()
    (d / "mystyle.safetensors").write_bytes(b"x")
    (d / "other.gguf").write_bytes(b"y")
    (d / "ignore.txt").write_bytes(b"z")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    local = {e.id: e for e in dl.list_loras() if e.source == "local"}
    assert set(local) == {"mystyle", "other"}
    assert local["other"].fmt == "gguf" and local["mystyle"].fmt == "safetensors"


def test_resolve_one_local_and_unknown(tmp_path, monkeypatch):
    d = tmp_path / "loras"
    d.mkdir()
    (d / "mystyle.safetensors").write_bytes(b"x")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    r = dl.resolve_one("mystyle", 0.7)
    assert r.path.endswith("mystyle.safetensors") and r.weight == 0.7
    with pytest.raises(FileNotFoundError):
        dl.resolve_one("does-not-exist", 1.0)


def test_resolve_one_rejects_cross_family_catalog_entry(tmp_path, monkeypatch):
    # Enforced in the resolver, not just the UI picker, so direct API clients cannot bypass it.
    d = tmp_path / "loras"
    d.mkdir()
    (d / "krea-style.safetensors").write_bytes(b"x")
    (d / "krea-style.json").write_text('{"families": ["krea-2"]}', encoding = "utf-8")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    r = dl.resolve_one("krea-style", 0.7, family = "krea-2")
    assert r.path.endswith("krea-style.safetensors")
    with pytest.raises(ValueError):
        dl.resolve_one("krea-style", 0.7, family = "flux.1")
    assert dl.resolve_one("krea-style", 0.7).path.endswith("krea-style.safetensors")


def test_resolve_specs_drops_zero_weight(tmp_path, monkeypatch):
    d = tmp_path / "loras"
    d.mkdir()
    (d / "a.safetensors").write_bytes(b"x")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    out = dl.resolve_specs([("a", 0.0), ("a", 1.0)])
    assert len(out) == 1 and out[0].weight == 1.0


def test_resolve_specs_maps_unknown_id_to_valueerror(tmp_path, monkeypatch):
    d = tmp_path / "loras"
    d.mkdir()
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    with pytest.raises(ValueError):
        dl.resolve_specs([("nope", 1.0)])


def test_resolve_specs_maps_hub_error_to_valueerror(tmp_path, monkeypatch):
    # The Hub message embeds the request URL, which must be scrubbed from the client-facing 400.
    from huggingface_hub.errors import RepositoryNotFoundError

    def _boom(spec_id, weight, **kw):
        # response is optional in huggingface_hub 0.x but required in 1.x; a stub works on either.
        raise RepositoryNotFoundError(
            "404 Client Error. Repository Not Found for url: "
            "https://huggingface.co/api/models/nope/nope (Request ID: abc)",
            response = types.SimpleNamespace(headers = {}, request = None),
        )

    monkeypatch.setattr(dl, "resolve_one", _boom)
    with pytest.raises(ValueError) as ei:
        dl.resolve_specs([("nope/nope", 1.0)])
    assert "http" not in str(ei.value)
    assert "Repository Not Found" in str(ei.value)


def test_scan_local_disambiguates_identical_stems(tmp_path, monkeypatch):
    d = tmp_path / "loras"
    d.mkdir()
    (d / "foo.safetensors").write_bytes(b"x")
    (d / "foo.gguf").write_bytes(b"y")
    (d / "solo.safetensors").write_bytes(b"z")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    by_id = {e.id: e for e in dl.list_loras()}
    assert "foo.safetensors" in by_id and "foo.gguf" in by_id
    assert by_id["foo.safetensors"].fmt == "safetensors"
    assert by_id["foo.gguf"].fmt == "gguf"
    assert "solo" in by_id


def test_resolve_one_rejects_traversal_weight_name(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "loras_dir", lambda: tmp_path)
    for bad in ("owner/name:../secret.safetensors", "owner/name:/etc/x.safetensors"):
        with pytest.raises(ValueError):
            dl.resolve_one(bad, 1.0)


def test_lora_spec_and_request_validation():
    from models.inference import DiffusionGenerateRequest, LoraSpec

    assert DiffusionGenerateRequest(prompt = "x").loras is None
    req = DiffusionGenerateRequest(
        prompt = "x", loras = [{"id": "a", "weight": 0.5}, {"id": "b", "weight": 1.0}]
    )
    assert [l.id for l in req.loras] == ["a", "b"]
    with pytest.raises(Exception):
        LoraSpec(id = "a", weight = 3.0)
    with pytest.raises(Exception):
        LoraSpec(id = "a", weight = -0.1)
    assert LoraSpec(id = "a").weight == 1.0
    # Duplicates would load as several suffixed adapters and stack past the weight bound.
    with pytest.raises(Exception):
        DiffusionGenerateRequest(
            prompt = "x", loras = [{"id": "a", "weight": 0.5}, {"id": "a", "weight": 1.0}]
        )


class _FakePipe:
    def __init__(self):
        self.loaded: list[tuple[str, str]] = []
        self.active = None
        self.unloaded = 0

    def load_lora_weights(
        self,
        path,
        adapter_name = None,
    ):
        self.loaded.append((path, adapter_name))

    def set_adapters(
        self,
        names,
        adapter_weights = None,
    ):
        self.active = (list(names), list(adapter_weights) if adapter_weights else None)

    def unload_lora_weights(self):
        self.unloaded += 1
        self.loaded = []
        self.active = None


def _fake_state(
    pipe,
    *,
    kind = "pipeline",
    quant = None,
):
    fam = types.SimpleNamespace(name = "flux.1")
    return types.SimpleNamespace(
        pipe = pipe, family = fam, kind = kind, transformer_quant = quant, hf_token = None
    )


def _backend():
    from core.inference.diffusion import DiffusionBackend
    return DiffusionBackend()


def _inductor_builds_cpu_kernels() -> bool:
    """Inductor compiles CPU kernels with the host C++ compiler; a Windows runner without MSVC on PATH has none."""
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler
        get_cpp_compiler()
    except Exception:  # noqa: BLE001 -- InvalidCxxCompiler, or a torch without cpp_builder
        return False
    return True


def test_diffusers_apply_loads_and_sets_adapters(monkeypatch):
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    pipe = _FakePipe()
    _backend()._apply_loras(
        _fake_state(pipe), [("styleA", 0.8), ("styleB", 1.0)], threading.Event()
    )
    assert [n for _p, n in pipe.loaded] == ["styleA", "styleB"]
    assert pipe.active == (["styleA", "styleB"], [0.8, 1.0])
    assert getattr(pipe, "_unsloth_loras")


def test_diffusers_apply_noop_when_unchanged(monkeypatch):
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    pipe = _FakePipe()
    b = _backend()
    b._apply_loras(_fake_state(pipe), [("styleA", 0.8)], threading.Event())
    first_loaded = list(pipe.loaded)
    b._apply_loras(_fake_state(pipe), [("styleA", 0.8)], threading.Event())
    assert pipe.loaded == first_loaded
    assert pipe.unloaded == 0


def test_diffusers_apply_clears_when_empty(monkeypatch):
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    pipe = _FakePipe()
    b = _backend()
    b._apply_loras(_fake_state(pipe), [("styleA", 0.8)], threading.Event())
    b._apply_loras(_fake_state(pipe), [], threading.Event())
    assert pipe.unloaded == 1
    assert pipe._unsloth_loras == ()


def test_diffusers_apply_rejects_unsupported_quant():
    # int8/fp8 pipes bake adapters at load time; a bake-less quant pipe has frozen topology and must reload.
    import threading

    pipe = _FakePipe()
    with pytest.raises(ValueError, match = "Reload the model with the LoRA selection"):
        _backend()._apply_loras(
            _fake_state(pipe, kind = "single_file", quant = "fp8"),
            [("styleA", 1.0)],
            threading.Event(),
        )
    assert pipe.loaded == []


def test_baked_quant_pipe_disables_any_subset_of_its_adapters(monkeypatch):
    # Turning one of two baked adapters off arrives as the other alone: a weight change, not a new selection.
    # Every alias collides here, so a subset resolves to other names than the bake: adapters match by file.
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, "style", f"/{i}.safetensors", "safetensors", w) for i, w in specs
        ],
    )
    b = _backend()
    pipe = _FakePipe()
    state = _fake_state(pipe, quant = "int8")
    pipe._unsloth_loras = b._resolve_lora_set(
        [("styleA", 1.0), ("styleB", 1.0)], family = "flux.1", hf_token = None
    )
    pipe._unsloth_loras_baked = True
    assert [n for (n, _p, _w) in pipe._unsloth_loras] == ["style", "style_2"]

    b._apply_loras(state, [("styleA", 1.0), ("styleB", 0.0)], threading.Event())
    assert pipe.active == (["style", "style_2"], [1.0, 0.0])
    b._apply_loras(state, [("styleB", 0.5)], threading.Event())
    assert pipe.active == (["style", "style_2"], [0.0, 0.5])
    b._apply_loras(state, [("styleB", 1.0), ("styleA", 0.7)], threading.Event())
    assert pipe.active == (["style", "style_2"], [0.7, 1.0])
    assert pipe.loaded == []  # never reloaded or re-attached
    # A file the bake does not hold still needs a reload with the new selection.
    with pytest.raises(ValueError, match = "Reload the model with the LoRA selection"):
        b._apply_loras(state, [("styleA", 1.0), ("styleC", 1.0)], threading.Event())
    assert pipe.active == (["style", "style_2"], [0.7, 1.0])


def test_a_declined_quantize_keeps_the_dense_lora_path(monkeypatch):
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    b = _backend()
    pipe = _FakePipe()
    pipe._unsloth_loras = b._resolve_lora_set([("styleA", 1.0)], family = "flux.1", hf_token = None)
    pipe._unsloth_loras_baked = True
    b._apply_loras(_fake_state(pipe), [("styleB", 1.0)], threading.Event())
    assert [n for _p, n in pipe.loaded] == ["styleB"]
    assert pipe.active == (["styleB"], [1.0])


@pytest.mark.parametrize("mode, refused", [("group", True), ("resident", False), ("model", False)])
def test_baked_weights_stay_fixed_under_a_block_streamed_graph(monkeypatch, mode, refused):
    # Resetting a block-streamed graph for new LoRA scales left every later generate failing. Refuse the change.
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    b = _backend()
    pipe = _FakePipe()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = (
        types.SimpleNamespace(placement = types.SimpleNamespace(mode = mode), reset = lambda: None),
    )
    pipe._unsloth_loras = b._resolve_lora_set(
        [("styleA", 1.0), ("styleB", 1.0)], family = "flux.1", hf_token = None
    )
    pipe._unsloth_loras_baked = True
    baked = pipe._unsloth_loras
    # The baked weights themselves never touch the graph.
    b._apply_loras(state, [("styleA", 1.0), ("styleB", 1.0)], threading.Event())
    for loras in ([("styleA", 1.0)], [("styleA", 0.5), ("styleB", 1.0)], []):
        if refused:
            with pytest.raises(ValueError, match = "Reload the model with the LoRA selection"):
                b._apply_loras(state, loras, threading.Event())
            assert pipe._unsloth_loras == baked and pipe.active is None
        else:
            b._apply_loras(state, loras, threading.Event())
    if not refused:
        assert pipe.active == (["styleA", "styleB"], [0.0, 0.0])


def test_diffusers_apply_rejects_gguf_adapter(monkeypatch):
    import threading

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.gguf", "gguf", w) for i, w in specs
        ],
    )
    pipe = _FakePipe()
    with pytest.raises(ValueError, match = "GGUF LoRA"):
        _backend()._apply_loras(_fake_state(pipe), [("styleA", 1.0)], threading.Event())
    assert pipe.loaded == []


def test_scan_local_reads_family_sidecar(tmp_path, monkeypatch):
    import json

    d = tmp_path / "loras"
    d.mkdir()
    (d / "trained.safetensors").write_bytes(b"x")
    (d / "trained.json").write_text(
        json.dumps({"family": "sdxl", "base_model": "b", "weight_default": 0.8})
    )
    (d / "plain.safetensors").write_bytes(b"y")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)

    by_id = {e.id: e for e in dl.list_loras()}
    assert by_id["trained"].families == ("sdxl",)
    assert by_id["trained"].weight_default == 0.8
    assert by_id["plain"].families == ()
    assert by_id["plain"].weight_default == 1.0

    sdxl_ids = {e.id for e in dl.list_loras(family = "sdxl")}
    flux_ids = {e.id for e in dl.list_loras(family = "flux.1")}
    assert "trained" in sdxl_ids and "plain" in sdxl_ids
    assert "trained" not in flux_ids and "plain" in flux_ids


def test_scan_local_tolerates_bad_sidecar(tmp_path, monkeypatch):
    d = tmp_path / "loras"
    d.mkdir()
    (d / "a.safetensors").write_bytes(b"x")
    (d / "a.json").write_text("{ not valid json")
    monkeypatch.setattr(dl, "loras_dir", lambda: d)
    entry = next(e for e in dl.list_loras() if e.id == "a")
    assert entry.families == () and entry.weight_default == 1.0


def test_moss_image_has_a_lora_loader():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from core.inference.diffusion_moss_image import MOSSImagePipeline, MOSSImageTransformer

    for method in ("load_lora_weights", "set_adapters", "unload_lora_weights", "get_list_adapters"):
        assert hasattr(MOSSImagePipeline, method)
    assert hasattr(MOSSImageTransformer, "load_lora_adapter")
    assert dl.supports_lora(
        engine = "diffusers", family = "moss-image", model_kind = "pipeline", transformer_quant = None
    )


def test_a_family_without_a_lora_loader_is_gated_off(monkeypatch):
    """The gate for an in-tree pipeline with no LoRA loader, exercised on MOSS-Image as if it still had none."""
    import threading

    pytest.importorskip("torch")
    pytest.importorskip("diffusers")

    from core.inference.diffusion_families import detect_family

    monkeypatch.setattr(dl, "_DIFFUSERS_LORA_UNSUPPORTED_FAMILIES", ("moss-image",))
    for quant in (None, "int8", "fp8"):
        assert not dl.supports_lora(
            engine = "diffusers", family = "moss-image", model_kind = "pipeline", transformer_quant = quant
        )
    assert dl.supports_lora(
        engine = "diffusers", family = "flux.1", model_kind = "pipeline", transformer_quant = None
    )
    fam = detect_family("OpenMOSS-Team/MOSS-Image-SFT")
    assert fam is not None and fam.name == "moss-image"

    backend = _backend()
    monkeypatch.setattr(backend, "validate_load_request", lambda *a, **k: fam)
    # Refused before anything loads; a weight-0 selection is not active and is not refused here.
    for load in (backend.begin_load, backend.load_pipeline):
        with pytest.raises(ValueError, match = "no LoRA loader"):
            load("OpenMOSS-Team/MOSS-Image-SFT", loras = [("styleA", 1.0)])
    # A generation-time selection on a loaded MOSS pipe is refused the same way, for every quant.
    for quant in (None, "int8"):
        state = types.SimpleNamespace(
            pipe = _FakePipe(), family = fam, kind = "pipeline", transformer_quant = quant, hf_token = None
        )
        with pytest.raises(ValueError, match = "no LoRA loader"):
            backend._apply_loras(state, [("styleA", 1.0)], threading.Event())
        backend._apply_loras(state, [("styleA", 0.0)], threading.Event())


def _peft_add_adapter(layer, name, config):
    # PEFT >= 0.19 takes ``config``; 0.18 takes every option positionally (``use_rslora`` required). Pass by keyword
    # what the installed signature names, read off ``config``, so the helper holds across PEFT 0.18.0 -> 0.20.0.
    import inspect

    known = {"r": config.r, "lora_alpha": config.lora_alpha, "config": config}
    kwargs = {}
    for param in list(inspect.signature(layer.update_layer).parameters.values())[1:]:
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.name in known:
            kwargs[param.name] = known[param.name]
        elif hasattr(config, param.name):
            kwargs[param.name] = getattr(config, param.name)
    layer.update_layer(name, **kwargs)


def _peft_two_adapter_pipe():
    # A real PEFT LoRA Linear carrying two baked adapters, behind a pipe whose set_adapters does what diffusers does.
    import torch
    from peft import LoraConfig
    from peft.tuners.lora.layer import Linear

    torch.manual_seed(0)
    config = LoraConfig(r = 2, lora_alpha = 4, lora_dropout = 0.0, init_lora_weights = False)
    layer = Linear(
        torch.nn.Linear(8, 8, bias = False),
        "a",
        config = config,
        r = 2,
        lora_alpha = 4,
        init_lora_weights = False,
    )
    _peft_add_adapter(layer, "b", config)
    layer.set_adapter(["a", "b"])
    layer.eval()

    class _Pipe:
        transformer = torch.nn.Sequential(layer)

        def set_adapters(
            self,
            names,
            adapter_weights = None,
        ):
            layer.set_adapter(list(names))
            for name, weight in zip(names, adapter_weights):
                layer.set_scale(name, weight)

    return _Pipe(), layer


def test_baked_lora_subset_and_weight_changes_keep_compiled_graphs(monkeypatch):
    # A baked int8/fp8 load keeps its adapters, so a subset / weight change only moves scales. PEFT's float scale is
    # a Dynamo guard (self.scaling['b'] == 1.0) and a CUDA-graph kernel argument: each change recompiled and dropped
    # every captured graph. Pinned as device tensors, the first prompt's graph serves every selection.
    import threading

    import torch
    from torch._dynamo.testing import CompileCounter

    from core.inference import diffusion as diff

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    resets = []
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: resets.append(handles))
    b = _backend()
    pipe, layer = _peft_two_adapter_pipe()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = ()
    pipe._unsloth_loras = b._resolve_lora_set(
        [("a", 1.0), ("b", 1.0)], family = "flux.1", hf_token = None
    )
    pipe._unsloth_loras_baked = True
    # What the load does once the denoiser is placed (absent before the fix: the floats stay).
    getattr(diff, "_pin_baked_lora_scales", lambda *_: 0)(pipe, "cpu")

    x = torch.randn(3, 8)

    def expected(wa, wb):
        with torch.no_grad():
            out = layer.base_layer(x)
            for name, w in (("a", wa), ("b", wb)):
                out = out + layer.lora_B[name](layer.lora_A[name](x)) * (w * 4 / 2)
            return out

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(pipe.transformer, backend = counter)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), expected(1.0, 1.0))
        compiled(x)
    assert counter.frame_count == 1

    for loras, wa, wb in (
        ([("a", 1.0)], 1.0, 0.0),  # subset: b omitted
        ([("a", 1.0), ("b", 1.0)], 1.0, 1.0),  # back
        ([("b", 0.5)], 0.0, 0.5),  # the other subset, new weight
        ([("a", 0.7), ("b", 1.0)], 0.7, 1.0),  # weight tweak
        ([("a", 1.0), ("b", 1.0)], 1.0, 1.0),
    ):
        b._apply_loras(state, loras, threading.Event())
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), expected(wa, wb))
        assert [w for (_n, _p, w) in pipe._unsloth_loras] == [wa, wb]
    assert counter.frame_count == 1  # no recompile
    assert resets == []  # no captured graph dropped
    # Every adapter off bypasses the layers (the plain load's graph): one more frame, compiled once, then reused.
    for loras, wa, wb in (([], 0.0, 0.0), ([("a", 1.0), ("b", 1.0)], 1.0, 1.0), ([], 0.0, 0.0)):
        b._apply_loras(state, loras, threading.Event())
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), expected(wa, wb))
    assert counter.frame_count == 2
    assert len(resets) == 3
    torch._dynamo.reset()


def test_baked_lora_at_weight_zero_compiles_to_the_plain_load(monkeypatch):
    # A baked adapter at scale 0 adds an exact zero, so eager matched a load without it, but compiled it did not: the
    # LoRA term changed inductor's fusion and so where bf16 intermediates round (Z-Image LPIPS 0.017 on L4). Every
    # adapter at 0 now bypasses the layers, so the compiled forward is bit-identical to the plain one.
    import copy
    import threading

    import torch
    from peft import LoraConfig, inject_adapter_in_model

    from core.inference import diffusion as diff

    if not _inductor_builds_cpu_kernels():
        pytest.skip("inductor needs a host C++ compiler to build CPU kernels")
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: None)

    class Block(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.norm = torch.nn.LayerNorm(d, elementwise_affine = False)
            self.to_q = torch.nn.Linear(d, d)
            self.ff1 = torch.nn.Linear(d, 4 * d)
            self.ff2 = torch.nn.Linear(4 * d, d)
            self.gate = torch.nn.Parameter(torch.randn(d) * 0.5)

        def forward(self, x):
            x = x + self.gate * self.to_q(self.norm(x))
            act = torch.nn.functional.gelu(self.ff1(self.norm(x)), approximate = "tanh")
            return x + self.ff2(act)

    torch.manual_seed(0)
    plain = torch.nn.Sequential(*[Block(64) for _ in range(2)]).to(torch.bfloat16).eval()
    baked = copy.deepcopy(plain)
    inject_adapter_in_model(
        LoraConfig(r = 4, lora_alpha = 4, target_modules = ["to_q", "ff1", "ff2"]),
        baked,
        adapter_name = "a",
    )
    for name, param in baked.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std = 0.1)
    baked.to(torch.bfloat16).eval()

    class _Pipe:
        transformer = baked

    pipe = _Pipe()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = ()
    b = _backend()
    pipe._unsloth_loras = b._resolve_lora_set([("a", 1.0)], family = "flux.1", hf_token = None)
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 6

    x = torch.randn(2, 32, 64, dtype = torch.bfloat16)
    torch._dynamo.reset()
    try:
        with torch.no_grad():
            want = torch.compile(plain, backend = "inductor")(x)
            compiled = torch.compile(baked, backend = "inductor")
            with_lora = compiled(x)
            assert not torch.equal(with_lora, want)  # the adapter applies at weight 1
            b._apply_loras(state, [], threading.Event())
            assert torch.equal(compiled(x), want)
            b._apply_loras(state, [("a", 1.0)], threading.Event())
            assert torch.equal(compiled(x), with_lora)
    finally:
        torch._dynamo.reset()


def test_pinned_lora_scale_falls_back_when_a_scale_is_rewritten(monkeypatch):
    # Something rewriting a pinned scale as a float (a direct set_adapters) drops the pin: the next change takes the
    # set_adapters + graph reset path again instead of writing into a tensor the forward no longer reads.
    import threading

    from core.inference import diffusion as diff

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    resets = []
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: resets.append(handles))
    b = _backend()
    pipe, layer = _peft_two_adapter_pipe()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = ()
    pipe._unsloth_loras = b._resolve_lora_set(
        [("a", 1.0), ("b", 1.0)], family = "flux.1", hf_token = None
    )
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 2
    # Idempotent: a second call pins nothing.
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 0
    layer.set_scale("b", 1.0)
    b._apply_loras(state, [("a", 1.0)], threading.Event())
    assert layer.scaling["b"] == 0.0
    assert len(resets) == 1


def test_pin_declines_weights_off_the_target_device():
    from core.inference import diffusion as diff

    pipe, layer = _peft_two_adapter_pipe()
    pipe._unsloth_loras = (("a", "/a", 1.0), ("b", "/b", 1.0))
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cuda") == 0
    assert isinstance(layer.scaling["a"], float)


def test_replica_fingerprint_sees_an_in_place_scale_write():
    from core.inference import diffusion as diff
    from core.inference.diffusion_multigpu import weights_fingerprint

    pipe, _layer = _peft_two_adapter_pipe()
    pipe._unsloth_loras = (("a", "/a", 1.0), ("b", "/b", 1.0))
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 2
    before = weights_fingerprint(pipe.transformer)
    assert weights_fingerprint(pipe.transformer) == before
    assert diff._set_pinned_lora_scales(pipe, {"a": 1.0})
    assert weights_fingerprint(pipe.transformer) != before


def test_pinned_lora_change_also_sets_the_text_encoder_scales(monkeypatch):
    # A LoRA file can carry text-encoder weights too. The pinned path skips set_adapters, so it has to set the text
    # encoder's scales itself, or prompts encode with the bake-time weight while the marker names the new one.
    import threading

    import torch
    from peft import LoraConfig
    from peft.tuners.lora.layer import Linear

    from core.inference import diffusion as diff

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: None)
    pipe, _layer = _peft_two_adapter_pipe()
    config = LoraConfig(r = 2, lora_alpha = 4, lora_dropout = 0.0, init_lora_weights = False)
    te = Linear(
        torch.nn.Linear(8, 8, bias = False),
        "a",
        config = config,
        r = 2,
        lora_alpha = 4,
        init_lora_weights = False,
    )
    _peft_add_adapter(te, "b", config)
    pipe.components = {"transformer": pipe.transformer, "text_encoder": torch.nn.Sequential(te)}
    b = _backend()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = ()
    pipe._unsloth_loras = b._resolve_lora_set(
        [("a", 1.0), ("b", 1.0)], family = "flux.1", hf_token = None
    )
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 2
    b._apply_loras(state, [("a", 0.5)], threading.Event())
    assert te.scaling == {"a": 1.0, "b": 0.0}  # 0.5 * alpha / r, and the omitted adapter off


def _peft_embedding(name = "a"):
    import torch
    from peft import LoraConfig
    from peft.tuners.lora.layer import Embedding

    config = LoraConfig(r = 2, lora_alpha = 4, lora_dropout = 0.0, init_lora_weights = False)
    return Embedding(
        torch.nn.Embedding(10, 8),
        name,
        config = config,
        r = 2,
        lora_alpha = 4,
        init_lora_weights = False,
    )


def test_pin_declines_a_denoiser_lora_it_cannot_pin(monkeypatch):
    # A PEFT Embedding keeps its factors in lora_embedding_A/B, not lora_B. Pinning only the Linear would make a
    # weight change skip set_adapters and leave the embedding at its bake-time scale: decline, keep floats.
    import torch

    from core.inference import diffusion as diff

    pipe, layer = _peft_two_adapter_pipe()
    emb = _peft_embedding()
    pipe.transformer = torch.nn.Sequential(layer, emb)
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 0
    assert not getattr(pipe, diff._PINNED_LORA_SCALES_ATTR, None)
    assert all(not isinstance(v, torch.Tensor) for v in layer.scaling.values())
    assert diff._set_pinned_lora_scales(pipe, {"a": 0.5}) is False


def test_pinned_lora_change_also_sets_a_text_encoder_embedding_scale(monkeypatch):
    # The side layers include a text encoder's PEFT Embedding (no lora_B entry), so its scale follows the change.
    import torch

    from core.inference import diffusion as diff

    pipe, _layer = _peft_two_adapter_pipe()
    emb = _peft_embedding()
    pipe.components = {"transformer": pipe.transformer, "text_encoder": torch.nn.Sequential(emb)}
    pipe._unsloth_loras_baked = True
    assert diff._pin_baked_lora_scales(pipe, "cpu") == 2
    assert diff._set_pinned_lora_scales(pipe, {"a": 0.5}) is True
    assert emb.scaling == {"a": 1.0}  # 0.5 * alpha / r


def _real_file_specs(monkeypatch, root):
    """resolve_specs over real files under ``root``, so the adapter files can be stat'ed and rewritten."""
    for stem in ("styleA", "styleB"):
        (root / f"{stem}.safetensors").write_bytes(stem.encode() * 8)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(
                i, dl.sanitize_alias(i), str(root / f"{i}.safetensors"), "safetensors", w
            )
            for i, w in specs
        ],
    )


def test_diffusers_weight_only_change_sets_scales_without_reloading(monkeypatch, tmp_path):
    import threading

    from core.inference import diffusion as diffusion_mod

    _real_file_specs(monkeypatch, tmp_path)
    resets: list = []
    invalidated: list = []
    monkeypatch.setattr(
        diffusion_mod.cuda_graph, "reset_all", lambda handles: resets.append(handles)
    )
    monkeypatch.setattr(
        diffusion_mod, "invalidate_cfg_replica", lambda pipe, why, log: invalidated.append(why)
    )
    pipe = _FakePipe()
    b = _backend()
    state = _fake_state(pipe)
    b._apply_loras(state, [("styleA", 1.0), ("styleB", 0.5)], threading.Event())
    loaded = list(pipe.loaded)
    resets.clear()
    invalidated.clear()

    b._apply_loras(state, [("styleA", 0.6), ("styleB", 0.5)], threading.Event())

    assert pipe.unloaded == 0
    assert pipe.loaded == loaded
    assert pipe.active == (["styleA", "styleB"], [0.6, 0.5])
    assert [(n, w) for n, _p, w in pipe._unsloth_loras] == [("styleA", 0.6), ("styleB", 0.5)]
    # Scales are Python values a captured graph or a CFG replica bakes in, so both are still dropped.
    assert len(resets) == 1 and len(invalidated) == 1


def test_diffusers_weight_only_change_matches_a_fresh_load(monkeypatch, tmp_path):
    import threading

    _real_file_specs(monkeypatch, tmp_path)
    fast, fresh = _FakePipe(), _FakePipe()
    b = _backend()
    b._apply_loras(_fake_state(fast), [("styleA", 1.0)], threading.Event())
    b._apply_loras(_fake_state(fast), [("styleA", 0.3)], threading.Event())
    b._apply_loras(_fake_state(fresh), [("styleA", 0.3)], threading.Event())
    assert fast.active == fresh.active
    assert fast.loaded == fresh.loaded
    assert fast._unsloth_loras == fresh._unsloth_loras


def test_diffusers_weight_change_reloads_a_rewritten_adapter_file(monkeypatch, tmp_path):
    import threading

    _real_file_specs(monkeypatch, tmp_path)
    pipe = _FakePipe()
    b = _backend()
    b._apply_loras(_fake_state(pipe), [("styleA", 1.0)], threading.Event())
    target = tmp_path / "styleA.safetensors"
    st = target.stat()
    target.write_bytes(b"retrained adapter, same name")
    os.utime(target, ns = (st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    b._apply_loras(_fake_state(pipe), [("styleA", 0.5)], threading.Event())

    assert pipe.unloaded == 1
    assert pipe.loaded == [(str(target), "styleA")]
    assert pipe.active == (["styleA"], [0.5])


@pytest.mark.parametrize(
    "first, second",
    [
        ([("styleA", 1.0), ("styleB", 0.5)], [("styleB", 0.5), ("styleA", 0.6)]),
        ([("styleA", 1.0), ("styleB", 0.5)], [("styleA", 0.6)]),
        ([("styleA", 1.0)], [("styleB", 0.6)]),
    ],
)
def test_diffusers_adapter_set_change_still_reloads(monkeypatch, tmp_path, first, second):
    import threading

    _real_file_specs(monkeypatch, tmp_path)
    pipe = _FakePipe()
    b = _backend()
    b._apply_loras(_fake_state(pipe), first, threading.Event())
    b._apply_loras(_fake_state(pipe), second, threading.Event())
    assert pipe.unloaded == 1
    assert [n for _p, n in pipe.loaded] == [i for i, _w in second]
    assert pipe.active == ([i for i, _w in second], [w for _i, w in second])


def test_diffusers_weight_change_after_clear_reloads(monkeypatch, tmp_path):
    import threading

    _real_file_specs(monkeypatch, tmp_path)
    pipe = _FakePipe()
    b = _backend()
    b._apply_loras(_fake_state(pipe), [("styleA", 1.0)], threading.Event())
    b._apply_loras(_fake_state(pipe), [], threading.Event())
    b._apply_loras(_fake_state(pipe), [("styleA", 0.5)], threading.Event())
    assert pipe.unloaded == 1
    assert pipe.loaded == [(str(tmp_path / "styleA.safetensors"), "styleA")]
    assert pipe.active == (["styleA"], [0.5])


def test_diffusers_weight_change_on_a_streamed_graph_keeps_the_reload(monkeypatch, tmp_path):
    import threading

    _real_file_specs(monkeypatch, tmp_path)
    pipe = _FakePipe()
    b = _backend()
    state = _fake_state(pipe)
    b._apply_loras(state, [("styleA", 1.0)], threading.Event())
    state.cuda_graphs = (types.SimpleNamespace(placement = types.SimpleNamespace(mode = "group")),)
    b._apply_loras(state, [("styleA", 0.5)], threading.Event())
    assert pipe.unloaded == 1
    assert pipe.active == (["styleA"], [0.5])


def test_diffusers_weight_change_falls_back_to_reload_when_set_adapters_fails(
    monkeypatch, tmp_path
):
    import threading

    _real_file_specs(monkeypatch, tmp_path)

    class _FlakyPipe(_FakePipe):
        fail_next = False

        def set_adapters(
            self,
            names,
            adapter_weights = None,
        ):
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("adapter missing")
            super().set_adapters(names, adapter_weights)

    pipe = _FlakyPipe()
    b = _backend()
    b._apply_loras(_fake_state(pipe), [("styleA", 1.0)], threading.Event())
    pipe.fail_next = True
    b._apply_loras(_fake_state(pipe), [("styleA", 0.5)], threading.Event())
    assert pipe.unloaded == 1
    assert pipe.active == (["styleA"], [0.5])
    assert [(n, w) for n, _p, w in pipe._unsloth_loras] == [("styleA", 0.5)]


@pytest.mark.parametrize("baked", [True, False])
def test_a_lokr_only_weight_change_keeps_the_cuda_graphs(monkeypatch, tmp_path, baked):
    """A LoKR-only strength change (or disable) writes scale tensors in place: graphs kept, CFG replica dropped."""
    import threading

    from core.inference import diffusion as diffusion_mod
    from core.inference import diffusion_lora_files as lf

    _real_file_specs(monkeypatch, tmp_path)
    resets: list = []
    invalidated: list = []
    monkeypatch.setattr(
        diffusion_mod.cuda_graph, "reset_all", lambda handles: resets.append(handles)
    )
    monkeypatch.setattr(
        diffusion_mod, "invalidate_cfg_replica", lambda pipe, why, log = None: invalidated.append(why)
    )
    # The scale mirror copies PEFT scales only, so even a mirror that lines up must not keep the replica.
    monkeypatch.setattr(
        diffusion_mod, "mirror_cfg_replica_adapter_scales", lambda pipe, log = None: True
    )
    torch = pytest.importorskip("torch")
    block = torch.nn.ModuleDict({"q": torch.nn.Linear(24, 36, bias = False)})
    adapter = lf.KronAdapter(block, block["q"], torch.randn(4, 3), torch.randn(9, 8), 1.0)
    pipe = _FakePipe()
    pipe.__dict__[lf.KRON_ATTR] = {"styleA": [adapter]}
    pipe.__dict__[lf.KRON_ONLY_ATTR] = {"styleA"}
    b = _backend()
    state = _fake_state(pipe, quant = "int8" if baked else None)
    pipe._unsloth_loras = b._resolve_lora_set([("styleA", 1.0)], family = "flux.1", hf_token = None)
    pipe._unsloth_loras_baked = baked
    if not baked:
        monkeypatch.setattr(diffusion_mod, "_lora_weights_only_change", lambda *a: True)
        monkeypatch.setattr(diffusion_mod, "_lora_load_block_reason", lambda pipe: None)

    b._apply_loras(state, [("styleA", 0.4)], threading.Event())
    assert float(getattr(block["q"], adapter.prefix + "_scale")) == pytest.approx(0.4)
    if baked:
        b._apply_loras(state, [], threading.Event())  # disabling every adapter
        assert float(getattr(block["q"], adapter.prefix + "_scale")) == 0.0
    assert resets == []
    assert invalidated


def _roomy_host(monkeypatch):
    from core.inference import diffusion_lora_files, diffusion_memory
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    # No group offloading on a resident merge; the refresh imports diffusers, absent on CPU CI.
    monkeypatch.setattr(diffusion_lora_files, "_refresh_group_offload", lambda roots: None)


def test_merged_quant_file_adapters_change_weight_in_place_with_no_recompile(monkeypatch):
    """Quantized single-file adapters merged at load change weight in place: no recompile, no
    dropped graph; weight 0 is exactly the base weights."""
    import threading

    import torch
    from torch._dynamo.testing import CompileCounter

    from core.inference import diffusion as diff
    from core.inference import diffusion_lora_files as lf
    from core.inference import diffusion_lora_quant_merge as qm

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    resets = []
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: resets.append(handles))
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 8, bias = False)).requires_grad_(False)
    base = net[0].weight.detach().clone()

    class _Pipe:
        transformer = net
        components = {"transformer": net}

        def unload_lora_weights(self):
            pass

    pipe = _Pipe()
    w1, w2 = torch.randn(2, 2) * 0.1, torch.randn(4, 8) * 0.1
    pipe.__dict__[lf.KRON_ATTR] = {"a": [lf.KronAdapter(net, net[0], w1, w2, 1.0)]}
    pipe.__dict__[lf.KRON_ONLY_ATTR] = {"a"}
    b = _backend()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = ()
    pipe._unsloth_loras = b._resolve_lora_set([("a", 1.0)], family = "flux.1", hf_token = None)
    pipe._unsloth_loras_baked = True
    _roomy_host(monkeypatch)
    assert qm.merge(pipe, [net], {"a": 1.0}, "cpu")
    assert type(net[0]) is torch.nn.Linear

    x = torch.randn(3, 16)
    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(net, backend = counter)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), x @ (base + torch.kron(w1, w2)).T)
    for loras, w in (([("a", 0.4)], 0.4), ([], 0.0), ([("a", 1.0)], 1.0)):
        b._apply_loras(state, loras, threading.Event())
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), x @ (base + w * torch.kron(w1, w2)).T)
        assert [wt for (_n, _p, wt) in pipe._unsloth_loras] == [w]
        if not w:
            assert torch.equal(net[0].weight, base)
    assert counter.frame_count == 1
    assert resets == []
    torch._dynamo.reset()


def _merged_lokr_pipe(monkeypatch):
    from core.inference import diffusion_lora_files as lf
    from core.inference import diffusion_lora_quant_merge as qm

    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 8, bias = False)).requires_grad_(False)

    class _Pipe:
        transformer = net
        components = {"transformer": net}

        def unload_lora_weights(self):
            pass

    pipe = _Pipe()
    pipe.__dict__[lf.KRON_ATTR] = {
        "a": [lf.KronAdapter(net, net[0], torch.randn(2, 2), torch.randn(4, 8), 1.0)]
    }
    pipe.__dict__[lf.KRON_ONLY_ATTR] = {"a"}
    b = _backend()
    state = _fake_state(pipe, quant = "int8")
    state.cuda_graphs = ()
    pipe._unsloth_loras = b._resolve_lora_set([("a", 1.0)], family = "flux.1", hf_token = None)
    pipe._unsloth_loras_baked = True
    _roomy_host(monkeypatch)
    assert qm.merge(pipe, [net], {"a": 1.0}, "cpu")
    return b, state, pipe, net


def test_a_failed_remerge_records_the_adapters_as_off(monkeypatch):
    """A re-merge that fails (an OOM) leaves the base weights: the recorded weights say so, the CFG replica is dropped,
    and asking for the old weight again merges again instead of matching a stale record."""
    import threading

    from core.inference import diffusion as diff
    from core.inference import diffusion_lora_quant_merge as qm

    b, state, pipe, net = _merged_lokr_pipe(monkeypatch)
    base = qm.set_weights(pipe, {}) and net[0].weight.detach().clone()
    qm.set_weights(pipe, {"a": 1.0})
    invalidated = []
    monkeypatch.setattr(diff, "invalidate_cfg_replica", lambda *a, **k: invalidated.append(a[1]))
    real = qm._requant_
    monkeypatch.setattr(
        qm, "_requant_", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    )
    with pytest.raises(ValueError, match = "Could not apply the new LoRA weights"):
        b._apply_loras(state, [("a", 0.5)], threading.Event())
    assert [w for (_n, _p, w) in pipe._unsloth_loras] == [0.0]
    assert invalidated and __import__("torch").equal(net[0].weight, base)
    monkeypatch.setattr(qm, "_requant_", real)
    b._apply_loras(state, [("a", 1.0)], threading.Event())
    assert [w for (_n, _p, w) in pipe._unsloth_loras] == [1.0]
    assert not __import__("torch").equal(net[0].weight, base)


def test_merged_adapters_on_an_offloaded_load_need_a_reload(monkeypatch):
    import threading

    b, state, pipe, _net = _merged_lokr_pipe(monkeypatch)
    state.offload_policy = "group"
    with pytest.raises(ValueError, match = "Reload the model with the LoRA selection"):
        b._apply_loras(state, [("a", 0.5)], threading.Event())
    assert [w for (_n, _p, w) in pipe._unsloth_loras] == [1.0]


def test_hunyuanimage_21_is_gated_off_for_lora():
    """diffusers' HunyuanImagePipeline has no LoRA loader: refuse up front, not with an AttributeError mid-generate."""
    assert not dl.diffusers_lora_family_supported("hunyuanimage-2.1")
    for quant in (None, "int8", "fp8"):
        assert not dl.supports_lora(
            engine = "diffusers",
            family = "hunyuanimage-2.1",
            model_kind = "pipeline",
            transformer_quant = quant,
        )
        assert "no LoRA loader" in dl.lora_unavailable_reason(
            engine = "diffusers",
            family = "hunyuanimage-2.1",
            model_kind = "pipeline",
            transformer_quant = quant,
        )


# Families not checkable via ``getattr(diffusers, pipeline_class)``; any other missing class fails.
_LORA_LOADER_CHECK_EXCEPTIONS = {
    "flux.3-klein-base": "modular pipeline in diffusers 0.42+ only; its loader is asserted when the class imports",
    "flux.3-klein": "modular pipeline in diffusers 0.42+ only; its loader is asserted when the class imports",
    "moss-image": "in-tree MOSSImagePipeline with its own loader methods, asserted below",
    "minimax-h3-image": "in-tree pipeline; Studio merges its adapters at load, there is no per-generation loader",
}


def test_every_diffusers_pipeline_family_has_a_lora_loader_or_is_gated_off():
    """A family whose diffusers pipeline class lacks load_lora_weights must be listed as unsupported."""
    diffusers = pytest.importorskip("diffusers")
    from core.inference.diffusion_families import _FAMILIES

    missing, unchecked = [], []
    for fam in _FAMILIES:
        name = getattr(fam, "pipeline_class", None)
        if not name or not dl.diffusers_lora_family_supported(fam.name):
            continue  # already gated off
        try:
            cls = getattr(diffusers, name, None)
        except Exception as exc:  # noqa: BLE001 - the pipeline's own imports fail in this environment
            pytest.skip(f"cannot import diffusers.{name}: {exc}")
        if cls is None and fam.name == "ideogram-4.6":
            from core.inference.diffusion_ideogram4_6 import pipeline_class
            cls = (
                pipeline_class()
            )  # diffusers releases without the 4.6 pipeline run the vendored copy
        if cls is None:
            if fam.name not in _LORA_LOADER_CHECK_EXCEPTIONS:
                unchecked.append(f"{fam.name} ({name})")
            continue
        if not hasattr(cls, "load_lora_weights"):
            missing.append(fam.name)
    assert unchecked == [], "pipeline class missing from diffusers and not an allowed exception"
    assert missing == []


def test_ideogram46_lora_gated_on_the_resolved_pipeline_loader(monkeypatch):
    """Ideogram 4.6's LoRA support follows the pipeline class it actually runs: the vendored copy has no loader on
    diffusers releases without Ideogram46LoraLoaderMixin, so an active adapter is refused before load."""
    pytest.importorskip("diffusers")
    from core.inference import diffusion as dmod
    from core.inference.diffusion_ideogram4_6 import pipeline_class

    has_loader = callable(getattr(pipeline_class(), "load_lora_weights", None))
    assert dl.diffusers_lora_family_supported("ideogram-4.6") is has_loader
    assert dl.diffusers_lora_family_supported("Ideogram-4.6") is has_loader
    fam = types.SimpleNamespace(name = "ideogram-4.6", label = "Ideogram 4.6")
    loras = [{"path": "style.safetensors", "weight": 1.0}]
    if has_loader:
        dmod._refuse_lora_without_loader(fam, loras)
    else:
        with pytest.raises(ValueError, match = "no LoRA loader"):
            dmod._refuse_lora_without_loader(fam, loras)
    # Both answers, independent of the installed diffusers.
    monkeypatch.setattr(dl, "_in_tree_pipeline_has_lora_loader", lambda fam: False)
    assert not dl.diffusers_lora_family_supported("ideogram-4.6")
    assert dl.lora_unavailable_reason(
        engine = "diffusers", family = "ideogram-4.6", model_kind = None, transformer_quant = None
    )
    monkeypatch.setattr(dl, "_in_tree_pipeline_has_lora_loader", lambda fam: True)
    assert dl.diffusers_lora_family_supported("ideogram-4.6")
    assert dl.diffusers_lora_family_supported("flux.1-dev")


def test_lora_loader_check_exceptions_hold():
    """Each allowed exception is true: in-tree MOSS carries the loader, and FLUX.3 has one wherever it imports."""
    from core.inference.diffusion_families import _FAMILIES

    names = {fam.name for fam in _FAMILIES}
    assert set(_LORA_LOADER_CHECK_EXCEPTIONS) <= names
    # The in-tree MOSS pipeline subclasses diffusers' mixins, so it imports only where diffusers does.
    diffusers = pytest.importorskip("diffusers")
    from core.inference.diffusion_moss_image import MOSSImagePipeline

    for method in ("load_lora_weights", "set_adapters", "unload_lora_weights"):
        assert callable(getattr(MOSSImagePipeline, method, None)), method
    for fam in _FAMILIES:
        if fam.name.startswith("flux.3"):
            cls = getattr(diffusers, fam.pipeline_class, None)
            if cls is not None:
                assert hasattr(cls, "load_lora_weights"), fam.name


def test_planned_bare_repo_adapter_loads_from_the_original_cache(tmp_path, monkeypatch):
    # The planner can see the default Hub cache after a change of the Models directory.
    repo = "owner/adapter"
    filename = "style.safetensors"
    old = tmp_path / "old"
    old.mkdir()
    (old / filename).write_bytes(b"adapter")
    monkeypatch.setattr(dl, "_catalog_by_id", lambda: {})
    monkeypatch.setattr(
        "utils.hf_cache_settings.get_hf_cache_paths",
        lambda: types.SimpleNamespace(hub_cache = tmp_path / "new"),
    )

    def snapshot(repo_id, *, cache_dir, local_files_only, **kwargs):
        assert repo_id == repo and local_files_only
        if cache_dir is not None:
            raise FileNotFoundError(repo)
        return str(old)

    def cached(repo_id, name, token, **kwargs):
        assert kwargs["local_files_only"] and kwargs["reuse_other_cache_root"]
        assert repo_id == repo and name == filename
        return str(old / name)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(dl, "hf_hub_download_with_xet_fallback", cached)
    monkeypatch.setattr("huggingface_hub.HfApi.list_repo_files", lambda *a, **kw: [filename])
    plan = dl.lora_plan_files([(repo, 1)], family = None, hf_token = None)
    assert plan == {repo: [filename]}
    assert dl.resolve_one(repo, 1, local_files_only = True).path == str(old / filename)
