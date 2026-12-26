# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cancel during a load that quantizes the model itself stops between two layers, and reports the cancel instead of a
failed quantization."""

from __future__ import annotations

import json
import threading
import time
import types

import pytest
import torch
from torch import nn


class _Attn(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.to_q = nn.Linear(width, width, bias = False, dtype = torch.bfloat16)
        self.to_k = nn.Linear(width, width, bias = False, dtype = torch.bfloat16)
        self.to_v = nn.Linear(width, width, bias = False, dtype = torch.bfloat16)


class _Block(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.attn = _Attn(width)


class _MiniFlux2Transformer(nn.Module):
    def __init__(
        self,
        n_blocks: int = 4,
        width: int = 512,
    ) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(in_channels = 64, joint_attention_dim = 512)
        self.transformer_blocks = nn.ModuleList([_Block(width) for _ in range(n_blocks)])

    @classmethod
    def load_config(cls, *args, **kwargs):
        return {"n_blocks": 4, "width": 512}

    @staticmethod
    def _get_signature_keys(cls_arg):
        return ("n_blocks", "width"), ()

    @classmethod
    def from_config(cls, config):
        return cls(n_blocks = config.get("n_blocks", 4), width = config.get("width", 512))

    @property
    def dtype(self):
        return torch.bfloat16

    @property
    def device(self):
        return next(self.parameters()).device


class _MiniPipe:
    def __init__(self, transformer: nn.Module) -> None:
        self.transformer = transformer
        self.text_encoder = None
        self.vae = None
        self.scheduler = types.SimpleNamespace(config = {})
        self.components = {"transformer": transformer}

    def to(self, device):
        return self


def _cancel(backend, threads: list) -> None:
    """Cancel from another thread, as a request does: unload() waits until the load has left its step."""
    token = backend._load_token
    threads.append(threading.Thread(target = backend.unload, daemon = True))
    threads[-1].start()
    end = time.monotonic() + 20
    while backend._load_token == token and time.monotonic() < end:
        time.sleep(0.001)


def _cancel_finished(threads: list) -> None:
    for thread in threads:
        thread.join(20)
        assert not thread.is_alive(), "unload() still waits for the load"


def _write_local_pipeline(root) -> None:
    (root / "transformer").mkdir(parents = True, exist_ok = True)
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Flux2KleinPipeline",
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
            }
        )
    )
    (root / "transformer" / "config.json").write_text("{}")
    (root / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")


def _prepare_backend_load(monkeypatch, tmp_path, denoiser):
    diffusers = pytest.importorskip("diffusers")  # studio-vae-seam-guard.yml runs this file with it
    from core.inference import diffusion as dmod
    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_memory import DeviceMemory, MemoryPlan

    _write_local_pipeline(tmp_path)
    backend = DiffusionBackend()

    plan = MemoryPlan(
        requested_mode = "fast",
        offload_policy = "none",
        vae_tiling = False,
        vae_slicing = False,
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", 24000, 24576),
        estimates = {"model_dense_mib": 4000, "companion_dense_mib": 1000},
    )
    monkeypatch.setattr(DiffusionBackend, "_plan_memory", lambda self, *a, **k: plan)
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda: ("cuda", torch.bfloat16))
    monkeypatch.setattr(backend, "_dense_transformer_resident_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(dmod, "dense_transformer_supported", lambda target: True)
    monkeypatch.setattr(dmod, "_pipeline_quant_uncompilable_reason", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "resolve_prequant_source", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "denoiser_prequant_source", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "te_prequant_pipe_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(backend, "_pipeline_quant_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_save_pipeline_quant_to_cache", lambda *a, **k: None)

    class _FakeFlux2Transformer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return denoiser()

    class _FakeFlux2KleinPipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return _MiniPipe(kwargs.get("transformer") or denoiser())

    monkeypatch.setattr(diffusers, "Flux2Transformer2DModel", _FakeFlux2Transformer, raising = False)
    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", _FakeFlux2KleinPipeline, raising = False)
    return backend


@pytest.mark.parametrize("cancel_at", ["rotate", "quantize"])
def test_load_pipeline_torchao_convrot_int8_stops_between_linears(monkeypatch, tmp_path, cancel_at):
    """Cancel during DiffusionBackend.load_pipeline stops ConvRot / quantize_ after 2 Linears."""
    from core.inference import diffusion as dmod
    from core.inference import diffusion_convrot as convrot
    from core.inference import diffusion_transformer_quant as tq

    denoiser = _MiniFlux2Transformer(n_blocks = 4, width = 512)  # 12 linears
    backend = _prepare_backend_load(monkeypatch, tmp_path, lambda: denoiser)

    for mod in (dmod, tq):
        monkeypatch.setattr(mod, "native_quant_scheme", lambda *a, **k: None)
        monkeypatch.setattr(mod, "fp16_card_native_scheme", lambda *a, **k: None)
        monkeypatch.setattr(mod, "select_transformer_quant_scheme", lambda *a, **k: "int8")

    threads: list = []
    rotated_count = [0]
    quantized_count = [0]
    real_rotate_weight = convrot.rotate_convrot_weight_

    def counted_rotate(module, group_size = 256):
        rotated_count[0] += 1
        real_rotate_weight(module, group_size)
        if cancel_at == "rotate" and rotated_count[0] == 2:
            _cancel(backend, threads)

    def fake_quantize_(
        model,
        config,
        filter_fn = None,
    ):
        for fqn, mod in model.named_modules():
            if filter_fn is None or filter_fn(mod, fqn):
                quantized_count[0] += 1
                mod._unsloth_test_quantized = True
                if cancel_at == "quantize" and quantized_count[0] == 2:
                    _cancel(backend, threads)

    import torchao.quantization as ao_q

    monkeypatch.setattr(convrot, "rotate_convrot_weight_", counted_rotate)
    monkeypatch.setattr(ao_q, "quantize_", fake_quantize_)
    monkeypatch.setattr(tq, "_make_quant_config", lambda *a, **k: object())
    monkeypatch.setattr(
        tq,
        "transformer_is_quantised",
        lambda m: any(getattr(sub, "_unsloth_test_quantized", False) for sub in m.modules()),
    )

    token = backend._load_token
    with pytest.raises(RuntimeError, match = "(?i)cancelled"):
        backend.load_pipeline(
            str(tmp_path),
            model_kind = "pipeline",
            family_override = "flux.2-klein",
            transformer_quant = "int8",
            local_files_only = True,
            _load_token = token,
        )
    _cancel_finished(threads)

    if cancel_at == "rotate":
        assert rotated_count[0] == 2, f"rotated {rotated_count[0]}/12 Linears after Cancel"
        assert quantized_count[0] == 0, f"ran quantize_ ({quantized_count[0]}) after Cancel"
    else:
        assert rotated_count[0] == 12
        assert quantized_count[0] == 2, f"quantized {quantized_count[0]}/12 Linears after Cancel"


def test_load_pipeline_native_w8a8_stops_between_linears_and_closes_mover(monkeypatch, tmp_path):
    """Cancel during native W8A8 denoiser quantization stops at Linear 2 and closes _HostLinearMover."""
    from core.inference import diffusion as dmod
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_transformer_quant as tq

    denoisers = [_MiniFlux2Transformer(n_blocks = 4, width = 512)]  # 12 linears
    backend = _prepare_backend_load(monkeypatch, tmp_path, lambda: denoisers[0])
    saved: list = []
    monkeypatch.setattr(
        backend, "_save_pipeline_quant_to_cache", lambda *a, **k: saved.append(a[0].transformer)
    )

    for mod in (dmod, tq):
        monkeypatch.setattr(mod, "native_quant_scheme", lambda *a, **k: "int8")
        monkeypatch.setattr(mod, "fp16_card_native_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "native_int8_act", lambda *a, **k: True)
    monkeypatch.setattr(dmod, "rdna_w8a8_host_quant_device", lambda *a, **k: torch.device("cpu"))

    threads: list = []
    built_count = [0]
    closed_count = [0]
    real_cls = nq.native_linear_class()
    real_close = nq._HostLinearMover.close

    def counted_cls(linear, *args, **kwargs):
        built_count[0] += 1
        out = real_cls(linear, *args, **kwargs)
        if built_count[0] == 2:
            _cancel(backend, threads)
        return out

    def counted_close(self, logger = None):
        closed_count[0] += 1
        return real_close(self, logger)

    monkeypatch.setattr(nq, "native_linear_class", lambda: counted_cls)
    monkeypatch.setattr(nq._HostLinearMover, "close", counted_close)

    def load():
        backend.load_pipeline(
            str(tmp_path),
            model_kind = "pipeline",
            family_override = "flux.2-klein",
            transformer_quant = "int8",
            local_files_only = True,
            _load_token = backend._load_token,
        )

    with pytest.raises(RuntimeError, match = "(?i)cancelled"):
        load()
    _cancel_finished(threads)

    assert built_count[0] == 2, f"built {built_count[0]}/12 native Linears after Cancel"
    assert closed_count[0] == 1, "expected _HostLinearMover.close() to run on Cancel"
    assert not saved, "a half-built model went to the quantized-model cache"

    def reached(*args, **kwargs):
        saved.append(args[0].transformer)
        raise RuntimeError("the next load converted the model")

    monkeypatch.setattr(backend, "_save_pipeline_quant_to_cache", reached)
    denoisers[0] = _MiniFlux2Transformer(n_blocks = 4, width = 512)
    with pytest.raises(RuntimeError, match = "the next load converted the model"):
        load()
    assert built_count[0] == 2 + 12
    assert sum(map(nq.is_native_linear, saved[0].modules())) == 12


def test_hop_loop_nvfp4_policy_and_te_quant_stop_and_propagate_cancel(monkeypatch):
    """_hop_loop, quantize_with_policy, and quantize_text_encoders stop between layers and never swallow Cancel."""
    from core.inference import diffusion_load_stop as stop
    from core.inference import diffusion_nvfp4_policy as nvfp4_pol
    from core.inference import diffusion_precision as prec
    from core.inference import diffusion_transformer_quant as tq
    import torchao.quantization as ao_q

    class _Cancelled(RuntimeError):
        pass

    # 1. _hop_loop stops after Linear 1, restores home, and never uploads Linear 3+.
    cancelled = [False]

    def check():
        if cancelled[0]:
            raise _Cancelled("Model load cancelled.")

    mods = [nn.Linear(64, 64) for _ in range(6)]
    uploaded, ran, returned = [], [], []
    for m in mods:
        orig_to = m.to
        m.to = lambda dev, _m = m, _o = orig_to: (returned.append((_m, str(dev))), _o(dev))[1]

    def fake_up(m):
        uploaded.append(m)
        return "cpu"

    def fake_fn(m):
        ran.append(m)
        if len(ran) == 1:
            cancelled[0] = True

    with stop.load_stop_scope(check), pytest.raises(_Cancelled):
        tq._hop_loop(mods, fake_fn, fake_up)
    assert len(ran) == 1
    assert len(uploaded) <= 2
    assert len(returned) == len(uploaded)

    # 2. quantize_with_policy stops inside nvfp4_filter after 2 Linears.
    cancelled[0] = False
    pol_seen = [0]

    def fake_quantize_pol(
        model,
        config,
        filter_fn = None,
    ):
        for fqn, mod in model.named_modules():
            if filter_fn(mod, fqn):
                pol_seen[0] += 1
                if pol_seen[0] == 2:
                    cancelled[0] = True

    monkeypatch.setattr(ao_q, "quantize_", fake_quantize_pol)
    monkeypatch.setattr(tq, "_make_quant_config", lambda *a, **k: object())
    monkeypatch.setattr(
        nvfp4_pol,
        "assign_precisions",
        lambda model, policy, **kw: {
            f"transformer_blocks.{i}.attn.to_q": nvfp4_pol.PRECISION_NVFP4 for i in range(4)
        },
    )
    denoiser = _MiniFlux2Transformer(n_blocks = 4, width = 512)
    dummy_pol = types.SimpleNamespace(policy_id = "test", version = 1)
    with stop.load_stop_scope(check), pytest.raises(_Cancelled):
        nvfp4_pol.quantize_with_policy(denoiser, dummy_pol)
    assert pol_seen[0] == 2

    # 3. quantize_text_encoders propagates Cancel instead of marking encoder as failed / fallback.
    cancelled[0] = False
    te_seen = [0]

    def fake_quantize_te(
        model,
        config,
        filter_fn = None,
    ):
        for fqn, mod in model.named_modules():
            if filter_fn(mod, fqn):
                te_seen[0] += 1
                if te_seen[0] == 2:
                    cancelled[0] = True

    monkeypatch.setattr(ao_q, "quantize_", fake_quantize_te)
    monkeypatch.setattr(prec, "te_quant_supported", lambda *a, **k: True)
    te_pipe = types.SimpleNamespace(text_encoder = _MiniFlux2Transformer(n_blocks = 4, width = 512))
    target = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)
    with stop.load_stop_scope(check), pytest.raises(_Cancelled):
        prec.quantize_text_encoders(
            te_pipe, target, mode = "fp8_dynamic", family = "flux.2-klein", offload_active = False
        )
    assert te_seen[0] == 2


def test_comfy_quant_single_file_load_stops_between_layers(monkeypatch, tmp_path):
    """load_comfy_quant_transformer stops between layers on Cancel instead of dequantizing the rest of the file."""
    from safetensors.torch import save_file
    from core.inference import diffusion_comfy_quant as cq
    from core.inference import diffusion_load_stop as stop

    class _Cancelled(RuntimeError):
        pass

    tensors = {}
    conf_bytes = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype = torch.uint8
    )
    for b in range(4):
        for proj in ("to_q", "to_k", "to_v"):
            stem = f"transformer_blocks.{b}.attn.{proj}"
            tensors[f"{stem}.weight"] = torch.ones((512, 512), dtype = torch.int8)
            tensors[f"{stem}.weight_scale"] = torch.tensor(0.01, dtype = torch.float32)
            tensors[f"{stem}.comfy_quant"] = conf_bytes.clone()
    sf_path = tmp_path / "comfy_int8.safetensors"
    save_file(tensors, str(sf_path))

    monkeypatch.setattr(
        cq,
        "_mapping",
        lambda cls: (
            lambda checkpoint = None, **_kw: checkpoint,
            types.SimpleNamespace(
                _should_convert_state_dict_to_diffusers = lambda a, b: False,
                _get_mapping_function_kwargs = lambda fn, **kw: {},
            ),
        ),
    )

    dequant_calls = [0]
    cancelled = [False]
    real_dequant = cq._dequant

    def counted_dequant(*args, **kwargs):
        dequant_calls[0] += 1
        if dequant_calls[0] == 2:
            cancelled[0] = True
        return real_dequant(*args, **kwargs)

    def check():
        if cancelled[0]:
            raise _Cancelled("Model load cancelled.")

    monkeypatch.setattr(cq, "_dequant", counted_dequant)
    scan = cq.refuse_comfy_quant(str(sf_path))
    with stop.load_stop_scope(check), pytest.raises(_Cancelled):
        cq.load_comfy_quant_transformer(
            _MiniFlux2Transformer,
            str(sf_path),
            scan,
            {"torch_dtype": torch.bfloat16, "config": "black-forest-labs/FLUX.2-klein-4B"},
            int8_backend = None,
            family = "flux.2-klein",
        )
    assert dequant_calls[0] == 2, f"dequantized {dequant_calls[0]}/12 layers after Cancel"


class _Stop(RuntimeError):
    pass


class _StopAfter:
    """The cancel arrives while layer ``n`` is worked on."""

    def __init__(self, n: int) -> None:
        self.n, self.seen = n, 0

    def count(self, *args, **kwargs):
        self.seen += 1

    def check(self) -> None:
        if self.seen >= self.n:
            raise _Stop("Model load cancelled.")


def _fp8_text_encoder(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_precision as prec

    LayerwiseCastingHook = pytest.importorskip(
        "diffusers.hooks.layerwise_casting"
    ).LayerwiseCastingHook

    real = LayerwiseCastingHook.initialize_hook
    monkeypatch.setattr(
        LayerwiseCastingHook, "initialize_hook", lambda s, m: (cancel.count(), real(s, m))[1]
    )
    monkeypatch.setattr(prec, "te_quant_supported", lambda *a, **k: True)
    pipe = types.SimpleNamespace(text_encoder = _MiniFlux2Transformer())
    target = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)
    return lambda: prec.quantize_text_encoders(
        pipe, target, mode = "fp8", family = "flux.2-klein", offload_active = True
    )


def _hosted_int8_rotation(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_convrot as convrot
    from core.inference import diffusion_convrot_hosted as hosted

    model = _MiniFlux2Transformer()
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    monkeypatch.setattr(hosted, "rotate_hosted_enabled", lambda: True)
    monkeypatch.setattr(hosted, "_targets", lambda *a: (linears, []))
    monkeypatch.setattr(hosted, "_work_device", lambda *a: torch.device("cpu"))
    monkeypatch.setattr(hosted, "_host_has_room", lambda *a, **k: True)
    monkeypatch.setattr(hosted, "_rotate_weight_", cancel.count)
    monkeypatch.setattr(convrot, "_install_rotation", lambda *a: None)
    return lambda: hosted.rotate_hosted_int8(model, "int8", "flux.2-klein", {}, device = "cpu")


def _video_lora_bake(monkeypatch, tmp_path, cancel):
    from core.inference import lora_rounding, video_lora

    model = _MiniFlux2Transformer(width = 64)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    deltas = {n: [(torch.ones(1, 64), torch.ones(64, 1), 1.0)] for n in names}
    real = lora_rounding.round_merged
    monkeypatch.setattr(video_lora, "read_deltas", lambda *a, **k: deltas)
    monkeypatch.setattr(lora_rounding, "round_merged", lambda *a: (cancel.count(), real(*a))[1])
    return lambda: video_lora.bake_into_module_(model, [("lora.safetensors", 1.0)])


def _modelopt_fp8_file(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_modelopt_fp8 as mo
    from .test_diffusion_modelopt_fp8 import EDGE, Cosmos3OmniTransformer, _write_checkpoint

    root = _write_checkpoint(tmp_path, EDGE)[0]
    real = mo._scale_check
    monkeypatch.setattr(mo, "_scale_check", lambda *a: (cancel.count(), real(*a))[1])
    return lambda: mo.load_modelopt_fp8_transformer(
        Cosmos3OmniTransformer, root, runtime = mo.RUNTIME_DEQUANT
    )


def _back_to_host(monkeypatch, tmp_path, cancel):
    from core.inference import video

    class _Unit(nn.Linear):
        def to(self, *args, **kwargs):
            cancel.count()
            return super().to(*args, **kwargs)

    units = [_Unit(8, 8) for _ in range(12)]
    return lambda: video._unstage_modules(units)


@pytest.mark.parametrize(
    "step",
    [
        _fp8_text_encoder,
        _hosted_int8_rotation,
        _video_lora_bake,
        _modelopt_fp8_file,
        _back_to_host,
    ],
)
def test_the_other_layer_loops_of_a_load_stop_too(monkeypatch, tmp_path, step):
    from core.inference import diffusion_load_stop as stop

    cancel = _StopAfter(2)
    run = step(monkeypatch, tmp_path, cancel)
    with stop.load_stop_scope(cancel.check), pytest.raises(_Stop):
        run()
    # a ModelOpt layer checks up to three scales
    assert 2 <= cancel.seen <= 3, f"{cancel.seen} layers were still worked on after Cancel"


@pytest.mark.parametrize(
    "reader, inner, args, kwargs",
    [
        (
            "diffusion_prequant.load_prequantized_transformer",
            "diffusion_prequant.hosted_prequant_refusal",
            (None, "base", types.SimpleNamespace(kind = "repo", location = "x")),
            {"device": "cpu", "dtype": None, "scheme": "int8"},
        ),
        (
            "diffusion_native_hosted.load_native_from_hosted",
            "diffusion_native_hosted.hosted_metadata",
            ("x.safetensors", None, "base"),
            {"spec": {}, "family": None},
        ),
        (
            "diffusion_denoiser_prequant._denoiser_prequant_pipe_kwargs",
            "diffusion_denoiser_prequant.pipeline_seed_supported",
            (None, "base"),
            {"scheme": "int8", "dtype": None, "device": "cpu"},
        ),
        (
            "video_denoiser_prequant.denoiser_prequant_pipe_kwargs",
            "video_denoiser_prequant.denoiser_prequant_sources",
            (None, "base"),
            {"scheme": "int8", "dtype": None, "device": "cpu"},
        ),
        (
            "video_ltx2.load_ltx23_prequant_transformer",
            "video_ltx2.ltx23_source_file_verified",
            (None, "fp8", "x"),
            {"config_repo": "base", "device": "cpu", "dtype": None},
        ),
    ],
    ids = ["prequant", "native_int8", "image_seed", "video_seed", "ltx23"],
)
def test_a_cancel_while_a_ready_file_is_read_does_not_start_the_full_size_load(
    monkeypatch, reader, inner, args, kwargs
):
    import importlib

    from core.inference import diffusion_load_stop as stop

    def cancelled(*_args, **_kwargs):
        raise _Stop("Model load cancelled.")

    monkeypatch.setattr(f"core.inference.{inner}", cancelled)
    module, name = reader.split(".")
    read = getattr(importlib.import_module(f"core.inference.{module}"), name)
    assert not read(*args, **kwargs), "outside a load the reader falls back as before"
    with stop.load_stop_scope(cancelled), pytest.raises(_Stop):
        read(*args, **kwargs)
