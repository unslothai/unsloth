# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm shared read-only weight mappings stay shared across LTX-2.5 two-stage upsampling and Gemma 4 encodes."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "Linux /proc/self/maps shared mappings"
)

_PR_GET_DUMPABLE, _PR_SET_DUMPABLE = 3, 4
MIB = 1 << 20


def _prctl(*args: int) -> int:
    return int(ctypes.CDLL(None, use_errno = True).prctl(*args, 0, 0, 0))


@pytest.fixture(autouse = True)
def _dumpable():
    before = _prctl(_PR_GET_DUMPABLE)
    _prctl(_PR_SET_DUMPABLE, 1)
    yield
    _prctl(_PR_SET_DUMPABLE, before)


def _mapping_perms(ptr: int) -> str:
    with open("/proc/self/maps", encoding = "utf-8", errors = "replace") as fh:
        for line in fh:
            lo, _, hi = line.split()[0].partition("-")
            if int(lo, 16) <= ptr < int(hi, 16):
                return line.split()[1]
    return ""


def _assert_readonly_shared(tensor: torch.Tensor) -> None:
    perms = _mapping_perms(int(tensor.data_ptr()))
    assert perms.startswith("r-") and len(perms) >= 4 and perms[3] == "s", perms


def _mapped_upsampler(tmp_path, dtype: torch.dtype = torch.bfloat16):
    from diffusers import LTX2LatentUpsamplerModel
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.manual_seed(0)
    template = LTX2LatentUpsamplerModel(
        in_channels = 8,
        mid_channels = 32,
        num_blocks_per_stage = 1,
        dims = 3,
        spatial_upsample = True,
        temporal_upsample = False,
    ).to(dtype = dtype)
    ckpt = tmp_path / "upsampler.safetensors"
    save_file({k: v.detach().contiguous() for k, v in template.state_dict().items()}, str(ckpt))

    up = LTX2LatentUpsamplerModel(
        in_channels = 8,
        mid_channels = 32,
        num_blocks_per_stage = 1,
        dims = 3,
        spatial_upsample = True,
        temporal_upsample = False,
    ).to(dtype = dtype)
    handle = safe_open(str(ckpt), framework = "pt", device = "cpu")
    for sub_name, sub in up.named_modules():
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            key = f"{sub_name}.{name}" if sub_name else name
            sub._parameters[name] = torch.nn.Parameter(handle.get_tensor(key), requires_grad = False)
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            key = f"{sub_name}.{name}" if sub_name else name
            if key in handle.keys():
                sub._buffers[name] = handle.get_tensor(key)
    up.eval()
    # Keep handle reachable on the test fixture's module as safe_open storage views do.
    up._test_safetensors_handle = handle
    return up


class _MetaStagePipe:
    """Two-stage LTX-2.5 runner double returning Stage 1 latents on ``stage1_device`` so render() moves upsampler."""

    vae_spatial_compression_ratio = 32
    vae_temporal_compression_ratio = 8
    audio_sampling_rate = 16000
    audio_hop_length = 160
    audio_vae_temporal_compression_ratio = 4

    def __init__(
        self,
        stage1_device: torch.device,
        batch_size: int = 1,
    ):
        self.scheduler = SimpleNamespace(keep_tokens = None)
        self.stage1_device = stage1_device
        self.batch_size = batch_size
        self.calls: list[dict] = []

    def __call__(
        self,
        width: int,
        height: int,
        num_frames: int = 17,
        frame_rate: float = 24.0,
        num_inference_steps: int | None = None,
        sigmas: list[float] | None = None,
        latents: Any = None,
        audio_latents: Any = None,
        output_type: str | None = None,
        **kwargs,
    ):
        self.calls.append(
            {
                "width": width,
                "height": height,
                "output_type": output_type,
                "latents_shape": getattr(latents, "shape", None),
                "latents_device": getattr(latents, "device", None),
            }
        )
        if output_type == "latent":
            t_lat = (num_frames - 1) // self.vae_temporal_compression_ratio + 1
            v = torch.empty(
                (self.batch_size, 8, t_lat, height // 32, width // 32),
                dtype = torch.bfloat16,
                device = self.stage1_device,
            )
            a = torch.empty(
                (self.batch_size, 8, 4, 16), dtype = torch.bfloat16, device = self.stage1_device
            )
            return v, a
        return SimpleNamespace(frames = ["final"])


def _render_kwargs() -> dict:
    return {
        "prompt": "a red fox in snow",
        "num_inference_steps": 8,
        "width": 256,
        "height": 256,
        "num_frames": 17,
        "generator": None,
        "guidance_scale": 1.0,
        "frame_rate": 24.0,
    }


def test_share_pipeline_mapped_weights_includes_detached_ltx25_upsampler(tmp_path, monkeypatch):
    from core.inference import diffusion_lora_quant_merge as qm
    from core.inference.rocm_shared_mapping import share_pipeline_mapped_weights

    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    up = _mapped_upsampler(tmp_path)
    ref_state = {k: v.detach().clone() for k, v in up.state_dict().items()}
    assert all(_mapping_perms(p.data_ptr())[3] == "p" for p in up.parameters())

    pipe = SimpleNamespace(components = {}, _unsloth_ltx25_upsampler = up)
    moved, moved_bytes = share_pipeline_mapped_weights(pipe)
    tensors = list(up.parameters()) + list(up.buffers())
    assert moved == len(tensors)
    assert moved_bytes == sum(t.numel() * t.element_size() for t in tensors)
    for t in tensors:
        _assert_readonly_shared(t.data if isinstance(t, torch.nn.Parameter) else t)
    for key, expected in ref_state.items():
        assert torch.equal(up.state_dict()[key], expected)

    # LoRA-merged layers listed on pipe._MERGED_ATTR still keep their private view even inside the detached upsampler.
    sub_dir = tmp_path / "lora"
    sub_dir.mkdir(exist_ok = True)
    up_lora = _mapped_upsampler(sub_dir)
    skipped_conv = up_lora.initial_conv
    lora_pipe = SimpleNamespace(components = {}, _unsloth_ltx25_upsampler = up_lora)
    setattr(
        lora_pipe,
        qm._MERGED_ATTR,
        {"layers": [SimpleNamespace(module = skipped_conv)], "weights": {}, "device": "cpu"},
    )
    share_pipeline_mapped_weights(lora_pipe)
    assert _mapping_perms(skipped_conv.weight.data_ptr())[3] == "p"
    _assert_readonly_shared(up_lora.final_conv.weight.data)


def test_two_stage_render_restores_shared_upsampler_views_without_d2h_copy(tmp_path, monkeypatch):
    from core.inference import video_ltx25 as v25
    from core.inference import video_ltx25_lowram as lowram
    from core.inference.rocm_shared_mapping import share_mapped_weights

    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    monkeypatch.setenv(v25.TWO_STAGE_ENV, "1")
    monkeypatch.delenv("UNSLOTH_LTX25_UPSAMPLER_RESTORE_HOST", raising = False)

    up = _mapped_upsampler(tmp_path)
    pipe = _MetaStagePipe(torch.device("meta"), batch_size = 2)
    moved, _ = share_mapped_weights([up])
    tensors = list(up.parameters()) + list(up.buffers())
    assert moved == len(tensors)
    shared_ptrs = {id(t): t.data_ptr() for t in tensors}

    # 1. Full two-stage render() with off-CPU Stage 1 latents ("meta"): Module.to(home) would try a D2H meta->cpu
    # copy and raise NotImplementedError, whereas repointing restores the exact r--s shared views across renders.
    for _ in range(2):
        out = v25.render(pipe, _render_kwargs(), dev = False, upsampler = up)
        assert out.frames == ["final"]
    assert len(pipe.calls) == 4
    assert pipe.calls[1]["latents_shape"] == (2, 8, 3, 8, 8)
    assert pipe.calls[1]["latents_device"] == torch.device("meta")
    for t in tensors:
        raw_t = t.data if isinstance(t, torch.nn.Parameter) else t
        assert raw_t.data_ptr() == shared_ptrs[id(t)]
        _assert_readonly_shared(raw_t)

    # 2. Partial OOM partway through uploading the upsampler rolls back already-moved parameters to their r--s views.
    calls = 0
    real_to_device = getattr(v25, "_upsampler_to_device", None)
    assert callable(real_to_device)

    def _oom_on_third(tensor, device):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise torch.OutOfMemoryError("simulated upsampler upload OOM")
        return real_to_device(tensor, device)

    monkeypatch.setattr(v25, "_upsampler_to_device", _oom_on_third)
    oom_pipe = _MetaStagePipe(torch.device("meta"))
    with pytest.raises(torch.OutOfMemoryError, match = "simulated upsampler upload OOM"):
        v25.render(oom_pipe, _render_kwargs(), dev = False, upsampler = up)
    assert len(oom_pipe.calls) == 1  # Stage 2 never ran
    for t in tensors:
        raw_t = t.data if isinstance(t, torch.nn.Parameter) else t
        assert raw_t.data_ptr() == shared_ptrs[id(t)]
        _assert_readonly_shared(raw_t)
    monkeypatch.setattr(v25, "_upsampler_to_device", real_to_device)

    # 3. Numerical bit-identity on both bf16 and low-RAM fp32 upcast_compute_ (StorageCastHook) with distinct uploaded
    # storage pointers during forward and exact r--s restoration afterward.
    latents = torch.randn(2, 8, 3, 4, 4, dtype = torch.bfloat16)
    with torch.inference_mode():
        ref_bf16 = torch.cat([up(latents[i : i + 1]) for i in range(2)], dim = 0).clone()

    seen_onloaded: list[bool] = []
    initial_conv_ptr = up.initial_conv.weight.data_ptr()
    hook = up.initial_conv.register_forward_pre_hook(
        lambda mod, _args: seen_onloaded.append(mod.weight.data_ptr() != initial_conv_ptr)
    )
    onload = v25._UpsamplerOnload(torch.device("cpu:0"))
    try:
        onload.add(up)
        with torch.inference_mode():
            got_bf16 = torch.cat([up(latents[i : i + 1]) for i in range(2)], dim = 0)
    finally:
        onload.restore()
        hook.remove()
    assert seen_onloaded == [True, True]
    assert torch.equal(got_bf16, ref_bf16)
    restored_tensors = list(up.parameters()) + list(up.buffers())
    assert [id(t) for t in restored_tensors] == [id(t) for t in tensors]
    for t in restored_tensors:
        raw_t = t.data if isinstance(t, torch.nn.Parameter) else t
        assert raw_t.data_ptr() == shared_ptrs[id(t)]
        _assert_readonly_shared(raw_t)

    # Low-RAM fp16-card route: Conv3d weights stay bf16 r--s while GroupNorm widens to fp32; onload + StorageCastHook
    # must compute identical fp32 outputs and restore the bf16 r--s conv weights.
    lowram.upcast_compute_(SimpleNamespace(_unsloth_ltx25_upsampler = up), torch.float32)
    conv_shared_ptr = up.initial_conv.weight.data_ptr()
    _assert_readonly_shared(up.initial_conv.weight.data)
    latents_f32 = latents.to(up.dtype)
    assert latents_f32.dtype == torch.float32
    with torch.inference_mode():
        ref_f32 = up(latents_f32[:1]).clone()
    onload_f32 = v25._UpsamplerOnload(torch.device("cpu:0"))
    try:
        onload_f32.add(up)
        with torch.inference_mode():
            got_f32 = up(latents_f32[:1])
    finally:
        onload_f32.restore()
    assert torch.equal(got_f32, ref_f32)
    assert up.initial_conv.weight.data_ptr() == conv_shared_ptr
    _assert_readonly_shared(up.initial_conv.weight.data)

    # 4. Kill switch UNSLOTH_LTX25_UPSAMPLER_RESTORE_HOST=0 falls back to Module.to(home).
    monkeypatch.setenv("UNSLOTH_LTX25_UPSAMPLER_RESTORE_HOST", "0")
    with pytest.raises(NotImplementedError):
        v25.render(_MetaStagePipe(torch.device("meta")), _render_kwargs(), dev = False, upsampler = up)


class _FakeTokenizer:
    padding_side = "right"
    pad_token = "<pad>"

    def __call__(self, prompts, **kwargs):
        n = kwargs["max_length"]
        return SimpleNamespace(
            input_ids = torch.ones(len(prompts), n, dtype = torch.long),
            attention_mask = torch.ones(len(prompts), n, dtype = torch.long),
        )


def _mapped_gemma_stack(
    tmp_path,
    width: int = 512,
    layers: int = 4,
):
    """Safetensors-mapped miniature Gemma 4 encoder (1 MiB per float32 layer) matching worker._load's layout."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    class StackModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(64, width)
            language.layers = torch.nn.ModuleList(
                torch.nn.Linear(width, width, bias = False) for _ in range(layers)
            )
            language.norm = torch.nn.LayerNorm(width)
            language.register_buffer("scale", torch.tensor(0.5, dtype = torch.float32))
            inner = torch.nn.Module()
            inner.language_model = language
            inner.vision_tower = torch.nn.Linear(width, width, bias = False)
            self.model = inner
            self.lm_head = torch.nn.Linear(width, 64, bias = False)
            self.lm_head.weight = language.embed_tokens.weight
            self.dtype = torch.float32

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        def forward(
            self,
            input_ids,
            attention_mask,
            output_hidden_states,
            use_cache = None,
        ):
            language = self.model.language_model
            h = language.embed_tokens(input_ids) * language.scale
            states = [h]
            for layer in language.layers:
                h = torch.tanh(layer(h)) * attention_mask[..., None]
                states.append(h)
            states[-1] = language.norm(h)
            self.lm_head(h)
            return SimpleNamespace(hidden_states = tuple(states))

    raw = StackModel().eval()
    ckpt = tmp_path / "gemma4.safetensors"
    save_file(
        {k: v.detach().contiguous() for k, v in raw.state_dict().items() if k != "lm_head.weight"},
        str(ckpt),
    )

    mapped = StackModel().eval()
    handle = safe_open(str(ckpt), framework = "pt", device = "cpu")
    for sub_name, sub in mapped.named_modules():
        if sub is mapped.lm_head:
            continue
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            key = f"{sub_name}.{name}" if sub_name else name
            sub._parameters[name] = torch.nn.Parameter(handle.get_tensor(key), requires_grad = False)
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            key = f"{sub_name}.{name}" if sub_name else name
            sub._buffers[name] = handle.get_tensor(key)
    mapped.lm_head.weight = mapped.model.language_model.embed_tokens.weight
    mapped._test_safetensors_handle = handle
    return mapped


def test_te_worker_keeps_rocm_shared_mappings_across_short_and_full_host_encodes(
    tmp_path, monkeypatch, capsys
):
    from core.inference import diffusion_memory as dm
    from core.inference import video_ltx25_te_worker as worker
    from core.inference.rocm_shared_mapping import share_mapped_weights

    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    monkeypatch.delenv("UNSLOTH_LTX25_TE_ROCM_OWN_HOST", raising = False)
    monkeypatch.delenv("UNSLOTH_LTX25_TE_OWN_PARTIAL", raising = False)

    model = _mapped_gemma_stack(tmp_path)
    worker._truncate_dead_tail(_FakeTokenizer(), model)
    moved, moved_bytes = share_mapped_weights([model])
    tensors = list(model.parameters()) + list(model.buffers())
    assert moved == len(tensors) and moved_bytes > 4 * MIB
    shared_ptrs = {id(t): t.data_ptr() for t in tensors}
    for t in tensors:
        _assert_readonly_shared(t.data if isinstance(t, torch.nn.Parameter) else t)

    with torch.inference_mode():
        ref_embeds = worker._pack_hidden_states(
            model, torch.ones(1, 6, dtype = torch.long), torch.ones(1, 6, dtype = torch.long)
        ).clone()

    monkeypatch.setattr(worker, "_encode_plan", lambda config, m, reserved = None: ("cpu:0", None))
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 16 * 1024)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: 6)
    monkeypatch.setattr(dm, "_PIN_RESERVE_MIN_BYTES", 4 * MIB)
    monkeypatch.setattr(worker, "_OWN_PARTIAL_MIN_BYTES", 1024, raising = False)

    # 1. Short-host budget (2 MiB above a 4 MiB floor for >4 MiB of projections: #23971 partial-own trigger)
    # followed by a 64 GiB full-fit budget: ROCm r--s mappings must NEVER be cloned into rw-p anonymous RAM.
    config = {"device": "cuda:0", "resident": False}
    for avail_mib in (6, 64 * 1024):
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda a = avail_mib: a)
        embeds, _mask, dev = worker._encode_on(_FakeTokenizer(), model, config, ["a fox"], 6)
        assert dev == "cpu:0"
        assert torch.equal(embeds, ref_embeds)
        assert config.get("_owned_host") is False
        assert config.get("_owned_host_bytes", 0) == 0
        for t in tensors:
            raw_t = t.data if isinstance(t, torch.nn.Parameter) else t
            assert raw_t.data_ptr() == shared_ptrs[id(t)]
            _assert_readonly_shared(raw_t)
    # One engagement line per worker, on the first encode.
    assert (
        capsys.readouterr().err.count("stay on read-only shared mappings, no anonymous copy") == 1
    )

    # 2. Mixed model (one private/anonymous weight beside r--s shared weights): only the non-shared weight is owned.
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    mixed = _mapped_gemma_stack(mixed_dir)
    worker._truncate_dead_tail(_FakeTokenizer(), mixed)
    share_mapped_weights([mixed])
    first_layer = mixed.model.language_model.layers[0]
    first_layer.weight = torch.nn.Parameter(
        first_layer.weight.detach().clone(), requires_grad = False
    )
    anon_before = first_layer.weight.data_ptr()
    second_shared_ptr = mixed.model.language_model.layers[1].weight.data_ptr()
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64 * 1024)
    assert worker._own_host_copy(mixed) is True
    assert first_layer.weight.data_ptr() != anon_before
    assert (
        worker._owned_bytes(mixed) == first_layer.weight.numel() * first_layer.weight.element_size()
    )
    assert mixed.model.language_model.layers[1].weight.data_ptr() == second_shared_ptr
    _assert_readonly_shared(mixed.model.language_model.layers[1].weight.data)

    # 3. Opt-in UNSLOTH_LTX25_TE_ROCM_OWN_HOST=1 allows owning even from r--s shared views.
    monkeypatch.setenv("UNSLOTH_LTX25_TE_ROCM_OWN_HOST", "1")
    forced_config = {"device": "cuda:0", "resident": False}
    embeds_owned, _mask2, _dev2 = worker._encode_on(
        _FakeTokenizer(), model, forced_config, ["a fox"], 6
    )
    assert torch.equal(embeds_owned, ref_embeds)
    assert forced_config.get("_owned_host") is True
    assert forced_config.get("_owned_host_bytes", 0) > 0
