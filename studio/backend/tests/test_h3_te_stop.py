# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU tests: MiniMax-H3 Stop during the Qwen3-VL conditioner stops at the next vision block / decoder layer and
settles diffusers leaf-level group-offload state (lazy execution trace + prefetched / parent groups + resident share)."""

from __future__ import annotations

import contextlib
import copy
import types
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")


@pytest.fixture(autouse = True)
def _cpu_env(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(min(2, threads))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield
    torch.set_num_threads(threads)


class _Stopped(Exception):
    pass


class _FakeStream:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


class _FakeBackend:
    def __init__(self, stream):
        self._stream = stream

    def Stream(self):
        return self._stream

    def stream(self, _s):
        return contextlib.nullcontext()

    def current_stream(self):
        return self._stream


class _VisionBlock(torch.nn.Module):
    def __init__(self, width: int, calls: list, index: int):
        super().__init__()
        self.proj = torch.nn.Linear(width, width, bias = False)
        self.calls = calls
        self.index = index

    def forward(self, x):
        self.calls.append(("vision", self.index))
        return x + 0.1 * self.proj(x)


class _VisionTower(torch.nn.Module):
    def __init__(self, n_blocks: int, width: int, calls: list):
        super().__init__()
        # Direct parameter on the parent module so leaf_level offload creates a parent ModuleGroup too.
        self.pos_embed = torch.nn.Parameter(torch.randn(1, width) * 0.05)
        self.blocks = torch.nn.ModuleList([_VisionBlock(width, calls, i) for i in range(n_blocks)])

    def forward(self, pixel_values):
        x = pixel_values + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return x


class _BufferInt8Linear(torch.nn.Module):
    """Matches MiniMax-H3's bias=False ConvRot INT8 projection: weights live in buffers with 0 nn.Parameters."""

    def __init__(self, width: int):
        super().__init__()
        w = torch.randint(-64, 64, (width, width), dtype = torch.int8)
        s = torch.full((width, 1), 0.02, dtype = torch.float32)
        self.register_buffer("weight", w)
        self.register_buffer("weight_scale", s)
        self.last_weight_ptr: int | None = None

    def forward(self, x):
        self.last_weight_ptr = self.weight.data_ptr()
        deq = self.weight.to(x.dtype) * self.weight_scale.to(x.dtype)
        return torch.nn.functional.linear(x, deq)


class _DecoderLayer(torch.nn.Module):
    def __init__(self, width: int, calls: list, index: int):
        super().__init__()
        # Subclass nn.Linear on one leaf and buffer-only leaf on the other; register _BufferInt8Linear in supported
        # leaf classes during _attach_streamed_leaf_offload just as diffusers hooks Linear / quant leaves.
        self.q = _BufferInt8Linear(width)
        self.mlp = torch.nn.Linear(width, width, bias = False)
        self.calls = calls
        self.index = index

    def forward(self, x):
        self.calls.append(("layer", self.index))
        return x + 0.1 * self.mlp(torch.tanh(self.q(x)))


class _TerminatorLayer(torch.nn.Module):
    def __init__(self, calls: list, index: int):
        super().__init__()
        self.calls = calls
        self.index = index

    def forward(self, x):
        self.calls.append(("layer", self.index))
        return x


class _TinyQwen3VLModel(torch.nn.Module):
    def __init__(
        self,
        n_vision: int = 3,
        n_layers: int = 4,
        width: int = 16,
    ):
        super().__init__()
        self.calls: list = []
        self.on_layer: Any = None
        self.visual = _VisionTower(n_vision, width, self.calls)
        self.language_model = torch.nn.Module()
        self.language_model.embed_tokens = torch.nn.Embedding(32, width)
        self.language_model.layers = torch.nn.ModuleList(
            [_DecoderLayer(width, self.calls, i) for i in range(n_layers)]
            + [_TerminatorLayer(self.calls, n_layers)]
        )

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def forward(
        self,
        input_ids = None,
        pixel_values = None,
        output_hidden_states: bool = True,
        **_kwargs,
    ):
        x = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            v = self.visual(pixel_values)
            x = x + v.mean(dim = 0, keepdim = True)
        states = [x] if output_hidden_states else None
        for idx, layer in enumerate(self.language_model.layers):
            x = layer(x)
            if self.on_layer is not None:
                self.on_layer(idx)
            if states is not None:
                states.append(x)
        return types.SimpleNamespace(
            last_hidden_state = x,
            hidden_states = tuple(states) if states is not None else None,
        )


class _TinyQwen3VL(torch.nn.Module):
    def __init__(
        self,
        n_vision: int = 3,
        n_layers: int = 4,
        width: int = 16,
        seed: int = 0,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.dtype = torch.float32
        self.config = types.SimpleNamespace(
            text_config = types.SimpleNamespace(num_hidden_layers = n_layers + 1),
            vision_config = types.SimpleNamespace(deepstack_visual_indexes = [0]),
        )
        self.model = _TinyQwen3VLModel(n_vision = n_vision, n_layers = n_layers, width = width)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def _attach_streamed_leaf_offload(monkeypatch, te: _TinyQwen3VL):
    from diffusers.hooks import group_offloading as go

    from core.inference.diffusion_memory import (
        _offload_groups,
        install_group_offload_buffer_restore,
    )
    from core.inference.video_minimax_h3_te import (
        install_h3_te_read_capture,
        keep_h3_embedding_on_host,
    )

    # On a no-GPU host with low_cpu_mem_usage=True (the streamed-denoiser production path), clone() stands in
    # for temporary pinned staging so every onload allocates distinct storage and offload_ restores cpu_param_dict.
    @contextlib.contextmanager
    def _cloned_staging(self):
        yield {param: tensor.clone() for param, tensor in self.cpu_param_dict.items()}

    monkeypatch.setattr(go.ModuleGroup, "_pinned_memory_tensors", _cloned_staging)
    if _BufferInt8Linear not in go._GO_LC_SUPPORTED_PYTORCH_LAYERS:
        monkeypatch.setattr(
            go,
            "_GO_LC_SUPPORTED_PYTORCH_LAYERS",
            (*go._GO_LC_SUPPORTED_PYTORCH_LAYERS, _BufferInt8Linear),
        )
    stream = _FakeStream()
    backend = _FakeBackend(stream)
    monkeypatch.setattr(go, "TorchDeviceBackend", lambda _dev: backend)

    te.requires_grad_(False)
    install_group_offload_buffer_restore()
    cfg = go.GroupOffloadingConfig(
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = go.GroupOffloadingType.LEAF_LEVEL,
        non_blocking = True,
        record_stream = False,
        low_cpu_mem_usage = True,
        stream = stream,
    )
    go._apply_group_offloading(te.model, cfg)
    assert keep_h3_embedding_on_host(te.model) is True
    assert install_h3_te_read_capture(te, layer = 4) is True
    return stream, _offload_groups(te)


def _hook_counts(te: _TinyQwen3VL) -> dict:
    return {
        name: (len(m._forward_pre_hooks), len(m._forward_hooks)) for name, m in te.named_modules()
    }


def _all_groups_offloaded(groups, skip = ()) -> bool:
    from core.inference.video_minimax_h3_residency import _group_tensors

    skip_ids = {id(g) for g in skip}
    for group in groups:
        if id(group) in skip_ids:
            continue
        cpu = getattr(group, "cpu_param_dict", None) or {}
        for t in _group_tensors(group):
            if t in cpu and t.data_ptr() != cpu[t].data_ptr():
                return False
    return True


def test_stop_during_first_traced_forward_clears_lazy_trace_and_next_render_matches(monkeypatch):
    from core.inference.video_minimax_h3_te import h3_te_stop_scope

    ref = _TinyQwen3VL()
    install_ref = copy.deepcopy(ref)
    ids = torch.tensor([[1, 4, 7, 2]], dtype = torch.long)
    pixels = torch.randn(2, 16)
    with torch.no_grad():
        expected_vis = install_ref(
            input_ids = ids, pixel_values = pixels, output_hidden_states = True
        ).hidden_states[4]
        expected_txt = install_ref(input_ids = ids, output_hidden_states = True).hidden_states[4]

    # 1. Without settle_h3_te_offload, aborting an image-conditioned first traced forward inside the vision tower
    #    leaves LazyPrefetchGroupOffloadingHook.execution_order dirty: a subsequent text-only Render #2 wires
    #    base_hook.next_group -> visual (stranded on onload storage on Render #3) and wires visual.blocks.0.proj ->
    #    layers.0.q (onload_self=False), so on text-only Render #3 the buffer-only INT8 leaf layers.0.q (0 parameters,
    #    so diffusers' parameter-only Helios fallback never triggers) runs WITHOUT being onloaded (cpu vs cuda crash).
    te_unsettled = copy.deepcopy(ref)
    _, unsettled_groups = _attach_streamed_leaf_offload(monkeypatch, te_unsettled)
    bad_handle = te_unsettled.model.visual.blocks[1].register_forward_pre_hook(
        lambda _m, _a: (_ for _ in ()).throw(_Stopped())
    )
    with pytest.raises(_Stopped), torch.no_grad():
        te_unsettled(input_ids = ids, pixel_values = pixels, output_hidden_states = True)
    bad_handle.remove()
    lazy_bad = te_unsettled.model._diffusers_hook.hooks["lazy_prefetch_group_offloading"]
    assert [name for name, _ in lazy_bad.execution_order] == ["visual", "visual.blocks.0.proj"]
    with torch.no_grad():
        te_unsettled(
            input_ids = ids, output_hidden_states = True
        )  # Render #2 wires corrupted next_group chain
        te_unsettled(input_ids = ids, output_hidden_states = True)  # Render #3 executes corrupted chain
    q0_bad = te_unsettled.model.language_model.layers[0].q
    q0_bad_group = q0_bad._diffusers_hook.get_hook("group_offloading").group
    # q0 ran with its offloaded CPU buffer pointer (never onloaded!) and visual.pos_embed was left stranded onloaded.
    assert q0_bad.last_weight_ptr == q0_bad_group.cpu_param_dict[q0_bad.weight].data_ptr()
    assert not _all_groups_offloaded(unsettled_groups)

    # 2. With h3_te_stop_scope, cancelling on Render #1 inside vision tower and Render #2 inside decoder layers
    #    stops immediately, removes hooks, clears execution_order, offloads parent + leaf groups, and Render #3/#4
    #    onload buffer-only leaves properly, leave zero stranded groups, and match bit-identically.
    te = copy.deepcopy(ref)
    stream, groups = _attach_streamed_leaf_offload(monkeypatch, te)
    pipe = types.SimpleNamespace(text_encoder = te)
    hooks_before = _hook_counts(te)

    # Render #1: Stop after vision block 0 finishes (before vision block 1 runs).
    with pytest.raises(_Stopped), torch.no_grad():
        with h3_te_stop_scope(
            pipe,
            lambda: (_ for _ in ()).throw(_Stopped()) if ("vision", 0) in te.model.calls else None,
        ):
            te(input_ids = ids, pixel_values = pixels, output_hidden_states = True)

    assert te.model.calls == [("vision", 0)]
    assert _hook_counts(te) == hooks_before
    lazy = te.model._diffusers_hook.hooks["lazy_prefetch_group_offloading"]
    assert lazy.execution_order == []
    assert _all_groups_offloaded(groups)

    # Render #2: Stop after decoder layer 1 finishes (before decoder layer 2 runs).
    te.model.calls.clear()
    with pytest.raises(_Stopped), torch.no_grad():
        with h3_te_stop_scope(
            pipe,
            lambda: (_ for _ in ()).throw(_Stopped()) if ("layer", 1) in te.model.calls else None,
        ):
            te(input_ids = ids, output_hidden_states = True)

    assert te.model.calls == [("layer", 0), ("layer", 1)]
    assert _hook_counts(te) == hooks_before
    assert lazy.execution_order == []
    assert _all_groups_offloaded(groups)

    # Render #3 (text-only) and Render #4 (text-only, using wired prefetch chain): q0 buffer IS onloaded, 0 stranded!
    te.model.calls.clear()
    syncs_before = stream.syncs
    with torch.no_grad(), h3_te_stop_scope(pipe, lambda: None):
        out_txt_1 = te(input_ids = ids, output_hidden_states = True).hidden_states[4]
        out_txt_2 = te(input_ids = ids, output_hidden_states = True).hidden_states[4]
        q0 = te.model.language_model.layers[0].q
        q0_group = q0._diffusers_hook.get_hook("group_offloading").group
        assert q0.last_weight_ptr != q0_group.cpu_param_dict[q0.weight].data_ptr()
        out_vis = te(input_ids = ids, pixel_values = pixels, output_hidden_states = True).hidden_states[4]

    assert "lazy_prefetch_group_offloading" not in te.model._diffusers_hook.hooks
    assert stream.syncs > syncs_before
    assert _all_groups_offloaded(groups)
    assert torch.equal(out_txt_1, expected_txt)
    assert torch.equal(out_txt_2, expected_txt)
    assert torch.equal(out_vis, expected_vis)
    assert _hook_counts(te) == hooks_before


def test_stop_during_prefetched_forward_offloads_prefetched_leaf_and_keeps_device_share(
    monkeypatch,
):
    from core.inference.video_minimax_h3_te import H3TeDeviceShare, h3_te_stop_scope

    ids = torch.tensor([[3, 5, 9]], dtype = torch.long)
    pixels = torch.randn(2, 16)

    # 1. Prove that without settle_h3_te_offload, stopping at layer 2 on Render #2 (after lazy prefetching wired
    #    layer 1's last leaf -> layer 2's buffer-only INT8 first leaf) strands layer 2's prefetched leaf onloaded.
    te_unsettled = _TinyQwen3VL(seed = 7)
    _, unsettled_groups = _attach_streamed_leaf_offload(monkeypatch, te_unsettled)
    with torch.no_grad():
        te_unsettled(input_ids = ids, pixel_values = pixels, output_hidden_states = True)
    bad_handle = te_unsettled.model.language_model.layers[2].register_forward_pre_hook(
        lambda _m, _a: (_ for _ in ()).throw(_Stopped())
    )
    with pytest.raises(_Stopped), torch.no_grad():
        te_unsettled(input_ids = ids, output_hidden_states = True)
    bad_handle.remove()
    assert not _all_groups_offloaded(unsettled_groups)

    # 2. Now prove h3_te_stop_scope offloads both prefetched buffer-only leaves and parent groups while preserving
    #    H3TeDeviceShare resident prefix groups.
    te = _TinyQwen3VL(seed = 7)
    stream, groups = _attach_streamed_leaf_offload(monkeypatch, te)
    pipe = types.SimpleNamespace(text_encoder = te)

    with torch.no_grad():
        ref_out = (
            te(input_ids = ids, pixel_values = pixels, output_hidden_states = True)
            .hidden_states[4]
            .clone()
        )

    share = H3TeDeviceShare(te, "cpu")
    assert (
        share.usable and len(share.groups) == 8
    )  # 4 decoder layers x 2 leaves (q buffer + mlp param)
    share.grow(2)  # keep layer 0's 2 leaves resident on device
    resident_groups = share.groups[:2]
    resident_ptrs = [
        next(iter(list(g.modules[0].parameters()) + list(g.modules[0].buffers()))).data_ptr()
        for g in resident_groups
    ]
    assert share.resident_count() == 2

    # Stop at decoder layer 2 (after layer 1 prefetched layer 2's buffer-only first leaf).
    te.model.calls.clear()
    syncs_before = stream.syncs
    with pytest.raises(_Stopped), torch.no_grad():
        with h3_te_stop_scope(
            pipe,
            lambda: (_ for _ in ()).throw(_Stopped()) if ("layer", 1) in te.model.calls else None,
        ):
            te(input_ids = ids, output_hidden_states = True)

    assert te.model.calls == [("layer", 0), ("layer", 1)]
    assert stream.syncs > syncs_before
    assert share.resident_count() == 2
    assert [
        next(iter(list(g.modules[0].parameters()) + list(g.modules[0].buffers()))).data_ptr()
        for g in resident_groups
    ] == resident_ptrs
    assert _all_groups_offloaded(groups, skip = resident_groups)

    # Also test Stop mid-vision on a prefetched pass (parent visual.pos_embed onloaded + next vision leaf prefetched).
    te.model.calls.clear()
    with pytest.raises(_Stopped), torch.no_grad():
        with h3_te_stop_scope(
            pipe,
            lambda: (_ for _ in ()).throw(_Stopped()) if ("vision", 1) in te.model.calls else None,
        ):
            te(input_ids = ids, pixel_values = pixels, output_hidden_states = True)

    assert te.model.calls == [("vision", 0), ("vision", 1)]
    assert share.resident_count() == 2
    assert _all_groups_offloaded(groups, skip = resident_groups)

    # Next uncancelled render matches bit-identically.
    with torch.no_grad(), h3_te_stop_scope(pipe, lambda: None):
        out = te(input_ids = ids, pixel_values = pixels, output_hidden_states = True).hidden_states[4]
    assert torch.equal(out, ref_out)


def test_a_failed_reset_is_logged(monkeypatch):
    from core.inference.video_minimax_h3_te import h3_te_stop_scope

    te = _TinyQwen3VL()
    stream, _ = _attach_streamed_leaf_offload(monkeypatch, te)
    monkeypatch.setattr(
        stream, "synchronize", lambda: (_ for _ in ()).throw(OSError("device lost"))
    )
    # the first forward onloads through the stream too, so stop before anything runs
    warnings: list = []
    logger = types.SimpleNamespace(warning = lambda message, *args: warnings.append(message % args))
    with pytest.raises(_Stopped):
        with h3_te_stop_scope(
            types.SimpleNamespace(text_encoder = te),
            lambda: (_ for _ in ()).throw(_Stopped()),
            logger = logger,
        ):
            te.model.visual.blocks[0](torch.randn(2, 16))
    assert len(warnings) == 1 and "device lost" in warnings[0]


def test_text_encoder_without_layers_is_a_no_op():
    from core.inference.video_minimax_h3_te import h3_te_stop_scope, settle_h3_te_offload

    seen: list = []
    for pipe in (
        object(),
        types.SimpleNamespace(text_encoder = None),
        types.SimpleNamespace(text_encoder = object()),
    ):
        with h3_te_stop_scope(pipe, lambda: seen.append(1)):
            pass
    assert seen == []
    settle_h3_te_offload(None)
    settle_h3_te_offload(object())
