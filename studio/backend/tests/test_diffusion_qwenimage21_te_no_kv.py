# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 prompt encoding builds no text-encoder K/V cache and returns the same embeddings. Runs on CPU."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_vl")
q21 = pytest.importorskip("diffusers.pipelines.qwenimage21.pipeline_qwenimage21")

from core.inference import diffusion_qwenimage21_te as te  # noqa: E402

VOCAB, HIDDEN, IMG_PAD = 512, 128, 7


def _encoder():
    from transformers import Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLVisionConfig,
    )

    config = Qwen3VLConfig(
        vision_config = Qwen3VLVisionConfig(
            depth = 1,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 4,
            out_hidden_size = HIDDEN,
            deepstack_visual_indexes = [],
        ).to_dict(),
        text_config = Qwen3VLTextConfig(
            hidden_size = HIDDEN,
            intermediate_size = 256,
            num_hidden_layers = 3,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 32,
            vocab_size = VOCAB,
            use_cache = True,
            rope_scaling = {
                "rope_type": "default",
                "mrope_section": [8, 4, 4],
                "mrope_interleaved": True,
            },
        ).to_dict(),
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3VLForConditionalGeneration(config).eval()


class _Inputs(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def to(self, device):
        return self


class _Processor:
    def __call__(self, text, **kwargs):
        ids = torch.stack([(torch.arange(40) * (7 + len(t)) % (VOCAB - 10)) + 10 for t in text])
        return _Inputs(input_ids = ids, attention_mask = torch.ones_like(ids))


class _Pipe:
    """The real pipeline's encoding methods on a hand-built instance (no transformer / VAE / scheduler)."""

    _get_qwen_prompt_embeds = q21.QwenImage21Pipeline._get_qwen_prompt_embeds
    _extract_masked_hidden = q21.QwenImage21Pipeline._extract_masked_hidden

    def __init__(self):
        self.text_encoder = _encoder()
        self.processor = _Processor()
        self.prompt_template_t2i = "<s>{}</s>"
        self._drop_idx = 4
        self._img_token_id = IMG_PAD


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(te._ENV, raising = False)


def _encode(pipe):
    caches = []
    hook = pipe.text_encoder.register_forward_hook(
        lambda module, args, output: caches.append(getattr(output, "past_key_values", None))
    )
    try:
        with torch.no_grad():
            out = pipe._get_qwen_prompt_embeds(
                ["a red fox", "a long prompt about a city"], device = "cpu"
            )
    finally:
        hook.remove()
    return out, caches


def test_prompt_encoding_builds_no_kv_cache_and_keeps_the_embeddings_bitwise():
    pipe = _Pipe()
    (embeds, mask, pad), caches = _encode(pipe)
    assert caches[0] is not None  # the stock call builds a cache the pipeline never reads

    assert te.skip_text_encoder_kv_cache(pipe) is True
    (embeds2, mask2, pad2), caches2 = _encode(pipe)
    assert caches2 == [None]
    assert torch.equal(embeds2.view(torch.int32), embeds.view(torch.int32))
    assert torch.equal(mask2, mask) and torch.equal(pad2, pad)
    # only this call: a direct forward of the same encoder still caches as configured
    with torch.no_grad():
        direct = pipe.text_encoder(input_ids = torch.tensor([[11, 12, 13]]))
    assert direct.past_key_values is not None


def test_install_is_idempotent_and_the_kill_switch_keeps_the_stock_call(monkeypatch):
    pipe = _Pipe()
    assert te.skip_text_encoder_kv_cache(pipe) is True
    wrapped = pipe._get_qwen_prompt_embeds
    assert te.skip_text_encoder_kv_cache(pipe) is True and pipe._get_qwen_prompt_embeds is wrapped

    monkeypatch.setenv(te._ENV, "0")
    stock = _Pipe()
    assert te.skip_text_encoder_kv_cache(stock) is False
    assert _encode(stock)[1][0] is not None


def test_other_pipelines_are_left_alone():
    class _Other:
        text_encoder = torch.nn.Linear(2, 2)

        def _get_qwen_prompt_embeds(self):
            return None

    other = _Other()
    assert te.skip_text_encoder_kv_cache(other) is False
    assert te.skip_text_encoder_kv_cache(object()) is False


def test_final_state_selection_keeps_the_embeddings_bitwise(monkeypatch):
    from core.inference import diffusion_te_select as sel

    monkeypatch.delenv(sel.SELECT_ENV, raising = False)
    pipe = _Pipe()
    (embeds, mask, pad), _ = _encode(pipe)
    assert te.skip_text_encoder_kv_cache(pipe) is True
    assert te.select_final_hidden_state(pipe) is True
    wrapped = pipe._get_qwen_prompt_embeds
    assert te.select_final_hidden_state(pipe) is True and pipe._get_qwen_prompt_embeds is wrapped
    assert te.skip_text_encoder_kv_cache(pipe) is True and pipe._get_qwen_prompt_embeds is wrapped
    before = sel.call_count()
    (embeds2, mask2, pad2), caches = _encode(pipe)
    assert sel.call_count() == before + 1  # the selective encode ran (no stock fallback)
    assert caches == [None]
    assert torch.equal(embeds2.view(torch.int32), embeds.view(torch.int32))
    assert torch.equal(mask2, mask) and torch.equal(pad2, pad)


def test_final_state_selection_kill_switch(monkeypatch):
    from core.inference import diffusion_te_select as sel

    monkeypatch.setenv(sel.SELECT_ENV, "0")
    pipe = _Pipe()
    assert te.select_final_hidden_state(pipe) is False
    assert te.select_final_hidden_state(object()) is False


def _fake_card(monkeypatch, uploads):
    """diffusers' streamed group offload without an accelerator: an upload is a copy at another address."""
    import contextlib
    from types import SimpleNamespace

    from diffusers.hooks import group_offloading as go

    from core.inference import diffusion_memory as memory

    stream = SimpleNamespace(synchronize = lambda: None)
    backend = SimpleNamespace(
        Stream = lambda: stream,
        current_stream = lambda: stream,
        stream = lambda s: contextlib.nullcontext(),
    )

    def transfer(group, tensor, source, default_stream):
        uploads.append(group.onload_leader)
        tensor.data = source.clone()

    monkeypatch.setattr(go, "TorchDeviceBackend", lambda _: backend)
    monkeypatch.setattr(go, "send_to_device", lambda x, *a, **k: x)
    # Before the stand-in: the install sets this method too, and its real pinning needs an accelerator.
    memory.install_group_offload_buffer_restore()
    monkeypatch.setattr(
        go.ModuleGroup,
        "_pinned_memory_tensors",
        lambda g: contextlib.nullcontext(g.cpu_param_dict),
    )
    monkeypatch.setattr(go.ModuleGroup, "_transfer_tensor_to_device", transfer)


@pytest.mark.parametrize("text_first", [False, True])
@pytest.mark.parametrize("mode", ["stock", "h3_rows", "host_table", "no_route"])
def test_streamed_text_rotary_after_edit(monkeypatch, text_first, mode):
    from types import SimpleNamespace

    from PIL import Image
    from diffusers.hooks import group_offloading as go

    from core.inference import diffusion_memory as memory

    host_rows, host_table = mode == "h3_rows", mode == "host_table"
    # without the route the chain still leads to the picture stem, which then waits on the card for the next edit
    routed = mode in ("stock", "h3_rows")

    class WithImage(_Processor):
        def __call__(self, text, **kwargs):
            out = super().__call__(text, **kwargs)
            if "images" in kwargs:
                out.input_ids[:, 6] = IMG_PAD
                out.update(
                    pixel_values = torch.randn(4, 3 * 2 * 16 * 16),
                    image_grid_thw = torch.tensor([[1, 2, 2]]),
                    mm_token_type_ids = (out.input_ids == IMG_PAD).int(),
                )
            return out

    pipe = _Pipe()
    pipe.processor = WithImage()
    pipe.prompt_template_ti2i = "<image1><|vision_start|><|image_pad|><|vision_end|>{}"
    encoder = pipe.text_encoder
    encoder.config.image_token_id = encoder.model.config.image_token_id = IMG_PAD
    pipe.components = {"text_encoder": encoder}
    vision = encoder.model.visual.patch_embed.proj
    rot = encoder.model.language_model.rotary_emb
    live, uploads = [], []
    original = rot.forward

    def observe(*args, **kwargs):
        group = rot._diffusers_hook.get_hook(go._GROUP_OFFLOADING).group
        live.append(rot.inv_freq.data_ptr() != group.cpu_param_dict[rot.inv_freq].data_ptr())
        return original(*args, **kwargs)

    monkeypatch.setattr(rot, "forward", observe)
    _fake_card(monkeypatch, uploads)
    monkeypatch.setattr(memory, "host_pinning_allowed", lambda *a: True)
    monkeypatch.setattr(memory, "_streamed_pin_plan", lambda *a, **k: (False, False))
    monkeypatch.delenv("UNSLOTH_QWEN3VL_TEXT_PREFETCH", raising = False)
    if mode == "no_route":
        monkeypatch.setenv("UNSLOTH_QWEN3VL_TEXT_PREFETCH", "0")
    if host_rows:
        from core.inference import host_pinning, video_minimax_h3_te as h3

        monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *a: True)
        monkeypatch.delenv(h3.H3_HOST_EMBED_ROWS_ENV, raising = False)
        monkeypatch.delenv(h3.H3_TE_STREAM_ENV, raising = False)
        manager = SimpleNamespace(model_hooks = [SimpleNamespace(model = encoder, remove = lambda: None)])
        assert h3.stream_h3_text_encoder(manager, encoder, "cuda:0", pin = False) == "stream_lazy"
        emb = encoder.model.language_model.embed_tokens
        assert h3._HOST_ROWS_ATTR in emb.__dict__
        emb.__dict__[h3._HOST_ROWS_ATTR] = torch.device("cpu")
        origin = encoder.model
    else:
        assert memory.stream_text_encoders_onto(pipe, "cuda:0") == ["text_encoder"]
        te.skip_text_encoder_kv_cache(pipe)
        origin = encoder.model.language_model.embed_tokens
        if host_table:
            from core.inference import video_minimax_h3_te as h3

            monkeypatch.setattr(memory, "TOKEN_TABLE_HOST_MIN_MIB", 0)
            assert memory._keep_token_table_on_host(encoder) is True
            origin.__dict__[h3._HOST_ROWS_ATTR] = torch.device("cpu")
    image = [Image.new("RGB", (32, 32))]

    def encode(edit):
        if host_rows:
            inputs = pipe.processor(["red fox"], **({"images": image} if edit else {}))
            return encoder.model(**inputs, use_cache = False)
        return pipe._get_qwen_prompt_embeds(["red fox"], image if edit else None, device = "cpu")

    with torch.inference_mode():
        for edit in [not text_first, True, False, False, True]:
            uploads.clear()
            live.clear()
            encode(edit)
            assert live == [True], "text rotary buffer was still on its host storage"
            if routed:
                assert (vision in uploads) == edit
            for group in memory._offload_groups(encoder):
                if not routed and group.onload_leader is vision:
                    continue
                for weight, home in group.cpu_param_dict.items():
                    assert weight.data_ptr() == home.data_ptr()

        if not text_first and routed:
            previous = origin._diffusers_hook.get_hook(go._GROUP_OFFLOADING)
            before = previous.next_group

            def interrupt(*args):
                assert (
                    previous.next_group is rot._diffusers_hook.get_hook(go._GROUP_OFFLOADING).group
                )
                raise RuntimeError("interrupted")

            handle = encoder.model.register_forward_pre_hook(interrupt)
            try:
                with pytest.raises(RuntimeError, match = "interrupted"):
                    encode(False)
            finally:
                handle.remove()
            assert previous.next_group is before


def test_streamed_qwen25_vl_decodes_a_caption(monkeypatch):
    """Qwen2.5-VL, an encoder without a route of its own: every token after the first skips the vision tower."""
    from diffusers.hooks import apply_group_offloading, group_offloading as go
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    rope = {"rope_type": "default", "mrope_section": [8, 4, 4]}
    config = Qwen2_5_VLConfig(
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 64, num_heads = 4, out_hidden_size = 128
        ),
        text_config = dict(
            hidden_size = 128,
            intermediate_size = 256,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            vocab_size = VOCAB,
            rope_scaling = rope,
        ),
        image_token_id = IMG_PAD,
    )
    torch.manual_seed(0)
    encoder = Qwen2_5_VLForConditionalGeneration(config).eval()
    ids = torch.arange(20)[None] + 20
    ids[:, 6] = IMG_PAD
    inputs = dict(
        input_ids = ids,
        attention_mask = torch.ones_like(ids),
        pixel_values = torch.randn(4, 3 * 2 * 14 * 14),
        image_grid_thw = torch.tensor([[1, 2, 2]]),
        mm_token_type_ids = (ids == IMG_PAD).int(),
    )
    ask = dict(max_new_tokens = 4, min_new_tokens = 4, do_sample = False)
    with torch.inference_mode():
        want = encoder.generate(**inputs, **ask)
    rot, live = encoder.model.language_model.rotary_emb, []
    original = rot.forward

    def observe(*args, **kwargs):
        group = rot._diffusers_hook.get_hook(go._GROUP_OFFLOADING).group
        live.append(rot.inv_freq.data_ptr() != group.cpu_param_dict[rot.inv_freq].data_ptr())
        return original(*args, **kwargs)

    monkeypatch.setattr(rot, "forward", observe)
    _fake_card(monkeypatch, [])
    apply_group_offloading(
        encoder,
        onload_device = torch.device("cuda:0"),
        offload_type = "leaf_level",
        use_stream = True,
        low_cpu_mem_usage = True,
    )
    with torch.inference_mode():
        assert torch.equal(encoder.generate(**inputs, **ask), want)
    assert live == [True] * 4, "text rotary buffer was still on its host storage"


@pytest.mark.parametrize(
    "buffer_on, params, onload_self, uploads",
    [
        ("cpu", 0, False, 1),  # the chain missed it
        ("meta", 0, False, 0),  # the chain brought it
        ("cpu", 0, True, 0),  # uploads itself in diffusers' own code
        ("cpu", 1, False, 0),  # diffusers covers groups with weights
    ],
)
def test_a_missed_group_of_buffers_is_uploaded_once(
    monkeypatch, buffer_on, params, onload_self, uploads
):
    from types import SimpleNamespace

    from core.inference import diffusion_memory as memory

    seen, waits, ran = [], [], []

    class Hook:
        def pre_forward(self, module, *args, **kwargs):
            ran.append(module)
            return args, kwargs

    go = SimpleNamespace(GroupOffloadingHook = Hook)
    assert memory._install_group_offload_buffer_onload(go) is True
    assert memory._install_group_offload_buffer_onload(go) is False
    leader = torch.nn.Identity()
    hook = Hook()
    hook.group = SimpleNamespace(
        modules = [],
        parameters = [torch.nn.Parameter(torch.ones(2))] * params,
        buffers = [torch.ones(2, device = buffer_on)],
        onload_self = onload_self,
        onload_leader = leader,
        offload_device = torch.device("cpu"),
        onload_ = lambda: seen.append(1),
        stream = SimpleNamespace(synchronize = lambda: waits.append(1)),
    )
    assert hook.pre_forward(leader, 3, a = 4) == ((3,), {"a": 4})
    assert (len(seen), len(waits), ran) == (uploads, uploads, [leader])
    hook.pre_forward(torch.nn.Identity())  # not the leader: the group is not its business
    assert len(seen) == uploads
