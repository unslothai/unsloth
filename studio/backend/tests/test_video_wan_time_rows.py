# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import copy
import io
import types
import weakref

import numpy as np
import pytest
from . import test_video_batch as base

torch = pytest.importorskip("torch")
ENV = "UNSLOTH_VIDEO_WAN_TIME_ROWS"
SHAPE = dict(width = 64, height = 64, num_frames = 9, steps = 2, guidance = 5.0)
FRAMES, TOKENS = 3, 3 * 4 * 4


@pytest.fixture(autouse = True)
def _threads():
    """A real CPU load changes torch's process-wide thread count; other tests compare bits."""
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope = "module")
def model_dir(tmp_path_factory):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate("<pad> </s> <unk> a cat on the sofa".split())}
    words = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    words.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    pipe = base._tiny_wan()
    pipe.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = words,
        pad_token = "<pad>",
        eos_token = "</s>",
        unk_token = "<unk>",
        model_max_length = 512,
    )
    # Wan 2.2 TI2V-5B's model_index sets it.
    pipe.register_to_config(expand_timesteps = True)
    path = tmp_path_factory.mktemp("wan") / "Wan2.2-TI2V-5B-Diffusers"
    pipe.save_pretrained(str(path))
    return str(path)


def _held(temb):
    return tuple(getattr(temb, "rows", temb).shape)


def _render(model_dir, monkeypatch, **request):
    """Returns (timestep table shapes the blocks got, clip frames)."""
    from core.inference import diffusion_attention
    from core.inference import video as video_module

    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setattr(video_module, "validate_video_request_shape", lambda *a, **k: None)
    backend = video_module.VideoBackend()
    frames, shapes = [], set()
    backend._encode_mp4 = lambda clip, *a, **k: frames.append(np.asarray(clip)) or b""
    monkeypatch.setattr(base.video_gallery, "save", lambda *a, **k: {"id": "v"})
    monkeypatch.setattr(base.video_gallery, "record_job_outcome", lambda *a, **k: None)
    backend.load_pipeline(model_dir, family_override = "wan2.2-ti2v-5b")
    try:
        for block in backend._state.pipe.transformer.blocks:
            block.register_forward_pre_hook(lambda m, args: shapes.add(_held(args[2])))
        backend.begin_generate(
            prompt = "a cat on the sofa", seed = 5, video_id = "v", **{**SHAPE, **request}
        )
        base._wait_idle(backend)
        assert backend._gen.get("error") is None, backend._gen
    finally:
        backend.unload()
    return shapes, frames[0]


def _picture():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


@pytest.mark.parametrize(
    "request_, rows",
    [
        ({}, FRAMES),
        ({"guidance": 1.0}, FRAMES),
        ({"num_frames": 17}, 5),
        ({"width": 128}, FRAMES),
        ({"first_frame": True}, FRAMES),
        ({"first_frame": True, "guidance": 1.0, "num_frames": 17}, 5),
    ],
)
def test_a_clip_holds_one_row_per_frame(model_dir, monkeypatch, request_, rows):
    request_ = {**request_, **({"first_frame": _picture()} if "first_frame" in request_ else {})}
    shapes, clip = _render(model_dir, monkeypatch, **request_)
    # Two rows when the card can batch both guidance passes.
    assert {shape[1:] for shape in shapes} == {
        (rows, 6, 24)
    }, "a row per video token stays on the card for the whole step"
    monkeypatch.setenv(ENV, "0")
    shapes, before = _render(model_dir, monkeypatch, **request_)
    assert min(s[1] for s in shapes) >= TOKENS
    assert np.array_equal(clip, before)


def _module():
    from core.inference import video_wan_time_rows
    return video_wan_time_rows


def _installed(expand = True):
    pipe = base._tiny_wan()
    pipe.register_to_config(expand_timesteps = expand)
    on = _module().install_for_pipe(pipe)
    pipe.transformer._pipe = [pipe]  # The module holds it weakly, as Studio's load state does.
    return pipe.transformer, on


def _call(dit, timestep):
    """(output, shape of the table the first block got)."""
    torch.manual_seed(0)
    clips, seen = timestep.shape[0], []
    handle = dit.blocks[0].register_forward_pre_hook(lambda m, args: seen.append(_held(args[2])))
    with torch.no_grad():
        out = dit(
            hidden_states = torch.randn(clips, 16, 3, 8, 8),
            timestep = timestep,
            encoder_hidden_states = torch.randn(clips, 6, 32),
            return_dict = False,
        )[0]
    handle.remove()
    return out, seen[0]


def _start_frame(clips = 1):
    timestep = torch.full((clips, TOKENS), 900.0)
    timestep[:, : TOKENS // FRAMES] = 0.0
    return timestep


def _stock(timestep):
    out, held = _call(base._tiny_wan().transformer, timestep)
    assert held == (timestep.shape[0], TOKENS, 6, 24)
    return out


@pytest.mark.parametrize(
    "timestep",
    [
        torch.tensor([[900.0], [300.0]]).expand(2, TOKENS),
        _start_frame(),
        _start_frame(2) * torch.tensor([[1.0], [0.5]]),
        torch.cat([_start_frame(), torch.full((1, TOKENS), 900.0)]),
    ],
)
def test_batches_and_start_frames_match_the_stock_model(timestep, monkeypatch):
    dit, on = _installed()
    assert on
    got, held = _call(dit, timestep)
    assert held == (timestep.shape[0], FRAMES, 6, 24)
    assert torch.equal(got, _stock(timestep))
    # Studio's own block takes the short table as a tensor.
    _own_blocks(monkeypatch)
    got, held = _call(dit, timestep)
    assert held == (timestep.shape[0], FRAMES, 6, 24)
    assert torch.equal(got, _stock(timestep))


def _own_blocks(monkeypatch):
    from core.inference import video_wan_fused as wf

    WanTransformerBlock = pytest.importorskip(
        "diffusers.models.transformers.transformer_wan"
    ).WanTransformerBlock
    monkeypatch.setitem(wf._STATE, "forward", WanTransformerBlock.forward)
    monkeypatch.setattr(
        WanTransformerBlock, "forward", wf._make_forward(WanTransformerBlock.forward)
    )


@pytest.mark.parametrize("token", [0, 5, TOKENS - 1])
def test_a_token_at_another_time_inside_a_frame_keeps_the_table(token):
    dit, _ = _installed()
    timestep = torch.full((1, TOKENS), 900.0)
    timestep[0, token] = 0.0
    got, held = _call(dit, timestep)
    assert held == (1, TOKENS, 6, 24)
    assert torch.equal(got, _stock(timestep))


def test_a_step_split_by_tokens_keeps_the_table():
    dit, _ = _installed()
    handle = dit.condition_embedder.register_forward_hook(lambda m, args, out: None)
    assert _call(dit, _start_frame())[1] == (1, TOKENS, 6, 24)
    handle.remove()
    assert _call(dit, _start_frame())[1] == (1, FRAMES, 6, 24)


@pytest.mark.parametrize("why", ["compiled", "two cards", "CUDA graphs"])
def test_stock_blocks_that_take_tensors_only_keep_the_table(monkeypatch, why):
    from core.inference import diffusion_layer_split

    dit, _ = _installed()
    if why == "compiled":
        dit._unsloth_regional_compile_kwargs = {}
    elif why == "CUDA graphs":
        dit._pipe[0]._unsloth_cuda_graphs = (object(),)
    else:
        monkeypatch.setattr(diffusion_layer_split, "is_layer_split", lambda module: module is dit)
    assert _call(dit, _start_frame())[1] == (1, TOKENS, 6, 24)
    _own_blocks(monkeypatch)
    assert _call(dit, _start_frame())[1] == (1, FRAMES, 6, 24)


def test_the_price_knows_which_loads_hold_a_row_per_frame(monkeypatch):
    holds = _module().holds_frame_rows
    dit, _ = _installed()
    pipe = dit._pipe[0]
    assert holds(pipe) and not holds(base._tiny_wan()) and not holds(types.SimpleNamespace())
    dit._unsloth_regional_compile_kwargs = {}
    assert not holds(pipe)
    _own_blocks(monkeypatch)
    assert holds(pipe)
    monkeypatch.setenv(ENV, "0")
    assert not holds(pipe)


def test_compiled_blocks_take_text_and_start_frames_with_one_graph(monkeypatch):
    _own_blocks(monkeypatch)
    dit, _ = _installed()
    graphs = []

    def backend(graph, _example):
        graphs.append(graph)
        return graph.forward

    for block in dit.blocks:
        block.compile(backend = backend, fullgraph = True, dynamic = True)
    dit._unsloth_regional_compile_kwargs = {}
    clip = torch.full((1, TOKENS), 900.0)
    counts = []
    for timestep in (clip, _start_frame(), clip):
        got, held = _call(dit, timestep)
        assert held == (1, FRAMES, 6, 24)
        assert torch.allclose(got, _stock(timestep), atol = 1e-6)
        counts.append(len(graphs))
    assert counts[0] and len(set(counts)) == 1, "a start frame compiled the block again"


def _int8_wan():
    """Studio's INT8 route: bf16 blocks, float32 modulation, W8A8 linears with rotation."""
    from core.inference import diffusion_native_quant as nq
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    dit = WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 4,
        attention_head_dim = 128,
        in_channels = 16,
        out_channels = 16,
        text_dim = 32,
        freq_dim = 256,
        ffn_dim = 512,
        num_layers = 2,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
    )
    dit = dit.eval().to(torch.bfloat16)
    dit.condition_embedder.time_embedder.float()
    for part in (dit, *dit.blocks):
        part.scale_shift_table.data = part.scale_shift_table.data.float()
    for block in dit.blocks:
        block.norm2.float()
    layers = nq.apply_native_weight_quant(
        dit,
        nq.NATIVE_INT8,
        filter_fn = lambda module, name: (
            isinstance(module, torch.nn.Linear) and name.startswith("blocks.")
        ),
        act_int8 = True,
    )
    assert layers == 20
    owner = types.new_class("Pipe")()
    owner.transformer, owner.config = dit, types.SimpleNamespace(expand_timesteps = True)
    dit._pipe = [owner]
    return dit


def _int8_pass(dit):
    torch.manual_seed(1)
    timestep = torch.full((1, 3 * 256), 900.0)
    timestep[:, :256] = 0.0
    with torch.no_grad():
        return dit(
            hidden_states = torch.randn(1, 16, 3, 32, 32, dtype = torch.bfloat16),
            timestep = timestep,
            encoder_hidden_states = torch.randn(1, 6, 32, dtype = torch.bfloat16),
            return_dict = False,
        )[0].double()


def test_int8_blocks_give_the_stock_bits_uncompiled_and_the_old_rounding_compiled(monkeypatch):
    """Compiling rounds the block differently with either table: rows must stay as near to the stock block."""
    dit = _int8_wan()
    stock = _int8_pass(dit)
    assert _module().install_for_pipe(dit._pipe[0])
    assert torch.equal(_int8_pass(dit), stock)
    _own_blocks(monkeypatch)
    assert torch.equal(_int8_pass(dit), stock)

    # Inductor's operators without its code generation: its layer norm rounds differently.
    from torch._dynamo.backends.common import aot_autograd
    from torch._inductor.decomposition import select_decomp_table

    backend = aot_autograd(
        fw_compiler = lambda graph, _example: graph, decompositions = select_decomp_table()
    )
    for block in dit.blocks:
        block.compile(backend = backend, fullgraph = True, dynamic = True)
    dit._unsloth_regional_compile_kwargs = {}
    off, seen = {}, []
    dit.blocks[0].register_forward_pre_hook(lambda m, args: seen.append(_held(args[2])[1]))
    for rows in ("0", "1"):
        monkeypatch.setenv(ENV, rows)
        off[rows] = float((_int8_pass(dit) - stock).norm() / stock.norm())
    assert seen == [3 * 256, FRAMES]
    assert 0 < off["0"] < 0.02, "the full table is not exact either once the block is compiled"
    assert off["1"] <= 1.25 * off["0"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_rows_have_the_bits_of_the_full_table_at_the_models_width(dtype):
    wan = pytest.importorskip("diffusers.models.transformers.transformer_wan")
    torch.manual_seed(0)
    embedder = wan.WanTimeTextImageEmbedding(3072, 256, 6 * 3072, 32).to(dtype)
    embedder.time_embedder.float()
    text = torch.zeros(1, 4, 32, dtype = dtype)
    clip = torch.full((2048,), 937.5)
    start = clip.clone()
    start[:128] = 0.0
    owner = types.new_class("Pipe")()
    owner.transformer = torch.nn.Module()
    owner.transformer.__dict__[_module()._FRAMES] = 16
    with torch.no_grad():
        full = [embedder(t, text, None, 2048)[:2] for t in (clip, start)]
        embedder.__dict__[_module()._PIPE] = weakref.ref(owner)
        embedder.forward = types.MethodType(_module()._embed, embedder)
        short = [embedder(t, text, None, 2048)[:2] for t in (clip, start)]
    for tables, held in zip(full, short):
        for table, value in zip(tables, (h.rows for h in held)):
            assert value.shape == (1, 16, table.shape[-1])
            assert torch.equal(table, value.repeat_interleave(128, dim = 1))
            assert value.untyped_storage().nbytes() == value.numel() * value.element_size()


def test_a_copy_for_a_second_card_embeds_with_its_own_weights():
    dit, _ = _installed()
    other = copy.deepcopy(dit)
    _call(
        dit, _start_frame()
    )  # the source's hook notes the frames, as for both cards' halves of a step
    with torch.no_grad():
        dit.condition_embedder.time_proj.weight.zero_()
    got, held = _call(other, _start_frame())
    assert held == (1, FRAMES, 6, 24)
    assert torch.equal(got, _stock(_start_frame()))


def test_a_copy_for_a_second_card_is_not_refused():
    from core.inference.diffusion_multigpu import _hooks_present, build_replica

    dit, _ = _installed()
    assert _hooks_present(dit) is None
    replica = build_replica(dit, "cpu")
    _call(dit, _start_frame())
    got, held = _call(replica, _start_frame())
    assert held == (1, FRAMES, 6, 24) and torch.equal(got, _stock(_start_frame()))


def test_a_model_with_one_timestep_per_clip_is_left_alone(monkeypatch):
    dit, on = _installed(expand = False)
    assert not on and "forward" not in vars(dit.condition_embedder)
    monkeypatch.setenv(ENV, "0")
    assert _installed()[1] is False


def _wan_block(device, dtype):
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    torch.manual_seed(0)
    block = WanTransformerBlock(96, 192, 2, "rms_norm_across_heads", cross_attn_norm = True)
    block = block.to(device, dtype).eval()
    block.scale_shift_table.data = block.scale_shift_table.data.float()
    block.norm2.float()
    return block


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("clips", [1, 2])
@pytest.mark.parametrize("rows", [1, 6])
def test_the_fused_kernels_read_short_tables_like_the_full_one(dtype, clips, rows):
    from core.inference import video_wan_fused as wf
    if not wf.install(dtype, "cuda"):
        pytest.skip("the fused block does not run on this card")
    try:
        block = _wan_block("cuda", dtype)
        tokens = 6 * 1024  # above the self-check's slice
        x = torch.randn(clips, tokens, 96, device = "cuda", dtype = dtype)
        text = torch.randn(clips, 8, 96, device = "cuda", dtype = dtype)
        rope = tuple(torch.randn(1, tokens, 1, 48, device = "cuda") for _ in range(2))
        short = torch.randn(clips, rows, 6, 96, device = "cuda", dtype = dtype)
        full = short.repeat_interleave(tokens // rows, dim = 1)
        with torch.no_grad():
            want = block(x, text, full, rope)
            before = wf.counts()
            got = block(x, text, short, rope)
        assert torch.equal(want, got)
        assert wf.counts() == {"fused": before["fused"] + 1, "stock": before["stock"]}
        assert set(wf._VERIFIED.values()) == {True}
    finally:
        wf.uninstall()
