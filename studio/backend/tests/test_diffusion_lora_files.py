# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA and LyCORIS LoKR files: key normalization and the Kronecker adapter."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_lora_files as lf  # noqa: E402

REWRITE_METADATA_ENV = "UNSLOTH_DIFFUSION_LORA_REWRITE_METADATA"


def test_alpha_folds_into_lora_b_and_down_up_rename():
    a, b = torch.randn(4, 8), torch.randn(6, 4)
    out = lf.normalize_lora(
        {
            "diffusion_model.blocks.0.attn.wq.lora_down.weight": a,
            "diffusion_model.blocks.0.attn.wq.lora_up.weight": b,
            "diffusion_model.blocks.0.attn.wq.alpha": torch.tensor(2.0),
            "diffusion_model.blocks.0.attn.wk.alpha": torch.tensor(
                1.0
            ),  # an orphan alpha is dropped
        },
        "krea-2",
    )
    assert sorted(out) == [
        "diffusion_model.blocks.0.attn.wq.lora_A.weight",
        "diffusion_model.blocks.0.attn.wq.lora_B.weight",
    ]
    assert torch.allclose(out["diffusion_model.blocks.0.attn.wq.lora_B.weight"], b * 0.5)


def test_anima_embedding_pair_becomes_a_peft_embedding_lora():
    a, b = (
        torch.randn(3, 5),
        torch.randn(11, 3),
    )  # ComfyUI: delta = B @ A on the [vocab 11, dim 5] table
    out = lf.normalize_lora(
        {
            "diffusion_model.llm_adapter.embed.lora_A.weight": a,
            "diffusion_model.llm_adapter.embed.lora_B.weight": b,
        },
        "anima",
    )
    ea = out["diffusion_model.llm_adapter.embed.lora_embedding_A"]
    eb = out["diffusion_model.llm_adapter.embed.lora_embedding_B"]
    # PEFT's embedding delta is (B' @ A').T
    assert torch.allclose((eb @ ea).T, b @ a)


def test_moss_fused_qkv_lora_splits_rows_and_shares_a():
    a, b = torch.randn(4, 6), torch.randn(9, 4)
    out = lf.normalize_lora(
        {
            "diffusion_model.layers.0.proj.qkv.lora_A.weight": a,
            "diffusion_model.layers.0.proj.qkv.lora_B.weight": b,
        },
        "moss-image",
    )
    for i, name in enumerate(("q", "k", "v")):
        assert torch.equal(out[f"diffusion_model.layers.0.proj.{name}.lora_A.weight"], a)
        assert torch.equal(
            out[f"diffusion_model.layers.0.proj.{name}.lora_B.weight"], b[i * 3 : (i + 1) * 3]
        )


def test_split_lokr_keeps_alpha_with_its_module():
    w1, w2 = torch.randn(2, 2), torch.randn(3, 3)
    lokr, rest = lf.split_lokr(
        {
            "m.lokr_w1": w1,
            "m.lokr_w2": w2,
            "m.alpha": torch.tensor(4.0),
            "n.lora_A.weight": torch.randn(1, 6),
            "n.alpha": torch.tensor(1.0),
        }
    )
    assert set(lokr["m"]) == {"lokr_w1", "lokr_w2", "alpha"}
    assert set(rest) == {"n.lora_A.weight", "n.alpha"}


def test_kron_factors_scale_like_comfyui():
    w1, w2 = torch.randn(2, 2), torch.randn(3, 3)
    # Full factors: alpha is ignored (scale 1).
    assert lf._kron_factors({"lokr_w1": w1, "lokr_w2": w2, "alpha": torch.tensor(8.0)})[2] == 1.0
    # A low-rank factor: alpha / its rank.
    _, _, scale = lf._kron_factors(
        {
            "lokr_w1": w1,
            "lokr_w2_a": torch.randn(3, 2),
            "lokr_w2_b": torch.randn(2, 3),
            "alpha": torch.tensor(1.0),
        }
    )
    assert scale == 0.5


class _Block(torch.nn.Module):
    def __init__(self, out_features = 36):
        super().__init__()
        self.proj = torch.nn.ModuleDict({"q": torch.nn.Linear(24, out_features, bias = False)})

    def forward(self, x):
        return self.proj["q"](x)


def test_kron_adapter_matches_the_dense_delta_and_restores_the_layer():
    torch.manual_seed(0)
    block = _Block().double()
    base = block.proj["q"]
    w1, w2 = torch.randn(4, 3).double(), torch.randn(9, 8).double()
    first = lf.KronAdapter(block, base, w1, w2, 1.0)
    second = lf.KronAdapter(block, block.proj["q"], w1, w2, 1.0)
    first.set_weight(0.7)
    second.set_weight(0.3)
    x = torch.randn(2, 5, 24, dtype = torch.float64)
    expected = x @ (base.weight + torch.kron(w1, w2)).T
    assert torch.allclose(block(x), expected, atol = 1e-10)
    assert block.proj["q"].weight is base.weight
    first.remove()
    second.remove()
    assert block.proj["q"] is base


def test_kron_adapter_row_slice_for_a_fused_qkv_factor():
    torch.manual_seed(1)
    block = _Block(out_features = 12).double()
    w1, w2 = (
        torch.randn(4, 3).double(),
        torch.randn(9, 8).double(),
    )  # 36 rows, this layer takes rows 12..24
    lf.KronAdapter(block, block.proj["q"], w1, w2, 1.0, rows = (12, 24))
    x = torch.randn(3, 24, dtype = torch.float64)
    base = block.proj["q"].base_layer
    assert torch.allclose(block(x), x @ (base.weight + torch.kron(w1, w2)[12:24]).T, atol = 1e-10)


def test_a_failed_lokr_allocation_leaves_the_layer_alone():
    class _OutOfMemory:
        def to(self, **_kwargs):
            raise RuntimeError("CUDA out of memory")

    block = _Block()
    base = block.proj["q"]
    with pytest.raises(RuntimeError, match = "out of memory"):
        lf.KronAdapter(block, base, torch.randn(4, 3), _OutOfMemory(), 1.0)
    assert block.proj["q"] is base


def test_the_moss_loader_keeps_the_adapter_metadata(tmp_path):
    pytest.importorskip("diffusers")
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from core.inference.diffusion_moss_image import MOSSImagePipeline

    path = tmp_path / "moss.safetensors"
    meta = {"transformer.r": 2, "transformer.lora_alpha": 8}
    save_file(
        {
            "transformer.layers.0.proj.q.lora_A.weight": torch.randn(2, 4),
            "transformer.layers.0.proj.q.lora_B.weight": torch.randn(4, 2),
        },
        str(path),
        metadata = {"lora_adapter_metadata": json.dumps(meta)},
    )
    calls = []
    pipe = SimpleNamespace(
        transformer = SimpleNamespace(load_lora_adapter = lambda sd, **kw: calls.append((sd, kw)))
    )
    MOSSImagePipeline.load_lora_weights(pipe, str(path), adapter_name = "m")
    ((state, kwargs),) = calls
    assert sorted(state) == [
        "transformer.layers.0.proj.q.lora_A.weight",
        "transformer.layers.0.proj.q.lora_B.weight",
    ]
    assert kwargs["metadata"] == meta


def test_peft_loads_around_an_existing_lokr_wrapper():
    """A LoRA added after a LoKR on one layer: PEFT injects into the bare Linear, then the wrapper goes back on."""
    pytest.importorskip("peft")
    from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard

    install_peft_torchao_dispatch_guard()  # as every diffusion entry point does
    block = _Block().double()

    class _Pipe:
        def __init__(self, transformer):
            self.transformer = transformer

        def load_lora_weights(
            self,
            _state,
            adapter_name = None,
        ):
            from peft import LoraConfig, inject_adapter_in_model
            inject_adapter_in_model(
                LoraConfig(r = 2, target_modules = ["q"]), self.transformer, adapter_name
            )

    pipe = _Pipe(block)
    adapter = lf.KronAdapter(
        block, block.proj["q"], torch.randn(4, 3).double(), torch.randn(9, 8).double(), 1.0
    )
    pipe.__dict__[lf.KRON_ATTR] = {"k": [adapter]}
    wrappers = lf._unwrap_kron(pipe)
    pipe.load_lora_weights({}, adapter_name = "l")
    lf._rewrap_kron(wrappers)
    wrapper = block.proj["q"]
    assert isinstance(wrapper, lf.kron_linear_class())
    assert type(wrapper.base_layer).__name__ == "Linear" and hasattr(wrapper.base_layer, "lora_A")


def test_an_embedding_lokr_is_refused_at_load(tmp_path):
    """A LoKR on Anima's ``llm_adapter.embed`` table (token ids, not features) fails at load, not at render."""
    conversion = pytest.importorskip("diffusers.loaders.lora_conversion_utils")
    if not hasattr(conversion, "_convert_non_diffusers_anima_lora_to_diffusers"):
        pytest.skip("this diffusers has no Anima LoRA converter")
    from safetensors.torch import save_file

    class _Conditioner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(12, 6)

    class _Pipe:
        def __init__(self):
            self.text_conditioner = _Conditioner()

    pipe = _Pipe()
    embed = pipe.text_conditioner.embed
    path = tmp_path / "lokr.safetensors"
    # A [12, 6] table: w1 [3, 2], w2 [4, 3].
    save_file(
        {
            "diffusion_model.llm_adapter.embed.lokr_w1": torch.randn(3, 2),
            "diffusion_model.llm_adapter.embed.lokr_w2": torch.randn(4, 3),
        },
        path,
    )
    with pytest.raises(ValueError, match = "embedding"):
        lf.load_adapter(pipe, str(path), "k", "anima")
    assert pipe.text_conditioner.embed is embed
    assert lf.kron_names(pipe) == ()


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(), _Block(24)])


class _RecordingPipe:
    def __init__(self, loads = True):
        self.transformer = _Net()
        self.loads = loads
        self.loaded: dict = {}

    def load_lora_weights(
        self,
        state,
        adapter_name = None,
    ):
        if self.loads:
            self.loaded[adapter_name] = dict(state)

    def get_list_adapters(self):
        return {"transformer": list(self.loaded)} if self.loaded else {}


def test_kohya_keys_resolve_to_the_layer_they_name(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    monkeypatch.setattr(lf, "_refresh_group_offload", lambda roots: None)  # no diffusers needed

    a, b = torch.randn(2, 24), torch.randn(24, 2)
    path = tmp_path / "kohya.safetensors"
    save_file(
        {
            "lora_unet_blocks_1_proj_q.lora_down.weight": a,
            "lora_unet_blocks_1_proj_q.lora_up.weight": b,
            "lora_unet_blocks_1_proj_q.alpha": torch.tensor(1.0),
            "lycoris_blocks_0_proj_q.lokr_w1": torch.randn(4, 3),
            "lycoris_blocks_0_proj_q.lokr_w2": torch.randn(9, 8),
        },
        path,
    )
    pipe = _RecordingPipe()
    lf.load_adapter(pipe, str(path), "k", "moss-image")
    loaded = pipe.loaded["k"]
    assert sorted(loaded) == [
        "diffusion_model.blocks.1.proj.q.lora_A.weight",
        "diffusion_model.blocks.1.proj.q.lora_B.weight",
    ]
    assert torch.allclose(loaded["diffusion_model.blocks.1.proj.q.lora_B.weight"], b * 0.5)
    assert isinstance(pipe.transformer.blocks[0].proj["q"], lf.kron_linear_class())


def test_a_file_needing_no_rewrite_loads_by_path(tmp_path):
    from safetensors.torch import save_file

    diffusers_format = tmp_path / "diffusers.safetensors"
    save_file(
        {
            "transformer.blocks.1.proj.q.lora_A.weight": torch.randn(2, 24),
            "transformer.blocks.1.proj.q.lora_B.weight": torch.randn(24, 2),
        },
        diffusers_format,
        metadata = {"lora_adapter_metadata": '{"r": 2, "lora_alpha": 8}'},
    )
    pipe = _RecordingPipe()
    received = []
    pipe.load_lora_weights = lambda source, adapter_name = None: (
        received.append(source),
        pipe.loaded.setdefault(adapter_name, {}),
    )
    lf.load_adapter(pipe, str(diffusers_format), "d", "krea-2")
    assert received == [str(diffusers_format)]
    reference_format = tmp_path / "reference.safetensors"
    save_file(
        {
            "diffusion_model.blocks.1.proj.q.lora_down.weight": torch.randn(2, 24),
            "diffusion_model.blocks.1.proj.q.lora_up.weight": torch.randn(24, 2),
        },
        reference_format,
    )
    lf.load_adapter(pipe, str(reference_format), "r", "krea-2")
    assert isinstance(received[-1], dict)


def test_a_lora_that_loads_into_no_layer_is_refused(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "te_only.safetensors"
    save_file(
        {
            "lora_te_layers_0_mlp_up.lora_down.weight": torch.randn(2, 8),
            "lora_te_layers_0_mlp_up.lora_up.weight": torch.randn(8, 2),
        },
        path,
    )
    with pytest.raises(ValueError, match = "none of its LoRA keys"):
        lf.load_adapter(_RecordingPipe(loads = False), str(path), "k", "moss-image")


def test_a_dora_lokr_is_refused(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "dora.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.proj.q.lokr_w1": torch.randn(4, 3),
            "diffusion_model.blocks.0.proj.q.lokr_w2": torch.randn(9, 8),
            "diffusion_model.blocks.0.proj.q.dora_scale": torch.ones(1, 24),
        },
        path,
    )
    pipe = _RecordingPipe()
    with pytest.raises(ValueError, match = "DoRA"):
        lf.load_adapter(pipe, str(path), "k", "moss-image")
    assert lf.kron_names(pipe) == ()


def test_compiled_block_reads_a_new_lokr_weight():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    block = _Block().cuda().bfloat16()
    adapter = lf.KronAdapter(block, block.proj["q"], torch.randn(4, 3), torch.randn(9, 8), 1.0)
    block.compile(fullgraph = True)
    x = torch.randn(2, 24, device = "cuda", dtype = torch.bfloat16)
    on = block(x)
    adapter.set_weight(0.0)
    off = block(x)
    assert (on - off).abs().max() > 0
    assert torch.allclose(off, x @ block.proj["q"].weight.T)


def test_moss_and_anima_have_a_lora_loader():
    from core.inference.diffusion_lora import diffusers_lora_family_supported
    assert diffusers_lora_family_supported("moss-image")
    assert diffusers_lora_family_supported("anima")


@pytest.mark.parametrize("use_stream", [False, True])
def test_lokr_attached_under_group_offload_moves_with_its_group(tmp_path, use_stream):
    """LoKR attached under group offload: groups rebuild, so factors move with their block."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from diffusers.hooks import apply_group_offloading
    from safetensors.torch import save_file

    torch.manual_seed(0)

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block(), _Block(24)])

        def forward(self, x):
            return self.blocks[0](self.blocks[1](x))

    class _Pipe:
        def __init__(self, transformer):
            self.transformer = transformer

        def unload_lora_weights(self):
            pass

    net = _Net().bfloat16()
    apply_group_offloading(
        net,
        onload_device = torch.device("cuda"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
        use_stream = use_stream,
    )
    x = torch.randn(2, 24, device = "cuda", dtype = torch.bfloat16)
    bare = net(x)
    w1, w2 = torch.randn(4, 3), torch.randn(9, 8)
    path = tmp_path / "lokr.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.proj.q.lokr_w1": w1,
            "diffusion_model.blocks.0.proj.q.lokr_w2": w2,
        },
        path,
    )
    pipe = _Pipe(net)
    lf.load_adapter(pipe, str(path), "k", "moss-image")
    out = net(x)
    inner = net.blocks[1](x)
    expected = bare + (inner @ torch.kron(w1, w2).to("cuda", torch.bfloat16).T)
    assert torch.allclose(out.float(), expected.float(), atol = 0.25, rtol = 0.05)
    lf.unload_adapters(pipe)
    assert torch.equal(net(x), bare)


def _moss_transformer():
    from core.inference.diffusion_moss_image import MOSSImageTransformer
    torch.manual_seed(1)
    return MOSSImageTransformer(
        dim = 16,
        ffn_dim = 32,
        num_heads = 2,
        num_layers = 1,
        text_dim = 16,
        freq_dim = 8,
        latent_channels = 8,
    )


@pytest.mark.parametrize("spelling", ["lora_A", "lora_down"])
def test_a_rewritten_file_keeps_the_strength_its_metadata_sets(tmp_path, monkeypatch, spelling):
    # Same tensors, same lora_adapter_metadata: only the key spelling decides whether the file is rewritten.
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    import json

    from safetensors.torch import save_file

    from core.inference.diffusion_moss_image import MOSSImagePipeline
    from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard

    install_peft_torchao_dispatch_guard()
    monkeypatch.delenv(REWRITE_METADATA_ENV, raising = False)
    model = _moss_transformer()
    x = torch.randn(3, 16)
    base = model.layers[0].proj.q(x).detach()
    torch.manual_seed(2)
    a, b = torch.randn(2, 16), torch.randn(16, 2)
    up = "lora_B" if spelling == "lora_A" else "lora_up"
    path = tmp_path / f"{spelling}.safetensors"
    save_file(
        {
            f"transformer.layers.0.proj.q.{spelling}.weight": a,
            f"transformer.layers.0.proj.q.{up}.weight": b,
        },
        str(path),
        metadata = {
            "lora_adapter_metadata": json.dumps(
                {
                    "transformer.r": 2,
                    "transformer.lora_alpha": 8,
                    "transformer.target_modules": ["layers.0.proj.q"],
                }
            )
        },
    )
    lf.load_adapter(MOSSImagePipeline(model, scheduler = None), str(path), "m", "moss-image")
    delta = model.layers[0].proj.q(x).detach() - base
    expected = 4.0 * (x @ a.T @ b.T)  # lora_alpha 8 / r 2
    assert (delta - expected).norm() / expected.norm() < 1e-6


def test_the_metadata_kill_switch_keeps_unit_strength(tmp_path, monkeypatch):
    import json

    from safetensors.torch import save_file

    path = tmp_path / "kohya.safetensors"
    b = torch.randn(24, 2)
    save_file(
        {
            "diffusion_model.blocks.1.proj.q.lora_down.weight": torch.randn(2, 24),
            "diffusion_model.blocks.1.proj.q.lora_up.weight": b,
        },
        str(path),
        metadata = {
            "lora_adapter_metadata": json.dumps({"transformer.r": 2, "transformer.lora_alpha": 8})
        },
    )
    key = "diffusion_model.blocks.1.proj.q.lora_B.weight"
    monkeypatch.delenv(REWRITE_METADATA_ENV, raising = False)
    pipe = _RecordingPipe()
    lf.load_adapter(pipe, str(path), "on", "krea-2")
    assert torch.equal(pipe.loaded["on"][key], b * 4.0)
    monkeypatch.setenv(REWRITE_METADATA_ENV, "0")
    lf.load_adapter(pipe, str(path), "off", "krea-2")
    assert pipe.loaded["off"][key] is not None and torch.equal(pipe.loaded["off"][key], b)


def test_metadata_scales_follow_peft_patterns_and_yield_to_alpha_tensors():
    a, b = torch.randn(4, 8), torch.randn(6, 4)
    meta = {"r": 4, "lora_alpha": 8, "alpha_pattern": {"attn.wk": 2}}
    state = {
        "diffusion_model.blocks.0.attn.wq.lora_A.weight": a,
        "diffusion_model.blocks.0.attn.wq.lora_B.weight": b,
        "diffusion_model.blocks.0.attn.wk.lora_A.weight": a,
        "diffusion_model.blocks.0.attn.wk.lora_B.weight": b,
        "diffusion_model.blocks.0.attn.wv.lora_down.weight": a,
        "diffusion_model.blocks.0.attn.wv.lora_up.weight": b,
        "diffusion_model.blocks.0.attn.wv.alpha": torch.tensor(1.0),  # the tensor alpha wins
    }
    out = lf.normalize_lora(state, "krea-2", meta)
    stem = "diffusion_model.blocks.0.attn."
    assert torch.allclose(out[stem + "wq.lora_B.weight"], b * 2.0)
    assert torch.allclose(out[stem + "wk.lora_B.weight"], b * 0.5)  # alpha_pattern 2 / 4
    assert torch.allclose(out[stem + "wv.lora_B.weight"], b * 0.25)
    rs = lf.normalize_lora(state, "krea-2", dict(meta, use_rslora = True))
    assert torch.allclose(rs[stem + "wq.lora_B.weight"], b * 4.0)
    dora = lf.normalize_lora(state, "krea-2", dict(meta, use_dora = True))
    assert torch.allclose(dora[stem + "wq.lora_B.weight"], b * 2.0)
    assert lf.normalize_lora(state, "krea-2")[stem + "wq.lora_B.weight"] is b


def test_moss_fused_qkv_metadata_scales_every_split_projection():
    a, b = torch.randn(4, 6), torch.randn(9, 4)
    out = lf.normalize_lora(
        {
            "diffusion_model.layers.0.proj.qkv.lora_A.weight": a,
            "diffusion_model.layers.0.proj.qkv.lora_B.weight": b,
        },
        "moss-image",
        {"r": 4, "lora_alpha": 2},
    )
    for i, name in enumerate("qkv"):
        assert torch.allclose(
            out[f"diffusion_model.layers.0.proj.{name}.lora_B.weight"], b[i * 3 : (i + 1) * 3] * 0.5
        )


def test_only_the_transformers_metadata_is_read(tmp_path):
    import json

    from safetensors.torch import save_file

    def write(meta):
        path = tmp_path / "m.safetensors"
        save_file(
            {"x.lora_A.weight": torch.zeros(1, 1)},
            str(path),
            metadata = None if meta is None else {"lora_adapter_metadata": json.dumps(meta)},
        )
        return lf.read_lora_metadata(str(path))

    assert write(
        {"transformer.r": 2, "transformer.lora_alpha": 8, "text_encoder.lora_alpha": 1}
    ) == {
        "r": 2,
        "lora_alpha": 8,
    }
    assert (
        write({"r": 2, "lora_alpha": 8}) is None
    )  # diffusers drops unprefixed keys under its prefix
    assert write(None) is None
    assert lf.REWRITE_METADATA_ENV == REWRITE_METADATA_ENV
    assert lf.read_lora_metadata(str(tmp_path / "missing.safetensors")) is None


def test_a_caret_pattern_is_anchored_at_both_ends_as_in_peft():
    peft_other = pytest.importorskip("peft.utils.other")
    meta = {"r": 4, "lora_alpha": 4, "alpha_pattern": {r"^layers\.0\.proj\.q": 8}}
    for stem in ("layers.0.proj.q", "layers.0.proj.qkv"):
        want = (
            8
            if peft_other.get_pattern_key(meta["alpha_pattern"], stem) in meta["alpha_pattern"]
            else 4
        )
        assert lf._metadata_scale(meta, stem, 4) == want / 4
    assert lf._metadata_scale(meta, "layers.0.proj.qkv", 4) == 1.0


@pytest.mark.parametrize("source", ["alpha", "metadata"])
def test_the_folded_scale_covers_the_lora_b_bias(source):
    a, b, bias = torch.randn(2, 8), torch.randn(6, 2), torch.randn(6)
    stem = "diffusion_model.blocks.0.attn.wq"
    state = {
        f"{stem}.lora_down.weight": a,
        f"{stem}.lora_up.weight": b,
        f"{stem}.lora_up.bias": bias,
    }
    meta = None
    if source == "alpha":
        state[f"{stem}.alpha"] = torch.tensor(8.0)
    else:
        meta = {"r": 2, "lora_alpha": 8}
    out = lf.normalize_lora(state, "krea-2", meta)
    assert torch.allclose(out[f"{stem}.lora_B.weight"], b * 4.0)
    assert torch.allclose(out[f"{stem}.lora_B.bias"], bias * 4.0)


def test_kron_factor_pair_larger_than_any_layer_is_refused_before_multiplying():
    # ~400 KB on disk, a 100000 x 100000 fp32 product (40 GB) once multiplied; meta tensors keep the test free.
    a = torch.empty(100_000, 1, dtype = torch.bfloat16, device = "meta")
    b = torch.empty(1, 100_000, dtype = torch.bfloat16, device = "meta")
    for name in ("w1", "w2"):
        parts = {"lokr_w1": torch.randn(2, 2), "lokr_w2": torch.randn(3, 3)}
        parts.pop("lokr_" + name)
        parts.update({f"lokr_{name}_a": a, f"lokr_{name}_b": b})
        with pytest.raises(ValueError, match = "larger than any layer"):
            lf._kron_factors(parts)


def test_dora_metadata_scale_folded_into_b_matches_peft_scaling():
    """A rewritten DoRA file loads at scaling 1 (no metadata reaches PEFT): B pre-scaled by lora_alpha / r must give
    PEFT's own DoRA layer at that lora_alpha, magnitude unchanged."""
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 12, bias = False)
    x = torch.randn(3, 16)
    a, b = torch.randn(4, 16) * 0.1, torch.randn(12, 4) * 0.1

    def dora_layer(alpha, b_weight):
        model = torch.nn.Sequential(torch.nn.Linear(16, 12, bias = False))
        model[0].weight.data.copy_(base.weight.data)
        cfg = peft.LoraConfig(
            r = 4, lora_alpha = alpha, use_dora = True, target_modules = ["0"], init_lora_weights = False
        )
        model = peft.get_peft_model(model, cfg)
        layer = model.base_model.model[0]
        layer.lora_A["default"].weight.data.copy_(a)
        layer.lora_B["default"].weight.data.copy_(b_weight)
        return model, layer

    ref, ref_layer = dora_layer(8, b)
    meta = {"lora_alpha": 8, "r": 4, "use_dora": True}
    folded_b = lf.normalize_lora({"m.lora_A.weight": a, "m.lora_B.weight": b}, "krea-2", meta)[
        "m.lora_B.weight"
    ]
    got, got_layer = dora_layer(4, folded_b)  # lora_alpha == r: scaling 1, as a dict load gets
    magnitude = ref_layer.lora_magnitude_vector["default"].weight.data.clone()
    got_layer.lora_magnitude_vector["default"].weight.data.copy_(magnitude)
    with torch.no_grad():
        assert torch.allclose(ref(x), got(x), atol = 1e-6)


def test_qwen21_fused_gate_up_splits_rows_gate_first_and_shares_a():
    a, b = torch.randn(2, 8), torch.randn(12, 2)
    out = lf._qwen21_split_gate_up(
        {
            "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight": a,
            "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight": b,
            "diffusion_model.transformer_blocks.0.img_mlp.out.lora_A.weight": a,
        }
    )
    stem = "diffusion_model.transformer_blocks.0.img_mlp."
    assert sorted(out) == sorted(
        [
            stem + p
            for p in (
                "gate_layer.lora_A.weight",
                "gate_layer.lora_B.weight",
                "proj.lora_A.weight",
                "proj.lora_B.weight",
                "out.lora_A.weight",
            )
        ]
    )
    assert out[stem + "gate_layer.lora_A.weight"] is a and out[stem + "proj.lora_A.weight"] is a
    assert torch.equal(out[stem + "gate_layer.lora_B.weight"], b[:6])
    assert torch.equal(out[stem + "proj.lora_B.weight"], b[6:])
    with pytest.raises(ValueError, match = "odd row count"):
        lf._qwen21_split_gate_up({stem + "gate_up.lora_B.weight": torch.randn(5, 2)})


def test_a_qwen21_file_without_fused_gate_up_still_loads_by_path(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "split.safetensors"
    save_file(
        {
            "transformer.transformer_blocks.0.img_mlp.proj.lora_A.weight": torch.randn(2, 8),
            "transformer.transformer_blocks.0.img_mlp.proj.lora_B.weight": torch.randn(12, 2),
        },
        path,
    )
    pipe = _RecordingPipe()
    received = []

    def load(source, adapter_name = None):
        received.append(source)
        pipe.loaded[adapter_name] = {}

    pipe.load_lora_weights = load
    lf.load_adapter(pipe, str(path), "q", "qwen-image-2.1")
    assert received == [str(path)]


def _tiny_qwen21_pipe():
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    if not hasattr(diffusers, "QwenImage21Transformer2DModel"):
        pytest.skip("this diffusers has no Qwen-Image-2.1")

    class _Pipe(diffusers.QwenImage21Pipeline):
        def __init__(self, transformer):
            diffusers.DiffusionPipeline.__init__(self)
            self.register_modules(transformer = transformer)

    torch.manual_seed(0)
    transformer = diffusers.QwenImage21Transformer2DModel(
        attention_head_dim = 16,
        axes_dims_rope = [4, 6, 6],
        context_in_dim = 32,
        in_channels = 16,
        num_attention_heads = 2,
        num_layers = 2,
        out_channels = 16,
        mlp_ratio = 3,
    )
    return _Pipe(transformer), transformer


def test_a_packed_qwen21_gate_up_lora_lands_like_the_pre_split_file(tmp_path):
    """ai-toolkit's fused ``img_mlp.gate_up`` used to load every other module while PEFT dropped both MLP halves."""
    from safetensors.torch import save_file

    _pipe, probe = _tiny_qwen21_pipe()
    torch.manual_seed(1)
    packed, split = {}, {}
    for name, module in probe.named_modules():
        if not isinstance(module, torch.nn.Linear) or not name.startswith("transformer_blocks."):
            continue
        if name.endswith("img_mlp.gate_layer"):
            stem = name[: -len("gate_layer")]
            a = torch.randn(2, module.in_features)
            b = torch.randn(2 * module.out_features, 2)
            packed[f"diffusion_model.{stem}gate_up.lora_A.weight"] = a
            packed[f"diffusion_model.{stem}gate_up.lora_B.weight"] = b
            half = module.out_features
            for part, rows in (("gate_layer", b[:half]), ("proj", b[half:])):
                split[f"transformer.{stem}{part}.lora_A.weight"] = a.clone()
                split[f"transformer.{stem}{part}.lora_B.weight"] = rows.contiguous()
        elif name.endswith(("attn.to_q", "img_mlp.out")):
            a, b = torch.randn(2, module.in_features), torch.randn(module.out_features, 2)
            packed[f"diffusion_model.{name}.lora_A.weight"] = a
            packed[f"diffusion_model.{name}.lora_B.weight"] = b
            split[f"transformer.{name}.lora_A.weight"] = a.clone()
            split[f"transformer.{name}.lora_B.weight"] = b.clone()
    save_file(packed, tmp_path / "packed.safetensors")
    save_file(split, tmp_path / "split.safetensors")

    def lora_modules(fname):
        pipe, transformer = _tiny_qwen21_pipe()
        lf.load_adapter(pipe, str(tmp_path / fname), "x", "qwen-image-2.1")
        return {n: m for n, m in transformer.named_modules() if "x" in getattr(m, "lora_A", {})}

    got, want = lora_modules("packed.safetensors"), lora_modules("split.safetensors")
    assert sorted(got) == sorted(want)
    assert sum(n.endswith(("img_mlp.gate_layer", "img_mlp.proj")) for n in got) == 4
    torch.manual_seed(2)
    for name, module in want.items():
        x = torch.randn(3, module.in_features)
        with torch.no_grad():
            assert torch.equal(got[name](x), module(x)), name


def _minimal_diffusers_pipe(mixin_name: str, transformer: torch.nn.Module):
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    mixin = getattr(diffusers.loaders, mixin_name, None)
    if mixin is None:
        pytest.skip(f"this diffusers has no {mixin_name}")

    class _Pipe(mixin):
        hf_device_map = None
        text_encoder = None

        @property
        def components(self):
            return {"transformer": self.transformer}

    pipe = _Pipe()
    pipe.transformer = transformer
    return pipe


def _minimal_qwen21_transformer():
    diffusers = pytest.importorskip("diffusers")

    class _Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(16, 16, bias = False)

    class _Mlp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_layer = torch.nn.Linear(16, 24, bias = False)

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _Attn()
            self.img_mlp = _Mlp()

    class _Model(diffusers.ModelMixin, diffusers.loaders.PeftAdapterMixin):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([_Block()])

    torch.manual_seed(0)
    return _Model()


@pytest.mark.parametrize("layout", ["kohya_attn", "kohya_gate_layer", "diffusion_model"])
@pytest.mark.parametrize("alpha", [0.0, None])
def test_qwen21_zero_or_missing_alpha_loads_at_alpha_equal_rank(tmp_path, layout, alpha):
    """Non-gate_up Qwen-Image-2.1 files with alpha 0 or missing alpha must load at alpha = rank, not zeroed or KeyError."""
    from safetensors.torch import save_file

    rank = 4
    torch.manual_seed(11)
    if layout == "kohya_gate_layer":
        stems = [
            ("lora_unet_transformer_blocks_0_attn_to_q", 16, 16),
            ("lora_unet_transformer_blocks_0_img_mlp_gate_layer", 16, 24),
        ]
    elif layout == "kohya_attn":
        stems = [("lora_unet_transformer_blocks_0_attn_to_q", 16, 16)]
    else:
        stems = [("diffusion_model.transformer_blocks.0.attn.to_q", 16, 16)]

    def write(fname, alpha_value):
        state = {}
        g = torch.Generator().manual_seed(12)
        for stem, in_f, out_f in stems:
            state[f"{stem}.lora_down.weight"] = torch.randn(rank, in_f, generator = g)
            state[f"{stem}.lora_up.weight"] = torch.randn(out_f, rank, generator = g)
            if alpha_value is not None:
                state[f"{stem}.alpha"] = torch.tensor(float(alpha_value))
        path = tmp_path / fname
        save_file(state, str(path))
        return str(path)

    test_path = write("test.safetensors", alpha)
    ref_path = write("ref.safetensors", float(rank))

    got = _minimal_diffusers_pipe("QwenImageLoraLoaderMixin", _minimal_qwen21_transformer())
    want = _minimal_diffusers_pipe("QwenImageLoraLoaderMixin", _minimal_qwen21_transformer())
    lf.load_adapter(got, test_path, "x", "qwen-image-2.1")
    lf.load_adapter(want, ref_path, "x", "qwen-image-2.1")

    got_mods = {n: m for n, m in got.transformer.named_modules() if "x" in getattr(m, "lora_A", {})}
    want_mods = {
        n: m for n, m in want.transformer.named_modules() if "x" in getattr(m, "lora_A", {})
    }
    assert sorted(got_mods) == sorted(want_mods) and len(got_mods) == len(stems)
    for name in want_mods:
        assert torch.equal(got_mods[name].lora_A["x"].weight, want_mods[name].lora_A["x"].weight)
        assert torch.equal(got_mods[name].lora_B["x"].weight, want_mods[name].lora_B["x"].weight)
        assert got_mods[name].lora_A["x"].weight.abs().max().item() > 0


@pytest.mark.parametrize("suffix", ["kohya", "peft"])
def test_ideogram4_diffusion_model_zero_alpha_loads_at_alpha_equal_rank(tmp_path, suffix):
    """Non-renamed Ideogram 4 files with alpha 0 must load at alpha = rank instead of zeroing the adapter."""
    from safetensors.torch import save_file

    class _Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_out = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias = False)])

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = _Attn()

    diffusers = pytest.importorskip("diffusers")

    class _Model(diffusers.ModelMixin, diffusers.loaders.PeftAdapterMixin):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer()])

    rank = 4
    down_sfx, up_sfx = (
        ("lora_down.weight", "lora_up.weight")
        if suffix == "kohya"
        else ("lora_A.weight", "lora_B.weight")
    )
    stem = "diffusion_model.layers.0.attention.o"

    def write(fname, alpha_value):
        g = torch.Generator().manual_seed(13)
        path = tmp_path / fname
        save_file(
            {
                f"{stem}.{down_sfx}": torch.randn(rank, 16, generator = g),
                f"{stem}.{up_sfx}": torch.randn(16, rank, generator = g),
                f"{stem}.alpha": torch.tensor(float(alpha_value)),
            },
            str(path),
        )
        return str(path)

    zero_path = write("zero.safetensors", 0.0)
    ref_path = write("ref.safetensors", float(rank))

    got = _minimal_diffusers_pipe("Ideogram4LoraLoaderMixin", _Model())
    want = _minimal_diffusers_pipe("Ideogram4LoraLoaderMixin", _Model())
    lf.load_adapter(got, zero_path, "x", "ideogram-4")
    lf.load_adapter(want, ref_path, "x", "ideogram-4")

    got_mod = got.transformer.layers[0].attention.to_out[0]
    want_mod = want.transformer.layers[0].attention.to_out[0]
    assert torch.equal(got_mod.lora_A["x"].weight, want_mod.lora_A["x"].weight)
    assert torch.equal(got_mod.lora_B["x"].weight, want_mod.lora_B["x"].weight)
    assert got_mod.lora_A["x"].weight.abs().max().item() > 0


def test_flux3_model_diffusion_model_prefix_is_normalized(tmp_path, monkeypatch):
    """``model.diffusion_model.`` block keys must not be treated as plain ``diffusion_model.`` BFL keys."""
    import types

    lcu = pytest.importorskip("diffusers.loaders.lora_conversion_utils")

    def fake_flux3_converter(state_dict):
        out = {}
        for k, v in state_dict.items():
            if k.startswith("diffusion_model.single_blocks."):
                out[
                    k.replace(
                        "diffusion_model.single_blocks.", "transformer.single_transformer_blocks."
                    ).replace(".q_proj.", ".attn.to_q.")
                ] = v
            else:
                out[k] = v
        return out

    monkeypatch.setattr(
        lcu, "_convert_non_diffusers_flux3_lora_to_diffusers", fake_flux3_converter, raising = False
    )

    class _Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(16, 16, bias = False)

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _Attn()

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.single_transformer_blocks = torch.nn.ModuleList([_Block()])

    pipe = types.SimpleNamespace(transformer = _Model())
    a, b = torch.randn(4, 16), torch.randn(16, 4)

    # Plain diffusion_model. block keys still defer to diffusers by path.
    assert (
        lf._flux3_native_lora(
            pipe,
            {
                "diffusion_model.single_blocks.0.q_proj.lora_A.weight": a,
                "diffusion_model.single_blocks.0.q_proj.lora_B.weight": b,
            },
            str(tmp_path / "bfl.safetensors"),
        )
        is None
    )

    # model.diffusion_model. block keys must be normalized into transformer.* keys.
    normalized = lf._flux3_native_lora(
        pipe,
        {
            "model.diffusion_model.single_blocks.0.q_proj.lora_A.weight": a,
            "model.diffusion_model.single_blocks.0.q_proj.lora_B.weight": b,
        },
        str(tmp_path / "model_bfl.safetensors"),
    )
    assert normalized is not None
    assert sorted(normalized) == [
        "transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight",
        "transformer.single_transformer_blocks.0.attn.to_q.lora_B.weight",
    ]
    assert torch.equal(
        normalized["transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight"], a
    )
    assert torch.equal(
        normalized["transformer.single_transformer_blocks.0.attn.to_q.lora_B.weight"], b
    )
