# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import os
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
peft = pytest.importorskip("peft")
if not hasattr(diffusers, "Krea2Transformer2DModel"):
    pytest.skip(
        reason = "this diffusers has no Krea2Transformer2DModel to build the tiny model",
        allow_module_level = True,
    )

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_diffusion_tp2_krea2 import BLOCKS, CPU2, _inputs, _model, _run  # noqa: E402

from core.inference import diffusion_small_host as small_host  # noqa: E402
from core.inference import diffusion_tp2 as tp2  # noqa: E402
from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard  # noqa: E402

install_peft_torchao_dispatch_guard()

_PATHS = tp2._KREA2_COLUMN + tp2._KREA2_ROW
RANK = 4


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(tp2.TP_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_TP_LORA", raising = False)


def _lora(
    model,
    seed,
    extra = ("final_layer.linear",),
):
    g = torch.Generator().manual_seed(seed)
    mods = dict(model.named_modules())
    names = [f"transformer_blocks.{i}.{p}" for i in range(BLOCKS) for p in _PATHS] + list(extra)
    sd = {}
    for n in names:
        lin = mods[n]
        sd[f"transformer.{n}.lora_A.weight"] = torch.randn(RANK, lin.in_features, generator = g) * 0.3
        sd[f"transformer.{n}.lora_B.weight"] = (
            torch.randn(lin.out_features, RANK, generator = g) * 0.3
        )
    return sd


def _load(model, sd, name):
    model.load_lora_adapter(dict(sd), adapter_name = name, prefix = "transformer")


def _pair(dtype = torch.float32):
    ref = _model().to(dtype).requires_grad_(False)
    tp = copy.deepcopy(ref)
    tp2.install(tp, CPU2)
    return ref, tp


def test_sharded_lora_matches_unsplit_peft():
    ref, tp = _pair()
    base_tp = _run(tp)
    sd1, sd2 = _lora(ref, 1), _lora(ref, 2)
    _load(ref, sd1, "a")
    _load(ref, sd2, "b")
    ref.set_adapters(["a", "b"], [0.7, -0.4])
    with tp2.lora_view(tp):
        _load(tp, sd1, "a")
        _load(tp, sd2, "b")
        tp.set_adapters(["a", "b"], [0.7, -0.4])
        tp2.check_loras(tp)
    assert type(tp.transformer_blocks[0]).__name__ == "TPStack"
    assert tp2.status(tp)["lora_layers"] == BLOCKS * len(_PATHS) * 2
    want = _run(ref)
    got = _run(tp)
    assert not torch.allclose(want, base_tp, atol = 1e-3)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)
    st = tp2.status(tp)
    assert st["lora_calls"] == BLOCKS * len(_PATHS) * 2 and st["calls"] == 2


def test_slices_are_the_unsplit_factors():
    ref, tp = _pair()
    sd = _lora(ref, 3)
    with tp2.lora_view(tp):
        _load(tp, sd, "a")
    cards = tp.transformer_blocks[0].shards()
    b0, b1 = cards[0][1], cards[1][1]

    def factors(blk, path):
        hook = next(iter(tp2._get(blk, path)._forward_hooks.values()))
        cells = {type(c.cell_contents).__name__: c.cell_contents for c in hook.__closure__}
        ((a, b, s),) = cells["list"]
        return a, b, s

    full_a = sd["transformer.transformer_blocks.1.attn.to_k.lora_A.weight"]
    full_b = sd["transformer.transformer_blocks.1.attn.to_k.lora_B.weight"]
    (a0, bb0, s0), (a1, bb1, s1) = factors(b0, "attn.to_k"), factors(b1, "attn.to_k")
    assert torch.equal(a0, full_a) and torch.equal(a1, full_a)
    assert torch.equal(torch.cat([bb0, bb1]), full_b) and s0 == s1 == 1.0
    full_a = sd["transformer.transformer_blocks.1.ff.down.lora_A.weight"]
    full_b = sd["transformer.transformer_blocks.1.ff.down.lora_B.weight"]
    (a0, bb0, _), (a1, bb1, _) = factors(b0, "ff.down"), factors(b1, "ff.down")
    assert torch.equal(torch.cat([a0, a1], dim = 1), full_a)
    assert torch.equal(bb0, full_b) and torch.equal(bb1, full_b)


def test_weight_change_zero_and_unload_follow_peft():
    ref, tp = _pair()
    base = _run(tp)
    sd = _lora(ref, 4)
    _load(ref, sd, "a")
    with tp2.lora_view(tp):
        _load(tp, sd, "a")
    for w in (0.25, 1.5):
        ref.set_adapters(["a"], [w])
        with tp2.lora_view(tp):
            tp.set_adapters(["a"], [w])
        torch.testing.assert_close(_run(tp), _run(ref), rtol = 1e-5, atol = 1e-5)
    with tp2.lora_view(tp):
        tp.set_adapters(["a"], [0.0])
    assert torch.equal(_run(tp), base)
    with tp2.lora_view(tp):
        tp.unload_lora()
    assert tp2.status(tp)["lora_layers"] == 0
    assert all(not m._forward_hooks for m in tp2.shard_modules(tp))
    assert torch.equal(_run(tp), base)


def test_half_precision_row_partials_carry_the_adapter():
    ref, tp = _pair(torch.float16)
    sd = {k: v.half() for k, v in _lora(ref, 5).items()}
    _load(ref, sd, "a")
    with tp2.lora_view(tp):
        _load(tp, sd, "a")

    def run(m):
        kw = {
            k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in _inputs().items()
        }
        with torch.no_grad():
            return m(**kw)[0]

    got, want = run(tp), run(ref)
    assert got.dtype == torch.float16
    torch.testing.assert_close(got.float(), want.float(), rtol = 2e-2, atol = 2e-2)


def test_int8_shards_take_the_side_branch(monkeypatch):
    monkeypatch.setattr(small_host, "_INT8_MIN_ELEMENTS", 1)
    ref = _model()
    small_host.quantize_int8_weight_(
        ref, compute_dtype = torch.float32, work_device = "cpu", keep_device = "cpu"
    )
    tp = copy.deepcopy(ref)
    tp2.install(tp, CPU2)
    shapes = {
        f"transformer_blocks.{i}.{p}": tp2._block_shapes(tp.transformer_blocks[0], i)[p]
        for i in range(BLOCKS)
        for p in _PATHS
    }
    g = torch.Generator().manual_seed(6)
    sd = {}
    for n, (o, i_) in shapes.items():
        sd[f"transformer.{n}.lora_A.weight"] = torch.randn(RANK, i_, generator = g) * 0.3
        sd[f"transformer.{n}.lora_B.weight"] = torch.randn(o, RANK, generator = g) * 0.3
    base = _run(tp)
    with tp2.lora_view(tp):
        _load(tp, sd, "a")
        tp.set_adapters(["a"], [0.8])
    mods = dict(ref.named_modules())
    for n in shapes:
        a = sd[f"transformer.{n}.lora_A.weight"]
        b = sd[f"transformer.{n}.lora_B.weight"]
        mods[n].register_forward_hook(
            lambda m, args, out, a = a, b = b: out + (args[0] @ a.t() @ b.t()) * 0.8
        )
    got = _run(tp)
    assert not torch.allclose(got, base, atol = 1e-3)
    torch.testing.assert_close(got, _run(ref), rtol = 1e-5, atol = 1e-5)


def test_unsupported_adapters_are_refused_and_left_off():
    _ref, tp = _pair()
    base = _run(tp)
    cfg = peft.LoraConfig(
        r = 2,
        target_modules = r"transformer_blocks\.0\.attn\.to_q",
        use_dora = True,
        init_lora_weights = False,
    )
    with tp2.lora_view(tp):
        peft.inject_adapter_in_model(cfg, tp, adapter_name = "d")
        with pytest.raises(ValueError, match = "DoRA"):
            tp2.check_loras(tp)
    assert tp2.status(tp)["lora_layers"] == 0
    assert torch.equal(_run(tp), base)


def test_kill_switch_restores_the_refusal(monkeypatch):
    _ref, tp = _pair()
    monkeypatch.setenv(tp2.TP_LORA_ENV, "0")
    assert not tp2.carries_loras(tp)
    reason = tp2.lora_block_reason(SimpleNamespace(transformer = tp))
    assert reason and tp2.TP_LORA_ENV in reason
    with tp2.lora_view(tp):
        assert type(tp.transformer_blocks[0]).__name__ == "TPStack"
    monkeypatch.delenv(tp2.TP_LORA_ENV)
    assert tp2.carries_loras(tp) and tp2.lora_block_reason(SimpleNamespace(transformer = tp)) is None


class _Pipe:
    _lora_loadable_modules = ("transformer",)

    def __init__(self, transformer):
        self.transformer = transformer

    def load_lora_weights(self, source, adapter_name):
        from safetensors.torch import load_file
        sd = load_file(source) if isinstance(source, (str, os.PathLike)) else dict(source)
        self.transformer.load_lora_adapter(sd, adapter_name = adapter_name, prefix = "transformer")

    def set_adapters(self, names, adapter_weights):
        self.transformer.set_adapters(names, adapter_weights)

    def get_list_adapters(self):
        return {"transformer": list(getattr(self.transformer, "peft_config", {}) or {})}

    def unload_lora_weights(self):
        self.transformer.unload_lora()


def test_studio_loader_through_the_view(tmp_path):
    from safetensors.torch import save_file

    from core.inference import diffusion_lora_files as lora_files

    ref, tp = _pair()
    base = _run(tp)
    sd = _lora(ref, 7)
    path = str(tmp_path / "style.safetensors")
    save_file({k: v.contiguous() for k, v in sd.items()}, path)
    ref_pipe, tp_pipe = _Pipe(ref), _Pipe(tp)
    lora_files.load_adapter(ref_pipe, path, "style", "krea-2")
    lora_files.set_adapter_weights(ref_pipe, ["style"], [0.6])
    with tp2.lora_view(tp):
        lora_files.load_adapter(tp_pipe, path, "style", "krea-2")
        lora_files.set_adapter_weights(tp_pipe, ["style"], [0.6])
        tp2.check_loras(tp)
    torch.testing.assert_close(_run(tp), _run(ref), rtol = 1e-5, atol = 1e-5)
    with tp2.lora_view(tp):
        lora_files.unload_adapters(tp_pipe)
    assert torch.equal(_run(tp), base)


def test_studio_lora_gates_follow_the_switch(monkeypatch):
    from core.inference import diffusion as backend_mod

    _ref, tp = _pair()
    pipe = SimpleNamespace(transformer = tp)
    assert backend_mod._lora_load_block_reason(pipe) is None
    assert backend_mod._tp2_carries_loras_on(pipe)
    monkeypatch.setenv(tp2.TP_LORA_ENV, "0")
    assert tp2.TP_LORA_ENV in (backend_mod._lora_load_block_reason(pipe) or "")
    assert not backend_mod._tp2_carries_loras_on(pipe)


def test_backend_request_path_on_a_tp_load(monkeypatch, tmp_path):
    import threading

    from safetensors.torch import save_file

    from core.inference import diffusion as backend_mod
    from core.inference import diffusion_lora as dl

    ref, tp = _pair()
    base = _run(tp)
    sd = _lora(ref, 8)
    path = str(tmp_path / "style.safetensors")
    save_file({k: v.contiguous() for k, v in sd.items()}, path)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), path, "safetensors", w) for i, w in specs
        ],
    )
    ref.load_lora_adapter(dict(sd), adapter_name = "style", prefix = "transformer")
    pipe = _Pipe(tp)
    state = SimpleNamespace(
        pipe = pipe,
        family = SimpleNamespace(name = "krea-2"),
        kind = "pipeline",
        transformer_quant = "int8",
        hf_token = None,
    )
    backend = backend_mod.DiffusionBackend()
    for w in (0.8, 0.3):
        backend._apply_loras_with_tp_view(state, [("style", w)], threading.Event())
        ref.set_adapters(["style"], [w])
        assert type(tp.transformer_blocks[0]).__name__ == "TPStack"
        torch.testing.assert_close(_run(tp), _run(ref), rtol = 1e-5, atol = 1e-5)
    assert tp2.status(tp)["lora_layers"] == BLOCKS * len(_PATHS) * 2
    backend._apply_loras_with_tp_view(state, [], threading.Event())
    assert tp2.status(tp)["lora_layers"] == 0 and pipe._unsloth_loras == ()
    assert torch.equal(_run(tp), base)


def test_lokr_is_refused_not_silently_dropped(tmp_path):
    from safetensors.torch import save_file

    from core.inference import diffusion_lora_files as lora_files

    _ref, tp = _pair()
    base = _run(tp)
    q = _ref.transformer_blocks[0].attn.to_q
    stem = "transformer.transformer_blocks.0.attn.to_q"
    path = str(tmp_path / "kron.safetensors")
    save_file(
        {
            f"{stem}.lokr_w1": torch.randn(2, 2),
            f"{stem}.lokr_w2": torch.randn(q.out_features // 2, q.in_features // 2),
            f"{stem}.alpha": torch.tensor(1.0),
        },
        path,
    )
    assert tp2.adapter_file_refusal(path) == "it is a LoKR adapter"
    pipe = _Pipe(tp)
    with tp2.lora_view(tp):
        lora_files.load_adapter(pipe, path, "k", "krea-2")
        with pytest.raises(ValueError, match = "LoKR"):
            tp2.check_loras(tp)
        lora_files.unload_adapters(pipe)
    assert torch.equal(_run(tp), base)


def _cancelling_row_case(dtype):
    """``ff.down`` of block 0 with an adapter whose rank activation cancels across the two input halves: each
    shard-local partial is +-1.6e5 (past fp16), the unsplit product is exactly 0."""
    ref, tp = _pair(dtype)
    stem = "transformer.transformer_blocks.0.ff.down"
    lin = dict(ref.named_modules())["transformer_blocks.0.ff.down"]
    k = lin.in_features // 2
    a = torch.zeros(RANK, lin.in_features)
    a[0, 0] = a[0, k] = 2.0
    b = torch.zeros(lin.out_features, RANK)
    b[:, 0] = 1.0
    sd = {f"{stem}.lora_A.weight": a.to(dtype), f"{stem}.lora_B.weight": b.to(dtype)}
    _load(ref, sd, "a")
    with tp2.lora_view(tp):
        _load(tp, sd, "a")
    x = torch.zeros(3, lin.in_features)
    x[:, 0], x[:, k] = 40000.0, -40000.0
    cards = tp.transformer_blocks[0].shards()
    shards = [tp2._get(cards[c][0], "ff.down") for c in range(2)]
    ref_layer = dict(ref.named_modules())["transformer_blocks.0.ff.down"]
    return x, k, shards, ref_layer


def test_fp16_row_adapter_partials_do_not_overflow_before_the_reduce():
    x, k, shards, ref_layer = _cancelling_row_case(torch.float16)
    xh = x.half()
    with torch.no_grad():
        parts = [shards[0](xh[:, :k]), shards[1](xh[:, k:])]
        want = ref_layer(xh).float()
    assert all(p.dtype == torch.float32 for p in parts)
    got = parts[0] + parts[1]
    assert torch.isfinite(want).all()
    assert torch.isfinite(
        got
    ).all(), "a shard-local adapter partial overflowed fp16 before the reduce"
    torch.testing.assert_close(got.half().float(), want, rtol = 1e-2, atol = 1.0)


def test_fp16_autocast_row_adapter_partials_do_not_overflow_before_the_reduce():
    x, k, shards, ref_layer = _cancelling_row_case(torch.float32)
    try:
        with torch.autocast("cpu", dtype = torch.float16):
            torch.mm(torch.ones(2, 2), torch.ones(2, 2))
    except Exception:  # noqa: BLE001
        pytest.skip("this torch has no fp16 CPU autocast")
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.float16):
        parts = [shards[0](x[:, :k]), shards[1](x[:, k:])]
        want = ref_layer(x).float()
    got = parts[0] + parts[1]
    assert torch.isfinite(want).all()
    assert torch.isfinite(
        got
    ).all(), "a shard-local adapter partial overflowed fp16 before the reduce"


def test_backend_request_path_refuses_a_dora_file_on_a_tp_load(monkeypatch, tmp_path):
    """The diffusers Krea 2 loader drops ``dora_scale`` with a warning, so the layer check after loading sees a
    plain LoRA: the file itself has to be refused before it reaches the loader."""
    import threading

    from diffusers.loaders.lora_pipeline import Krea2LoraLoaderMixin
    from safetensors.torch import save_file

    from core.inference import diffusion as backend_mod
    from core.inference import diffusion_lora as dl

    class Pipe(Krea2LoraLoaderMixin):
        def __init__(self, m):
            self.transformer = m
            self.hf_device_map = None
            self.components = {"transformer": m}

    ref, tp = _pair()
    base = _run(tp)
    stem = "transformer.transformer_blocks.0.attn.to_q."
    sd = {k: v for k, v in _lora(ref, 9).items() if k.startswith(stem)}
    sd[stem + "dora_scale"] = torch.full((len(sd[stem + "lora_B.weight"]),), 2.0)
    path = str(tmp_path / "dora.safetensors")
    save_file({k: v.contiguous() for k, v in sd.items()}, path)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), path, "safetensors", w) for i, w in specs
        ],
    )
    pipe = Pipe(tp)
    state = SimpleNamespace(
        pipe = pipe,
        family = SimpleNamespace(name = "krea-2"),
        kind = "pipeline",
        transformer_quant = None,
        hf_token = None,
    )
    backend = backend_mod.DiffusionBackend()
    with pytest.raises(ValueError, match = "DoRA"):
        backend._apply_loras_with_tp_view(state, [("style", 1.0)], threading.Event())
    assert tp2.status(tp)["lora_layers"] == 0
    assert getattr(pipe, "_unsloth_loras", ()) == ()
    assert torch.equal(_run(tp), base)


def test_status_response_keeps_tp_lora():
    from models.inference import DiffusionStatusResponse
    assert DiffusionStatusResponse(loaded = True, tp_lora = True).model_dump()["tp_lora"] is True
    assert DiffusionStatusResponse(loaded = True).model_dump()["tp_lora"] is False
