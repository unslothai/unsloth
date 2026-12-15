# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import copy
import io
import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_PATH = pathlib.Path(__file__).resolve().parents[2] / "unsloth" / "models" / "nf4_embedding.py"
_spec = importlib.util.spec_from_file_location("nf4_embedding", _PATH)
nf4 = importlib.util.module_from_spec(_spec)
sys.modules["nf4_embedding"] = nf4  # importable for pickling
_spec.loader.exec_module(nf4)


class ToyScaledWordEmbedding(nn.Embedding):
    def __init__(self, n, d, scale):
        super().__init__(n, d)
        self.embed_scale = nn.Buffer(torch.tensor(scale), persistent = False)

    def forward(self, ids):
        return super().forward(ids) * self.embed_scale.to(self.weight.dtype)


class Toy(nn.Module):
    def __init__(
        self,
        V = 4096,
        H = 256,
        tie = False,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, H, dtype = torch.bfloat16)
        self.per_layer = ToyScaledWordEmbedding(V, H * 2, 16.0).to(torch.bfloat16)
        self.small = nn.Embedding(8, 64)
        self.lm_head = nn.Linear(H, V, bias = False, dtype = torch.bfloat16)
        if tie:
            self.lm_head.weight = self.embed_tokens.weight
        for p in self.parameters():
            p.requires_grad_(False)

    def get_input_embeddings(self):
        # The vocab table is never converted; tests treat embed_tokens as an extra table.
        return self.small

    def get_output_embeddings(self):
        return self.lm_head


def _convert(model, monkeypatch):
    monkeypatch.setattr(nf4, "_MIN_BYTES", 64 * 1024)
    return nf4.quantize_frozen_embeddings_nf4(model, force = True, verbose = False)


def test_roundtrip_codes_exact():
    torch.manual_seed(0)
    w = torch.randn(33, 128)
    packed, absmax = nf4.quantize_rows_nf4(w)
    assert packed.shape == (33, 64) and packed.dtype == torch.uint8 and absmax.shape == (33, 2)
    deq = nf4.dequantize_rows_nf4(packed, absmax, torch.float32)
    # Re-quantizing the dequantized values reproduces the same codes (fixed point).
    p2, a2 = nf4.quantize_rows_nf4(deq)
    assert torch.equal(p2, packed) and torch.allclose(a2, absmax)
    rel = (deq - w).norm() / w.norm()
    assert rel < 0.12, rel


def test_matches_bitsandbytes_layout_if_available():
    try:
        import bitsandbytes.functional as bf
        w = torch.randn(16, 128, dtype = torch.float32)
        q, st = bf.quantize_4bit(w, blocksize = 64, compress_statistics = False, quant_type = "nf4")
    except Exception as e:
        pytest.skip(reason = f"bitsandbytes CPU NF4 quantize unavailable: {e}")
    packed, absmax = nf4.quantize_rows_nf4(w)
    assert torch.allclose(absmax.reshape(-1), st.absmax.float().reshape(-1))
    ref = bf.dequantize_4bit(q, st).float()
    ours = nf4.dequantize_rows_nf4(packed, absmax, torch.float32)
    assert torch.allclose(ours, ref, atol = 1e-6), (ours - ref).abs().max()


def test_forward_gathers_rows_and_matches_full_table(monkeypatch):
    torch.manual_seed(0)
    model = Toy()
    ref_e = model.embed_tokens.weight.detach().clone()
    ref_p = model.per_layer.weight.detach().clone()
    saved = _convert(model, monkeypatch)
    assert saved > 0
    assert nf4.is_nf4_embedding(model.embed_tokens) and nf4.is_nf4_embedding(model.per_layer)
    assert not nf4.is_nf4_embedding(model.small)  # below the size floor
    ids = torch.randint(0, 4096, (3, 17))
    out = model.embed_tokens(ids)
    full = model.embed_tokens.dequantize_weight()
    assert out.dtype == torch.bfloat16 and out.shape == (3, 17, 256)
    assert torch.equal(out, F.embedding(ids, full))
    assert (out.float() - F.embedding(ids, ref_e).float()).norm() / F.embedding(
        ids, ref_e
    ).float().norm() < 0.12
    outp = model.per_layer(ids)
    assert torch.equal(
        outp,
        F.embedding(ids, model.per_layer.dequantize_weight())
        * torch.tensor(16.0, dtype = torch.bfloat16),
    )
    assert torch.allclose(outp.float(), (F.embedding(ids, ref_p) * 16).float(), rtol = 0.3, atol = 2.0)
    # Packed storage: 0.5 + 4/64 bytes per value.
    e = model.embed_tokens
    assert e.nf4_packed.numel() + 4 * e.nf4_absmax.numel() == int(4096 * 256 * 0.5625)
    assert "weight" not in dict(model.named_parameters(remove_duplicate = False))


def test_weight_metadata_is_free_and_values_dequantize(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    w = model.embed_tokens.weight
    assert w.shape == (4096, 256) and w.dtype == torch.bfloat16 and w.device.type == "cpu"
    assert w.requires_grad is False and w.dim() == 2 and w.numel() == 4096 * 256
    assert w.data_ptr() != model.lm_head.weight.data_ptr()
    full = model.embed_tokens.dequantize_weight()
    assert torch.equal(w.data[:10], full[:10])
    assert torch.equal(w.clone(), full) and type(w.clone()) is torch.Tensor
    assert torch.equal(w.to(torch.float32), full.float())
    assert torch.equal(copy.deepcopy(w), full)
    try:
        w.requires_grad_(True)
        raise AssertionError("requires_grad_ should refuse")
    except RuntimeError as e:
        assert "NF4" in str(e)


def test_state_dict_save_load_roundtrip(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    sd = model.state_dict()
    assert "embed_tokens.weight" in sd and "per_layer.weight" in sd
    assert "embed_tokens.nf4_packed" not in sd
    full = model.embed_tokens.dequantize_weight()
    buf = io.BytesIO()
    torch.save(sd, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only = True)
    assert type(loaded["embed_tokens.weight"]) is torch.Tensor
    assert torch.equal(loaded["embed_tokens.weight"], full)
    # safetensors path
    try:
        from safetensors.torch import save as st_save, load as st_load
        out = st_load(st_save({k: v.contiguous() for k, v in sd.items()}))
        assert torch.equal(out["embed_tokens.weight"], full)
    except ImportError:
        pass
    # Loading a state dict requantizes into the packed buffers.
    other = Toy()
    _convert(other, monkeypatch)
    loaded["embed_tokens.weight"] = loaded["embed_tokens.weight"] + 1
    other.load_state_dict(loaded)
    assert type(other.embed_tokens) is nn.Embedding  # loaded rows stay exact
    assert torch.equal(other.embed_tokens.weight, full + 1)


def test_tied_and_trainable_untouched(monkeypatch):
    tied = Toy(tie = True)
    _convert(tied, monkeypatch)
    assert not nf4.is_nf4_embedding(tied.embed_tokens)
    assert nf4.is_nf4_embedding(tied.per_layer)  # untied extra table still converts
    trained = Toy()
    trained.embed_tokens.weight.requires_grad_(True)
    _convert(trained, monkeypatch)
    assert not nf4.is_nf4_embedding(trained.embed_tokens)
    assert trained.embed_tokens.weight.dtype == torch.bfloat16


def test_assigning_weight_and_dequantize_restore_plain(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    full = model.embed_tokens.dequantize_weight()
    model.embed_tokens.weight = nn.Parameter(full.clone() + 1, requires_grad = False)
    assert type(model.embed_tokens) is nn.Embedding
    assert torch.equal(model.embed_tokens.weight, full + 1)
    assert "nf4_packed" not in dict(model.embed_tokens.named_buffers())
    assert nf4.dequantize_nf4_embeddings(model) == 1  # per_layer
    assert type(model.per_layer) is ToyScaledWordEmbedding and isinstance(
        model.per_layer.weight, nn.Parameter
    )


def test_resize_token_embeddings_like_copy(monkeypatch):
    # resize_token_embeddings builds a new table and copies old rows through .weight.data.
    model = Toy()
    _convert(model, monkeypatch)
    old = model.embed_tokens
    new = nn.Embedding(4100, 256, dtype = old.weight.dtype)
    n = min(old.weight.shape[0], 4100)
    new.weight.data[:n, :] = old.weight.data[:n, :]
    assert torch.equal(new.weight.data[:n], old.dequantize_weight())


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NF4_EMBEDDING", raising = False)
    model = Toy()
    assert nf4.quantize_frozen_embeddings_nf4(model) == 0
    assert not nf4.is_nf4_embedding(model.embed_tokens)


def test_peft_base_layer_skipped(monkeypatch):
    model = Toy()
    wrapper = nn.Module()
    wrapper.base_layer = model.per_layer
    model.per_layer = wrapper
    _convert(model, monkeypatch)
    assert not nf4.is_nf4_embedding(model.per_layer.base_layer)
    assert nf4.is_nf4_embedding(model.embed_tokens)


def test_multi_rank_launch_stays_16bit(monkeypatch):
    monkeypatch.setenv("UNSLOTH_NF4_EMBEDDING", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(nf4, "_MIN_BYTES", 64 * 1024)
    model = Toy()
    model.is_loaded_in_4bit = True
    assert nf4.quantize_frozen_embeddings_nf4(model, verbose = False) == 0


def test_weight_data_assignment_restores_plain_table(monkeypatch):
    # transformers' resize_token_embeddings ends with `old.weight.data = new.weight.data`.
    model = Toy()
    _convert(model, monkeypatch)
    new = torch.randn(4100, 256, dtype = torch.bfloat16)
    model.embed_tokens.weight.data = new
    assert type(model.embed_tokens) is nn.Embedding
    assert torch.equal(model.embed_tokens.weight, new)
    assert model.embed_tokens(torch.tensor([4099])).shape == (1, 256)


def test_strict_load_rejects_wrong_shape(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    sd["embed_tokens.weight"] = torch.zeros(4097, 256, dtype = torch.bfloat16)
    with pytest.raises(RuntimeError, match = "size mismatch"):
        model.load_state_dict(sd)


def test_empty_input_keeps_shape(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    assert model.embed_tokens(torch.zeros(1, 0, dtype = torch.long)).shape == (1, 0, 256)


class ForcedFloat32ScaledWordEmbedding(ToyScaledWordEmbedding):
    def forward(self, ids):
        return F.embedding(ids, self.weight).float() * self.embed_scale.float()


def test_keeps_replaced_forward_output_dtype(monkeypatch):
    model = Toy()
    model.per_layer.__class__ = ForcedFloat32ScaledWordEmbedding
    ids = torch.randint(0, 4096, (2, 5))
    _convert(model, monkeypatch)
    full = model.per_layer.dequantize_weight()
    out = model.per_layer(ids)
    assert out.dtype == torch.float32
    assert torch.equal(out, F.embedding(ids, full).float() * 16.0)


def test_only_4bit_loads_convert(monkeypatch):
    monkeypatch.setenv("UNSLOTH_NF4_EMBEDDING", "1")
    monkeypatch.setattr(nf4, "_MIN_BYTES", 64 * 1024)
    model = Toy()
    model.config = type("C", (), {"quantization_config": {"load_in_8bit": True}})()
    assert nf4.quantize_frozen_embeddings_nf4(model, verbose = False) == 0


def test_deepcopy_gives_a_trainable_dense_table(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    dup = copy.deepcopy(model.embed_tokens)
    assert type(dup) is nn.Embedding and isinstance(dup.weight, nn.Parameter)
    assert torch.equal(dup.weight, model.embed_tokens.dequantize_weight())
    assert nf4.is_nf4_embedding(model.embed_tokens)


def test_strict_load_reports_missing_weight(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    sd = {k: v.contiguous() for k, v in model.state_dict().items() if k != "embed_tokens.weight"}
    with pytest.raises(RuntimeError, match = "embed_tokens.weight"):
        model.load_state_dict(sd)


def test_out_of_memory_leaves_table_16bit(monkeypatch):
    def oom(module):
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(nf4, "_quantize_module", oom)
    model = Toy()
    assert _convert(model, monkeypatch) == 0
    assert isinstance(model.embed_tokens.weight, nn.Parameter)


def test_inplace_writes_and_freeze_calls(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    w = model.embed_tokens.weight
    assert w.requires_grad_(False) is w and nf4.is_nf4_embedding(model.embed_tokens)
    with torch.no_grad():
        nn.init.constant_(model.embed_tokens.weight, 2.0)
    assert type(model.embed_tokens) is nn.Embedding
    assert torch.equal(
        model.embed_tokens(torch.tensor([7])), torch.full((1, 256), 2.0, dtype = torch.bfloat16)
    )
    with torch.no_grad():
        model.per_layer.weight[3] = 0
    assert torch.count_nonzero(model.per_layer.weight[3]) == 0


def test_tied_through_peft_lm_head_wrapper(monkeypatch):
    model = Toy(tie = True)
    wrapper = nn.Module()
    wrapper.original_module = model.lm_head
    wrapper.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.get_output_embeddings = lambda: wrapper
    _convert(model, monkeypatch)
    assert not nf4.is_nf4_embedding(model.embed_tokens)


def test_size_queries_do_not_decode(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    w = model.embed_tokens.weight
    monkeypatch.setattr(type(model.embed_tokens), "dequantize_weight", lambda *a, **k: 1 / 0)
    assert w.nbytes == 4096 * 256 * 2
    assert w.untyped_storage().nbytes() == 4096 * 256 * 2


def test_load_own_state_dict_round_trip(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    full = model.embed_tokens.dequantize_weight()
    model.load_state_dict(model.state_dict())
    assert nf4.is_nf4_embedding(model.embed_tokens)
    assert torch.equal(model.embed_tokens.dequantize_weight(), full)
    other = Toy()
    _convert(other, monkeypatch)
    other.load_state_dict(model.state_dict())
    assert torch.equal(other.embed_tokens.weight, full)


def test_vocab_input_table_is_never_converted(monkeypatch):
    model = Toy()
    model.get_input_embeddings = lambda: model.embed_tokens
    _convert(model, monkeypatch)
    assert not nf4.is_nf4_embedding(model.embed_tokens)
    assert nf4.is_nf4_embedding(model.per_layer)


def test_input_ids_keyword(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    ids = torch.tensor([[1, 2]])
    assert torch.equal(model.per_layer(input_ids = ids), model.per_layer(ids))


def test_requires_grad_property_and_whole_model_pickle(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    model.per_layer.weight.requires_grad = False
    with pytest.raises(RuntimeError, match = "NF4"):
        model.per_layer.weight.requires_grad = True
    full = model.per_layer.dequantize_weight()
    buf = io.BytesIO()
    torch.save(model, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only = False)
    assert type(loaded.per_layer) is ToyScaledWordEmbedding
    assert torch.equal(loaded.per_layer.weight, full)
    assert nf4.is_nf4_embedding(model.per_layer)


def test_module_casts_follow_the_model(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    ids = torch.tensor([[1, 2]])
    ref = model.per_layer(ids).half()
    model.half()
    assert model.per_layer.nf4_absmax.dtype == torch.float32
    assert model.per_layer.weight.dtype == torch.float16
    out = model.per_layer(ids)
    assert out.dtype == torch.float16
    assert torch.allclose(out.float(), ref.float(), rtol = 1e-2, atol = 1e-2)


class FloatScaledWordEmbedding(nn.Embedding):
    def __init__(self, n, d, scale):
        super().__init__(n, d)
        self.embed_scale = scale

    def forward(self, ids):
        return super().forward(ids) * self.embed_scale


def test_float_embed_scale(monkeypatch):
    emb = FloatScaledWordEmbedding(512, 128, 8.0).requires_grad_(False)
    model = nn.Module()
    model.emb = emb
    ids = torch.tensor([[1, 2, 3]])
    ref = emb(ids)
    assert _convert(model, monkeypatch) > 0 and nf4.is_nf4_embedding(emb)
    out = emb(ids)
    assert out.shape == ref.shape and (out - ref).norm() / ref.norm() < 0.12


def test_table_shared_by_several_modules_untouched(monkeypatch):
    model = nn.Module()
    model.shared = nn.Embedding(512, 128).requires_grad_(False)
    model.enc = nn.Embedding(512, 128)
    model.enc.weight = model.shared.weight
    assert _convert(model, monkeypatch) == 0
    assert not nf4.is_nf4_embedding(model.shared) and not nf4.is_nf4_embedding(model.enc)


def test_half_cast_keeps_fp32_scales(monkeypatch):
    emb = nn.Embedding(256, 128).requires_grad_(False)
    with torch.no_grad():
        emb.weight[0] *= 1e6
        emb.weight[1] = emb.weight[1] * 1e-3 + 0.1234567
    model = nn.Module()
    model.emb = emb
    _convert(model, monkeypatch)
    absmax = emb.nf4_absmax.clone()
    model.half()
    assert emb.weight.dtype == torch.float16 and emb.nf4_absmax.dtype == torch.float32
    model.float()
    assert torch.equal(emb.nf4_absmax, absmax)


class Fp32OutEmbedding(nn.Embedding):
    def forward(self, ids):
        return super().forward(ids).float()


def test_forced_output_dtype_survives_cast_round_trip(monkeypatch):
    emb = Fp32OutEmbedding(512, 128, dtype = torch.bfloat16).requires_grad_(False)
    monkeypatch.setattr(nf4, "_supported", lambda m: m is emb and not nf4.is_nf4_embedding(m))
    model = nn.Module()
    model.emb = emb
    _convert(model, monkeypatch)
    model.float()
    model.half()
    assert emb(torch.tensor([[1, 2]])).dtype == torch.float32


def test_replacing_the_table_does_not_decode_it(monkeypatch):
    for how in ("data", "param"):
        model = Toy()
        _convert(model, monkeypatch)
        emb = model.per_layer
        monkeypatch.setattr(type(emb), "dequantize_weight", lambda self, device = None: 1 / 0)
        new = torch.randn(4100, 512, dtype = torch.bfloat16)
        if how == "data":
            emb.weight.data = new
        else:
            emb.weight = nn.Parameter(new, requires_grad = False)
        monkeypatch.undo()
        assert not nf4.is_nf4_embedding(emb) and not hasattr(emb, "nf4_packed")
        assert emb.weight.data_ptr() == new.data_ptr()


def test_assign_load_does_not_decode_old_table(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    emb = model.per_layer
    new = torch.randn(4096, 512, dtype = torch.bfloat16)
    monkeypatch.setattr(type(emb), "dequantize_weight", lambda self, device = None: 1 / 0)
    emb.load_state_dict({"weight": new}, assign = True)
    monkeypatch.undo()
    assert not nf4.is_nf4_embedding(emb) and torch.equal(emb.weight, new)
    assert not emb.weight.requires_grad
    with pytest.raises(RuntimeError):
        model2 = Toy()
        _convert(model2, monkeypatch)
        model2.per_layer.load_state_dict({"weight": torch.randn(10, 512)}, assign = True)


def test_rejected_plain_tensor_assignment_keeps_rows(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    emb = model.per_layer
    ids = torch.tensor([[1, 2]])
    ref = emb(ids)
    with pytest.raises(TypeError):
        emb.weight = torch.full(tuple(emb.weight.shape), 5.0, dtype = emb.weight.dtype)
    assert torch.equal(emb(ids), ref)


def test_to_empty_from_meta(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    emb = model.per_layer
    emb.to("meta").to_empty(device = "cpu")
    assert emb.nf4_packed.device.type == "cpu" and emb.nf4_absmax.device.type == "cpu"
    assert emb.nf4_absmax.dtype == torch.float32


def test_module_requires_grad_unfreezes_a_dense_table(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    emb = model.per_layer
    emb.requires_grad_(False)
    assert nf4.is_nf4_embedding(emb)
    emb.requires_grad_(True)
    assert not nf4.is_nf4_embedding(emb) and emb.weight.requires_grad
    emb(torch.tensor([[1, 2]])).float().sum().backward()
    assert emb.weight.grad is not None


def test_storage_aliased_tables_untouched(monkeypatch):
    model = nn.Module()
    model.main = nn.Embedding(512, 128).requires_grad_(False)
    model.extra = nn.Embedding.from_pretrained(model.main.weight)
    assert _convert(model, monkeypatch) == 0
    assert not nf4.is_nf4_embedding(model.extra)


def test_module_type_cast_restores_dense(monkeypatch):
    model = Toy()
    _convert(model, monkeypatch)
    emb = model.per_layer
    emb.type(torch.FloatTensor)
    assert not nf4.is_nf4_embedding(emb) and emb.weight.dtype == torch.float32
    assert emb(torch.tensor([[1, 2]])).dtype == torch.float32


def test_decode_every_byte_matches_the_two_nibble_reference():
    # High nibble first, scaled in float32, then cast: the pair lookup must keep every bit of that.
    code = torch.tensor(nf4._NF4_CODE, dtype = torch.float32)
    packed = torch.arange(256, dtype = torch.uint8).repeat(3, 1)  # [3, 256] -> 512 values, 8 blocks
    absmax = torch.tensor([0.0, 1.0, 0.37, 1e-30, 3.5e4, 7.0, 2.0**-20, 123.456] * 3).view(3, 8)
    ref = torch.stack((code[(packed >> 4).long()], code[(packed & 15).long()]), -1)
    ref = (ref.view(3, 8, 64) * absmax.unsqueeze(-1)).view(3, 512)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        out = nf4.dequantize_rows_nf4(packed, absmax, dtype)
        assert out.dtype == dtype and out.shape == (3, 512)
        assert torch.equal(out, ref.to(dtype))
    lead = nf4.dequantize_rows_nf4(packed.view(3, 1, 256), absmax.view(3, 1, 8), torch.bfloat16)
    assert torch.equal(lead.view(3, 512), ref.to(torch.bfloat16))
    empty = nf4.dequantize_rows_nf4(packed[:0], absmax[:0], torch.bfloat16)
    assert empty.shape == (0, 512)


def test_decode_scratch_stays_small():
    # One int32 index and one float32 pair per byte; the old path held two nibble arrays, their stack
    # and the scaled copy (24 bytes per packed byte) before the cast.
    import weakref
    from torch.utils._python_dispatch import TorchDispatchMode

    class Live(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.live, self.peak = {}, 0

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor):
                    s = t.untyped_storage()
                    self.live.setdefault(s.data_ptr(), [s.nbytes(), []])[1].append(weakref.ref(t))
            self.live = {k: v for k, v in self.live.items() if any(r() is not None for r in v[1])}
            self.peak = max(self.peak, sum(v[0] for v in self.live.values()))
            return out

    packed = torch.randint(0, 256, (64, 512), dtype = torch.uint8)
    absmax = torch.rand(64, 16)
    with Live() as live:
        out = nf4.dequantize_rows_nf4(packed, absmax, torch.bfloat16)
    del out
    assert live.peak <= 12 * packed.numel() + 4096, live.peak / packed.numel()
