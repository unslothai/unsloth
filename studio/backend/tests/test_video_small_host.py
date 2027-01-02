# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from core.inference import diffusion_cast_cache as CC  # noqa: E402
from core.inference import diffusion_prequant_cache as C  # noqa: E402
from core.inference import video_small_host as VS  # noqa: E402

FP16_DEFAULT = {"vae": torch.float32, "default": torch.float16}
# Wan2.1-T2V-1.3B on a Colab T4, sizes in MiB.
WAN13 = {"text_encoder": 12748, "transformer": 2709}


@pytest.fixture(autouse = True)
def _clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv(C.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.delenv(CC.CAST_CACHE_ENV, raising = False)
    monkeypatch.delenv(C.ENV_MODE, raising = False)
    monkeypatch.delenv(VS.SMALL_HOST_ENV, raising = False)
    monkeypatch.delenv(VS.FIT_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", raising = False)
    monkeypatch.setattr(C, "_hub_source_stale", lambda shards, logger = None: False)
    with C._lock:
        C._REJECTED.clear()


def test_big_host_is_unchanged():
    plan = VS.plan_stage(WAN13, available_mib = 48000, reserve_mib = 5300, device_free_mib = 22000)
    assert not plan.engaged and plan.stage == ()
    assert "fits" in plan.reason


def test_small_t4_host_stages_the_encoder_only():
    plan = VS.plan_stage(WAN13, available_mib = 10100, reserve_mib = 3072, device_free_mib = 14600)
    assert plan.engaged
    # The DiT's dense conversion fits once the encoder is off the host.
    assert plan.stage == ("text_encoder",)
    assert plan.dense_mib == sum(WAN13.values())


def test_stages_largest_first_until_the_rest_fits():
    misses = {"text_encoder": 9000, "transformer": 6000, "transformer_2": 6000}
    plan = VS.plan_stage(misses, available_mib = 12000, reserve_mib = 3000, device_free_mib = 40000)
    assert plan.stage == ("text_encoder", "transformer")


def test_card_too_small_for_the_encoder_stages_it_split():
    plan = VS.plan_stage(WAN13, available_mib = 10100, reserve_mib = 3072, device_free_mib = 11000)
    # The card takes what fits of the encoder, host RAM the rest; the DiT converts densely.
    assert plan.stage == ("text_encoder",)
    assert plan.split == {"text_encoder": 11000 - VS._DEVICE_MARGIN_MIB}


def test_a_split_whose_host_share_does_not_fit_keeps_the_dense_load():
    plan = VS.plan_stage(WAN13, available_mib = 10100, reserve_mib = 3072, device_free_mib = 4000)
    # Too much of the encoder would stay in host RAM, so only the DiT is staged.
    assert "text_encoder" in plan.skipped
    assert plan.stage == ("transformer",) and plan.split == {}


def test_kill_switch_and_force(monkeypatch):
    monkeypatch.setenv(VS.SMALL_HOST_ENV, "0")
    assert VS.stage_disabled()
    plan = VS.plan_stage(
        WAN13,
        available_mib = 100,
        reserve_mib = 3072,
        device_free_mib = 14600,
        disabled = VS.stage_disabled(),
    )
    assert not plan.engaged
    monkeypatch.setenv(VS.SMALL_HOST_ENV, "1")
    plan = VS.plan_stage(
        WAN13,
        available_mib = 48000,
        reserve_mib = 5300,
        device_free_mib = 22000,
        forced = VS.stage_forced(),
    )
    assert plan.stage == ("text_encoder", "transformer")


def test_unreadable_host_ram_changes_nothing():
    plan = VS.plan_stage(WAN13, available_mib = None, reserve_mib = 3072, device_free_mib = 14600)
    assert not plan.engaged


def test_small_candidates_are_never_staged():
    plan = VS.plan_stage({"vae": 200}, available_mib = 100, reserve_mib = 3072, device_free_mib = 14600)
    assert not plan.engaged and plan.skipped == {"vae": "small"}


def _tiny_umt5():
    torch.manual_seed(1)
    config = transformers.UMT5Config(
        vocab_size = 64,
        d_model = 32,
        d_kv = 8,
        d_ff = 64,
        num_layers = 2,
        num_heads = 4,
        relative_attention_num_buckets = 8,
    )
    return transformers.UMT5EncoderModel(config).to(torch.float32)


def _tiny_wan():
    torch.manual_seed(0)
    return diffusers.WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 16,
        in_channels = 4,
        out_channels = 4,
        text_dim = 32,
        freq_dim = 16,
        ffn_dim = 64,
        num_layers = 2,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        eps = 1e-6,
        rope_max_seq_len = 32,
    ).to(torch.float32)


@pytest.fixture
def pipe_dir(tmp_path):
    root = tmp_path / "Wan2.1-T2V-tiny-Diffusers"
    _tiny_wan().save_pretrained(root / "transformer", max_shard_size = "60KB")
    _tiny_umt5().save_pretrained(root / "text_encoder")
    (root / "vae").mkdir()
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "transformer": ["diffusers", "WanTransformer3DModel"],
                "text_encoder": ["transformers", "UMT5EncoderModel"],
                "vae": ["diffusers", "AutoencoderKLWan"],
                "tokenizer": ["transformers", "T5TokenizerFast"],
                "scheduler": ["diffusers", "UniPCMultistepScheduler"],
            }
        )
    )
    return root


def _cands(pipe_dir):
    return {c.component: c for c in CC.candidates(pipe_dir, torch_dtype = FP16_DEFAULT)}


def _dense(cand):
    kwargs = CC._load_kwargs(cand)
    kwargs.pop("output_loading_info")
    return cand.cls.from_pretrained(str(Path(cand.source) / cand.component), **kwargs)


def _identical(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].dtype == sb[k].dtype, k
        assert sa[k].device.type == "cpu" and sb[k].device.type == "cpu", k
        assert torch.equal(
            sa[k].reshape(-1).view(torch.uint8), sb[k].reshape(-1).view(torch.uint8)
        ), k


def test_loaded_mib_keeps_wo_wide(pipe_dir):
    cand = _cands(pipe_dir)["text_encoder"]
    assert cand.parts["keep_in_fp32"] == ["wo"]
    dense = _dense(cand)
    want = sum(t.numel() * t.element_size() for t in dense.state_dict().values())
    # Tied embed_tokens is stored once; the estimate counts stored tensors at loaded width.
    got_bytes = 0
    for shard in cand.shards:
        for name, e in CC._shard_header(shard).items():
            b, end = e["data_offsets"]
            got_bytes += (end - b) if ".wo." in f".{name}" else (end - b) // 2
    assert VS.loaded_mib(cand) == -(-got_bytes // VS._MIB)
    assert got_bytes <= want


@pytest.mark.parametrize("component", ["text_encoder", "transformer"])
def test_staged_entry_reads_bit_identical_to_the_dense_load(pipe_dir, component):
    cand = _cands(pipe_dir)[component]
    assert VS.stage_on_device(cand, "cpu")
    hit = CC.read(_cands(pipe_dir)[component])
    assert hit is not None
    _identical(hit, _dense(cand))
    if component == "text_encoder":
        assert hit.encoder.block[0].layer[1].DenseReluDense.wo.weight.dtype == torch.float32
        assert hit.shared.weight.dtype == torch.float16


def _wire(
    monkeypatch,
    available,
    total = 13000,
    free = 14600,
):
    from core.inference import diffusion_small_host as SH

    calls = []
    real = VS.stage_on_device

    def fake_stage(cand, device, **kw):
        calls.append((cand.component, str(device)))
        return real(cand, "cpu", **kw)

    monkeypatch.setattr(VS, "stage_on_device", fake_stage)
    monkeypatch.setattr(VS, "_device_free_mib", lambda device: free)
    monkeypatch.setattr(VS, "_STAGE_MIN_MIB", 0)
    monkeypatch.setattr(SH, "host_ram_mib", lambda: (total, available))
    return calls


def test_video_reader_stages_then_serves_the_encoder_on_a_small_host(pipe_dir, monkeypatch):
    from core.inference import video as V

    sizes = {"text_encoder": 9000, "transformer": 2700}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    calls = _wire(monkeypatch, available = 10000)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    missed = V._read_cast_cache(
        pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda"
    )
    assert calls == [("text_encoder", "cuda")]
    assert [c.component for c in missed] == ["transformer"]
    _identical(pipe_kwargs["text_encoder"], _dense(_cands(pipe_dir)["text_encoder"]))


def test_video_reader_on_a_big_host_never_stages(pipe_dir, monkeypatch):
    from core.inference import video as V

    calls = _wire(monkeypatch, available = 48000, total = 52000)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    missed = V._read_cast_cache(
        pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda"
    )
    assert calls == []
    assert sorted(c.component for c in missed) == ["text_encoder", "transformer"]
    assert "text_encoder" not in pipe_kwargs


def test_video_reader_kill_switch(pipe_dir, monkeypatch):
    from core.inference import video as V

    monkeypatch.setenv(VS.SMALL_HOST_ENV, "0")
    calls = _wire(monkeypatch, available = 10)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda")
    assert calls == []


def test_non_cuda_device_never_stages(pipe_dir, monkeypatch):
    calls = _wire(monkeypatch, available = 10)
    assert VS.stage_misses(list(_cands(pipe_dir).values()), "cpu") == []
    assert calls == []


# Pricing the DiT alone let fp16 casts overrun host RAM on a T4.
HV15_T4 = {"transformer": 18827}
HV15_TE_MIB = 15600


def test_the_encoder_converted_beside_the_dit_is_priced():
    old = VS.plan_stage(HV15_T4, available_mib = 29238, reserve_mib = 3174, device_free_mib = 14600)
    assert not old.engaged
    plan = VS.plan_stage(
        HV15_T4,
        available_mib = 29238,
        reserve_mib = 3174,
        device_free_mib = 14600,
        others_mib = HV15_TE_MIB,
    )
    assert plan.engaged and plan.stage == ("transformer",)
    # A 15 GB card splits the DiT; its host share sits beside the encoder.
    assert plan.split == {"transformer": 14600 - VS._DEVICE_MARGIN_MIB}
    assert plan.others_mib == HV15_TE_MIB and "other converted components" in plan.reason


def test_others_that_fit_change_nothing():
    plan = VS.plan_stage(
        HV15_T4,
        available_mib = 60000,
        reserve_mib = 6000,
        device_free_mib = 14600,
        others_mib = HV15_TE_MIB,
    )
    assert not plan.engaged and "fits" in plan.reason


def test_converted_others_counts_only_a_half_dtype_change(pipe_dir):
    import safetensors.torch as st

    te = pipe_dir / "text_encoder"
    for f in te.glob("*.safetensors"):
        f.unlink()
    st.save_file({"w": torch.zeros(1024, 512, dtype = torch.bfloat16)}, str(te / "model.safetensors"))
    cands = [c for c in CC.candidates(pipe_dir, torch_dtype = FP16_DEFAULT)]
    assert {c.component for c in cands} == {
        "transformer"
    }  # the bf16 encoder is not a cast candidate
    fp16 = VS.converted_others_mib(pipe_dir, cands, torch_dtype = FP16_DEFAULT)
    assert fp16 == 1  # 1 MiB of bf16 converted to fp16 in host RAM
    bf16 = VS.converted_others_mib(
        pipe_dir, cands, torch_dtype = {"default": torch.bfloat16, "vae": torch.float32}
    )
    assert bf16 == 0  # same dtype: memory-mapped, nothing converted
    assert (
        VS.converted_others_mib(pipe_dir, cands, torch_dtype = FP16_DEFAULT, skip = ("text_encoder",))
        == 0
    )


def test_device_load_kwargs_put_the_whole_component_on_the_card():
    import types
    from unittest import mock

    cand = types.SimpleNamespace()
    with mock.patch.object(
        CC, "_load_kwargs", lambda c: {"torch_dtype": torch.float16, "output_loading_info": True}
    ):
        whole = VS._device_load_kwargs(cand, "cuda:0")
    assert whole["device_map"] == {"": "cuda:0"} and "max_memory" not in whole
    assert "output_loading_info" not in whole


def test_a_dit_neither_the_card_nor_a_split_takes_is_cast_from_its_shards(pipe_dir, monkeypatch):
    from core.inference import video as V

    sizes = {"text_encoder": 100, "transformer": 20000}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    calls = _wire(monkeypatch, available = 3500, total = 13000)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    written = []
    real = CC.save_from_source
    monkeypatch.setattr(
        CC,
        "save_from_source",
        lambda cand, **kw: written.append(cand.component) or real(cand, **kw),
    )
    missed = V._read_cast_cache(
        pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda"
    )
    assert written == ["transformer"] and ("transformer", "cuda") not in calls
    assert "transformer" in pipe_kwargs and "transformer" not in [c.component for c in missed]
    _identical(pipe_kwargs["transformer"], _dense(_cands(pipe_dir)["transformer"]))


def test_source_cast_respects_the_kill_switch(pipe_dir, monkeypatch):
    from core.inference import video as V

    monkeypatch.setenv(VS.SMALL_HOST_ENV, "0")
    sizes = {"text_encoder": 100, "transformer": 20000}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    _wire(monkeypatch, available = 3000, total = 13000)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda")
    assert "transformer" not in pipe_kwargs


def test_a_split_plan_casts_from_the_source_shards_instead(pipe_dir, monkeypatch):
    """The split DiT is cast from source shards: the dense load ran out of T4 host RAM."""
    from core.inference import video as V

    sizes = {"text_encoder": 100, "transformer": 16000}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    calls = _wire(monkeypatch, available = 18000, total = 20000)
    written = []
    real = CC.save_from_source
    monkeypatch.setattr(
        CC,
        "save_from_source",
        lambda cand, **kw: written.append(cand.component) or real(cand, **kw),
    )
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda")
    assert written == ["transformer"] and ("transformer", "cuda") not in calls
    _identical(pipe_kwargs["transformer"], _dense(_cands(pipe_dir)["transformer"]))


def test_a_split_plan_whose_source_cast_fails_is_left_to_the_normal_load(pipe_dir, monkeypatch):
    """No card/host split fallback: its host share comes back as meta tensors."""
    from core.inference import diffusion_small_host as SH
    from core.inference import video as V

    sizes = {"text_encoder": 100, "transformer": 16000}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    calls = _wire(monkeypatch, available = 18000, total = 20000)
    monkeypatch.setattr(CC, "save_from_source", lambda cand, **kw: None)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    with pytest.raises(VS.HostRamRefusal, match = "Not enough system RAM"):
        V._read_cast_cache(
            pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda"
        )
    monkeypatch.setenv(SH.HOST_RAM_CHECK_ENV, "0")
    V._read_cast_cache(pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda")
    assert ("transformer", "cuda") not in calls and "transformer" not in pipe_kwargs


def test_a_lone_dit_too_big_for_the_card_is_still_cast_from_its_shards(pipe_dir, monkeypatch):
    from core.inference import video as V

    sizes = {"text_encoder": 100, "transformer": 20000}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    _wire(monkeypatch, available = 3500, total = 13000)
    monkeypatch.setattr(VS, "_STAGE_MIN_MIB", 512)
    written = []
    real = CC.save_from_source
    monkeypatch.setattr(
        CC,
        "save_from_source",
        lambda cand, **kw: written.append(cand.component) or real(cand, **kw),
    )
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(pipe_kwargs, source = str(pipe_dir), revision = None, base = None, device = "cuda")
    assert written == ["transformer"] and "transformer" in pipe_kwargs


def test_a_transformers_encoder_over_the_card_is_not_split_planned():
    """Source-shard casts cover diffusers components only, so this encoder is skipped."""
    plan = VS.plan_stage(
        WAN13,
        available_mib = 16000,
        reserve_mib = 3000,
        device_free_mib = 11000,
        source_castable = {"transformer"},
    )
    assert "text_encoder" in plan.skipped and plan.split == {}
    assert plan.stage == ("transformer",)


# Wan2.2-TI2V-5B on a Colab T4: converting bf16 UMT5 in host RAM OOM-killed it.
WAN5B_T4 = {"transformer": 9558}
WAN5B_TE_MIB = 10836
WAN5B_TE_LOADED_MIB = 11414
T4_HOST = dict(available_mib = 10944, reserve_mib = 3072, device_free_mib = 14600)


def test_wan5b_on_a_standard_t4_maps_the_encoder_and_fits():
    plan = VS.plan_stage(
        WAN5B_T4,
        others_mib = WAN5B_TE_MIB,
        backable = {"text_encoder": WAN5B_TE_LOADED_MIB},
        refuse = True,
        label = "Wan2.2 TI2V 5B",
        **T4_HOST,
    )
    assert plan.engaged and plan.stage == ("transformer",) and plan.backed == ("text_encoder",)
    assert plan.host_mib == 0 and plan.refusal is None


def test_wan5b_plan_on_main_left_the_encoder_in_host_ram_and_now_refuses():
    plan = VS.plan_stage(
        WAN5B_T4, others_mib = WAN5B_TE_MIB, refuse = True, label = "Wan2.2 TI2V 5B", **T4_HOST
    )
    assert plan.stage == ("transformer",) and plan.host_mib == WAN5B_TE_MIB
    assert plan.refusal is not None and "Wan2.2 TI2V 5B" in plan.refusal
    assert "UNSLOTH_DIFFUSION_HOST_RAM_CHECK=0" in plan.refusal and "ComfyUI" not in plan.refusal
    old = VS.plan_stage(WAN5B_T4, others_mib = WAN5B_TE_MIB, **T4_HOST)
    assert old.engaged and old.stage == ("transformer",) and old.refusal is None


def test_wan5b_second_load_with_both_casts_cached_maps_the_encoder():
    plan = VS.plan_stage(
        {},
        others_mib = WAN5B_TE_MIB,
        backable = {"text_encoder": WAN5B_TE_LOADED_MIB},
        refuse = True,
        **T4_HOST,
    )
    assert plan.backed == ("text_encoder",) and plan.host_mib == 0 and plan.refusal is None


def test_an_encoder_that_cannot_be_mapped_still_refuses():
    plan = VS.plan_stage(
        WAN5B_T4,
        others_mib = WAN5B_TE_MIB + 9000,
        backable = {"text_encoder": WAN5B_TE_LOADED_MIB},
        refuse = True,
        **T4_HOST,
    )
    assert plan.backed == ("text_encoder",) and plan.refusal is not None
    assert plan.host_mib == WAN5B_TE_MIB + 9000 - WAN5B_TE_LOADED_MIB


@pytest.mark.parametrize("available", [10944, 48000])
def test_mapping_only_when_the_host_is_short(available):
    plan = VS.plan_stage(
        WAN5B_T4,
        available_mib = available,
        reserve_mib = 3072,
        device_free_mib = 14600,
        others_mib = 2000,
        backable = {"text_encoder": 2100},
        refuse = True,
    )
    assert plan.backed == () and plan.refusal is None


@pytest.fixture
def bf16_te_dir(pipe_dir):
    te = pipe_dir / "text_encoder"
    for f in te.glob("*.safetensors*"):
        f.unlink()
    _tiny_umt5().to(torch.bfloat16).save_pretrained(te)
    return pipe_dir


def _narrow(pipe_dir):
    return {c.component: c for c in CC.candidates(pipe_dir, torch_dtype = FP16_DEFAULT, narrow = True)}


def _dense_te(pipe_dir):
    return transformers.UMT5EncoderModel.from_pretrained(
        str(pipe_dir / "text_encoder"), torch_dtype = torch.float16, low_cpu_mem_usage = True
    )


def test_narrow_candidates_are_the_bf16_encoder_only(bf16_te_dir, pipe_dir):
    assert set(_cands(bf16_te_dir)) == {"transformer"}
    narrow = _narrow(bf16_te_dir)
    assert set(narrow) == {"text_encoder"} and narrow["text_encoder"].parts["from"] == "bfloat16"
    bf16 = {"vae": torch.float32, "default": torch.bfloat16}
    assert CC.candidates(bf16_te_dir, torch_dtype = bf16, narrow = True) == []


def test_narrow_candidates_fit_the_budget_left_by_the_staged_ones(monkeypatch):
    from types import SimpleNamespace

    gib = 1 << 30
    dit = SimpleNamespace(component = "transformer", nbytes = int(9.3 * gib))
    te = SimpleNamespace(component = "text_encoder", nbytes = int(12.5 * gib))
    monkeypatch.setenv(CC._cache.ENV_MAX_GB, "40")
    assert CC.fit_beside([te], [dit]) == [te]
    monkeypatch.setenv(CC._cache.ENV_MAX_GB, "20")
    assert CC.fit_beside([te], [dit]) == []
    assert CC.fit_beside([te], []) == [te]


def test_narrow_cast_reads_bit_identical_to_the_dense_load(bf16_te_dir):
    cand = _narrow(bf16_te_dir)["text_encoder"]
    assert CC.save_from_source(cand) is not None
    hit = CC.read(_narrow(bf16_te_dir)["text_encoder"])
    assert hit is not None
    _identical(hit, _dense_te(bf16_te_dir))
    assert hit.encoder.block[0].layer[1].DenseReluDense.wo.weight.dtype == torch.float32
    assert hit.shared.weight.dtype == torch.float16
    header = CC._shard_header(str(Path(CC._cache._entry(cand.key))))
    loaded = dict(hit.state_dict())
    assert cand.nbytes == sum(
        e["data_offsets"][1] - e["data_offsets"][0]
        for e in header.values()
        if isinstance(e, dict) and "dtype" in e
    )
    for name, entry in header.items():
        assert {"F16": torch.float16, "F32": torch.float32}[entry["dtype"]] == loaded[
            name
        ].dtype, name


def _wan5b_sizes(monkeypatch):
    sizes = {"transformer": 9558, "text_encoder": WAN5B_TE_LOADED_MIB}
    monkeypatch.setattr(VS, "loaded_mib", lambda cand: sizes[cand.component])
    monkeypatch.setattr(
        VS,
        "converted_others_mib",
        lambda *a, skip = (), **k: 0 if "text_encoder" in skip else WAN5B_TE_MIB,
    )


def test_wan5b_t4_reader_stages_the_dit_and_maps_the_encoder(bf16_te_dir, monkeypatch):
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    calls = _wire(monkeypatch, available = 10944, total = 12975)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    missed = V._read_cast_cache(
        pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
    )
    assert calls == [("transformer", "cuda")] and missed == []
    _identical(pipe_kwargs["text_encoder"], _dense_te(bf16_te_dir))
    calls.clear()
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(
        pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
    )
    assert calls == [] and {"transformer", "text_encoder"} <= set(pipe_kwargs)


def test_wan5b_t4_reader_refuses_when_the_encoder_cannot_be_written(bf16_te_dir, monkeypatch):
    from core.inference import diffusion_small_host as SH
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    _wire(monkeypatch, available = 10944, total = 12975)
    real = CC.save_from_source
    monkeypatch.setattr(
        CC,
        "save_from_source",
        lambda cand, **kw: None if cand.component == "text_encoder" else real(cand, **kw),
    )
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    with pytest.raises(VS.HostRamRefusal, match = "Not enough system RAM"):
        V._read_cast_cache(
            pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
        )
    monkeypatch.setenv(SH.HOST_RAM_CHECK_ENV, "0")
    V._read_cast_cache(
        pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
    )
    assert "text_encoder" not in pipe_kwargs


def test_wan5b_t4_reader_refuses_before_staging_on_a_host_too_small_even_mapped(
    bf16_te_dir, monkeypatch
):
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    monkeypatch.setattr(VS, "converted_others_mib", lambda *a, **k: WAN5B_TE_MIB + 9000)
    calls = _wire(monkeypatch, available = 10944, total = 12975)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    with pytest.raises(VS.HostRamRefusal):
        V._read_cast_cache(
            pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
        )
    assert calls == []


@pytest.mark.parametrize("env", [(VS.FIT_ENV, "0"), (VS.SMALL_HOST_ENV, "0")])
def test_wan5b_t4_kill_switch_restores_main(bf16_te_dir, monkeypatch, env):
    from core.inference import video as V

    monkeypatch.setenv(*env)
    _wan5b_sizes(monkeypatch)
    calls = _wire(monkeypatch, available = 10944, total = 12975)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(
        pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
    )
    assert "text_encoder" not in pipe_kwargs
    assert calls == ([("transformer", "cuda")] if env[0] == VS.FIT_ENV else [])


def test_wan5b_big_host_maps_nothing(bf16_te_dir, monkeypatch):
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    calls = _wire(monkeypatch, available = 48000, total = 52000)
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(
        pipe_kwargs, source = str(bf16_te_dir), revision = None, base = None, device = "cuda"
    )
    assert calls == [] and "text_encoder" not in pipe_kwargs and "transformer" not in pipe_kwargs


# A warm load priced "fits" and converted the bf16 encoder densely, causing an OOM kill.
W6800_COLD = dict(available = 13602, total = 15360)
W6800_WARM = dict(available = 14200, total = 15360)


class _Log:
    def __init__(self):
        self.lines = []

    def _add(self, msg, *args, **kw):
        self.lines.append(msg % args if args else msg)

    info = warning = error = debug = _add


def _read(V, src):
    pipe_kwargs = {"torch_dtype": dict(FP16_DEFAULT), "cache_dir": None, "local_files_only": True}
    V._read_cast_cache(pipe_kwargs, source = str(src), revision = None, base = None, device = "cuda")
    return pipe_kwargs


def test_wan5b_second_load_maps_the_cached_encoder_even_when_the_plan_fits(
    bf16_te_dir, monkeypatch
):
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    calls = _wire(monkeypatch, **W6800_COLD)
    first = _read(V, bf16_te_dir)
    assert calls == [("transformer", "cuda")] and {"transformer", "text_encoder"} <= set(first)
    log = _Log()
    monkeypatch.setattr(V, "logger", log)
    calls.clear()
    _wire(monkeypatch, **W6800_WARM)
    second = _read(V, bf16_te_dir)
    assert "text_encoder" in second
    _identical(second["text_encoder"], first["text_encoder"])
    _identical(second["text_encoder"], _dense_te(bf16_te_dir))
    assert any(
        "video.small_host: mapping cached float16 casts of ['text_encoder']" in line
        for line in log.lines
    ), log.lines


@pytest.mark.parametrize("env", [(VS.FIT_ENV, "0"), (VS.SMALL_HOST_ENV, "0")])
def test_cached_encoder_kill_switch_keeps_the_dense_conversion(bf16_te_dir, monkeypatch, env):
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    _wire(monkeypatch, **W6800_COLD)
    assert "text_encoder" in _read(V, bf16_te_dir)
    monkeypatch.setenv(*env)
    _wire(monkeypatch, **W6800_WARM)
    assert "text_encoder" not in _read(V, bf16_te_dir)


def test_cached_encoder_mapping_drops_it_from_the_host_price(bf16_te_dir, monkeypatch):
    # The cached encoder is mapped, not priced as a host conversion.
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    _wire(monkeypatch, **W6800_COLD)
    _read(V, bf16_te_dir)
    _wire(monkeypatch, available = 9000, total = 15360)
    assert {"transformer", "text_encoder"} <= set(_read(V, bf16_te_dir))


def test_cached_encoder_leaves_the_other_conversions_priced(bf16_te_dir, monkeypatch):
    # Subtracting the cached encoder's loaded size from others under-priced them.
    from core.inference import video as V

    _wan5b_sizes(monkeypatch)
    _wire(monkeypatch, **W6800_COLD)
    _read(V, bf16_te_dir)
    expert = 20000
    monkeypatch.setattr(
        VS,
        "converted_others_mib",
        lambda *a, skip = (), **k: expert + (0 if "text_encoder" in skip else WAN5B_TE_MIB),
    )
    seen = []
    real = VS.plan_stage
    monkeypatch.setattr(
        VS, "plan_stage", lambda *a, **k: seen.append(k["others_mib"]) or real(*a, **k)
    )
    _wire(monkeypatch, **W6800_WARM)
    assert "text_encoder" in _read(V, bf16_te_dir)
    assert seen == [expert]


def _real_encoder_sizes(monkeypatch, **encoders):
    from core.inference import diffusion_small_host as SH

    # Wan 2.2 5B / A14B as stored: UMT5-XXL in bf16, 1920 MiB of it kept in float32 once loaded.
    encoders = encoders or {"text_encoder": (10835, 1920)}
    stored = {
        name: SH.StoredComponent(name, mib, "bfloat16", kept, "transformers")
        for name, (mib, kept) in encoders.items()
    }
    stored["transformer"] = SH.StoredComponent("transformer", 9558, "bfloat16", 0, "diffusers")
    monkeypatch.setattr(SH, "stored_components", lambda snapshot: stored)
    monkeypatch.setattr(SH, "host_commit_mib", lambda: None)


def _decide(
    source,
    dtype = torch.float16,
    **kwargs,
):
    return VS.mapped_encoder_decision(
        str(source), dtype, label = "Wan 2.2 5B", **{"device": "cuda", **kwargs}
    )


@pytest.mark.parametrize(
    "available, kept_in_file",
    [(4000, True), (10859, True), (13500, True), (15400, True), (20000, False)],
)
def test_a_gguf_keeps_the_encoder_in_its_file_until_the_copy_and_the_reserve_fit(
    bf16_te_dir, monkeypatch, available, kept_in_file
):
    _real_encoder_sizes(monkeypatch)
    _wire(monkeypatch, available = available, total = 16000)
    decision = _decide(bf16_te_dir)
    assert (decision is not None) is kept_in_file
    if kept_in_file:
        # The denoiser comes from the GGUF: the dense one beside it is never priced or loaded.
        assert decision.storage_dtypes == {"text_encoder": "bfloat16"}


def test_a_gguf_on_a_pc_too_small_even_so_ends_with_a_sentence(bf16_te_dir, monkeypatch):
    from core.inference import diffusion_small_host as SH

    _real_encoder_sizes(monkeypatch)
    _wire(monkeypatch, available = 1, total = 16000)
    with pytest.raises(VS.HostRamRefusal, match = "Not enough system RAM to load Wan 2.2 5B"):
        _decide(bf16_te_dir)
    monkeypatch.setenv(SH.HOST_RAM_CHECK_ENV, "0")
    assert _decide(bf16_te_dir) is not None


def test_a_gguf_load_changes_nothing_elsewhere(bf16_te_dir, monkeypatch):
    _real_encoder_sizes(monkeypatch)
    _wire(monkeypatch, available = 1, total = 16000)
    assert _decide(bf16_te_dir, dtype = torch.bfloat16) is None
    assert _decide(bf16_te_dir, dtype = torch.float32) is None
    assert _decide(bf16_te_dir, device = "rocm") is None
    assert _decide(bf16_te_dir, device = "cpu") is None
    assert _decide(bf16_te_dir, skip = ("text_encoder",)) is None
    assert _decide(bf16_te_dir / "text_encoder") is None  # no model_index.json
    for env in (VS.SMALL_HOST_ENV, VS.FIT_ENV):
        with monkeypatch.context() as m:
            m.setenv(env, "0")
            assert _decide(bf16_te_dir) is None


def _encoded(model, **kwargs):
    ids = torch.randint(1, 60, (2, 11), generator = torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    with torch.no_grad():
        return model(input_ids = ids, attention_mask = mask, **kwargs)[0]


@pytest.mark.parametrize("offloaded", [False, True])
def test_an_encoder_cast_layer_by_layer_gives_the_bits_of_the_copy(
    bf16_te_dir, monkeypatch, offloaded
):
    from types import SimpleNamespace

    from core.inference import diffusion_small_host as SH

    monkeypatch.setattr(SH, "_STREAM_MIN_MIB", 0)
    _wire(monkeypatch, available = 7000, total = 16000)
    monkeypatch.setenv(SH.SMALL_HOST_ENV, "1")  # the tiny files fit any PC
    decision = _decide(bf16_te_dir)
    te = transformers.UMT5EncoderModel.from_pretrained(
        str(bf16_te_dir / "text_encoder"), torch_dtype = torch.bfloat16, low_cpu_mem_usage = True
    ).eval()
    VS.cast_mapped_encoders_(SimpleNamespace(text_encoder = te), decision, torch.float16)
    block = te.encoder.block[1].layer[1].DenseReluDense
    assert te.dtype == torch.float16 and block.wi_0.weight.dtype == torch.bfloat16
    # the layer that must run in float32 stays bf16 in its file too, T5's own code reads float32
    kept = block.wo._parameters["weight"]
    assert kept.dtype == torch.bfloat16 and block.wo.weight.dtype == torch.float32
    assert all(p.dtype != torch.float32 for p in te.parameters())
    if offloaded:
        from diffusers.hooks import apply_group_offloading
        apply_group_offloading(
            te,
            onload_device = torch.device("cpu"),
            offload_device = torch.device("cpu"),
            offload_type = "leaf_level",
        )
    want = _encoded(_dense_te(bf16_te_dir).eval())
    got = _encoded(te)
    assert got.dtype == want.dtype == torch.float16 and torch.equal(got, want)


def test_hunyuanvideos_encoder_gives_the_bits_of_the_copy_too(tmp_path):
    from types import SimpleNamespace

    config = transformers.Qwen2_5_VLTextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        rope_parameters = {"rope_type": "default", "mrope_section": [1, 1, 2], "rope_theta": 1e6},
    )
    torch.manual_seed(2)
    cls = transformers.Qwen2_5_VLTextModel
    cls(config).to(torch.bfloat16).save_pretrained(tmp_path)
    dense, te = (
        cls.from_pretrained(tmp_path, torch_dtype = dtype).eval()
        for dtype in (torch.float16, torch.bfloat16)
    )
    decision = SimpleNamespace(storage_dtypes = {"text_encoder": "bfloat16"})
    VS.cast_mapped_encoders_(SimpleNamespace(text_encoder = te), decision, torch.float16)
    assert te.layers[2].mlp.up_proj.weight.dtype == torch.bfloat16
    assert torch.equal(_encoded(te), _encoded(dense))


def test_a_resident_plan_casts_on_the_card(bf16_te_dir):
    from types import SimpleNamespace

    te = transformers.UMT5EncoderModel.from_pretrained(
        str(bf16_te_dir / "text_encoder"), torch_dtype = torch.bfloat16
    ).eval()
    decision = SimpleNamespace(storage_dtypes = {"text_encoder": "bfloat16"})
    pipe = SimpleNamespace(text_encoder = te)
    VS.cast_mapped_encoders_(pipe, decision, torch.float16, resident_device = "cpu")
    _identical(te, _dense_te(bf16_te_dir))
