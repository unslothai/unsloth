# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 defaults to the hosted int8 ConvRot weight-only text encoder and falls back to the fp8 one."""

from __future__ import annotations

import json
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_vl")
pytest.importorskip("accelerate")

import core.inference.diffusion_te_prequant as tpq  # noqa: E402
import core.inference.prequant_safetensors as ps  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from core.inference.diffusion_precision import (  # noqa: E402
    AutoTeQuant,
    RESOLVED_APPLIED,
    RESOLVED_FELL_BACK,
    effective_te_quant,
    quantize_text_encoders,
    resolve_te_quant_request,
    te_quant_needs_resident_weights,
)
from core.inference.diffusion_prequant import ALLOW_LOCAL_PREQUANT_PATH_ENV  # noqa: E402
from core.inference.diffusion_text_encoder_trim import is_trimmed  # noqa: E402

GROUP = 256
HIDDEN, VOCAB = 256, 64
BASE = "Qwen/Qwen-Image-2.1"
REPO, INT8_NAME = (
    "unsloth/Qwen-Image-2.1-FP8",
    "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors",
)
FP8_NAME = "Qwen-Image-2.1-text_encoder-FP8.safetensors"
CUDA_BF16 = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)


def get_family(name):
    return detect_family("", override = name)


def _config():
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
            intermediate_size = 512,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 64,
            vocab_size = VOCAB,
            tie_word_embeddings = False,
            rope_scaling = {
                "rope_type": "default",
                "mrope_section": [16, 8, 8],
                "mrope_interleaved": True,
            },
        ).to_dict(),
        tie_word_embeddings = False,
    )
    config._attn_implementation = "sdpa"
    return config


def _encoder(seed = 0):
    from transformers import Qwen3VLForConditionalGeneration
    torch.manual_seed(seed)
    return Qwen3VLForConditionalGeneration(_config()).eval()


def _hidden(encoder, ids):
    lm = encoder.model.language_model
    handle = lm.norm.register_forward_hook(lambda m, a, o: a[0])
    try:
        with torch.no_grad():
            out = encoder(
                input_ids = ids, attention_mask = torch.ones_like(ids), output_hidden_states = True
            )
    finally:
        handle.remove()
    return out.hidden_states


def _container(tmp_path, name, state, fmt, scheme):
    from safetensors.torch import save_file

    meta = {
        ps.UNSLOTH_FORMAT_KEY: fmt,
        ps.UNSLOTH_METADATA_KEY: json.dumps(
            {
                "scheme": scheme,
                "component": "text_encoder",
                "base_model_id": BASE,
                "te_class": "Qwen3VLForConditionalGeneration",
            }
        ),
        "tensor_names": json.dumps(sorted(state)),
        **{n: json.dumps({"_type": "Tensor"}) for n in state},
    }
    path = tmp_path / name
    save_file({k: v.contiguous() for k, v in state.items()}, str(path), metadata = meta)
    return path


def _int8_state(encoder):
    """The builder's layout: decoder projections int8 + scale + comfy_quant, lm_head dropped, the rest dense."""
    import re

    lin = re.compile(
        r"^model\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$"
    )
    blob = torch.tensor(
        list(
            json.dumps(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}
            ).encode()
        ),
        dtype = torch.uint8,
    )
    state = {}
    for k, v in encoder.state_dict().items():
        if k == "lm_head.weight":
            continue
        if lin.match(k):
            q, s = tpq.quantize_int8_convrot_weight(v, GROUP)
            state[k] = q
            state[k[:-7] + ".weight_scale"] = s
            state[k[:-7] + ".comfy_quant"] = blob.clone()
        else:
            state[k] = v.detach().clone()
    return state


def _dequantized_reference(encoder, state):
    """Dense encoder whose projections are the int8 weights mapped back: W = (q * s) @ blockdiag(H)."""
    from core.inference.diffusion_convrot import build_convrot_hadamard

    h = build_convrot_hadamard(GROUP, dtype = torch.float32)
    sd = encoder.state_dict()
    for k in list(sd):
        if k + "_scale" in state:
            q, s = state[k].float(), state[k + "_scale"]
            o, i = q.shape
            sd[k] = ((q * s).reshape(o, i // GROUP, GROUP) @ h).reshape(o, i)
    encoder.load_state_dict(sd)
    return encoder


@pytest.fixture
def int8_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "_torchao_helpers", lambda: None)
    monkeypatch.setenv(ALLOW_LOCAL_PREQUANT_PATH_ENV, str(tmp_path))
    import transformers

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *_a, **_k: _config())
    encoder = _encoder(seed = 5)
    state = _int8_state(encoder)
    path = _container(tmp_path, INT8_NAME, state, tpq.TE_PREQUANT_FORMAT_INT8_CONVROT, "int8")
    return encoder, state, path


def _load(
    path,
    scheme = "int8",
    trim = True,
):
    return tpq.load_prequant_text_encoder(
        BASE,
        "text_encoder",
        tpq.TePrequantSource(kind = "path", location = str(path)),
        dtype = torch.float32,
        scheme = scheme,
        local_files_only = True,
        trim_lm_head = trim,
    )


def test_family_default_is_hosted_int8_and_needs_no_torchao():
    fam = get_family("qwen-image-2.1")
    mode, auto = resolve_te_quant_request(None, fam.te_quant_auto)
    assert (mode, auto) == ("int8", True)
    # No keep-bf16 schedule, so pre-load gates see the fp8 storage cast: no torchao, offload allowed.
    assert effective_te_quant(mode, fam.name) == "fp8"
    assert not te_quant_needs_resident_weights(effective_te_quant(mode, fam.name))


def test_int8_source_prefers_the_convrot_file_then_the_fp8_one():
    fam = get_family("qwen-image-2.1")
    sources = tpq.te_prequant_sources_for_base(fam, BASE, te_quant_mode = "int8", target = CUDA_BF16)
    src = sources["text_encoder"]
    assert (src.kind, src.location) == ("repo", REPO)
    assert tpq.te_candidate_filenames(src) == (
        INT8_NAME,
        FP8_NAME,
        "Qwen-Image-2.1-text_encoder-FP8.pt",
    )
    fp8 = tpq.te_prequant_sources(fam, te_quant_mode = "fp8", target = CUDA_BF16)["text_encoder"]
    assert INT8_NAME not in tpq.te_candidate_filenames(fp8)
    # Families without a hosted int8 encoder resolve nothing for int8, as before.
    assert tpq.te_prequant_sources(get_family("sdxl"), te_quant_mode = "int8", target = CUDA_BF16) == {}


def test_keeping_the_lm_head_resolves_the_fp8_file(monkeypatch):
    from core.inference.diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV

    monkeypatch.setenv(KEEP_LM_HEAD_ENV, "1")
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")
    assert src.filename == FP8_NAME


def test_int8_file_loads_as_convrot_linears_and_matches_its_dequantized_weights(int8_file):
    from core.inference.video_minimax_h3_te import _int8_convrot_linear_class

    reference, state, path = int8_file
    encoder = _load(path)
    assert encoder is not None
    assert getattr(encoder, tpq.TE_PREQUANT_SCHEME_ATTR) == "int8"
    assert is_trimmed(encoder)
    cls = _int8_convrot_linear_class()
    layers = encoder.model.language_model.layers
    assert sum(isinstance(m, cls) for m in layers.modules()) == 2 * 7
    assert not any(isinstance(m, torch.nn.Linear) for m in layers.modules())
    assert all(m.weight.dtype == torch.int8 for m in layers.modules() if isinstance(m, cls))
    assert any(isinstance(m, torch.nn.Linear) for m in encoder.model.visual.modules())
    # Plain tensors only, so Module.to() and group offloading move it like any module.
    assert all(
        type(t) in (torch.Tensor, torch.nn.Parameter)
        for t in [*encoder.parameters(), *encoder.buffers()]
    )
    ids = torch.randint(0, VOCAB, (1, 9))
    expected = _hidden(_dequantized_reference(_encoder(seed = 5), state), ids)
    got = _hidden(encoder, ids)
    for a, b in zip(expected, got):
        torch.testing.assert_close(b, a, rtol = 1e-4, atol = 1e-4)
    dense = _hidden(reference, ids)[-1]
    cos = torch.nn.functional.cosine_similarity(dense.flatten(), got[-1].flatten(), dim = 0)
    assert cos > 0.99


def test_int8_file_is_refused_for_an_fp8_request_and_without_the_trim(int8_file):
    _, _, path = int8_file
    assert _load(path, scheme = "fp8") is None
    assert _load(path, trim = False) is None


def test_int8_request_falls_back_to_the_fp8_file_when_the_hub_404s(tmp_path, monkeypatch):
    from huggingface_hub.errors import EntryNotFoundError

    monkeypatch.setattr(ps, "_torchao_helpers", lambda: None)
    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    fp8 = tmp_path / FP8_NAME
    fp8.write_bytes(b"x")
    asked: list = []

    def fake_download(repo_id, filename, **_k):
        asked.append(filename)
        if filename == INT8_NAME:
            raise EntryNotFoundError(f"404 {filename}")
        return str(fp8)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")
    assert tpq._resolve_checkpoint_path(src, None, cache_dir = str(tmp_path)) == str(fp8)
    assert asked == [INT8_NAME, FP8_NAME]


def test_mirror_serves_the_int8_file_before_the_hub(tmp_path, monkeypatch):
    mirror = tmp_path / "mirror"
    target = mirror / REPO / INT8_NAME
    target.parent.mkdir(parents = True)
    target.write_bytes(b"x" * 7)
    monkeypatch.setenv(tpq.TE_PREQUANT_MIRROR_ENV, str(mirror))
    monkeypatch.setattr(ps, "_torchao_helpers", lambda: None)
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("the Hub was asked")
    )
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")
    assert tpq._resolve_checkpoint_path(src, None, cache_dir = str(tmp_path)) == str(target.resolve())

    class NoApi:
        def model_info(self, *a, **k):
            raise AssertionError("planning asked the Hub")

    assert tpq.te_prequant_hub_files({"text_encoder": src}, NoApi()) == {
        "text_encoder": [(INT8_NAME, 7)]
    }
    assert tpq.te_prequant_mirror_path(REPO, "../x") is None


def test_hub_plan_counts_the_file_the_repo_holds(monkeypatch):
    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")

    def api(names):
        sib = [types.SimpleNamespace(rfilename = n, size = s) for n, s in names]
        return types.SimpleNamespace(model_info = lambda *a, **k: types.SimpleNamespace(siblings = sib))

    assert tpq.te_prequant_hub_files({"te": src}, api([(FP8_NAME, 9)])) == {"te": [(FP8_NAME, 9)]}
    assert tpq.te_prequant_hub_files({"te": src}, api([(FP8_NAME, 9), (INT8_NAME, 8)])) == {
        "te": [(INT8_NAME, 8)]
    }


def _pipe(encoder):
    return types.SimpleNamespace(text_encoder = encoder)


@pytest.mark.parametrize("hosted", [False, True])
def test_rocm_fp16_qwen_encodes_with_fp8_storage(tmp_path, monkeypatch, hosted):
    pytest.importorskip("diffusers")
    target = types.SimpleNamespace(device = "cuda", backend = "rocm", dtype = torch.float16)
    encoder = _encoder().half()
    if hosted:
        monkeypatch.setenv(ALLOW_LOCAL_PREQUANT_PATH_ENV, str(tmp_path))
        monkeypatch.setattr(tpq, "_keeps_bf16_weights_mapped", lambda: True)
        encoder.config.save_pretrained(tmp_path / "text_encoder")
        state = {
            k: v.to(torch.float8_e4m3fn if k.endswith("_proj.weight") else torch.bfloat16)
            for k, v in encoder.state_dict().items()
        }
        path = _container(tmp_path, FP8_NAME, state, tpq.TE_PREQUANT_FORMAT, "fp8")
        encoder = tpq.load_prequant_text_encoder(
            BASE,
            "text_encoder",
            tpq.TePrequantSource(kind = "path", location = str(path)),
            dtype = target.dtype,
            scheme = "fp8",
            config_source = str(tmp_path),
            local_files_only = True,
        )
        assert encoder is not None
    plain = _encoder() if hosted else _encoder().half()
    pipe = _pipe(encoder)
    if hosted:
        pipe.text_encoder_2 = _encoder(1).half()
        assert encoder._unsloth_te_cast_complete
    for _ in range(2):  # the second pass finds the hooks of the first
        outcome = quantize_text_encoders(
            pipe, target, mode = "fp8", family = "qwen-image-2.1", offload_active = True
        )
        assert (outcome.mode, outcome.status) == ("fp8", RESOLVED_APPLIED)
    fp8 = {n for n, p in encoder.named_parameters() if p.dtype == torch.float8_e4m3fn}
    assert "model.language_model.layers.0.self_attn.q_proj.weight" in fp8
    for name, p in plain.named_parameters():
        stored = torch.float8_e4m3fn if name in fp8 else torch.bfloat16 if hosted else torch.float16
        p.data = p.data.half().to(stored).to(torch.float16)
    ids = torch.arange(1, 9).reshape(1, -1)
    want = _hidden(plain, ids)[-1]
    for _ in range(2):
        hidden = _hidden(encoder, ids)[-1]
        assert hidden.dtype == torch.float16 and torch.equal(hidden, want)
    assert fp8 == {n for n, p in encoder.named_parameters() if p.dtype == torch.float8_e4m3fn}


def test_an_fp8_conv_on_the_mapped_route_is_widened():
    from core.inference.diffusion_small_host import prepare_streamed_encoder_

    layers = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 2), torch.nn.Flatten(), torch.nn.Linear(4, 4)
    )
    layers.to(torch.float8_e4m3fn)
    prepare_streamed_encoder_(layers, torch.float16)
    tpq._widen_fp8_without_upcast_(layers, torch.float16)
    assert layers[0].weight.dtype == torch.float16
    assert layers[2].weight.dtype == torch.float8_e4m3fn
    assert torch.isfinite(layers(torch.ones(1, 3, 2, 2, dtype = torch.float16))).all()


@pytest.mark.parametrize("mode", ["int8", AutoTeQuant("fp8"), AutoTeQuant("int8")])
def test_rocm_fp16_keeps_the_encoder_dense_unless_fp8_was_asked_for(mode):
    target = types.SimpleNamespace(device = "cuda", backend = "rocm", dtype = torch.float16)
    encoder = _encoder().half()
    outcome = quantize_text_encoders(_pipe(encoder), target, mode = mode, family = "flux.1")
    assert outcome.mode is None
    assert {p.dtype for p in encoder.parameters()} == {torch.float16}


def test_hosted_int8_encoder_is_reported_and_never_recast(int8_file, monkeypatch):
    import core.inference.diffusion_precision as prec

    _, _, path = int8_file
    encoder = _load(path)
    monkeypatch.setattr(
        prec, "_cast_fp8", lambda *a, **k: pytest.fail("int8 encoder re-cast to fp8")
    )
    for offload in (False, True):
        out = quantize_text_encoders(
            _pipe(encoder), CUDA_BF16, mode = "int8", family = "qwen-image-2.1", offload_active = offload
        )
        assert (out.mode, out.status) == ("int8", RESOLVED_APPLIED)


def test_fp8_fallback_encoder_reports_why_int8_did_not_engage(monkeypatch):
    import core.inference.diffusion_precision as prec

    encoder = torch.nn.Linear(2, 2)
    setattr(encoder, tpq.TE_PREQUANT_SCHEME_ATTR, "fp8")
    cast: list = []
    monkeypatch.setattr(prec, "_cast_fp8", lambda enc, tgt: cast.append(enc))
    monkeypatch.setattr(prec, "te_quant_supported", lambda *a: True)
    out = quantize_text_encoders(_pipe(encoder), CUDA_BF16, mode = "int8", family = "qwen-image-2.1")
    assert (out.mode, out.status) == ("fp8", RESOLVED_FELL_BACK)
    assert "int8 ConvRot" in out.reason
    assert cast == [encoder]


def test_pipe_kwargs_loads_with_the_requested_scheme(monkeypatch):
    seen: list = []
    monkeypatch.setattr(
        tpq,
        "te_prequant_sources_for_base",
        lambda *a, **k: {"text_encoder": tpq.TePrequantSource(kind = "repo", location = REPO)},
    )
    monkeypatch.setattr(
        tpq, "load_prequant_text_encoder", lambda *a, **k: seen.append(k["scheme"]) or object()
    )
    for mode in ("int8", "fp8"):
        tpq.te_prequant_pipe_kwargs(
            get_family("qwen-image-2.1"), BASE, te_quant_mode = mode, target = CUDA_BF16, dtype = None
        )
    assert seen == ["int8", "fp8"]


def test_an_unreachable_hub_still_takes_the_cached_fp8_file(tmp_path, monkeypatch):
    """Online, int8 never cached, Hub down: the cached fp8 file loads instead of a dense pull."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.setattr(ps, "_torchao_helpers", lambda: None)
    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    fp8 = tmp_path / FP8_NAME
    fp8.write_bytes(b"x")
    asked: list = []

    def fake_download(
        repo_id,
        filename,
        local_files_only = False,
        **_k,
    ):
        asked.append((filename, local_files_only))
        if filename == FP8_NAME and local_files_only:
            return str(fp8)
        raise LocalEntryNotFoundError("connection error")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")
    assert tpq._resolve_checkpoint_path(src, None, cache_dir = str(tmp_path)) == str(fp8)
    assert asked == [(INT8_NAME, False), (FP8_NAME, True)]
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *a, **k: (_ for _ in ()).throw(LocalEntryNotFoundError("connection error")),
    )
    with pytest.raises(LocalEntryNotFoundError):
        tpq._resolve_checkpoint_path(src, None, cache_dir = str(tmp_path))


def test_an_unreachable_hub_takes_the_fp8_file_from_the_other_cache_root(tmp_path, monkeypatch):
    """Outage with the fp8 file cached only under the default root (a moved cache setting)."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    monkeypatch.setattr(ps, "_torchao_helpers", lambda: None)
    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    fp8 = tmp_path / "other" / FP8_NAME
    fp8.parent.mkdir()
    fp8.write_bytes(b"x")
    import core.inference.diffusion_prequant as dpq

    monkeypatch.setattr(
        dpq,
        "_cached_in_root",
        lambda _src, root, name = None: str(fp8) if root is None and name == FP8_NAME else None,
    )

    def fake_download(
        repo_id,
        filename,
        cache_dir = None,
        local_files_only = False,
        **_k,
    ):
        if filename == FP8_NAME and local_files_only and cache_dir is None:
            return str(fp8)
        raise LocalEntryNotFoundError("connection error")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")
    assert tpq._resolve_checkpoint_path(src, None, cache_dir = str(tmp_path / "live")) == str(fp8)


def test_an_int8_file_that_will_not_build_falls_back_to_the_fp8_names(monkeypatch):
    calls: list = []
    sentinel = object()
    src = tpq.resolve_te_prequant_source(get_family("qwen-image-2.1"), "text_encoder", "int8")
    monkeypatch.setattr(tpq, "te_prequant_sources_for_base", lambda *a, **k: {"text_encoder": src})

    def fake_load(base, component, source, **k):
        calls.append((source.filename, k["scheme"]))
        return None if source.filename == INT8_NAME else sentinel

    monkeypatch.setattr(tpq, "load_prequant_text_encoder", fake_load)
    for held, expected in ((True, sentinel), (False, None)):
        calls.clear()
        monkeypatch.setattr(tpq, "_held_locally", lambda *a, held = held: held)
        out = tpq.te_prequant_pipe_kwargs(
            get_family("qwen-image-2.1"), BASE, te_quant_mode = "int8", target = CUDA_BF16, dtype = None
        )
        assert out.get("text_encoder") is expected
        # Only a present-but-unbuildable int8 file earns an fp8 retry; a 404 already fell through.
        assert calls == (
            [(INT8_NAME, "int8"), (FP8_NAME, "fp8")] if held else [(INT8_NAME, "int8")]
        )


def test_keep_lm_head_reason_names_the_switch(monkeypatch):
    import core.inference.diffusion_precision as prec
    from core.inference.diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV

    monkeypatch.setenv(KEEP_LM_HEAD_ENV, "1")
    monkeypatch.setattr(prec, "_cast_fp8", lambda enc, tgt: None)
    monkeypatch.setattr(prec, "te_quant_supported", lambda *a: True)
    out = quantize_text_encoders(
        _pipe(torch.nn.Linear(2, 2)), CUDA_BF16, mode = "int8", family = "qwen-image-2.1"
    )
    assert out.mode == "fp8" and KEEP_LM_HEAD_ENV in out.reason


def _te_gate_mps(monkeypatch, family, te_mode):
    import core.inference.diffusion as d
    from core.inference.diffusion_families import _FAMILIES

    monkeypatch.delenv("UNSLOTH_TE_KEEP_LM_HEAD", raising = False)
    fam = next(f for f in _FAMILIES if f.name == family)
    d.DiffusionBackend._assert_precision_for_target(
        None,
        fam,
        types.SimpleNamespace(device = "mps", dtype = torch.bfloat16),
        model_kind = "pipeline",
        pinned = None,
        te_mode = te_mode,
        memory_mode = None,
        cpu_offload = False,
    )


@pytest.mark.parametrize("family", ["flux.3-klein", "flux.3-klein-base", "qwen-image-2.1"])
def test_preflight_admits_the_hosted_int8_encoder_on_mps(monkeypatch, family):
    # These families host an int8 ConvRot file for MPS; preflight checks it is published.
    import types

    import huggingface_hub

    import core.inference.diffusion_te_prequant as tpq

    names = [e[1] for comps in tpq.TE_INT8_CONVROT_FILES.values() for e in comps.values()]

    class _Api:
        def model_info(
            self,
            repo,
            files_metadata = False,
        ):
            return types.SimpleNamespace(
                siblings = [types.SimpleNamespace(rfilename = n, size = 1) for n in names]
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda *a, **k: _Api())
    monkeypatch.setattr(tpq, "_held_locally", lambda *a, **k: False)
    monkeypatch.setattr(tpq, "_hub_offline", lambda: False)
    tpq._confirmed_cache.clear()
    _te_gate_mps(monkeypatch, family, "int8")


def test_preflight_still_refuses_int8_on_mps_without_a_hosted_file(monkeypatch):
    import core.inference.diffusion_te_prequant as tpq

    # Every family with a hosted encoder now has an int8 file too, so take one away.
    monkeypatch.delitem(tpq.TE_INT8_CONVROT_FILES, "flux.2-klein")
    with pytest.raises(RuntimeError, match = "text_encoder_quant"):
        _te_gate_mps(monkeypatch, "flux.2-klein", "int8")
    with pytest.raises(RuntimeError, match = "text_encoder_quant"):
        _te_gate_mps(monkeypatch, "flux.3-klein", "fp8")


def test_preflight_refuses_int8_on_mps_when_the_lm_head_is_kept(monkeypatch):
    # UNSLOTH_TE_KEEP_LM_HEAD resolves int8 to the fp8 file, which MPS cannot run.
    import core.inference.diffusion as d
    from core.inference.diffusion_families import _FAMILIES
    from core.inference.diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV

    monkeypatch.setenv(KEEP_LM_HEAD_ENV, "1")
    fam = next(f for f in _FAMILIES if f.name == "flux.3-klein")
    with pytest.raises(RuntimeError, match = "text_encoder_quant"):
        d.DiffusionBackend._assert_precision_for_target(
            None,
            fam,
            types.SimpleNamespace(device = "mps", dtype = torch.bfloat16),
            model_kind = "pipeline",
            pinned = None,
            te_mode = "int8",
            memory_mode = None,
            cpu_offload = False,
        )


@pytest.fixture
def cached_fp8(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    path = _container(tmp_path, FP8_NAME, _encoder().state_dict(), tpq.TE_PREQUANT_FORMAT, "fp8")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: str(path)
        if (repo_id, filename) == (REPO, FP8_NAME)
        else None,
    )
    return path


@pytest.mark.parametrize("base", [BASE, "Qwen/Qwen-Image-2.1-Turbo"])
def test_auto_reuses_only_the_cached_fp8_encoder(cached_fp8, monkeypatch, base):
    import huggingface_hub
    import transformers
    from core.inference import diffusion as dmod, diffusion_precision as prec

    fam = get_family("qwen-image-2.1")
    mode, auto = resolve_te_quant_request(None, fam.te_quant_auto)
    assert auto
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: CUDA_BF16)
    monkeypatch.setattr(
        huggingface_hub.HfApi, "model_info", lambda *a, **k: pytest.fail("queried encoder repo")
    )
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("downloaded encoder")
    )
    assert dmod.DiffusionBackend._te_prequant_plan_files(fam, mode, None, base_repo = base) == {
        "text_encoder": (REPO, [(FP8_NAME, cached_fp8.stat().st_size)])
    }
    assert (
        tpq.te_prequant_budget_scale(fam, te_quant_mode = mode, target = CUDA_BF16, base = base)
        == tpq.TE_PREQUANT_BUDGET_SCALE
    )

    assert dmod.DiffusionBackend._precast_text_encoder_mib(fam, base, CUDA_BF16, mode) == (
        cached_fp8.stat().st_size // (1024 * 1024),
        ("text_encoder",),
        True,
    )
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: _config())
    monkeypatch.setattr(prec, "_cast_fp8", lambda *a, **kw: None)
    # Chat swaps are cache-only. The Images page can load online.
    for offline in (True, False):
        with tpq.auto_te_request(True):
            loaded = tpq.te_prequant_pipe_kwargs(
                fam,
                base,
                te_quant_mode = "int8",
                target = CUDA_BF16,
                dtype = torch.bfloat16,
                local_files_only = offline,
            )
            assert getattr(loaded["text_encoder"], tpq.TE_PREQUANT_SCHEME_ATTR) == "fp8"
            outcome = quantize_text_encoders(
                types.SimpleNamespace(**loaded),
                CUDA_BF16,
                mode = "int8",
                family = fam.name,
                offload_active = offline,
            )
        assert outcome.mode == "fp8" and "cached" in outcome.reason


def test_cached_fp8_does_not_change_pins_or_unsupported_loads(cached_fp8, monkeypatch):
    from core.inference.diffusion_text_encoder_trim import KEEP_LM_HEAD_ENV

    fam = get_family("qwen-image-2.1")
    auto, _ = resolve_te_quant_request("auto", fam.te_quant_auto)

    def source(
        mode = auto,
        target = CUDA_BF16,
        base = BASE,
    ):
        return tpq.te_prequant_sources_for_base(fam, base, te_quant_mode = mode, target = target).get(
            "text_encoder"
        )

    assert source("int8").filename == INT8_NAME
    assert source("fp8").filename == FP8_NAME
    assert source("none") is None
    assert source(base = "other/finetune") is None
    assert source(base = str(cached_fp8.parent)) is None
    assert source(target = types.SimpleNamespace(device = "mps")).filename == INT8_NAME
    assert source(target = types.SimpleNamespace(device = "cpu")) is None
    monkeypatch.setenv(KEEP_LM_HEAD_ENV, "1")
    assert source() is None
    monkeypatch.delenv(KEEP_LM_HEAD_ENV)
    assert source().filename == FP8_NAME
    # An existing int8 always wins, including one in the configured mirror.
    int8 = cached_fp8.parent / REPO / INT8_NAME
    int8.parent.mkdir(parents = True)
    int8.touch()
    monkeypatch.setenv(tpq.TE_PREQUANT_MIRROR_ENV, str(cached_fp8.parent))
    assert tpq.te_candidate_filenames(source()) == (INT8_NAME,)


def test_auto_ignores_an_unusable_cached_fp8_encoder(cached_fp8, monkeypatch):
    fam = get_family("qwen-image-2.1")
    mode, _ = resolve_te_quant_request(None, fam.te_quant_auto)
    for header in (
        None,
        {
            "format": tpq.TE_PREQUANT_FORMAT,
            "metadata": {
                "base_model_id": "other/finetune",
                "component": "text_encoder",
                "scheme": "fp8",
            },
        },
    ):
        monkeypatch.setattr(ps, "read_prequant_header", lambda path: header)
        source = tpq.te_prequant_sources_for_base(fam, BASE, te_quant_mode = mode, target = CUDA_BF16)[
            "text_encoder"
        ]
        assert tpq.te_candidate_filenames(source) == (INT8_NAME,)


def test_qwen_gguf_auto_plan_downloads_nothing_with_cached_fp8(cached_fp8, monkeypatch):
    import huggingface_hub
    from core.inference import diffusion as dmod
    from models.inference import DiffusionDownloadPlanResponse

    repo = "unsloth/Qwen-Image-2.1-GGUF"
    gguf = "qwen-image-2.1-Q4_K_M.gguf"
    backend = dmod.DiffusionBackend()
    for name in ("flux2_pick_mismatch", "flux3_pick_mismatch", "speech_pick_refusal"):
        monkeypatch.setattr(dmod, name, lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_dit_prequant_plan_source", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_hosted_vae_plan_files", lambda *a, **kw: {})
    monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_reusable_from_older_snapshot", lambda *a, **kw: set())
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: CUDA_BF16)
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **k: BASE)
    monkeypatch.setattr(dmod, "_assert_base_repo_accessible", lambda *a, **k: None)

    def companions(*args, skip_te_components, **kwargs):
        assert "text_encoder" in skip_te_components
        return 0, []

    monkeypatch.setattr(backend, "_estimate_download_bytes", companions)
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: str(cached_fp8)
        if (repo_id, filename) in {(repo, gguf), (REPO, FP8_NAME)}
        else None,
    )
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "model_info",
        lambda *a, **k: types.SimpleNamespace(
            siblings = [types.SimpleNamespace(rfilename = INT8_NAME, size = 9_349_769_248)]
        ),
    )
    auto = backend.download_plan(repo, gguf_filename = gguf, memory_verdict = False)
    assert auto["entries"] == [] and auto["total_bytes"] == 0
    assert auto["required_bytes"] == cached_fp8.stat().st_size
    assert DiffusionDownloadPlanResponse(**auto).reused_text_encoder == "fp8"
    explicit = backend.download_plan(
        repo, gguf_filename = gguf, text_encoder_quant = "int8", memory_verdict = False
    )
    assert explicit["entries"][0]["files"] == [INT8_NAME]
    assert explicit["total_bytes"] == 9_349_769_248
    assert explicit["reused_text_encoder"] is None

    # A job for another file in the same repo cannot include the locally pinned encoder.
    monkeypatch.setattr(
        backend,
        "_dit_prequant_plan_source",
        lambda *a, **kw: (REPO, "Qwen-Image-2.1-INT8.safetensors", 42),
    )
    grouped = backend.download_plan(repo, gguf_filename = gguf, memory_verdict = False)
    assert grouped["entries"][0]["files"] == ["Qwen-Image-2.1-INT8.safetensors"]
    assert grouped["total_bytes"] == 42 and grouped["reused_text_encoder"] == "fp8"


def test_reused_int8_encoder_is_not_reported_as_fp8(cached_fp8, monkeypatch):
    import huggingface_hub
    from core.inference import diffusion as dmod

    repo = "unsloth/Qwen-Image-2.1-GGUF"
    gguf = "qwen-image-2.1-Q4_K_M.gguf"
    backend = dmod.DiffusionBackend()
    for name in ("flux2_pick_mismatch", "flux3_pick_mismatch", "speech_pick_refusal"):
        monkeypatch.setattr(dmod, name, lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_dit_prequant_plan_source", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_hosted_vae_plan_files", lambda *a, **kw: {})
    monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_reusable_from_older_snapshot", lambda *a, **kw: set())
    monkeypatch.setattr(backend, "_estimate_download_bytes", lambda *a, **kw: (0, []))
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: CUDA_BF16)
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **k: BASE)
    monkeypatch.setattr(dmod, "_assert_base_repo_accessible", lambda *a, **k: None)
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: str(cached_fp8)
        if (repo_id, filename) == (repo, gguf)
        else None,
    )
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "model_info",
        lambda *a, **k: types.SimpleNamespace(
            siblings = [types.SimpleNamespace(rfilename = INT8_NAME, size = 9_349_769_248)]
        ),
    )
    int8_reused = tpq.TePrequantSource(
        kind = "repo", location = REPO, filename = INT8_NAME, cached_bytes = 9_349_769_248
    )
    monkeypatch.setattr(
        tpq, "te_prequant_sources_for_base", lambda *a, **kw: {"text_encoder": int8_reused}
    )
    plan = backend.download_plan(repo, gguf_filename = gguf, memory_verdict = False)
    assert plan["entries"] == [] and plan["total_bytes"] == 0
    assert plan["reused_text_encoder"] is None


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_auto_does_not_download_a_replacement_after_planning(cached_fp8, monkeypatch, damage):
    import huggingface_hub

    fam = get_family("qwen-image-2.1")
    mode, _ = resolve_te_quant_request(None, fam.te_quant_auto)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("unexpected download")
    )
    monkeypatch.setattr(
        tpq, "_fetch_dense_components", lambda *a, **kw: pytest.fail("unexpected dense download")
    )

    def pick():
        return tpq.te_prequant_sources_for_base(fam, BASE, te_quant_mode = mode, target = CUDA_BF16)[
            "text_encoder"
        ]

    with tpq.cached_te_pick_scope():
        assert pick().filename == FP8_NAME
        if damage == "missing":
            cached_fp8.unlink()
        else:
            with cached_fp8.open("r+b") as handle:
                handle.truncate(cached_fp8.stat().st_size - 1)
        with pytest.raises(RuntimeError, match = "missing or unreadable"):
            tpq.te_prequant_pipe_kwargs(
                fam, BASE, te_quant_mode = mode, target = CUDA_BF16, dtype = torch.bfloat16
            )
    # A fresh plan sees the miss, including a partial file whose header is intact.
    assert pick().filename == INT8_NAME


@pytest.mark.parametrize("scheme", ["fp8", "int8"])
def test_guarded_encoder_stays_local_even_while_online(cached_fp8, int8_file, monkeypatch, scheme):
    import huggingface_hub
    from core.inference import diffusion as dmod

    fam = get_family("qwen-image-2.1")
    paths = {FP8_NAME: cached_fp8, INT8_NAME: int8_file[2]}
    chosen = INT8_NAME if scheme == "int8" else FP8_NAME
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, name, **kw: str(paths[name]) if repo == REPO and name in paths else None,
    )
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("unexpected download")
    )
    monkeypatch.setattr(
        huggingface_hub.HfApi, "model_info", lambda *a, **kw: pytest.fail("queried encoder repo")
    )
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: CUDA_BF16)
    with tpq.cached_te_pick_scope():
        tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, scheme)
        plan = dmod.DiffusionBackend._te_prequant_plan_files(fam, scheme, None, base_repo = BASE)
        assert plan == {"text_encoder": (REPO, [(chosen, paths[chosen].stat().st_size)])}
        sources = tpq.te_prequant_sources_for_base(
            fam, BASE, te_quant_mode = scheme, target = CUDA_BF16
        )
        assert tpq.te_candidate_filenames(sources["text_encoder"]) == (chosen,)
        assert tpq._resolve_checkpoint_path(
            sources["text_encoder"], None, cache_dir = "unused"
        ) == str(paths[chosen])
        with pytest.raises(RuntimeError, match = "no longer matches"):
            tpq.te_prequant_pipe_kwargs(
                fam, "other/finetune", te_quant_mode = scheme, target = CUDA_BF16, dtype = torch.bfloat16
            )
        # A race after the worker's check cannot switch to the other file or start a download.
        paths.pop(chosen)
        with pytest.raises(RuntimeError, match = "Review the download options"):
            tpq.te_prequant_pipe_kwargs(
                fam, BASE, te_quant_mode = scheme, target = CUDA_BF16, dtype = torch.bfloat16
            )


@pytest.mark.parametrize("scheme", ["fp8", "int8"])
def test_guarded_load_rechecks_the_choice_before_staging(cached_fp8, monkeypatch, scheme):
    from core.inference import diffusion as dmod

    if scheme == "fp8":
        cached_fp8.unlink()
    # For INT8 the old FP8 remains available. The user's choice still cannot change.
    repo = "unsloth/Qwen-Image-2.1-GGUF"
    backend = dmod.DiffusionBackend()
    backend._load_token = 7
    backend._loading = dmod._LoadingState(repo_id = repo, base_repo = BASE)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a: CUDA_BF16)
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **kw: BASE)
    monkeypatch.setattr(
        backend, "_prefetch_files", lambda *a, **kw: pytest.fail("unexpected download")
    )
    backend._run_load(
        repo_id = repo,
        gguf_filename = "qwen-image-2.1-Q4_K_M.gguf",
        model_kind = "gguf",
        text_encoder_quant = scheme,
        require_cached_text_encoder = scheme,
        _load_token = 7,
    )
    assert backend.load_progress()["phase"] == "error"
    assert "Review the download options" in backend.load_progress()["error"]


@pytest.mark.parametrize("guarded", [None, "fp8", "int8"])
def test_cached_encoder_survives_denoiser_ref_advance(tmp_path, monkeypatch, guarded):
    import huggingface_hub
    from utils import hf_cache_settings
    from core.inference.diffusion_fast_load import te_precast_files

    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT", raising = False)
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / ("models--" + REPO.replace("/", "--"))
    ref = repo / "refs" / "main"
    ref.parent.mkdir(parents = True)
    old, new = (repo / "snapshots" / (c * 40) for c in "ab")
    old.mkdir(parents = True)
    new.mkdir()
    ref.write_text(old.name)
    if guarded == "int8":
        path = _container(
            old, INT8_NAME, _int8_state(_encoder()), tpq.TE_PREQUANT_FORMAT_INT8_CONVROT, "int8"
        )
    else:
        path = _container(old, FP8_NAME, _encoder().state_dict(), tpq.TE_PREQUANT_FORMAT, "fp8")
    fam = get_family("qwen-image-2.1")
    mode = guarded or resolve_te_quant_request(None, fam.te_quant_auto)[0]

    def sources():
        return tpq.te_prequant_sources_for_base(fam, BASE, te_quant_mode = mode, target = CUDA_BF16)

    def resolve():
        return tpq._resolve_checkpoint_path(
            sources()["text_encoder"], None, cache_dir = str(tmp_path)
        )

    with tpq.cached_te_pick_scope():
        if guarded:
            tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        assert resolve() == str(path)
        # Staging a denoiser from the same repo updates refs/main, without copying the encoder.
        ref.write_text(new.name)
        assert huggingface_hub.try_to_load_from_cache(REPO, path.name) is None
        assert tpq.te_prequant_sources_confirmed(sources())
        assert resolve() == str(path)
        other = new / path.name
        other.write_bytes(path.read_bytes())
        assert te_precast_files(fam, BASE, mode, CUDA_BF16) == [str(path)]
        assert resolve() == str(path)
        path.write_bytes(b"short")
        assert resolve() is None
        path.unlink()
        assert te_precast_files(fam, BASE, mode, CUDA_BF16) == []
        assert not tpq.te_prequant_sources_confirmed(sources())
        assert resolve() is None
    with tpq.cached_te_pick_scope():
        if guarded:
            tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        assert resolve() == str(other)


@pytest.mark.parametrize("scheme", ["auto_fp8", "auto_int8", "guarded_fp8", "guarded_int8"])
def test_later_loads_reuse_older_encoder_snapshot_after_ref_advance(tmp_path, monkeypatch, scheme):
    import huggingface_hub
    from utils import hf_cache_settings
    from core.inference.diffusion_fast_load import te_precast_files

    if scheme.endswith("fp8"):
        # Backend CI has no diffusers, so stub _cast_fp8 to keep the snapshot-reuse checks.
        try:
            import diffusers.hooks.layerwise_casting  # noqa: F401
        except ImportError:
            import core.inference.diffusion_precision as prec
            monkeypatch.setattr(prec, "_cast_fp8", lambda *a, **kw: None)

    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT", raising = False)
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / ("models--" + REPO.replace("/", "--"))
    ref = repo / "refs" / "main"
    ref.parent.mkdir(parents = True)
    old, new = (repo / "snapshots" / (c * 40) for c in "ab")
    old.mkdir(parents = True)
    new.mkdir()
    enc = _encoder().to(torch.bfloat16)
    if scheme.endswith("int8"):
        path = _container(
            old, INT8_NAME, _int8_state(enc), tpq.TE_PREQUANT_FORMAT_INT8_CONVROT, "int8"
        )
    else:
        path = _container(old, FP8_NAME, enc.state_dict(), tpq.TE_PREQUANT_FORMAT, "fp8")
    fam = get_family("qwen-image-2.1")
    guarded = scheme.split("_", 1)[1] if scheme.startswith("guarded_") else None
    mode = guarded or resolve_te_quant_request(None, fam.te_quant_auto)[0]

    ref.write_text(old.name)
    cfg = tmp_path / "base_cfg"
    enc.config.save_pretrained(cfg / "text_encoder")
    tokens = torch.tensor([[1, 2, 3, 4]], dtype = torch.long)
    with tpq.cached_te_pick_scope(), torch.no_grad():
        if guarded:
            tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        ref_enc = tpq.te_prequant_pipe_kwargs(
            fam,
            BASE,
            te_quant_mode = mode,
            target = CUDA_BF16,
            dtype = torch.bfloat16,
            local_files_only = True,
            config_source = str(cfg),
        )["text_encoder"]
        ref_hidden = ref_enc(input_ids = tokens, output_hidden_states = True).hidden_states[-1]

    ref.write_text(new.name)
    assert huggingface_hub.try_to_load_from_cache(REPO, path.name) is None
    with tpq.cached_te_pick_scope(), torch.no_grad():
        if guarded:
            tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        sources = tpq.te_prequant_sources_for_base(fam, BASE, te_quant_mode = mode, target = CUDA_BF16)
        src = sources["text_encoder"]
        assert src.cached_bytes == path.stat().st_size
        assert tpq.te_prequant_sources_confirmed(sources, local_files_only = True)
        assert te_precast_files(fam, BASE, mode, CUDA_BF16) == [str(path)]
        assert tpq._resolve_checkpoint_path(src, None, cache_dir = str(tmp_path)) == str(path)
        if scheme == "auto_int8":
            assert tpq.auto_int8_takes_file_only(mode, sources)
        elif scheme == "auto_fp8":
            assert not tpq.auto_int8_takes_file_only(mode, sources)
        later_enc = tpq.te_prequant_pipe_kwargs(
            fam,
            BASE,
            te_quant_mode = mode,
            target = CUDA_BF16,
            dtype = torch.bfloat16,
            local_files_only = True,
            config_source = str(cfg),
        )["text_encoder"]
        later_hidden = later_enc(input_ids = tokens, output_hidden_states = True).hidden_states[-1]
        assert torch.equal(later_hidden, ref_hidden)

    monkeypatch.setenv("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT", "0")
    with tpq.cached_te_pick_scope():
        if guarded:
            with pytest.raises(tpq._CachedEncoderUnavailable):
                tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        else:
            sources = tpq.te_prequant_sources_for_base(
                fam, BASE, te_quant_mode = mode, target = CUDA_BF16
            )
            assert sources["text_encoder"].cached_bytes == 0
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT", raising = False)

    tombstone = repo / ".no_exist" / new.name / path.name
    tombstone.parent.mkdir(parents = True, exist_ok = True)
    tombstone.write_bytes(b"")
    with tpq.cached_te_pick_scope():
        if guarded:
            with pytest.raises(tpq._CachedEncoderUnavailable):
                tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        else:
            sources = tpq.te_prequant_sources_for_base(
                fam, BASE, te_quant_mode = mode, target = CUDA_BF16
            )
            assert sources["text_encoder"].cached_bytes == 0
    tombstone.unlink()

    damaged = new / path.name
    damaged.write_bytes(b"short")
    with tpq.cached_te_pick_scope():
        if guarded:
            with pytest.raises(tpq._CachedEncoderUnavailable):
                tpq.require_cached_te_pick(fam, BASE, CUDA_BF16, mode)
        else:
            sources = tpq.te_prequant_sources_for_base(
                fam, BASE, te_quant_mode = mode, target = CUDA_BF16
            )
            assert sources["text_encoder"].cached_bytes == 0


def test_run_load_keeps_reused_cached_encoder_out_of_download_progress(tmp_path, monkeypatch):
    import huggingface_hub
    from core.inference import diffusion as dmod
    from utils import hf_cache_settings
    from .test_diffusion_backend import _FakeSibling, _fake_hf_api, _no_dense_prefetch

    monkeypatch.delenv(tpq.TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_TE_SNAPSHOT", raising = False)
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: str(tmp_path))

    repo_dir = tmp_path / ("models--" + REPO.replace("/", "--"))
    ref = repo_dir / "refs" / "main"
    ref.parent.mkdir(parents = True)
    old_snap = repo_dir / "snapshots" / ("a" * 40)
    new_snap = repo_dir / "snapshots" / ("b" * 40)
    old_snap.mkdir(parents = True)
    new_snap.mkdir(parents = True)
    ref.write_text(old_snap.name)

    fp8_path = _container(
        old_snap, FP8_NAME, _encoder().state_dict(), tpq.TE_PREQUANT_FORMAT, "fp8"
    )
    dit_name = "Qwen-Image-2.1-INT8-ConvRot.safetensors"
    dit_size = 720

    _fake_hf_api(
        monkeypatch,
        {
            BASE: [
                _FakeSibling("model_index.json", 32),
                _FakeSibling("transformer/diffusion_pytorch_model.safetensors", 5000),
                _FakeSibling("text_encoder/model.safetensors", 9000),
            ],
            REPO: [
                _FakeSibling(dit_name, dit_size),
                _FakeSibling(FP8_NAME, fp8_path.stat().st_size),
            ],
        },
    )
    _no_dense_prefetch(monkeypatch)
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda r, *a, **kw: r)
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **kw: BASE)
    monkeypatch.setattr(dmod, "_assert_base_repo_accessible", lambda *a, **kw: None)
    for guard in (
        "assert_flux2_pick_compatible",
        "assert_flux3_pick_compatible",
        "assert_pick_is_not_speech",
    ):
        monkeypatch.setattr(dmod, guard, lambda *a, **kw: None)

    backend = dmod.DiffusionBackend()
    backend._load_token = 19
    backend._loading = dmod._LoadingState(repo_id = BASE, base_repo = BASE)
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda *a, **kw: CUDA_BF16)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a: CUDA_BF16)
    monkeypatch.setattr(backend, "_hosted_vae_plan_files", lambda *a, **kw: {})
    monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *a, **kw: "int8")
    monkeypatch.setattr(
        backend, "_dit_prequant_plan_source", lambda *a, **kw: (REPO, dit_name, dit_size)
    )
    monkeypatch.setattr(backend, "declared_footprint_shortfall", lambda *a, **kw: None)

    base_repo_dir = tmp_path / ("models--" + BASE.replace("/", "--"))
    (base_repo_dir / "refs").mkdir(parents = True, exist_ok = True)
    (base_repo_dir / "refs" / "main").write_text("d" * 40)
    staged_idx = base_repo_dir / "snapshots" / ("d" * 40) / "model_index.json"
    staged_idx.parent.mkdir(parents = True, exist_ok = True)

    def fake_fetch_dit(*_a, **_kw):
        (new_snap / dit_name).write_bytes(b"d" * dit_size)
        ref.write_text(new_snap.name)

    def fake_prefetch(*_a, **_kw):
        staged_idx.write_bytes(b"{" + b" " * 30 + b"}")
        return str(staged_idx.parent)

    captured: dict = {}

    def fake_load_pipeline(**_kwargs):
        captured["expected_bytes"] = backend._loading.expected_bytes
        captured["planned_files"] = backend._loading.planned_files
        captured["progress"] = backend.load_progress()

    monkeypatch.setattr(backend, "_fetch_denoiser_prequant", fake_fetch_dit)
    monkeypatch.setattr(backend, "_prefetch_files", fake_prefetch)
    monkeypatch.setattr(backend, "load_pipeline", fake_load_pipeline)

    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 19,
    )
    assert backend.load_progress()["phase"] != "error", backend.load_progress()
    assert captured["expected_bytes"] == dit_size + 32
    assert {f for _r, f, _s in captured["planned_files"]} == {dit_name, "model_index.json"}
    assert captured["progress"]["phase"] == "finalizing"
