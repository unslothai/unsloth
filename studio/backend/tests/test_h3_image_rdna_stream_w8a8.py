# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Streamed and sequential MiniMax-H3-Image hosted INT8-ConvRot loads on the ROCm RDNA W8A8 route
(``diffusion_minimax_h3_image_rdna`` + ``diffusion_minimax_h3_image``), and which hosts keep the route when
it streams. CPU only."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")
pytest.importorskip("safetensors")

from core.inference import diffusion_int8_gemm as int8_gemm  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_rdna as R  # noqa: E402
from core.inference import diffusion_native_quant as dq  # noqa: E402
from core.inference import diffusion_native_w8a8_rdna as rdna  # noqa: E402
from core.inference import diffusion_prequant as prequant  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402

GROUP = 16
REPO = "MiniMaxAI/MiniMax-H3-Image"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    for env in (
        R.H3_IMAGE_RDNA_ENV,
        R.H3_IMAGE_RDNA_AUTO_ENV,
        R.H3_IMAGE_RDNA_GFX1201_ENV,
        "UNSLOTH_H3_IMAGE_RDNA_STREAM",
        "UNSLOTH_NATIVE_INT8_ACT",
        rdna.RDNA_TRITON_ENV,
        "UNSLOTH_ROCM_IMAGE_HOSTED_INT8",
        "UNSLOTH_DIFFUSION_INT8_CONVROT",
        h3i.QUANT_CONDITIONING_ENV,
        h3i.PLACEMENT_ENV,
    ):
        monkeypatch.delenv(env, raising = False)


def _fake_rocm(
    monkeypatch,
    arch = "gfx1201",
    probe = True,
    calls = None,
):
    import core._torchao_stub as stub

    monkeypatch.setattr(torch.version, "hip", "7.2.0", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch_, ordinal: arch)
    cap = (12, 0) if arch.startswith("gfx12") else (11, 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: cap)

    def prepare(device = None):
        if calls is not None:
            calls.append(device)
        return probe

    monkeypatch.setattr(rdna, "prepare", prepare)


def _stub_torchao(monkeypatch, stubbed: bool):
    from core.inference import diffusion_precision
    monkeypatch.setattr(diffusion_precision, "torchao_quantize_importable", lambda: not stubbed)


def _write_hosted(
    path: Path,
    base: str,
    *,
    group: int = GROUP,
    seed: int = 0,
) -> None:
    import _minimax_h3_image_tiny as tiny
    from safetensors.torch import save_file

    from core.inference.diffusion_convrot import (
        CONVROT_KIND,
        ROTATION_FQNS_KEY,
        ROTATION_GROUP_KEY,
        ROTATION_KEY,
        build_convrot_hadamard,
    )

    meta = {
        "base_model_id": base,
        "family": h3i.H3_IMAGE_FAMILY_NAME,
        "scheme": "int8",
        "quant_backend": "torchao",
        "component": "transformer",
        "adaln_form": "curve",
        "curve_dim": 8,
        "curve_grid": 17,
        "adaln_out_dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        ROTATION_KEY: CONVROT_KIND,
        ROTATION_GROUP_KEY: group,
    }
    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(seed)
    model = h3i.transformer_class()(**cfg).eval()
    h3i.h3_image_prepare_prequant_model()(model, meta)
    tiny.randomize(model, seed)
    with torch.no_grad():
        model.time_embedder.table.normal_(0, 1.0)
    fp32 = ("proj_in.", "time_embedder.", "pdd_proj_out.", "norm_out.linear.")
    state = {}
    for k, v in model.state_dict().items():
        keep32 = k.startswith(fp32) or ".adaln_proj.linear." in k
        state[k] = v.detach().to(torch.float32 if keep32 else torch.bfloat16).contiguous()
    h = build_convrot_hadamard(group, device = "cpu", dtype = torch.float32)
    quant_fqns = sorted(
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and n.startswith(("context_embedder", "token_refiner.", "transformer_blocks."))
        and "adaln_proj" not in n
    )
    rotated = []
    for fqn in quant_fqns:
        w = state.pop(fqn + ".weight").float()
        out_f, in_f = w.shape
        if in_f % group == 0:
            w = (w.reshape(out_f, -1, group) @ h.T).reshape(out_f, -1)
            rotated.append(fqn)
        scale = w.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-12) / 127.0
        codes = (w / scale).round().clamp(-127, 127).to(torch.int8)
        state[fqn + "._weight_qdata"] = codes.contiguous()
        state[fqn + "._weight_scale"] = scale.to(torch.float32).contiguous()
        state[fqn + "._weight_zero_point"] = torch.zeros((out_f, 1), dtype = torch.int8)
    meta[ROTATION_FQNS_KEY] = rotated
    save_file(state, str(path), metadata = {"unsloth_metadata": json.dumps(meta)})


@pytest.fixture
def release(tmp_path):
    import _minimax_h3_image_tiny as tiny

    root = tmp_path / "release"
    tiny.make_tiny_release(root)
    return root


@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
@pytest.mark.parametrize("ram_short", [False, True], ids = ["enough_ram", "short_ram"])
def test_a_streamed_load_takes_the_route_whatever_the_ram(monkeypatch, ram_short, stubbed):
    _stub_torchao(monkeypatch, stubbed)
    plan = h3i.plan_placement(
        vram_gb = 17.07,
        host_gb = 31.0 if ram_short else 120.0,
        dit_gb = h3i.dit_gb_for("int8", h3i.adaln_table_enabled()),
        te_gb = h3i.te_gb_for("int8"),
        inflight = 2,
        te_mapped = True,
    )
    assert plan.placement == h3i.PLACE_STREAM and plan.te_kept_on_host is not ram_short
    assert h3i._rdna_takes_plan(plan)
    for resident in (h3i.PLACE_RESIDENT, h3i.PLACE_DIT_RESIDENT):
        assert h3i._rdna_takes_plan(dataclasses.replace(plan, placement = resident))
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
    assert not h3i._rdna_takes_plan(plan)


def test_keep_on_device_false_probes_target_card_without_uploading_model(
    monkeypatch, release, tmp_path
):
    """Streamed loads build and probe NativeWeightOnlyLinear for ``device`` while leaving weights on CPU so a
    16-24 GB card never stages the full 21.9 GB DiT in VRAM before ``_place_streamed_dit`` runs."""
    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted(path, str(release))
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    _fake_rocm(monkeypatch, arch = "gfx1201")
    current = [0]

    class _Card:
        def __init__(self, dev):
            self.index = torch.device(dev).index or 0

        def __enter__(self):
            self.prev, current[0] = current[0], self.index
            return self

        def __exit__(self, *exc):
            current[0] = self.prev
            return False

    monkeypatch.setattr(torch.cuda, "device", _Card)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    probed = []
    monkeypatch.setattr(
        rdna,
        "prepare",
        lambda device = None: (
            probed.append(current[0] if device is None else torch.device(device).index) or True
        ),
    )
    monkeypatch.setattr(rdna, "shape_supported", lambda i, o, g: True)
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: str(path))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *a, **k: cls.load_config(str(release), subfolder = "transformer"),
    )

    cuda_uploads = []
    orig_to = torch.nn.Module.to

    def guard_to(self, *args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        if target is not None and str(target).startswith("cuda"):
            cuda_uploads.append(type(self).__name__)
            raise RuntimeError("full-model upload to CUDA must not run when keep_on_device=False")
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", guard_to)
    model = R.load_h3_image_rdna_transformer(
        str(release),
        device = "cuda:1",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        keep_on_device = False,
    )
    assert model is not None
    assert cuda_uploads == []
    assert set(probed) == {1}
    natives = [m for m in model.modules() if type(m).__name__ == "NativeWeightOnlyLinear"]
    assert natives and all(m._rdna for m in natives)
    assert all(t.device.type == "cpu" for t in (*model.parameters(), *model.buffers()))


@pytest.mark.parametrize("placement", [h3i.PLACE_STREAM, h3i.PLACE_SEQUENTIAL])
@pytest.mark.parametrize("torchao", [True, False], ids = ["linux", "windows_stub"])
def test_stream_and_sequential_placements_load_hosted_rdna_w8a8_and_match_resident(
    monkeypatch, release, tmp_path, placement, torchao
):
    import _minimax_h3_image_tiny as tiny

    te = tiny.make_text_encoder(tiny.make_tokenizer_and_processor(tmp_path / "tok")[0])
    path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted(path, REPO)
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: str(path))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *a, **k: cls.load_config(str(release), subfolder = "transformer"),
    )
    monkeypatch.setattr(h3i, "_hub_files", lambda *a, **k: release)
    monkeypatch.setattr(h3i, "_hosted_int8_reachable", lambda *a, **k: True)
    monkeypatch.setattr(
        h3i, "_rdna_reason", lambda device, dtype = None, probe = True: R.RDNA_H3_IMAGE_W8A8_REASON
    )
    monkeypatch.setattr(
        h3i,
        "resolve_dit_scheme",
        lambda req, **k: ("int8", R.RDNA_H3_IMAGE_AUTO_REASON),
    )
    _stub_torchao(monkeypatch, not torchao)
    torchao_loads = []
    monkeypatch.setattr(
        h3i,
        "load_hosted_prequant_transformer",
        lambda *a, **k: torchao_loads.append(1),
    )

    # Reference resident render
    ref_pipe = h3i.load_minimax_h3_image_pipeline(
        REPO, device = "cpu", text_encoder = te, transformer_quant = None
    )
    ref_img = ref_pipe(
        prompt = "a red fox",
        width = 64,
        height = 64,
        num_inference_steps = 2,
        generator = torch.Generator().manual_seed(11),
        output_type = "pt",
    ).images

    real_plan = h3i.plan_placement
    monkeypatch.setattr(
        h3i,
        "plan_placement",
        lambda **k: dataclasses.replace(
            real_plan(**k),
            placement = placement,
            dit_resident_blocks = 1 if placement == h3i.PLACE_STREAM else None,
        ),
    )
    keep_flags = []
    real_loader = R.load_h3_image_rdna_transformer

    def spy_loader(*a, **k):
        keep_flags.append(k.get("keep_on_device", True))
        return real_loader(*a, **k)

    monkeypatch.setattr(R, "load_h3_image_rdna_transformer", spy_loader)
    pipe = h3i.load_minimax_h3_image_pipeline(
        REPO, device = "cpu", text_encoder = te, transformer_quant = None
    )
    report = pipe._unsloth_h3_report.as_dict()
    assert report["layout"] == "hosted_native_w8a8_rdna"
    assert report["transformer_quant"] == "int8"
    assert report["plan_placement"] == placement
    assert keep_flags == [False]
    assert torchao_loads == []
    natives = [
        m for m in pipe.transformer.modules() if type(m).__name__ == "NativeWeightOnlyLinear"
    ]
    assert natives
    out_img = pipe(
        prompt = "a red fox",
        width = 64,
        height = 64,
        num_inference_steps = 2,
        generator = torch.Generator().manual_seed(11),
        output_type = "pt",
    ).images
    assert torch.equal(out_img, ref_img)


@pytest.mark.parametrize("stream", [True, False], ids = ["stream", "switch_off"])
@pytest.mark.parametrize("stubbed", [False, True], ids = ["linux", "windows_stub"])
def test_the_download_plan_fetches_the_file_a_streamed_load_reads(monkeypatch, stubbed, stream):
    """The staging plan decides as the loader does: a streamed RDNA load must not first download the bf16 shards."""
    import contextlib

    from core.inference import diffusion_download_pool as pool

    _fake_rocm(monkeypatch, arch = "gfx1201")
    _stub_torchao(monkeypatch, stubbed)
    if not stream:
        monkeypatch.setenv("UNSLOTH_H3_IMAGE_RDNA_STREAM", "0")
    # room for the bf16 plan too, so that a dropped route shows as a bf16 download
    monkeypatch.setattr(h3i, "device_budgets", lambda dev: (17.07, 64.0))
    monkeypatch.setattr(h3i, "link_measurements", lambda *a, **k: (None, None))
    monkeypatch.setattr(h3i, "_hosted_int8_reachable", lambda *a, **k: True)
    monkeypatch.setattr(h3i, "hosted_prequant_available", lambda *a, **k: True)

    def stop(*_a, **_k):
        raise RuntimeError("the plan is made")

    monkeypatch.setattr(pool, "run_downloads", stop)
    sources = []
    with contextlib.suppress(Exception):
        h3i.stage_minimax_h3_image_downloads(
            REPO,
            device = "cuda",
            listings = {REPO: {"config.json": (10, None)}},
            on_dit_source = sources.append,
            include_te = False,
        )
    # with the switch off, torchao still reads the hosted file on Linux; Windows has only the bf16 shards
    assert sources == ["int8" if stream or not stubbed else None]


def test_windows_stub_16gb_rdna4_plans_streamed_int8_where_bf16_refuses(monkeypatch):
    """On a 16 GB RX 9070 XT with 31 GB of RAM, bf16 refuses for 36.9 GB host RAM
    while streamed int8 fits in 20.9 GB; under the Windows torchao stub both Auto and explicit int8 now plan int8."""
    vram, host = 17.07, 31.0
    _fake_rocm(monkeypatch, arch = "gfx1201")
    _stub_torchao(monkeypatch, True)
    monkeypatch.setattr(h3i, "_planning_budgets", lambda dev, reclaimable = 0.0: (vram, host))

    assert h3i.planned_dit_scheme(None, "cuda") == "int8"
    assert h3i.planned_dit_scheme("int8", "cuda") == "int8"
    assert h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO) is None
    monkeypatch.setenv(h3i.PLACEMENT_ENV, h3i.PLACE_STREAM)
    assert h3i.planned_dit_scheme(None, "cuda") == "int8"
    assert h3i.explicit_scheme_refusal("int8", "cuda", repo_id = REPO) is None

    table = h3i.adaln_table_enabled()
    te_mapped = h3i.te_mapped_for("int8", supplied = False, local_encoder = False)
    int8_plan = h3i.plan_placement(
        vram_gb = vram,
        host_gb = host,
        dit_gb = h3i.dit_gb_for("int8", table),
        te_gb = h3i.te_gb_for("int8"),
        width = 2048,
        height = 2048,
        inflight = 2,
        te_mapped = te_mapped,
    )
    assert int8_plan.placement == h3i.PLACE_STREAM
    assert int8_plan.dit_resident_blocks > 0
    with pytest.raises(RuntimeError, match = "system memory"):
        h3i.plan_placement(
            vram_gb = vram,
            host_gb = host,
            dit_gb = h3i.dit_gb_for(None, table),
            te_gb = h3i.te_gb_for("int8"),
            width = 2048,
            height = 2048,
            inflight = 2,
            te_mapped = te_mapped,
        )


def test_rdna_shared_qkv_bails_cleanly_when_weight_buffer_is_off_input_device(monkeypatch):
    """Matches ``_cuda_native_shared``: if a Linear's ``weight_q`` buffer is not on ``x.device``, ``_rdna_shared``
    returns ``None`` instead of handing a mismatched-device tensor to ``rdna.w8a8_mm``."""
    _fake_rocm(monkeypatch, arch = "gfx1201")
    monkeypatch.setattr(rdna, "shape_supported", lambda i, o, g: True)
    monkeypatch.setattr(rdna, "enabled_for", lambda idx: True)

    cls = dq.native_linear_class()
    linears = []
    for _ in range(3):
        src = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
        m = cls(src, "int8", act_int8 = True, rot_group = 256)
        m._rdna = True
        linears.append(m)

    class _FakeCudaInput:
        shape = (2, 16, 256)
        dtype = torch.bfloat16
        is_cuda = True
        requires_grad = False
        device = torch.device("cuda", 0)

        def numel(self):
            return 2 * 16 * 256

    monkeypatch.setattr(
        rdna,
        "rotq",
        lambda *a, **k: pytest.fail("rotq must not run when weight_q is on CPU and x is on cuda:0"),
    )
    assert int8_gemm._rdna_shared(_FakeCudaInput(), tuple(linears)) is None
