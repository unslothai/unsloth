# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image Linux ROCm placements upload and stream from read-only shared checkpoint views.

``load_minimax_h3_image_pipeline`` and ``read_hosted_rdna_linears`` bypass ``apply_memory_plan``, so their ``.to(device)``
uploads and pageable streamers otherwise read ``MAP_PRIVATE`` safetensors mappings (turning copied pages into copy-on-write
anonymous memory on ROCm). CPU only: ``UNSLOTH_ROCM_SHARED_MAPPING=1`` forces the Linux ROCm mapping gate while keeping
execution on CPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for _p in (_BACKEND, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")
pytest.importorskip("safetensors")

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_rdna as R  # noqa: E402
from core.inference import diffusion_prequant as prequant  # noqa: E402

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "Linux /proc file mappings"
)

GROUP = 16
REPO = "MiniMaxAI/MiniMax-H3-Image"


def _file_perms(tensor) -> str | None:
    ptr = int(tensor.data_ptr())
    with open("/proc/self/maps") as maps:
        for line in maps:
            parts = line.split(None, 5)
            if len(parts) < 6 or not parts[5].startswith("/"):
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            if lo <= ptr < hi:
                return parts[1]
    return None


def _file_backed_tensors(module):
    out = []
    seen = set()
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor is None or not tensor.numel():
            continue
        ptr = int(tensor.data_ptr())
        if ptr in seen:
            continue
        seen.add(ptr)
        with open("/proc/self/maps") as maps:
            for line in maps:
                parts = line.split(None, 5)
                if len(parts) < 6 or not parts[5].startswith("/"):
                    continue
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                if lo <= ptr < hi:
                    out.append((tensor, parts[1]))
                    break
    return out


def _mapped_clone(module, path: Path):
    """Save ``module``'s state dict to ``path`` and reload with ``assign=True`` so weights live in a private safetensors VMA."""
    from safetensors.torch import load_file, save_file

    state = {k: v.detach().contiguous() for k, v in module.state_dict().items()}
    save_file(state, str(path))
    module.load_state_dict(load_file(str(path)), strict = False, assign = True)
    backed = _file_backed_tensors(module)
    assert backed and all(p.endswith("p") for _t, p in backed)
    return module


def _write_hosted_dit(
    path: Path,
    base: str,
    group: int = GROUP,
):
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
    torch.manual_seed(0)
    model = h3i.transformer_class()(**cfg).eval()
    h3i.h3_image_prepare_prequant_model()(model, meta)
    tiny.randomize(model, 0)
    with torch.no_grad():
        model.time_embedder.table.normal_(0, 1.0)
    fp32 = ("proj_in.", "time_embedder.", "pdd_proj_out.", "norm_out.linear.")
    state = {}
    for k, v in model.state_dict().items():
        keep32 = k.startswith(fp32) or ".adaln_proj.linear." in k
        state[k] = v.detach().to(torch.float32 if keep32 else torch.bfloat16).contiguous()
    quantised = sorted(
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and n.startswith(("context_embedder", "token_refiner.", "transformer_blocks."))
        and "adaln_proj" not in n
    )
    h = build_convrot_hadamard(group, device = "cpu", dtype = torch.float32)
    rotated = []
    for fqn in quantised:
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
def tiny_env(monkeypatch, tmp_path):
    import _minimax_h3_image_tiny as tiny

    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    monkeypatch.delenv(
        getattr(h3i, "H3_IMAGE_SHARED_UPLOAD_ENV", "UNSLOTH_H3_IMAGE_SHARED_UPLOAD"),
        raising = False,
    )
    root = tmp_path / "release"
    refs = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(refs["tokenizer"], layers = 51, seed = 3)
    te_path = tmp_path / "te.safetensors"
    _mapped_clone(te, te_path)
    return root, te, te_path


def _record_named_to(module, bucket: list):
    orig_to = module.to

    def wrapped_to(*args, **kwargs):
        seen = set()
        for name, tensor in (*module.named_parameters(), *module.named_buffers()):
            if tensor is None or not tensor.numel():
                continue
            ptr = int(tensor.data_ptr())
            if ptr in seen:
                continue
            seen.add(ptr)
            perms = _file_perms(tensor)
            if perms is not None:
                bucket.append((name, perms))
        return orig_to("cpu")

    module.to = wrapped_to


def test_rdna_hosted_dit_upload_shares_private_safetensors_views_before_to(
    monkeypatch, tiny_env, tmp_path
):
    root, _te, _te_path = tiny_env
    dit_path = tmp_path / "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    _write_hosted_dit(dit_path, REPO)

    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    monkeypatch.setattr("core.inference.diffusion_convrot.DEFAULT_CONVROT_GROUPSIZE", GROUP)
    monkeypatch.setattr(R, "_resolve_hosted_path", lambda *a, **k: str(dit_path))
    monkeypatch.setattr(
        prequant,
        "_load_transformer_config",
        lambda cls, *a, **k: cls.load_config(str(root), subfolder = "transformer"),
    )

    seen_upload_perms: list = []
    orig_cls_to = torch.nn.Module.to

    def fake_to(self, *args, **kwargs):
        if args and str(args[0]).startswith("cuda") and hasattr(self, "transformer_blocks"):
            for _t, perms in _file_backed_tensors(self):
                seen_upload_perms.append(perms)
            return self
        return orig_cls_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", fake_to)
    model = R.load_h3_image_rdna_transformer(
        REPO,
        device = "cuda:0",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
    )
    assert model is not None
    assert seen_upload_perms and all(p == "r--s" for p in seen_upload_perms), seen_upload_perms


def test_resident_h3_image_pipeline_uploads_te_vae_and_dit_from_shared_views(
    monkeypatch, tiny_env, tmp_path
):
    root, te, _te_path = tiny_env
    dit, _stats = h3i.load_h3_image_transformer(
        root, dtype = torch.bfloat16, scheme = None, device = "cpu", keep_on_device = False
    )
    _mapped_clone(dit, tmp_path / "dit.safetensors")

    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    monkeypatch.setenv(h3i.PLACEMENT_ENV, h3i.PLACE_RESIDENT)

    seen = {"te": [], "dit": [], "vae": []}
    _record_named_to(te, seen["te"])
    _record_named_to(dit, seen["dit"])
    orig_load_vae = h3i.load_h3_image_vae

    def mapped_vae(r, **kw):
        vae = orig_load_vae(r, **kw)
        _mapped_clone(vae, tmp_path / "vae.safetensors")
        _record_named_to(vae, seen["vae"])
        return vae

    monkeypatch.setattr(h3i, "load_h3_image_vae", mapped_vae)
    pipe = h3i.load_minimax_h3_image_pipeline(
        str(root),
        device = "cpu",
        dtype = torch.bfloat16,
        transformer_quant = "bf16",
        text_encoder = te,
        transformer = dit,
        local_files_only = True,
    )
    for key in ("te", "dit", "vae"):
        assert seen[key] and all(p == "r--s" for _n, p in seen[key]), (key, seen[key])
    # Re-running install_pdd_head_bank on an already-shared (r--s, PROT_READ) module never writes read-only pages.
    object.__setattr__(dit, h3i.PDD_BANK_ATTR, None)
    assert h3i.install_pdd_head_bank(dit)
    pipe.release()


@pytest.mark.parametrize("placement", [h3i.PLACE_DIT_RESIDENT, h3i.PLACE_STREAM])
def test_streamed_placements_keep_shared_views_and_render_bit_identically(
    monkeypatch, tiny_env, tmp_path, placement
):
    from core.inference.video_minimax_h3_te import _clean_file_mappings

    root, _te, te_path = tiny_env

    real_plan = h3i.plan_placement

    def _build_and_render(shared_on: bool):
        import _minimax_h3_image_tiny as tiny
        from safetensors.torch import load_file

        tok = tiny.make_tokenizer_and_processor(tmp_path / f"tok_{placement}_{int(shared_on)}")[0]
        te_mod = tiny.make_text_encoder(tok, layers = 51, seed = 3)
        te_mod.load_state_dict(load_file(str(te_path)), strict = False, assign = True)

        monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
        monkeypatch.setenv("UNSLOTH_H3_IMAGE_SHARED_UPLOAD", "1" if shared_on else "0")

        def forced_plan(**kw):
            kw["vram_gb"] = 48.0 if placement == h3i.PLACE_DIT_RESIDENT else 16.0
            kw["host_gb"] = 58.0
            kw["forced"] = placement
            plan = real_plan(**kw)
            if placement == h3i.PLACE_DIT_RESIDENT:
                plan.te_resident_layers = 20
            else:
                plan.dit_resident_blocks = 1
                plan.te_resident_layers = 0
            return plan

        monkeypatch.setattr(h3i, "plan_placement", forced_plan)
        pipe = h3i.load_minimax_h3_image_pipeline(
            str(root),
            device = "cpu",
            dtype = torch.bfloat16,
            transformer_quant = "bf16",
            text_encoder = te_mod,
            local_files_only = True,
        )
        assert pipe._unsloth_h3_plan.placement == placement
        stream_perms = []
        for streamer in getattr(pipe, "_unsloth_h3_streamers", ()):
            host_map = getattr(streamer, "_host", {}) or {}
            for entries in host_map.values():
                for _owner, _kind, _name, _tensor, host in entries:
                    if host is not None and host.numel():
                        p = _file_perms(host)
                        if p is not None:
                            stream_perms.append(p)
        img1 = pipe(
            prompt = "a cat",
            width = 64,
            height = 64,
            num_inference_steps = 2,
            generator = torch.Generator().manual_seed(11),
            output_type = "pt",
        ).images.clone()
        img2 = pipe(
            prompt = "the cat",
            width = 64,
            height = 64,
            num_inference_steps = 2,
            generator = torch.Generator().manual_seed(12),
            output_type = "pt",
        ).images.clone()
        clean_paths = {m[3] for m in _clean_file_mappings()}
        pipe.release()
        return img1, img2, stream_perms, str(te_path.resolve()) in clean_paths

    on1, on2, perms_on, clean_on = _build_and_render(True)
    off1, off2, perms_off, _clean_off = _build_and_render(False)
    assert perms_on and all(p == "r--s" for p in perms_on), perms_on
    assert perms_off and all(p == "rw-p" for p in perms_off), perms_off
    assert clean_on
    assert torch.equal(on1, off1)
    assert torch.equal(on2, off2)


@pytest.mark.parametrize(
    "envs, is_rocm",
    [
        ({"UNSLOTH_H3_IMAGE_SHARED_UPLOAD": "0", "UNSLOTH_ROCM_SHARED_MAPPING": "1"}, True),
        ({"UNSLOTH_ROCM_SHARED_MAPPING": "0"}, True),
        ({}, False),
    ],
)
def test_kill_switches_and_non_rocm_hosts_keep_private_views(monkeypatch, tiny_env, envs, is_rocm):
    import core.inference.rocm_bf16 as rbf

    root, te, _te_path = tiny_env
    monkeypatch.delenv("UNSLOTH_ROCM_SHARED_MAPPING", raising = False)
    monkeypatch.delenv("UNSLOTH_H3_IMAGE_SHARED_UPLOAD", raising = False)
    for k, v in envs.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(rbf, "is_rocm_torch", lambda *_a, **_k: is_rocm)
    monkeypatch.setenv(h3i.PLACEMENT_ENV, h3i.PLACE_RESIDENT)

    seen_te: list = []
    _record_named_to(te, seen_te)
    pipe = h3i.load_minimax_h3_image_pipeline(
        str(root),
        device = "cpu",
        dtype = torch.bfloat16,
        transformer_quant = "bf16",
        text_encoder = te,
        local_files_only = True,
    )
    assert seen_te and all(p == "rw-p" for _n, p in seen_te), seen_te
    pipe.release()


def test_per_prompt_te_loader_and_share_failure_fallback(monkeypatch, tiny_env, tmp_path):
    import _minimax_h3_image_tiny as tiny
    import core.inference.rocm_shared_mapping as rsm
    from safetensors.torch import load_file

    root, _te, te_path = tiny_env
    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")

    seen_per_prompt: list = []
    real_plan = h3i.plan_placement

    def low_host_plan(**kw):
        kw["vram_gb"] = 16.0
        kw["host_gb"] = 48.0
        kw["forced"] = h3i.PLACE_STREAM
        kw["te_mapped"] = True
        plan = real_plan(**kw)
        plan.dit_resident_blocks = 1
        plan.te_resident_layers = 0
        plan.te_kept_on_host = False
        plan.te_mapped = True
        return plan

    def load_mapped_te(scheme, **kw):
        tok = tiny.make_tokenizer_and_processor(tmp_path / "tok_pp")[0]
        enc = tiny.make_text_encoder(tok, layers = 51, seed = 3)
        enc.load_state_dict(load_file(str(te_path)), strict = False, assign = True)
        return enc, "int8"

    orig_place_te = h3i._place_text_encoder

    def inspect_place_te(pipe, encoder, *a, **kw):
        placed = orig_place_te(pipe, encoder, *a, **kw)
        for streamer in getattr(pipe, "_unsloth_h3_streamers", ()):
            if getattr(streamer, "_unsloth_role", None) == "text_encoder":
                for entries in (getattr(streamer, "_host", {}) or {}).values():
                    for _o, _k, _n, _t, host in entries:
                        if host is not None and host.numel():
                            p = _file_perms(host)
                            if p is not None:
                                seen_per_prompt.append(p)
        return placed

    monkeypatch.setattr(h3i, "plan_placement", low_host_plan)
    monkeypatch.setattr(h3i, "load_h3_image_text_encoder", load_mapped_te)
    monkeypatch.setattr(h3i, "_place_text_encoder", inspect_place_te)
    pipe = h3i.load_minimax_h3_image_pipeline(
        str(root),
        device = "cpu",
        dtype = torch.bfloat16,
        transformer_quant = "bf16",
        local_files_only = True,
    )
    img = pipe(
        prompt = "a cat",
        width = 64,
        height = 64,
        num_inference_steps = 2,
        generator = torch.Generator().manual_seed(5),
        output_type = "pt",
    ).images
    assert torch.isfinite(img).all()
    assert seen_per_prompt and all(p == "r--s" for p in seen_per_prompt), seen_per_prompt
    pipe.release()

    # A share_mapped_weights error never aborts placement.
    monkeypatch.setattr(
        rsm,
        "share_mapped_weights",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("maps unreadable")),
    )
    monkeypatch.setattr(h3i, "plan_placement", real_plan)
    pipe2 = h3i.load_minimax_h3_image_pipeline(
        str(root),
        device = "cpu",
        dtype = torch.bfloat16,
        transformer_quant = "bf16",
        text_encoder = _te,
        local_files_only = True,
    )
    pipe2.release()
