# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_adaln_precompute as ap  # noqa: E402

DTYPES = [torch.float32, torch.bfloat16]


def _flux(guidance: bool = True):
    torch.manual_seed(0)
    m = diffusers.FluxTransformer2DModel(
        patch_size = 1,
        in_channels = 16,
        num_layers = 2,
        num_single_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 32,
        pooled_projection_dim = 24,
        guidance_embeds = guidance,
        axes_dims_rope = (4, 6, 6),
    )
    return m.eval()


def _qwen(zero_cond_t: bool = False):
    torch.manual_seed(0)
    m = diffusers.QwenImageTransformer2DModel(
        patch_size = 2,
        in_channels = 16,
        out_channels = 4,
        num_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 32,
        axes_dims_rope = (4, 6, 6),
        zero_cond_t = zero_cond_t,
    )
    return m.eval()


class _Pipe:
    def __init__(self, timesteps):
        self.scheduler = types.SimpleNamespace(timesteps = timesteps)


_PIPES: list = []


def _keep(p):
    _PIPES.append(p)
    return p


def _pipe(steps: int):
    p = _Pipe(torch.linspace(1000.0, 30.0, steps))
    _PIPES.append(p)
    return p


def _flux_calls(
    dtype,
    batch = 1,
    guidance = 3.5,
    pooled_seed = 1,
    steps = 4,
):
    g = torch.Generator().manual_seed(pooled_seed)
    hs = torch.randn(batch, 16, 16, generator = g).to(dtype)
    ehs = torch.randn(batch, 8, 32, generator = g).to(dtype)
    pooled = torch.randn(batch, 24, generator = g).to(dtype)
    img_ids = torch.zeros(16, 3)
    img_ids[:, 1] = torch.arange(16) // 4
    img_ids[:, 2] = torch.arange(16) % 4
    txt_ids = torch.zeros(8, 3)
    sched = torch.linspace(1000.0, 30.0, steps)
    calls = []
    for t in sched:
        ts = t.expand(batch).to(dtype)
        kw = dict(
            hidden_states = hs,
            encoder_hidden_states = ehs,
            pooled_projections = pooled,
            timestep = ts / 1000,
            img_ids = img_ids,
            txt_ids = txt_ids,
            return_dict = False,
        )
        if guidance is not None:
            kw["guidance"] = torch.full([batch], guidance).to(dtype)
        calls.append(kw)
    return calls


def _qwen_calls(
    dtype,
    batch = 1,
    steps = 4,
    zero_cond_t = False,
):
    g = torch.Generator().manual_seed(2)
    n_img = 16 if not zero_cond_t else 32
    hs = torch.randn(batch, n_img, 16, generator = g).to(dtype)
    ehs = torch.randn(batch, 6, 32, generator = g).to(dtype)
    mask = torch.ones(batch, 6, dtype = torch.long)
    shapes = [[(1, 4, 4)] if not zero_cond_t else [(1, 4, 4), (1, 4, 4)]] * batch
    sched = torch.linspace(1000.0, 30.0, steps)
    calls = []
    for t in sched:
        ts = t.expand(batch).to(dtype)
        calls.append(
            dict(
                hidden_states = hs,
                encoder_hidden_states = ehs,
                encoder_hidden_states_mask = mask,
                timestep = ts / 1000,
                img_shapes = shapes,
                return_dict = False,
            )
        )
    return calls


def _run(model, calls):
    with torch.no_grad():
        return [model(**kw)[0].clone() for kw in calls]


def _counts():
    return dict(ap.COUNTS)


@pytest.fixture(autouse = True)
def _verify(monkeypatch):
    monkeypatch.setenv(ap.VERIFY_ENV, "1")
    yield


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 2])
def test_flux_bit_identical_one_weight_pass(dtype, batch):
    model = _flux().to(dtype)
    calls = _flux_calls(dtype, batch = batch)
    ref = _run(model, calls)
    mod_params = sum(
        p.numel() for n, p in model.named_parameters() if "norm" in n and "linear" in n
    )
    total = sum(p.numel() for p in model.parameters())
    before = _counts()
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    after_total = sum(p.numel() for p in model.parameters())
    # Modulation Linears leave the tree, so placement and offloaders never move them.
    assert total - after_total == mod_params
    assert not any("norm1.linear" in n or "norm.linear" in n for n, _ in model.named_parameters())
    out = _run(model, calls)
    c = _counts()
    for a, b in zip(ref, out):
        assert torch.equal(a, b)
    assert (
        c["weight_passes"] - before["weight_passes"] == 1
    )  # every step predicted from the scheduler
    assert c["served"] - before["served"] == len(calls)
    assert c["verify_checks"] > before["verify_checks"]
    out2 = _run(model, calls)
    assert _counts()["weight_passes"] == c["weight_passes"]
    assert all(torch.equal(a, b) for a, b in zip(ref, out2))


@pytest.mark.parametrize("dtype", DTYPES)
def test_flux_cfg_branches_and_guidance_change(dtype):
    model = _flux().to(dtype)
    cond = _flux_calls(dtype, pooled_seed = 1)
    uncond = _flux_calls(dtype, pooled_seed = 7)
    other_g = _flux_calls(dtype, pooled_seed = 1, guidance = 5.0)
    interleaved = [kw for pair in zip(cond, uncond) for kw in pair] + other_g
    ref = _run(model, interleaved)
    assert ap.install(model, _pipe(4), requested = ap.MODE_ON)
    out = _run(model, interleaved)
    for a, b in zip(ref, out):
        assert torch.equal(a, b)
    assert ap.summary(model)["cached_rows"] == 12


def test_flux_schnell_no_guidance():
    model = _flux(guidance = False)
    calls = _flux_calls(torch.float32, guidance = None)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_unpredicted_timestep_computes_lazily():
    model = _flux()
    calls = _flux_calls(torch.float32)
    ref = _run(model, calls)
    # A grid that never matches runs one lazy pass per step, still exact.
    assert ap.install(model, _keep(_Pipe(torch.linspace(999.0, 31.0, 9))), requested = ap.MODE_ON)
    before = _counts()["weight_passes"]
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    assert _counts()["weight_passes"] - before == len(calls)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("zero_cond_t", [False, True])
def test_qwen_image_bit_identical(dtype, zero_cond_t):
    model = _qwen(zero_cond_t = zero_cond_t).to(dtype)
    calls = _qwen_calls(dtype, zero_cond_t = zero_cond_t)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    assert not any("img_mod" in n or "txt_mod" in n for n, _ in model.named_parameters())
    before = _counts()["weight_passes"]
    out = _run(model, calls)
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
    assert _counts()["weight_passes"] - before == 1


def test_uninstall_restores_stock_modules():
    model = _flux()
    calls = _flux_calls(torch.float32)
    ref = _run(model, calls)
    n_params = sum(p.numel() for p in model.parameters())
    assert ap.install(model, _pipe(4), requested = ap.MODE_ON)
    assert ap.uninstall(model, reason = "test")
    assert not ap.installed(model)
    assert sum(p.numel() for p in model.parameters()) == n_params
    assert isinstance(model.transformer_blocks[0].norm1.linear, torch.nn.Linear)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_modes_and_declines(monkeypatch):
    model = _flux()
    monkeypatch.setenv(ap.ENV, "0")
    assert ap.decline_reason(model, offloaded = True) is not None
    monkeypatch.setenv(ap.ENV, "auto")
    assert ap.decline_reason(model, offloaded = False) is not None
    assert ap.decline_reason(model, offloaded = True) is None
    monkeypatch.setenv(ap.ENV, "1")
    assert ap.decline_reason(model, offloaded = False) is None
    assert ap.adapter_for(torch.nn.Linear(2, 2)) is None


def test_compiled_blocks_bit_identical():
    model = _flux()
    calls = _flux_calls(torch.float32)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    import os

    os.environ.pop(ap.VERIFY_ENV, None)
    for blk in list(model.transformer_blocks) + list(model.single_transformer_blocks):
        blk.compile(backend = "aot_eager", fullgraph = True)
    out = _run(model, calls)
    assert all(torch.allclose(a, b, atol = 1e-6, rtol = 0) for a, b in zip(ref, out))


def test_layer_split_declines_and_rows_follow_block_device():
    model = _flux()
    assert ap.install(model, _pipe(4), requested = ap.MODE_ON, split = True) is False
    assert not ap.installed(model)
    # Meta stands in for a second card; the row must return on the block's device.
    stand = ap.AdaLNTable(torch.nn.Linear(4, 6), "transformer_blocks.0.norm1.linear", "silu")
    stand.unsloth_adaln_cur = torch.randn(1, 6)
    out = stand(torch.empty(1, 4, device = "meta"))
    assert out.device.type == "meta" and tuple(out.shape) == (1, 6)
    same = torch.randn(1, 4)
    assert stand(same) is stand.unsloth_adaln_cur


def test_uninstall_restores_beside_owning_block():
    model = _flux()
    assert ap.install(model, _pipe(4), requested = ap.MODE_ON)
    model.to("meta")
    st = model.__dict__[ap.STATE_ATTR]
    # Placement follows the owning block, not its parameter-less norm or Sequential parent.
    for name, *_rest in st.sites:
        assert ap._owner_device(model, name).type == "meta", name
    assert ap.uninstall(model, reason = "LoRA adapters requested")
    # Never restore onto meta: sequential offload's meta params would drop real weights.
    assert model.transformer_blocks[0].norm1.linear.weight.device.type == "cpu"


def test_qwen_uninstall_restores_beside_owning_block():
    model = _qwen()
    assert ap.install(model, _pipe(4), requested = ap.MODE_ON)
    model.to("meta")
    st = model.__dict__[ap.STATE_ATTR]
    for name, *_rest in st.sites:
        assert ap._owner_device(model, name).type == "meta", name
    assert ap.uninstall(model)
    assert model.transformer_blocks[0].img_mod[1].weight.device.type == "cpu"


def test_predicted_rows_over_budget_keep_the_served_row(monkeypatch):
    model = _flux()
    calls = _flux_calls(torch.float32, steps = 6)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    # Budget fits about two rows, so the request overflows it on the first miss.
    with torch.no_grad():
        model(**calls[0])
        st = model.__dict__[ap.STATE_ATTR]
        assert len(st.rows) == len(calls)
        row = st.row_bytes / len(st.rows)
        ap.uninstall(model)
        assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
        monkeypatch.setattr(ap, "_table_budget_bytes", lambda: int(row * 2.5))
        out = [model(**kw)[0].clone() for kw in calls]
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
    assert ap.summary(model)["cached_rows"] <= 2


def test_learned_peak_label_records_the_lever():
    from core.inference.diffusion_memory import learned_peak_label

    model = _flux()
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe.transformer = model
    off = learned_peak_label(pipe, "native", "m")
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    on = learned_peak_label(pipe, "native", "m")
    assert on != off and on.endswith("|adaln:on")
    ap.uninstall(model)
    assert learned_peak_label(pipe, "native", "m") == off


def _mark_streamed(model):
    sub = model.transformer_blocks[0]
    sub._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    return model


def _flux_cfg_loop(model, steps = 4):
    calls_c = _flux_calls(torch.float32, pooled_seed = 1, steps = steps)
    calls_u = _flux_calls(torch.float32, pooled_seed = 7, steps = steps)
    outs = []
    with torch.no_grad():
        for c, u in zip(calls_c, calls_u):
            latent = c["hidden_states"].clone()  # the pipeline's one latent object per step
            c = dict(c, hidden_states = latent)
            u = dict(u, hidden_states = latent, img_ids = c["img_ids"], txt_ids = c["txt_ids"])
            cond = model(**c)[0]
            uncond = model(**u)[0]
            outs.append((uncond + 3.0 * (cond - uncond)).clone())
    return outs


def test_cfg_batch_router_merged_call_reads_each_branch_rows(monkeypatch):
    from core.inference import diffusion_cfg_batch as cb

    monkeypatch.setenv(cb.CFG_BATCH_ENV, "force")
    base = _mark_streamed(_flux())
    pipe_b = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe_b.transformer = base
    assert cb.install_cfg_batch(pipe_b, offload_policy = "group") is None
    ref = _flux_cfg_loop(base)
    assert cb.router_for(pipe_b).stats["batched_steps"] > 0

    head = _flux()
    assert ap.install(head, None, requested = ap.MODE_ON)
    head = _mark_streamed(head)
    pipe_h = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe_h.transformer = head
    ap.bind_pipe(pipe_h)
    assert cb.install_cfg_batch(pipe_h, offload_policy = "group") is None
    out = _flux_cfg_loop(head)
    assert cb.router_for(pipe_h).stats["batched_steps"] > 0
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def _lora_file(tmp_path, keys):
    from safetensors.torch import save_file

    path = tmp_path / f"lora_{abs(hash(tuple(keys)))}.safetensors"
    save_file({k: torch.zeros(2, 2) for k in keys}, str(path))
    return str(path)


def _group_offloaded(model, fake_stream = True):
    """Real block-level group offload on CPU; fake_stream adds the streaming slot ring."""
    from core.inference.diffusion_memory import _offload_groups
    from core.inference.diffusion_offload_prefetch import PREFETCHER_ATTR, GroupPrefetcher

    model.enable_group_offload(
        torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    groups = _offload_groups(model)
    assert groups
    if not fake_stream:
        return groups, None
    for g in groups:
        g.stream = object()
        g.low_cpu_mem_usage = True
        g.cpu_param_dict = g._init_cpu_param_dict()
    pf = GroupPrefetcher(model, groups, "cpu", depth = 1)
    model.__dict__[PREFETCHER_ATTR] = pf
    assert pf.enable_slots() >= 0
    return groups, pf


def test_streamed_restore_rebuilds_offload_bookkeeping():
    from core.inference.diffusion_offload_prefetch import (
        _group_nbytes,
        _group_tensors,
        _packed_bytes,
    )

    model = _flux()
    assert ap.install(model, _pipe(4), requested = ap.MODE_ON)  # Studio's order: before the offload
    groups, pf = _group_offloaded(model)
    before = {id(g): pf.nbytes[id(g)] for g in groups}
    assert ap.uninstall(model, reason = "LoRA adapters requested")
    assert isinstance(model.transformer_blocks[0].norm1.linear, torch.nn.Linear)
    grew = 0
    for g in groups:
        for t in _group_tensors(g):
            assert t in g.cpu_param_dict
        assert pf.nbytes[id(g)] == _group_nbytes(g)
        grew += pf.nbytes[id(g)] > before[id(g)]
        if id(g) in pf.slot_of:
            need = _packed_bytes([g.cpu_param_dict[t] for t in _group_tensors(g)])
            assert need <= pf.slot_size
            views = pf._views_for(g, pf.slot_of[id(g)])
            assert len(views) == len(_group_tensors(g))
    assert (
        grew == len(model.transformer_blocks) + len(model.single_transformer_blocks) + 1
    )  # + norm_out's group
    assert pf.window >= (pf.depth + 1) * max(pf.nbytes.values())


def test_group_offloaded_render_after_restore_matches_stock():
    calls = _flux_calls(torch.float32)
    stock = _flux()
    _group_offloaded(stock, fake_stream = False)
    ref = _run(stock, calls)
    model = _flux()
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    _group_offloaded(model, fake_stream = False)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    assert ap.uninstall(model)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_lora_on_streamed_load_restores_modules(tmp_path):
    from core.inference import diffusion as D
    from core.inference.diffusion_offload_prefetch import _group_tensors

    model = _flux()
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe.transformer = model
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    groups, _pf = _group_offloaded(model)
    path = _lora_file(
        tmp_path, ["transformer.time_text_embed.timestep_embedder.linear_1.lora_A.weight"]
    )
    D._adaln_before_loras(types.SimpleNamespace(cuda_graphs = ()), pipe, [("m", path, 1.0)], None)
    assert not ap.installed(model)
    assert isinstance(model.transformer_blocks[0].norm1.linear, torch.nn.Linear)
    assert all(t in g.cpu_param_dict for g in groups for t in _group_tensors(g))


def test_lora_on_resident_load_restores_modules(tmp_path):
    from core.inference import diffusion as D

    model = _flux()
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe.transformer = model
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    path = _lora_file(
        tmp_path, ["transformer.time_text_embed.timestep_embedder.linear_1.lora_A.weight"]
    )
    D._adaln_before_loras(types.SimpleNamespace(cuda_graphs = ()), pipe, [("m", path, 1.0)], None)
    assert not ap.installed(model)
    assert isinstance(model.transformer_blocks[0].norm1.linear, torch.nn.Linear)


def _factors(
    model,
    match,
    rank = 2,
):
    g = torch.Generator().manual_seed(3)
    out = {}
    for name, m in model.named_modules():
        if "blocks." in name and match(name) and getattr(m, "in_features", None):
            out[f"transformer.{name}.lora_A.weight"] = torch.randn(rank, m.in_features, generator = g)
            out[f"transformer.{name}.lora_B.weight"] = torch.randn(
                m.out_features, rank, generator = g
            )
    return out


@pytest.mark.parametrize("touches", [True, False], ids = ["modulation", "attention"])
@pytest.mark.parametrize("dense", [True, False], ids = ["dense", "gguf"])
@pytest.mark.parametrize("family", ["flux", "qwen"])
def test_the_weights_stay_out_beside_a_plain_lora(family, dense, touches):
    """Same output as with the real modules back in the model; the LoRA's own factors are in the model, the weights are not."""
    build, calls = (_flux, _flux_calls) if family == "flux" else (_qwen, _qwen_calls)
    calls = calls(torch.float32)
    live, out = build(), build()
    if not dense:
        for model in (live, out):
            _gguf_q8(model, lambda n: "norm" in n or "_mod" in n)
    lora = _factors(live, lambda n: "attn.to_q" in n or touches and ("norm" in n or "_mod" in n))
    bare = _run(live, calls)
    live.load_lora_adapter(dict(lora), adapter_name = "m")
    want = _run(live, calls)
    assert ap.install(out, _pipe(len(calls)), requested = ap.MODE_ON)
    sites = len(out.__dict__[ap.STATE_ATTR].stand_ins)
    with ap.takes_adapters(out):
        out.load_lora_adapter(dict(lora), adapter_name = "m")
    stands = [m for m in out.modules() if isinstance(m, ap.AdaLNTable)]
    assert ap.installed(out) and len(stands) == sites
    assert all(type(m) is ap.AdaLNTable for m in stands)
    assert sum("lora_A" in n for n, _p in out.named_parameters()) == len(lora) // 2
    weights = {id(p) for m in stands for p in m._unsloth_orig.parameters()}
    assert not weights & {id(p) for p in out.parameters()}
    served = ap.COUNTS["served"]
    assert all(torch.equal(a, b) for a, b in zip(want, _run(out, calls)))
    assert not all(torch.equal(a, b) for a, b in zip(want, bare))
    assert ap.COUNTS["served"] == served + len(calls)
    # the real modules can still come back below the adapters
    assert ap.uninstall(out)
    assert not any(isinstance(m, ap.AdaLNTable) for m in out.modules())
    assert all(torch.equal(a, b) for a, b in zip(want, _run(out, calls)))
    out.delete_adapters("m")
    assert all(torch.equal(a, b) for a, b in zip(bare, _run(out, calls)))


def test_the_weights_stay_out_after_the_lora_left():
    model, calls = _flux(), _flux_calls(torch.float32)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    with ap.takes_adapters(model):
        model.load_lora_adapter(_factors(_flux(), lambda n: "norm" in n), adapter_name = "m")
    model.unload_lora()
    assert ap.installed(model) and not any("lora_" in n for n, _p in model.named_parameters())
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


@pytest.mark.parametrize(
    "key, stay",
    [
        ("transformer.single_transformer_blocks.0.norm.linear.lora_A.weight", True),
        ("lora_unet_double_blocks_0_img_mod_lin.lora_down.weight", True),
        ("double_blocks.0.processor.proj_lora1.down.weight", True),
        ("lora_unet_time_in_in_layer.lora_down.weight", False),
        ("transformer.time_text_embed.timestep_embedder.linear_1.lora_A.weight", False),
        ("transformer.transformer_blocks.0.attn.to_q.dora_scale", False),
        ("transformer.transformer_blocks.0.attn.to_q.lora_magnitude_vector", False),
        ("lycoris_transformer_blocks_0_attn_to_q.lokr_w1", False),
        ("transformer_blocks.0.attn.to_q.diff_b", False),
    ],
)
def test_which_loras_run_beside_the_weights(tmp_path, monkeypatch, key, stay):
    plain = "transformer.transformer_blocks.0.attn.to_q.lora_B.weight"
    path = _lora_file(tmp_path, [plain, key])
    assert ap.loras_fit_beside([path]) is stay
    assert ap.loras_fit_beside([_lora_file(tmp_path, [plain]), path]) is stay
    model = _flux()
    pipe = _pipe(4)
    pipe.transformer = model
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    D._adaln_before_loras(types.SimpleNamespace(cuda_graphs = ()), pipe, [("m", path, 1.0)], None)
    assert ap.installed(model) is stay
    monkeypatch.setenv(ap.LORA_ENV, "0")
    assert not ap.loras_fit_beside([path])


def test_a_lora_that_is_folded_into_the_weights_gets_them_back(tmp_path):
    model = _flux()
    pipe = _pipe(4)
    pipe.transformer = model
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    path = _lora_file(tmp_path, ["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"])
    state = types.SimpleNamespace(cuda_graphs = (), lora_fuse = "on")
    D._adaln_before_loras(state, pipe, [("m", path, 1.0)], None)
    assert not ap.installed(model)


def test_step_protected_modulation_layers_stay_live():
    model = _flux()
    calls = _flux_calls(torch.float32)
    ref = _run(model, calls)
    protected = model.transformer_blocks[0].norm1.linear
    protected.protect = types.SimpleNamespace(
        armed = False, protected = False
    )  # NVFP4 per-step protection
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    assert model.transformer_blocks[0].norm1.linear is protected
    assert isinstance(model.transformer_blocks[0].norm1_context.linear, ap.AdaLNTable)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_baked_lora_load_declines():
    model = _flux()
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe._unsloth_loras = (("a", "x.safetensors", 1.0),)
    assert ap.install(model, pipe, requested = ap.MODE_ON) is False


def _int8_with_loras(
    build,
    targets,
    dora = False,
    quantize = True,
):
    peft = pytest.importorskip("peft")
    quant = pytest.importorskip("torchao.quantization")
    model = build().to(torch.bfloat16)
    for seed, name in enumerate(("a", "b")):
        cfg = peft.LoraConfig(r = 2, lora_alpha = 4, target_modules = targets, use_dora = dora)
        model.add_adapter(cfg, adapter_name = name)
        torch.manual_seed(seed)
        for m in model.modules():
            if name in getattr(m, "lora_B", {}):
                torch.nn.init.normal_(m.lora_B[name].weight, std = 0.2)
    model.set_adapters(["a", "b"], [1.0, 0.5])
    if quantize:
        quant.quantize_(
            model,
            quant.Int8DynamicActivationInt8WeightConfig(),
            filter_fn = lambda m, n: type(m) is torch.nn.Linear
            and ".attn.to_" in n
            and "lora" not in n,
        )
    pipe = _pipe(4)
    pipe.transformer = model.eval()
    pipe.components = {"transformer": model}
    pipe._unsloth_loras = (("a", "a.safetensors", 1.0), ("b", "b.safetensors", 0.5))
    pipe._unsloth_loras_baked = True
    return model, pipe


_LORA_FLUX = r".*\.(to_q|to_k|norm1\.linear|norm\.linear|proj_mlp)"
_LORA_QWEN = r".*\.(to_q|to_k|img_mod\.1|txt_mod\.1)"


@pytest.mark.parametrize("family", ["flux", "qwen"])
def test_quantized_load_with_loras_frees_the_modulation_layers(family):
    build, targets, calls = (
        (_flux, _LORA_FLUX, _flux_calls(torch.bfloat16))
        if family == "flux"
        else (_qwen, _LORA_QWEN, _qwen_calls(torch.bfloat16))
    )
    stock, stock_pipe = _int8_with_loras(build, targets)
    model, pipe = _int8_with_loras(build, targets)
    full = sum(p.numel() for n, p in model.named_parameters() if "lora" not in n)
    assert ap.install(model, pipe, offloaded = True)
    left = sum(p.numel() for n, p in model.named_parameters() if "lora" not in n)
    assert left < 0.8 * full
    lora = [n for n, _p in model.named_parameters() if "lora_B" in n]
    assert lora == [n for n, _p in stock.named_parameters() if "lora_B" in n]
    before = ap.COUNTS["rows_computed"]
    for m, p in ((stock, stock_pipe), (model, pipe)):
        assert D._pin_baked_lora_scales(p, "cpu") == len(lora)
    seen = []
    for weights in ({"a": 1.0, "b": 0.5}, {"a": 0.3, "b": 0.0}, {}, {"a": 0.8, "b": 1.2}):
        for p in (stock_pipe, pipe):
            assert D._set_pinned_lora_scales(p, weights)
            D._bypass_zero_baked_loras(p, weights)
        ref, got = _run(stock, calls), _run(model, calls)
        assert all(torch.equal(a, b) for a, b in zip(ref, got))
        seen.append(got[0])
    assert not any(torch.equal(a, b) for a, b in zip(seen, seen[1:]))
    assert ap.COUNTS["rows_computed"] - before == 4  # one per step: the rows hold no adapter
    assert ap.uninstall(model)
    assert not any(isinstance(m, ap.AdaLNTable) for m in model.modules())
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_loras_that_keep_the_modulation_layers(monkeypatch):
    model, pipe = _int8_with_loras(_flux, _LORA_FLUX)
    assert ap.install(model, pipe, offloaded = True, resident = True) is False
    assert not any(isinstance(m, ap.AdaLNTable) for m in model.modules())
    model, pipe = _int8_with_loras(_flux, _LORA_FLUX, quantize = False)
    assert ap.install(model, pipe, offloaded = True) is False
    model, pipe = _int8_with_loras(_flux, r".*(to_q|timestep_embedder\.linear_1)")
    assert ap.install(model, pipe, offloaded = True) is False
    model, pipe = _int8_with_loras(_flux, _LORA_FLUX)
    monkeypatch.setenv(ap.LORA_ENV, "0")
    assert ap.install(model, pipe, offloaded = True) is False


def test_the_loader_tells_which_plans_keep_the_denoiser_resident():
    import ast
    import inspect

    from core.inference import diffusion_memory as dm

    calls = [
        n
        for n in ast.walk(ast.parse(inspect.getsource(D)))
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "adaln_precompute.install"
    ]
    assert len(calls) == 1
    passed = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert passed["resident"] == "plan_keeps_transformer_resident(plan)"
    target = types.SimpleNamespace(supports_model_cpu_offload = True)
    for total, resident in ((32607, True), (24564, False), (16303, False)):
        plan = dm.plan_diffusion_memory(
            target = target,
            device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", total - 1000, total),
            model_dense_mib = 22019,
            companion_dense_mib = 9536,
            text_encoder_dense_mib = 9346,
            runtime_headroom_mib = 8192,
        )
        assert plan.offload_policy == dm.OFFLOAD_GROUP
        assert dm.plan_keeps_transformer_resident(plan) is resident


def test_only_a_new_prompt_moves_the_modulation_weights():
    model, pipe = _int8_with_loras(_flux, _LORA_FLUX)
    calls = _flux_calls(torch.bfloat16)
    assert ap.install(model, pipe, offloaded = True)
    _run(model, calls)
    passes = ap.COUNTS["weight_passes"]
    _run(model, calls)
    assert ap.COUNTS["weight_passes"] == passes
    _run(model, [{**c, "pooled_projections": c["pooled_projections"] + 1} for c in calls])
    assert ap.COUNTS["weight_passes"] > passes


@pytest.mark.parametrize("loras", [False, True])
def test_an_install_that_fails_halfway_puts_the_layers_back(monkeypatch, loras):
    if loras:
        model, pipe = _int8_with_loras(_flux, _LORA_FLUX)
    else:
        model, pipe = _flux().to(torch.bfloat16), _pipe(4)
    calls = _flux_calls(torch.bfloat16)
    ref, names = _run(model, calls), [n for n, _m in model.named_modules()]
    real, left = ap._to_host, [2]

    def full(mod, pin):
        if not left[0]:
            raise RuntimeError("not enough memory")
        left[0] -= 1
        return real(mod, pin)

    monkeypatch.setattr(ap, "_to_host", full)
    with pytest.raises(RuntimeError, match = "not enough memory"):
        ap.install(model, pipe, offloaded = True)
    assert [n for n, _m in model.named_modules()] == names
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_lokr_wrappers_on_a_lora_layer_stay_live():
    from core.inference import diffusion_lora_files as lf

    built = [_int8_with_loras(_flux, _LORA_FLUX) for _ in range(2)]
    krons = []
    for model, _p in built:
        layer = model.transformer_blocks[0].norm1.linear
        base = layer.get_base_layer()
        gen = torch.Generator().manual_seed(3)
        w1 = torch.randn(2, 2, generator = gen)
        w2 = torch.randn(base.out_features // 2, base.in_features // 2, generator = gen)
        krons.append(lf.KronAdapter(model, layer, w1, w2, 0.5))
    (stock, _sp), (model, pipe) = built
    calls = _flux_calls(torch.bfloat16)
    assert ap.install(model, pipe, offloaded = True)
    wrapper = model.transformer_blocks[0].norm1.linear
    assert isinstance(wrapper.base_layer.base_layer, ap.AdaLNTable)
    seen = []
    for strength in (1.0, 0.0, 0.4):
        for kron in krons:
            kron.set_weight(strength)
        ref, got = _run(stock, calls), _run(model, calls)
        assert all(torch.equal(a, b) for a, b in zip(ref, got))
        seen.append(got[0])
    assert not any(torch.equal(a, b) for a, b in zip(seen, seen[1:]))


def test_dora_modulation_layers_stay_live():
    stock, _p = _int8_with_loras(_flux, _LORA_FLUX.replace("to_q|to_k|", ""), dora = True)
    model, pipe = _int8_with_loras(_flux, _LORA_FLUX.replace("to_q|to_k|", ""), dora = True)
    calls = _flux_calls(torch.bfloat16)
    assert ap.install(model, pipe, offloaded = True)
    assert not isinstance(model.transformer_blocks[0].norm1.linear.base_layer, ap.AdaLNTable)
    assert isinstance(model.transformer_blocks[0].norm1_context.linear, ap.AdaLNTable)
    assert all(torch.equal(a, b) for a, b in zip(_run(stock, calls), _run(model, calls)))


def test_sequential_cpu_offload_restore_keeps_weights_and_renders():
    from accelerate import cpu_offload
    from accelerate.hooks import remove_hook_from_module

    calls = _flux_calls(torch.float32)
    stock = _flux()
    cpu_offload(stock, execution_device = torch.device("cpu"))
    ref = _run(stock, calls)

    model = _flux()
    assert ap.install(
        model, _pipe(len(calls)), requested = ap.MODE_ON
    )  # before placement, as in Studio
    cpu_offload(model, execution_device = torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    assert ap.uninstall(model, reason = "LoRA adapters requested")
    lin = model.transformer_blocks[0].norm1.linear
    hook = getattr(lin, "_hf_hook", None)
    assert isinstance(lin, torch.nn.Linear) and hook is not None
    align = [
        h
        for h in (getattr(hook, "hooks", None) or (hook,))
        if type(h).__name__ == "AlignDevicesHook" and h.offload
    ]
    assert align and align[0].offload
    assert all(align[0].weights_map[k].device.type != "meta" for k in ("weight", "bias"))
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    remove_hook_from_module(model, recurse = True)
    assert lin.weight.device.type != "meta"
    cpu_offload(model, execution_device = torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_precompute_holds_at_most_the_table_budget(monkeypatch):
    import weakref

    calls = _flux_calls(torch.float32, steps = 10)
    ref = _run(_flux(), calls)
    model = _flux()
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    st = model.__dict__[ap.STATE_ATTR]
    row = sum(int(stand.out_features) for stand in st.stand_ins) * 4
    budget = int(row * 3.5)
    monkeypatch.setattr(ap, "_table_budget_bytes", lambda: budget)
    live: list = []
    peak = [0]

    def watch(_mod, _inp, out):
        live.append(weakref.ref(out))
        held = sum(r().numel() * r().element_size() for r in live if r() is not None)
        peak[0] = max(peak[0], held + st.row_bytes)

    for stand in st.stand_ins:
        stand._unsloth_orig.register_forward_hook(watch)
    out = _run(model, calls)
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
    assert peak[0] <= budget + row, (peak[0], budget, row)
    assert st.row_bytes <= budget


def test_cfg_batch_doubled_call_failure_falls_back_on_its_own_rows(monkeypatch):
    from core.inference import diffusion_cfg_batch as cb

    monkeypatch.setenv(cb.CFG_BATCH_ENV, "force")
    ref = _flux_cfg_loop(_flux())

    head = _flux()
    assert ap.install(head, None, requested = ap.MODE_ON)
    head = _mark_streamed(head)
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe.transformer = head
    ap.bind_pipe(pipe)
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    router = cb.router_for(pipe)
    real = router.orig_forward
    doubled = []

    def forward(*args, **kwargs):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs is not None and hs.shape[0] == 2:
            doubled.append(1)
            raise torch.OutOfMemoryError("simulated: no room for the doubled activations")
        return real(*args, **kwargs)

    router.orig_forward = forward  # the forward the router calls past module.__call__
    served = ap.COUNTS["served"]
    out = _flux_cfg_loop(head)
    assert doubled, "the doubled call never ran"
    assert ap.COUNTS["served"] > served
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_renders_under_inference_mode_like_diffusion_backend(monkeypatch):
    """Inference tensors have no version counter; renders must still match stock."""
    from core.inference import diffusion_cfg_batch as cb

    with torch.inference_mode():
        calls = _flux_calls(torch.bfloat16)
        assert calls[0]["timestep"].is_inference()
        ref = [_flux().to(torch.bfloat16)(**kw)[0].clone() for kw in calls]
        ref_cfg = _flux_cfg_loop(_flux())
    model = _flux().to(torch.bfloat16)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    with torch.inference_mode():
        out = [model(**kw)[0].clone() for kw in calls]
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
    with torch.no_grad():
        plain_calls = _flux_calls(torch.bfloat16)
        again = [model(**kw)[0].clone() for kw in plain_calls]
    assert all(torch.equal(a, b) for a, b in zip(ref, again))

    monkeypatch.setenv(cb.CFG_BATCH_ENV, "force")
    base = _mark_streamed(_flux())
    pipe_b = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe_b.transformer = base
    assert cb.install_cfg_batch(pipe_b, offload_policy = "group") is None
    head = _flux()
    assert ap.install(head, None, requested = ap.MODE_ON)
    head = _mark_streamed(head)
    pipe_h = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe_h.transformer = head
    ap.bind_pipe(pipe_h)
    assert cb.install_cfg_batch(pipe_h, offload_policy = "group") is None
    with torch.inference_mode():
        ref_batched = _flux_cfg_loop(base)
        out_batched = _flux_cfg_loop(head)
    assert cb.router_for(pipe_h).stats["batched_steps"] > 0
    assert all(torch.equal(a, b) for a, b in zip(ref_batched, out_batched))
    assert len(ref_cfg) == len(out_batched)


def test_cfg_replica_copy_takes_the_real_modules():
    from core.inference.diffusion_multigpu import _copy_module

    calls = _flux_calls(torch.float32)
    ref = _run(_flux(), calls)
    model = _flux()
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    replica = _copy_module(model, torch.device("cpu"))
    assert ap.STATE_ATTR not in replica.__dict__
    for blk in replica.transformer_blocks:
        assert type(blk.norm1.linear) is torch.nn.Linear
        assert type(blk.norm1_context.linear) is torch.nn.Linear
    for blk in replica.single_transformer_blocks:
        assert type(blk.norm.linear) is torch.nn.Linear
    assert type(replica.norm_out.linear) is torch.nn.Linear
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(replica, calls)))
    assert ap.installed(model)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_layerwise_cast_modulation_layers_stay_live():
    """A layerwise-cast (hook-bound) Linear stays live: its device clone would use host weights."""
    from core.inference.diffusion_small_host import prepare_streamed_encoder_

    model = _flux().to(torch.bfloat16)
    prepare_streamed_encoder_(model, torch.float32)
    calls = _flux_calls(torch.float32)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON, offloaded = True) is False
    assert not any(isinstance(m, ap.AdaLNTable) for m in model.modules())
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_hook_bound_clone_would_read_the_host_original():
    """The clone keeps the original's bound forward, so its own weights are ignored."""
    from diffusers.hooks import apply_layerwise_casting

    lin = torch.nn.Linear(8, 4)
    apply_layerwise_casting(lin, storage_dtype = torch.bfloat16, compute_dtype = torch.float32)
    clone = ap._device_clone(lin, torch.device("cpu"))
    clone._parameters["weight"] = torch.nn.Parameter(torch.zeros(4, 8), requires_grad = False)
    clone._parameters["bias"] = torch.nn.Parameter(torch.zeros(4), requires_grad = False)
    assert clone(torch.ones(1, 8)).abs().sum() > 0
    assert ap._hook_bound(lin) and not ap._hook_bound(torch.nn.Linear(8, 4))


def test_small_host_route_declines():
    from core.inference.diffusion_small_host import SMALL_HOST_ATTR

    model = _flux()
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    setattr(pipe, SMALL_HOST_ATTR, {"reason": "dense load does not fit", "components": {}})
    assert ap.install(model, pipe, requested = ap.MODE_ON, offloaded = True) is False
    assert not any(isinstance(m, ap.AdaLNTable) for m in model.modules())


def test_streamed_restore_without_moduleGroup_to_cpu(tmp_path, monkeypatch):
    """diffusers 0.36 has no ``ModuleGroup._to_cpu``: the restore builds the same host copy."""
    from diffusers.hooks import group_offloading as go

    from core.inference import diffusion as D
    from core.inference.diffusion_offload_prefetch import _group_tensors

    model = _flux()
    pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, 4)))
    pipe.transformer = model
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    groups, _pf = _group_offloaded(model)
    monkeypatch.delattr(go.ModuleGroup, "_to_cpu", raising = False)
    path = _lora_file(
        tmp_path, ["transformer.time_text_embed.timestep_embedder.linear_1.lora_A.weight"]
    )
    D._adaln_before_loras(types.SimpleNamespace(cuda_graphs = ()), pipe, [("m", path, 1.0)], None)
    assert not ap.installed(model)
    lin = model.transformer_blocks[0].norm1.linear
    assert isinstance(lin, torch.nn.Linear)
    assert all(t in g.cpu_param_dict for g in groups for t in _group_tensors(g))
    host = next(g for g in groups if lin.weight in g.cpu_param_dict).cpu_param_dict[lin.weight]
    assert torch.equal(host, lin.weight.data)


def test_modulation_weights_pin_through_the_packed_arena(monkeypatch):
    from core.inference import diffusion_pinned_arena as arena_mod

    seen = []

    class _Arena:
        def __init__(
            self,
            slab_bytes = 1 << 30,
            expected_bytes = None,
        ):
            self.expected_bytes = expected_bytes

        def pin(self, t):
            seen.append(t.numel() * t.element_size())
            return t.clone()

    monkeypatch.setattr(arena_mod, "PinnedArena", _Arena)
    monkeypatch.setenv(arena_mod.PIN_ARENA_ENV, "1")
    model = _flux()
    calls = _flux_calls(torch.float32)
    ref = _run(model, calls)
    mod_bytes = sum(
        p.numel() * p.element_size()
        for n, p in model.named_parameters()
        if "norm" in n and "linear" in n
    )
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    assert sum(seen) == mod_bytes and ap.summary(model)["host_gib"] == round(mod_bytes / 2**30, 3)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_multigpu_batch_split_arms_each_half(monkeypatch):
    """The source half skips module.__call__, so it must arm its own half's rows."""
    from core.inference import diffusion_multigpu as mg

    monkeypatch.delenv("UNSLOTH_DIFFUSION_MULTIGPU_ALL", raising = False)
    calls = _flux_calls(torch.float32, batch = 2, steps = 4)
    for kw in calls:
        kw["hidden_states"] = kw["hidden_states"].clone()
    ref = _run(_flux(), calls)
    model = _flux()
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    router = mg.CfgParallelRouter(
        model,
        primary = "cpu",
        secondary = "cpu",
        replica_factory = lambda: mg.build_replica(model, torch.device("cpu")),
    )
    model.forward = router
    with torch.no_grad():
        out = [model(**kw)[0].clone() for kw in calls]
    assert router.stats["batch_splits"] == len(calls) - 1, router.stats
    for a, b in zip(ref, out):
        torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-6)

    monkeypatch.setattr(router, "run_pair", lambda primary_call, a, k, **kw: (primary_call(), None))
    with torch.no_grad():
        again = [model(**kw)[0].clone() for kw in calls]
    for a, b in zip(ref, again):
        torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-6)


def test_host_move_keeps_gguf_parameters_and_their_quant_type():
    utils = pytest.importorskip("diffusers.quantizers.gguf.utils")

    def arena_like(t):
        dst = (
            torch.empty(t.numel() * t.element_size(), dtype = torch.uint8).view(t.dtype).view(t.shape)
        )
        dst.copy_(t)
        return dst

    lin = torch.nn.Linear(4, 4, bias = True)
    packed = utils.GGUFParameter(torch.arange(16, dtype = torch.uint8).view(4, 4), quant_type = 8)
    lin.weight = packed
    ap._to_host(lin, pin = arena_like)
    assert type(lin.weight) is utils.GGUFParameter
    assert lin.weight.quant_type == 8 and lin.weight.quant_shape == packed.quant_shape
    assert torch.equal(
        lin.weight.detach().view(torch.uint8), torch.arange(16, dtype = torch.uint8).view(4, 4)
    )
    clone = ap._device_clone(lin, torch.device("cpu"))
    assert getattr(clone.weight, "quant_type", None) == 8
    assert type(lin.bias) is torch.nn.Parameter


def test_cross_device_rows_do_not_recompile_a_fullgraph_block():
    # Under compile the counter read becomes a Dynamo guard; each call would recompile.
    stand = ap.AdaLNTable(torch.nn.Linear(4, 6), "transformer_blocks.0.norm1.linear", "silu")
    stand.unsloth_adaln_cur = torch.randn(1, 6)
    compiled = torch.compile(stand, backend = "eager", fullgraph = True)
    x = torch.empty(1, 4, device = "meta")
    for _ in range(12):
        out = compiled(x)
    assert out.device.type == "meta" and tuple(out.shape) == (1, 6)


def _gguf_q8(model, match):
    gguf = pytest.importorskip("gguf")
    utils = pytest.importorskip("diffusers.quantizers.gguf.utils")
    dtype = next(model.parameters()).dtype
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not (isinstance(child, torch.nn.Linear) and match(full)):
                continue
            q = gguf.quantize(child.weight.detach().float().numpy(), gguf.GGMLQuantizationType.Q8_0)
            lin = utils.GGUFLinear(
                child.in_features,
                child.out_features,
                bias = child.bias is not None,
                compute_dtype = dtype,
            )
            lin.weight = utils.GGUFParameter(
                torch.from_numpy(q), quant_type = gguf.GGMLQuantizationType.Q8_0
            )
            if child.bias is not None:
                lin.bias = torch.nn.Parameter(child.bias.detach(), requires_grad = False)
            setattr(mod, cname, lin)
    return model


def _gguf_qwen_edit(dtype = torch.float32):
    model = _qwen(zero_cond_t = True).to(dtype)
    return _gguf_q8(model, lambda n: "time_text_embed" in n or "_mod." in n).requires_grad_(False)


def test_gguf_time_embedder_gets_a_host_copy():
    """A deep-copied GGUFParameter loses its quant_type, so the copy is built tensor by tensor."""
    model = _gguf_qwen_edit()
    calls = _qwen_calls(torch.float32, zero_cond_t = True)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    host = model.__dict__[ap.STATE_ATTR].tte_host
    assert host is not None
    live = model.time_text_embed.timestep_embedder.linear_1.weight
    copied = host.timestep_embedder.linear_1.weight
    assert copied.quant_type == live.quant_type and copied.data_ptr() != live.data_ptr()
    t = torch.rand(2) / 2
    hs = torch.empty(1)
    with torch.no_grad():
        assert torch.equal(host(t, hs, None), model.time_text_embed(t, hs, None))
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    assert ap.installed(model)


def test_fallback_restore_joins_the_top_level_host_map():
    """The top-level group onloads only its host map, so a restored norm_out must join it."""
    from diffusers.hooks import group_offloading as go

    from core.inference.diffusion_memory import TOP_GROUP_HOST_ATTR

    model = _qwen(zero_cond_t = True)
    calls = _qwen_calls(torch.float32, zero_cond_t = True)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    _group_offloaded(model, fake_stream = False)
    top = model._diffusers_hook.get_hook(go._GROUP_OFFLOADING).group
    host = {t: t.data for m in top.modules for t in list(m.parameters()) + list(m.buffers())}
    setattr(top, TOP_GROUP_HOST_ATTR, host)
    assert not any(t is model.norm_out.linear._unsloth_orig.weight for t in host)
    assert ap.uninstall(model, reason = "unsupported call: test")
    lin = model.norm_out.linear
    assert lin.weight in host and lin.bias in host
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


def test_host_copy_runs_on_its_own_weights():
    """Deep copy: an instance-bound forward is rebound to the copy, not the live module."""
    model = _gguf_qwen_edit()
    lin = model.time_text_embed.timestep_embedder.linear_2
    lin.forward = types.MethodType(type(lin).forward, lin)
    host = ap._host_copy(model.time_text_embed)
    copied = host.timestep_embedder.linear_2
    assert copied.forward.__self__ is copied
    assert copied.weight.quant_type == lin.weight.quant_type


@pytest.mark.parametrize("guidance", [True, False])
def test_gguf_flux_time_embedder_gets_a_host_copy(guidance):
    model = _gguf_q8(
        _flux(guidance = guidance), lambda n: "timestep_embedder" in n or "guidance_embedder" in n
    )
    calls = _flux_calls(torch.float32, guidance = 3.5 if guidance else None)
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), requested = ap.MODE_ON)
    assert model.__dict__[ap.STATE_ATTR].tte_host is not None
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


# Reproduces a CPU weight meeting a CUDA activation after an offload onload.
@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("policy", ["streaming", "group"])
@pytest.mark.parametrize("top", ["pinned", "pageable"])
@pytest.mark.parametrize("fallback", [False, True])
def test_gguf_qwen_edit_streamed_render_matches_stock(monkeypatch, policy, top, fallback):
    """Issue 18759: offloaded GGUF Qwen-Image-Edit must match stock, even after a fallback."""
    from diffusers.hooks import group_offloading as go

    from core.inference import diffusion_memory as dm

    if top == "pageable":
        monkeypatch.setattr(dm, "_pin_top_level_group", lambda *_a, **_k: False)

    def build(precompute):
        model = _gguf_qwen_edit(torch.bfloat16)
        calls = _qwen_calls(torch.bfloat16, zero_cond_t = True)
        pipe = _keep(_Pipe(torch.linspace(1000.0, 30.0, len(calls))))
        pipe.transformer = model
        pipe.components = {"transformer": model}
        if precompute:
            assert ap.install(model, pipe, offloaded = True)
            if fallback:
                model.__dict__[ap.STATE_ATTR].tte_host = None
        if policy == "streaming":
            dm._apply_streaming_offload(pipe, "cuda", None)
        else:
            assert dm._apply_group_offload(pipe, "cuda", None)
        group = model._diffusers_hook.get_hook(go._GROUP_OFFLOADING).group
        flag = "_unsloth_pinned_top" if top == "pinned" else "_unsloth_top_no_copy_back"
        if not getattr(group, flag, False):
            pytest.skip(f"{top} top-level group not built here")
        cuda = []
        for kw in calls:
            kw = dict(kw)
            for k in (
                "hidden_states",
                "encoder_hidden_states",
                "encoder_hidden_states_mask",
                "timestep",
            ):
                kw[k] = kw[k].to("cuda")
            cuda.append(kw)
        return model, cuda

    stock, calls = build(False)
    ref = [o.cpu() for o in _run(stock, calls)]
    model, calls = build(True)
    out = [o.cpu() for o in _run(model, calls)]
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
    assert all(torch.equal(a, b) for a, b in zip(ref, [o.cpu() for o in _run(model, calls)]))
    assert ap.installed(model) is not fallback


@pytest.mark.parametrize("mid_capture", [False, True])
def test_uninstall_drops_recorded_graphs_before_their_buffers(mid_capture):
    """Reset the pipe's graphs before freeing the buffers they read; defer past a capture."""
    import gc
    import weakref

    from core.inference import diffusion_cuda_graph as cg

    model = _flux()
    calls = _flux_calls(torch.float32)
    pipe = _pipe(len(calls))
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    _run(model, calls)
    st = model.__dict__[ap.STATE_ATTR]
    bufs = [weakref.ref(buf) for buf, _views in st.layouts.values()]
    del st
    assert bufs
    seen = []

    class _Handle:
        cache = {}

        def reset(self):
            gc.collect()
            seen.append(all(r() is not None for r in bufs))

    pipe._unsloth_cuda_graphs = (_Handle(),)
    recording = getattr(cg._OUTSIDE_LOCAL, "recording", 0)
    if mid_capture:
        cg._OUTSIDE_LOCAL.recording = recording + 1
    try:
        assert ap.uninstall(model, reason = "unsupported call: test")
        if mid_capture:
            assert seen == []
            gc.collect()
            assert all(r() is not None for r in bufs)
    finally:
        cg._OUTSIDE_LOCAL.recording = recording
    if mid_capture:
        cg.drain_deferred_releases()
    assert seen == [True]
    gc.collect()
    assert all(r() is None for r in bufs)


def _layout_refs(model):
    import weakref

    refs = [weakref.ref(buf) for buf, _views in model.__dict__[ap.STATE_ATTR].layouts.values()]
    assert refs and all(r() is not None for r in refs)
    return refs


@pytest.mark.parametrize("via_hook", [False, True])
def test_uninstall_from_a_workflow_pipe_resets_the_owner_graphs(via_hook):
    """A workflow pipe sharing the denoiser lacks the handles; reset the model's graph anyway."""
    import gc
    import types
    from unittest.mock import patch

    from core.inference import diffusion_cuda_graph as cg

    model = _flux()
    calls = _flux_calls(torch.float32)
    owner = _pipe(len(calls))
    owner.transformer = model
    assert ap.install(model, owner, requested = ap.MODE_ON)
    _run(model, calls)
    refs = _layout_refs(model)
    graph = cg.GraphedForward(model).enable()
    try:
        graph.cache["recorded"] = types.SimpleNamespace(pool_token = None, graph = None)
        owner._unsloth_cuda_graphs = (graph,)
        workflow = _pipe(len(calls))
        workflow.transformer = model
        ap.bind_pipe(workflow)
        if via_hook:
            with patch.object(
                ap, "_serve", side_effect = ap._Unsupported("synthetic unsupported call")
            ):
                ap._pre_hook(model, (), {})
        else:
            assert ap.uninstall(model, reason = "test")
        assert not ap.installed(model)
        assert workflow.transformer.forward is graph
        assert not graph.cache
        gc.collect()
        assert all(r() is None for r in refs)
    finally:
        graph.free()


def test_standalone_install_keeps_no_buffers_after_uninstall():
    """Without a pipe nothing graphs the model, so uninstall frees layouts at once."""
    import gc

    model = _flux()
    calls = _flux_calls(torch.float32)
    for _cycle in range(2):
        assert ap.install(model, requested = ap.MODE_ON)
        _run(model, calls)
        refs = _layout_refs(model)
        assert ap.uninstall(model)
        gc.collect()
        assert all(r() is None for r in refs)


def test_a_graph_that_failed_to_reset_keeps_the_buffers_it_reads():
    import gc

    model = _flux()
    calls = _flux_calls(torch.float32)
    pipe = _pipe(len(calls))
    assert ap.install(model, pipe, requested = ap.MODE_ON)
    _run(model, calls)
    refs = _layout_refs(model)

    class _Stuck:
        cache = {"recorded": object()}

        def reset(self):
            raise RuntimeError("reset failed")

    pipe._unsloth_cuda_graphs = (_Stuck(),)
    assert ap.uninstall(model)
    gc.collect()
    assert all(r() is not None for r in refs)
    pipe._unsloth_cuda_graphs = ()
    gc.collect()
    assert all(r() is None for r in refs)


def _bnb(model, match, kind):
    bnb = pytest.importorskip("bitsandbytes")
    if not hasattr(getattr(bnb, "nn", None), "Params4bit"):
        pytest.skip("bitsandbytes is stubbed here")
    dtype = next(model.parameters()).dtype
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not (isinstance(child, torch.nn.Linear) and match(full)):
                continue
            shape = (child.in_features, child.out_features, child.bias is not None)
            weight = child.weight.detach().clone()
            if kind == "nf4":
                lin = bnb.nn.Linear4bit(*shape, compute_dtype = dtype, quant_type = "nf4")
                # Like diffusers' loader (no module): bitsandbytes cannot recover a lost quant_state.
                lin.weight = bnb.nn.Params4bit(weight, quant_type = "nf4")
            else:
                lin = bnb.nn.Linear8bitLt(*shape, has_fp16_weights = False)
                lin.weight = bnb.nn.Int8Params(weight, requires_grad = False)
            if child.bias is not None:
                lin.bias = torch.nn.Parameter(child.bias.detach(), requires_grad = False)
            setattr(mod, cname, lin.to(BNB_DEVICE))
    return model.requires_grad_(False).to(BNB_DEVICE)


BNB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODULATION = ("_mod.", "norm1.linear", "norm1_context.linear", "norm.linear")


def _bnb_case(family, parts, kind):
    match = lambda n: any(p in n for p in parts)  # noqa: E731
    if family == "flux":
        model, calls = _flux().to(torch.bfloat16), _flux_calls(torch.bfloat16)
    else:
        model, calls = _qwen().to(torch.bfloat16), _qwen_calls(torch.bfloat16)
    calls = [
        {k: v.to(BNB_DEVICE) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
        for kw in calls
    ]
    return _bnb(model, match, kind), calls


@pytest.mark.parametrize("family", ["flux", "qwen"])
@pytest.mark.parametrize(
    "parts", [_MODULATION, ("time_text_embed",)], ids = ["modulation", "embedder"]
)
def test_bnb_4bit_layers_keep_their_quant_state(family, parts):
    """Issue 24790: per-request copies of NF4 layers must keep quant_state."""
    model, calls = _bnb_case(family, parts, "nf4")
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), offloaded = True)
    st = model.__dict__[ap.STATE_ATTR]
    if parts is _MODULATION:
        assert any(type(s._unsloth_orig).__name__ == "Linear4bit" for s in st.stand_ins)
    st._embedder = lambda _model, device: (ap._device_clone(st.tte_host, device),) * 2
    for _ in range(2):
        assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    assert ap.uninstall(model, device = torch.device(BNB_DEVICE))
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_bnb_4bit_clone_leaves_the_host_state_in_place():
    model, _calls = _bnb_case("qwen", _MODULATION, "nf4")
    lin = model.transformer_blocks[0].img_mod[1].to("cpu")
    state = lin.weight.quant_state
    clone = ap._device_clone(lin, torch.device("cuda"))
    moved = clone.weight.quant_state
    assert {t.device.type for t in (moved.absmax, moved.code, moved.state2.absmax)} == {"cuda"}
    assert lin.weight.quant_state is state
    assert {t.device.type for t in (state.absmax, state.code, state.state2.absmax)} == {"cpu"}


@pytest.mark.parametrize("family", ["flux", "qwen"])
def test_bnb_int8_modulation_layers_stay_live(family):
    model, calls = _bnb_case(family, _MODULATION, "int8")
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), offloaded = True)
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    stands = model.__dict__[ap.STATE_ATTR].stand_ins
    assert [type(s._unsloth_orig).__name__ for s in stands] == ["Linear"]


def test_bnb_int8_time_embedder_falls_back_when_off_the_card():
    model, calls = _bnb_case("qwen", ("time_text_embed",), "int8")
    ref = _run(model, calls)
    assert ap.install(model, _pipe(len(calls)), offloaded = True)
    st = model.__dict__[ap.STATE_ATTR]

    def off_card(_model, _device):
        assert st.tte_host is None
        raise ap._Unsupported("the time embedder is not on the call's device")

    st._embedder = off_card
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model, calls)))
    assert not ap.installed(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("family", ["flux", "qwen"])
@pytest.mark.parametrize("kind", ["nf4", "int8"])
def test_bnb_whole_model_offload_matches_stock(family, kind):
    accelerate = pytest.importorskip("accelerate")

    def render(precompute):
        model, calls = _bnb_case(family, (*_MODULATION, "time_text_embed"), kind)
        if precompute:
            assert ap.install(model, _pipe(len(calls)), offloaded = True)
        model, hook = accelerate.cpu_offload_with_hook(model, "cuda")
        out = []
        for _ in range(2):
            hook.offload()
            assert next(model.time_text_embed.parameters()).device.type == "cpu"
            out += _run(model, calls)
        return model, out

    _stock, ref = render(False)
    model, out = render(True)
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
    assert ap.installed(model) is (kind == "nf4")
