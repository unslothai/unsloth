# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
diffusers = pytest.importorskip("diffusers")
WanPipeline, WanTransformer3DModel = diffusers.WanPipeline, diffusers.WanTransformer3DModel
UniPC = diffusers.UniPCMultistepScheduler

from core.inference import diffusion_device as dd  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_small_host as sh  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference.video_families import _FAMILIES  # noqa: E402

MIB = 1 << 20
WAN5B = next(f for f in _FAMILIES if f.name == "wan2.2-ti2v-5b")


def _host(
    monkeypatch,
    total = 65536,
    free = 40000,
    commit = None,
):
    monkeypatch.setattr(sh, "host_ram_mib", lambda keep_mib = 0: (total, free))
    monkeypatch.setattr(sh, "host_commit_mib", lambda: commit)


@pytest.fixture
def two_cards(monkeypatch):
    # A render thread of an earlier test may have left new threads another count, and AMD CPUs then round differently
    torch.set_num_threads(torch.get_num_threads())
    monkeypatch.setattr(mg, "_free_total_mib", lambda o: (16080, 16380))
    monkeypatch.setattr(mg, "_capability", lambda o: (8, 9))
    monkeypatch.setattr(mg, "_smi_util_pct", lambda o: 0.0)
    monkeypatch.setattr(mg, "_util_pct", lambda o: 0.0)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(mg, "_NAMES", {0: "RTX 4060 Ti", 1: "RTX 4060 Ti"})
    monkeypatch.setattr(mg, "install_compile_recorder", lambda: False)
    monkeypatch.setattr(mg, "_gemm_tflops", lambda o, d: 20.0)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda *a, **k: (11.0, 11.0))
    monkeypatch.setattr(dd, "placed_cuda_ordinal", lambda target: 0)
    _host(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda o = 0: "RTX 4060 Ti")
    with mg.selection_scope(mg.make_selection(0, [0, 1], automatic = True)):
        yield


class _BufferLinear(torch.nn.Module):
    """Weights in buffers, as Studio's own INT8 layers keep them."""

    def __init__(self, linear):
        super().__init__()
        self.register_buffer("weight_q", linear.weight.detach().clone())
        self.register_buffer("bias_q", linear.bias.detach().clone())

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight_q, self.bias_q)


def _wan():
    torch.manual_seed(0)
    dit = WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 12,
        in_channels = 4,
        out_channels = 4,
        text_dim = 16,
        freq_dim = 32,
        ffn_dim = 32,
        num_layers = 2,
        rope_max_seq_len = 32,
    ).eval()
    for block in dit.blocks:
        block.ffn.net[2] = _BufferLinear(block.ffn.net[2])
    return WanPipeline(
        tokenizer = None,
        text_encoder = None,
        vae = None,
        scheduler = UniPC(prediction_type = "flow_prediction", use_flow_sigmas = True),
        transformer = dit,
        expand_timesteps = True,
    )


def _plan(pipe, monkeypatch):
    dit, te, vae = 4773, 6390, 2671
    monkeypatch.setattr(
        dm,
        "_loaded_component_mib",
        lambda p: {
            "transformer": (dit, "dit"),
            "text_encoder": (te, "text_encoder"),
            "vae": (vae, "other"),
        },
    )
    width, height = WAN5B.resolution_presets[0]
    runtime = dm.estimate_video_runtime_mib(
        width = width, height = height, num_frames = WAN5B.default_num_frames
    )
    target = types.SimpleNamespace(
        supports_model_cpu_offload = True,
        device = "cuda",
        torch_device = "cuda:0",
        backend = "cuda",
        dtype = torch.bfloat16,
        is_cuda_torch_device = True,
    )
    plan = V._video_prefer_whole_module(
        dm.plan_diffusion_memory(
            target = target,
            device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 16080, 16380),
            model_dense_mib = dit + te + vae,
            runtime_headroom_mib = runtime,
            companion_dense_mib = te + vae,
            text_encoder_dense_mib = te,
        ),
        denoiser_mib = dit,
        text_encoder_mib = te,
        vae_mib = vae,
        runtime_mib = runtime,
    )
    assert plan.offload_policy == "model"
    V._note_video_default_request(WAN5B, pipe)
    return V._video_refine_for_multigpu(WAN5B, pipe, plan)


def _on_cpu(monkeypatch):
    class Router(mg.CfgParallelRouter):
        def __init__(self, module, *, primary, secondary, **kw):
            assert (str(primary), str(secondary)) == ("cuda:0", "cuda:1")
            super().__init__(module, primary = "cpu", secondary = "cpu", **kw)

        def _secondary_free_total_mib(self):
            return 16080, 16380

    monkeypatch.setattr(mg, "CfgParallelRouter", Router)
    monkeypatch.setattr(mg, "_execution_device", lambda module: torch.device("cuda:0"))


def _place(pipe, monkeypatch):
    from accelerate import hooks

    init = hooks.CpuOffload.__init__

    def on_plain_cpu(
        self,
        execution_device = None,
        prev_module_hook = None,
    ):
        # "cpu:0" never equals a CPU tensor's device, so the hook would copy the inputs of every call; a card's does
        init(self, torch.device("cpu"), prev_module_hook)

    monkeypatch.setattr(hooks.CpuOffload, "__init__", on_plain_cpu)
    pipe.enable_model_cpu_offload(device = "cpu")
    dm.keep_cpu_weights_on_offload(pipe)


def _clip(pipe, seed = 0):
    embeds = torch.randn(1, 6, 16, generator = torch.Generator().manual_seed(1))
    negative = torch.randn(1, 6, 16, generator = torch.Generator().manual_seed(2))
    return pipe(
        prompt_embeds = embeds,
        negative_prompt_embeds = negative,
        height = 32,
        width = 32,
        num_frames = 5,
        num_inference_steps = 5,
        guidance_scale = 5.0,
        generator = torch.Generator().manual_seed(seed),
        output_type = "latent",
    ).frames


def test_a_default_wan_5b_load_on_two_16_gb_cards_uses_the_second_one(two_cards, monkeypatch):
    pipe = _wan()
    plan = _plan(pipe, monkeypatch)
    decision = mg.placement_decision(pipe)
    assert decision.chosen == "cfg_replica", decision
    assert plan.offload_policy == "model"


def test_kill_switch_keeps_one_card(two_cards, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CFG_REPLICA_PAGED", "0")
    pipe = _wan()
    _plan(pipe, monkeypatch)
    assert mg.placement_decision(pipe).chosen != "cfg_replica"
    _on_cpu(monkeypatch)
    _place(pipe, monkeypatch)
    assert "offloaded (model)" in mg.install_cfg_parallel(pipe, offload_policy = "model")


DIT = 4773
KEEP = 3276


@pytest.mark.parametrize(
    "free, commit, used",
    [
        (DIT + KEEP, None, True),
        (DIT + KEEP - 1, None, False),
        # Windows: the denoiser in RAM and its copy on the second card both count
        (DIT + KEEP, 2 * DIT + KEEP, True),
        (DIT + KEEP, 2 * DIT + KEEP - 1, False),
        (DIT + KEEP - 1, 99999, False),
        (None, None, False),
    ],
)
def test_a_pc_without_the_ram_keeps_the_plan_it_had(two_cards, monkeypatch, free, commit, used):
    def placed():
        pipe = _wan()
        plan = _plan(pipe, monkeypatch)
        return plan, mg.placement_decision(pipe)

    _host(monkeypatch, 32768, free, commit)
    plan, decision = placed()
    assert (decision.chosen == "cfg_replica") is used
    monkeypatch.setenv(mg.PAGED_REPLICA_ENV, "0")
    before, decided_before = placed()
    assert decided_before.chosen != "cfg_replica"
    if not used:
        assert (plan, decision.chosen) == (before, decided_before.chosen)
        assert any("host RAM" in c.reason for c in decision.rejected if c.kind == "cfg_replica")


def test_weights_still_in_the_checkpoint_file_count(two_cards, monkeypatch):
    from core.inference import video_load_host_ram
    _host(monkeypatch, 32768, DIT + KEEP + 7000)
    for mapped, used in ((7000, True), (7001, False)):
        monkeypatch.setattr(video_load_host_ram, "mapped_host_mib", lambda parts, n = mapped: n)
        pipe = _wan()
        _plan(pipe, monkeypatch)
        assert (mg.placement_decision(pipe).chosen == "cfg_replica") is used


def test_clips_equal_one_card_and_the_replica_survives_the_rehooking(two_cards, monkeypatch):
    alone = _wan()
    _place(alone, monkeypatch)
    want = [_clip(alone, seed) for seed in (0, 1, 2)]

    pipe = _wan()
    _plan(pipe, monkeypatch)
    _place(pipe, monkeypatch)
    _on_cpu(monkeypatch)
    assert mg.install_cfg_parallel(pipe, offload_policy = "model") is None
    router = mg._CFG_ROUTERS[pipe]
    built = []
    make = router.replica_factory
    router.replica_factory = lambda: built.append(make()) or built[-1]
    for seed in (0, 1, 2):
        assert torch.equal(_clip(pipe, seed), want[seed])
        mg.end_cfg_render(pipe)
        assert pipe.transformer._hf_hook is not None
    assert router.describe()["disabled_reason"] is None
    # five steps a clip: the first shows that the render is guided, the other four run on both cards
    assert router.stats["steps_parallel"] == 3 * 4
    assert len(built) == 1 and router.stats["replica_rebuilds"] == 0
    for sub in built[0].modules():
        assert not {"_hf_hook", "_old_forward", "_unsloth_offload_keep_cpu"} & set(sub.__dict__)

    mg.uninstall_cfg_parallel(pipe)
    assert mg._paged_call(pipe.transformer) is None
    assert torch.equal(_clip(pipe, 0), want[0])


@pytest.mark.parametrize("where", ["replica", "primary", "build"])
def test_an_out_of_memory_in_a_clip_leaves_later_clips_right(two_cards, monkeypatch, where):
    alone = _wan()
    _place(alone, monkeypatch)
    want = _clip(alone)
    pipe = _wan()
    _plan(pipe, monkeypatch)
    _place(pipe, monkeypatch)
    _on_cpu(monkeypatch)
    assert mg.install_cfg_parallel(pipe, offload_policy = "model") is None
    router = mg._CFG_ROUTERS[pipe]
    if where != "build":
        assert torch.equal(_clip(pipe), want)
        mg.end_cfg_render(pipe)
    owner, name = {
        "replica": (router.replica, "forward"),
        "primary": (router, "orig_forward"),
        "build": (router, "replica_factory"),
    }[where]
    real, failed = getattr(owner, name), []

    def full_once(*args, **kwargs):
        if not failed:
            failed.append(True)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kwargs)

    setattr(owner, name, full_once)
    if where == "primary":  # no other card can take that branch: the clip fails, as on one card
        with pytest.raises(torch.cuda.OutOfMemoryError):
            _clip(pipe)
        dm.offload_after_failed_render(pipe, "model")
    else:
        assert torch.equal(_clip(pipe), want)
    mg.end_cfg_render(pipe)
    assert failed
    assert (router.disabled_reason is None) is (where == "primary")
    assert torch.equal(_clip(pipe), want)


def test_an_image_load_under_whole_module_offload_is_unchanged(two_cards, monkeypatch):
    pipe = _wan()
    _place(pipe, monkeypatch)
    _on_cpu(monkeypatch)
    assert "offloaded (model)" in mg.install_cfg_parallel(pipe, offload_policy = "model")


def test_two_experts_keep_their_placement(two_cards, monkeypatch):
    pipe = _wan()
    pipe.transformer_2 = _wan().transformer
    _plan(pipe, monkeypatch)
    assert mg.placement_decision(pipe).chosen != "cfg_replica"


def test_new_buffer_objects_after_an_offload_round_trip_do_not_rebuild_the_replica():
    from accelerate import hooks

    class Layer(_BufferLinear):
        def to(self, device):
            for name, buffer in list(self._buffers.items()):
                self._buffers[name] = buffer.to(device)
            return self

    layer = Layer(torch.nn.Linear(8, 8))
    layer.register_parameter("scale", torch.nn.Parameter(torch.ones(1)))
    pipe = types.SimpleNamespace(components = {"transformer": layer})
    hook = hooks.CpuOffload(execution_device = "meta")
    hooks.add_hook_to_module(layer, hook)
    dm._wrap_cpu_offload_hooks(pipe, hooks.CpuOffload)
    layer._old_forward = mg._PagedCall(layer._old_forward)
    seen, objects = [], []
    with torch.no_grad():
        for _ in range(3):
            hook.pre_forward(layer)
            assert layer.weight_q.device.type == "meta"
            objects.append(layer.weight_q)
            seen.append(mg.weights_fingerprint(layer))
            hook.init_hook(layer)
        assert objects[0] is not objects[1]
        assert len(set(seen)) == 1
        hook.pre_forward(layer)
        layer.weight_q.add_(1)
        assert mg.weights_fingerprint(layer) != seen[0]


def test_graphs_are_not_armed_where_the_router_sits(two_cards, monkeypatch):
    from core.inference import diffusion_cuda_graph
    from core.inference.diffusion_speed import arm_graphs_after_placement

    pipe = _wan()
    _plan(pipe, monkeypatch)
    _place(pipe, monkeypatch)
    monkeypatch.setattr(
        diffusion_cuda_graph, "arm_after_placement", lambda *a, **k: pytest.fail("graph armed")
    )
    pipe._unsloth_cuda_graph_after_placement = True
    assert arm_graphs_after_placement(pipe, {"cuda_graph": True})["cuda_graph"] is False
    assert "second card" in pipe._unsloth_cuda_graph_reason
