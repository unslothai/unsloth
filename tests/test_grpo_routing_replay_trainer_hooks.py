# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import contextlib
import os
import pathlib
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
try:
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter  # noqa: F401
except Exception:
    pytest.skip("needs transformers >= 5 router modules", allow_module_level = True)
rr = pytest.importorskip("unsloth_zoo.routing_replay")

RL_PY = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl.py"
LAYERS, EXPERTS, TOP_K, PAD = 2, 8, 2, 0


def _post_init_code():
    # The string rl.py appends to RLTrainer_post for grpo_trainer.
    for node in ast.walk(ast.parse(RL_PY.read_text(encoding = "utf-8"))):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "UNSLOTH_GRPO_ROUTING_REPLAY', '0') == '1' and hasattr(model, 'vllm_engine')"
            in node.value
        ):
            return node.value
    raise AssertionError("routing replay post-init code not found in rl.py")


def _run_post_init(
    model,
    trainer_model = None,
    evaluation_loop = None,
):
    trainer = SimpleNamespace(
        model = trainer_model if trainer_model is not None else model,
        processing_class = SimpleNamespace(pad_token_id = PAD),
        evaluation_loop = evaluation_loop or (lambda **kwargs: model.generate(**kwargs)),
    )
    exec(_post_init_code(), {"os": os, "self": trainer, "model": model})
    return trainer


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    torch._dynamo.reset()
    yield
    rr.reset_routing_replay()
    torch._dynamo.reset()


def _moe(seed = 0):
    torch.manual_seed(seed)
    config = Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = EXPERTS,
        num_experts_per_tok = TOP_K,
        norm_topk_prob = True,
        pad_token_id = PAD,
    )
    model = Qwen3MoeForCausalLM(config).float().eval()
    for layer in model.model.layers:
        layer.mlp.gate.weight.data.normal_(0, 0.5)
    model.vllm_engine = None
    return model


def _natural(model, ids):
    captured = {}
    handles = [
        layer.mlp.gate.register_forward_hook(
            lambda m, a, out, i = i: captured.__setitem__(i, out[2].clone())
        )
        for i, layer in enumerate(model.model.layers)
    ]
    with torch.no_grad():
        logits = model(input_ids = torch.tensor([ids])).logits
    for h in handles:
        h.remove()
    return logits, torch.stack([captured[i] for i in range(LAYERS)], dim = 1)


def test_cold_router_compiles_fullgraph(replay):
    model = _moe()
    _run_post_init(model)
    router = model.model.layers[0].mlp.gate
    assert router._forward_hooks, "routing replay hooks were not installed"
    x = torch.randn(5, 32, generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        natural = router.forward(x)[2]
    forced = (natural + 3) % EXPERTS
    rr._STATE.in_forward, rr._STATE.record = True, None
    rr._STATE.current = forced[:, None, :].expand(-1, LAYERS, -1).contiguous()
    try:
        compiled = torch.compile(router, backend = "eager", fullgraph = True)
        logits, weights, ids = compiled(x.requires_grad_(True))  # first call: no eager warm-up
        weights.square().sum().backward()
    finally:
        rr._STATE.in_forward, rr._STATE.current = False, None
    assert torch.equal(ids.long(), forced.long())
    chosen = logits.detach().float().gather(-1, forced.long())
    if torch.allclose(logits.detach().float().sum(-1), torch.ones(len(logits)), atol = 1e-4):
        expected = chosen / chosen.sum(
            -1, keepdim = True
        )  # Transformers 5.5 returns the softmax itself
    else:
        expected = torch.softmax(chosen, -1)
    torch.testing.assert_close(weights.detach().float(), expected, rtol = 1e-5, atol = 1e-6)
    assert x.grad is not None and bool(x.grad.abs().sum() > 0)


def test_peft_reference_scoring_routes_naturally(replay):
    peft = pytest.importorskip("peft")
    base = _moe()
    ids = [5, 6, 7, 30, 31, 32]
    natural_logits, natural_ids = _natural(base, ids)
    model = peft.get_peft_model(base, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model.vllm_engine = None
    _run_post_init(model)
    routers = [layer.mlp.gate for layer in model.base_model.model.model.layers]
    hooks_before = [(dict(r._forward_hooks), dict(r._forward_pre_hooks)) for r in routers]
    assert all(h for h, _ in hooks_before)

    forced = ((natural_ids + 3) % EXPERTS).numpy().astype(np.int16)
    rr.record_routed_experts(
        [
            SimpleNamespace(
                prompt_token_ids = ids[:3],
                outputs = [SimpleNamespace(token_ids = ids[3:], routed_experts = forced[:-1])],
            )
        ],
        pad_token_id = PAD,
    )

    with torch.no_grad():
        policy = model(input_ids = torch.tensor([ids])).logits
        # LoRA B starts at zero: any difference from the base comes from the replayed routes.
        assert not torch.allclose(policy, natural_logits, atol = 1e-4)
        with model.disable_adapter():
            reference = model(input_ids = torch.tensor([ids])).logits
            assert all(not r._forward_hooks for r in routers)
        torch.testing.assert_close(reference, natural_logits, rtol = 1e-5, atol = 1e-6)
        again = model(input_ids = torch.tensor([ids])).logits
    torch.testing.assert_close(again, policy, rtol = 1e-5, atol = 1e-6)
    assert [(dict(r._forward_hooks), dict(r._forward_pre_hooks)) for r in routers] == hooks_before


def test_no_replay_installs_nothing(monkeypatch):
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_ROUTING_REPLAY_R2", raising = False)
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(_moe(), peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model.vllm_engine = None
    disable_adapter = model.disable_adapter
    _run_post_init(model)
    assert model.disable_adapter == disable_adapter
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_reference_pass_restores_hook_order_with_prepended_hooks(replay):
    # prepend=True hooks have newer ids but run first; hook table order must be restored.
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(_moe(), peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model.vllm_engine = None
    _run_post_init(model)
    decoder = model.base_model.model.model
    router = decoder.layers[0].mlp.gate
    calls = []
    router.register_forward_hook(lambda m, a, out: calls.append("prepended"), prepend = True)
    router.register_forward_hook(lambda m, a, out: calls.append("appended"))
    decoder.register_forward_pre_hook(lambda m, a, k: None, prepend = True, with_kwargs = True)
    decoder.layers[0].register_forward_pre_hook(lambda m, a: None, prepend = True)
    tables = (
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
    )

    def orders():
        return [[list(getattr(m, t, {}).items()) for t in tables] for m in model.modules()]

    before = orders()
    ids = torch.tensor([[5, 6, 7, 30]])
    with torch.no_grad():
        with model.disable_adapter():
            model(input_ids = ids)
        assert orders() == before
        calls.clear()
        model(input_ids = ids)
    assert calls == ["prepended", "appended"]


def _bias_router_model(model_type):
    from transformers import AutoConfig, AutoModelForCausalLM

    extra = {
        "minimax_m2": dict(num_local_experts = EXPERTS),
        "hy_v3": dict(num_local_experts = EXPERTS, router_scaling_factor = 2.0),
        "lfm2_moe": dict(
            num_experts = EXPERTS,
            use_expert_bias = True,
            num_dense_layers = 0,
            layer_types = ["full_attention"] * LAYERS,
        ),
        "deepseek_v3": dict(
            n_routed_experts = EXPERTS,
            n_shared_experts = 1,
            first_k_dense_replace = 0,
            n_group = 2,
            topk_group = 1,
            norm_topk_prob = True,
            routed_scaling_factor = 2.5,
            kv_lora_rank = 16,
            q_lora_rank = None,
            qk_rope_head_dim = 8,
            qk_nope_head_dim = 8,
            v_head_dim = 8,
            num_key_value_heads = 4,  # multi-head latent attention: one key / value head per query head
        ),
    }[model_type]
    kwargs = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts_per_tok = TOP_K,
        pad_token_id = PAD,
    )
    kwargs.update(extra)
    try:
        config = AutoConfig.for_model(model_type, **kwargs)
    except Exception as error:
        pytest.skip(f"this transformers has no {model_type}: {type(error).__name__}")
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).float().eval()
    model.vllm_engine = None
    return model


def _zoo_has_sigmoid_formulas():
    return "sigmoid_renorm" in getattr(rr, "_formulas", dict)()


def _record_other_experts(ids, layers):
    forced = np.full((len(ids) - 1, layers, TOP_K), 0, dtype = np.int16)
    forced[..., 1] = 1
    rr.record_routed_experts(
        [
            SimpleNamespace(
                prompt_token_ids = ids[:3],
                outputs = [SimpleNamespace(token_ids = ids[3:], routed_experts = forced)],
            )
        ],
        pad_token_id = PAD,
    )


@pytest.mark.parametrize("model_type", ["minimax_m2", "hy_v3", "lfm2_moe", "deepseek_v3"])
def test_sigmoid_correction_bias_routers(replay, model_type):
    # These routers pick experts by biased sigmoid scores; a zoo without those formulas only warns.
    model = _bias_router_model(model_type)
    routers = [m for m in model.modules() if type(m).__name__.lower().endswith("topkrouter")]
    if not routers:
        pytest.skip(
            f"{model_type} has no top-k router module in this transformers (gate inside the MoE block)"
        )
    for router in routers:
        router.weight.data.normal_(0, 0.5)
    ids = [5, 6, 7, 30, 31, 32]
    returned = []
    handle = routers[0].register_forward_hook(lambda module, args, out: returned.append(out))
    with torch.no_grad():
        natural = model(input_ids = torch.tensor([ids])).logits
    handle.remove()
    if not isinstance(returned[0], tuple):
        pytest.skip(f"the {model_type} router of this transformers returns no experts")
    name = type(routers[0]).__name__
    if not _zoo_has_sigmoid_formulas():
        with pytest.warns(
            UserWarning,
            match = rf"routing replay is off for {len(routers)} router.*{name} \(routing replay has no weight formula",
        ):
            _run_post_init(model)
        assert all(not r._forward_hooks for r in routers)
        _record_other_experts(ids, model.config.num_hidden_layers)
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids = torch.tensor([ids])).logits, natural)
        return
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message = r".*routing replay is off.*")
        _run_post_init(model)
    assert all(r._forward_hooks for r in routers)
    assert all(str(r._unsloth_replay_formula).startswith("sigmoid") for r in routers)
    _record_other_experts(ids, model.config.num_hidden_layers)
    with torch.no_grad():
        forced = model(input_ids = torch.tensor([ids])).logits
    assert not torch.allclose(forced, natural)
    assert rr.routing_replay_stats()["router_calls_replayed"] >= len(routers)


def test_formula_that_only_fits_the_priming_input_is_rejected(replay):
    # Tiny priming logits give weights ~1 / k, so softmax_renorm fits there but not on spread logits.
    import torch.nn.functional as F

    model = _moe()
    original = type(model.model.layers[0].mlp.gate)

    class SigmoidTopKRouter(original):
        def forward(self, hidden_states):
            hidden_states = hidden_states.reshape(-1, self.hidden_dim)
            logits = F.linear(hidden_states, self.weight)
            weights, ids = logits.float().sigmoid().topk(self.top_k, dim = -1)
            return logits, (weights / weights.sum(-1, keepdim = True)).to(logits.dtype), ids

    gate = model.model.layers[0].mlp.gate
    gate.__class__ = SigmoidTopKRouter
    gate.weight.data.normal_(0, 1e-4)
    with pytest.warns(
        UserWarning,
        match = r"SigmoidTopKRouter \(the softmax_renorm weight formula does not reproduce",
    ):
        _run_post_init(model)
    assert not gate._forward_hooks
    assert model.model.layers[1].mlp.gate._forward_hooks


def test_router_that_cannot_be_primed_loses_its_hook_with_a_warning(replay):
    model = _moe()
    original = type(model.model.layers[0].mlp.gate)

    class OddTopKRouter(original):
        # The parent block holds no routing_temperature, so priming cannot build the call.
        def forward(self, hidden_states, routing_temperature):
            return super().forward(hidden_states / routing_temperature)

    model.model.layers[0].mlp.gate.__class__ = OddTopKRouter
    with pytest.warns(UserWarning, match = r"routing replay is off for 1 router.*OddTopKRouter"):
        _run_post_init(model)
    assert not model.model.layers[0].mlp.gate._forward_hooks
    assert model.model.layers[1].mlp.gate._forward_hooks
    assert getattr(model.model.layers[1].mlp.gate, "_unsloth_replay_formula", None) is not None


def _use_adapter(model, adapter_name):
    try:
        from trl.trainer.utils import use_adapter
    except Exception:
        use_adapter = None
    if use_adapter is not None:
        return use_adapter(model, adapter_name)
    import contextlib

    @contextlib.contextmanager
    def fallback():
        previous = model.active_adapter
        model.set_adapter(adapter_name)
        try:
            yield
        finally:
            model.set_adapter(previous)

    return fallback()


def test_named_reference_adapter_routes_naturally(replay):
    peft = pytest.importorskip("peft")
    base = _moe()
    ids = [5, 6, 7, 30, 31, 32]
    natural_logits, natural_ids = _natural(base, ids)
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"])
    model = peft.get_peft_model(base, config)
    model.add_adapter("ref", config)
    for name, param in model.named_parameters():
        if ".default." in name:
            model.get_parameter(name.replace(".default.", ".ref.")).data.copy_(param.data)
    model.set_adapter("default")
    model.vllm_engine = None
    _run_post_init(model)
    decoder = model.base_model.model.model
    routers = [layer.mlp.gate for layer in decoder.layers]
    tables = lambda: [
        (dict(m._forward_hooks), dict(m._forward_pre_hooks), dict(m._forward_pre_hooks_with_kwargs))
        for m in [decoder, *decoder.layers, *routers]
    ]
    hooks_before = tables()
    assert all(r._forward_hooks for r in routers)

    forced = ((natural_ids + 3) % EXPERTS).numpy().astype(np.int16)
    rr.record_routed_experts(
        [
            SimpleNamespace(
                prompt_token_ids = ids[:3],
                outputs = [SimpleNamespace(token_ids = ids[3:], routed_experts = forced[:-1])],
            )
        ],
        pad_token_id = PAD,
    )
    x = torch.tensor([ids])
    with torch.no_grad():
        policy = model(input_ids = x).logits
        assert not torch.allclose(policy, natural_logits, atol = 1e-4)
        model.set_adapter("default")
        torch.testing.assert_close(model(input_ids = x).logits, policy, rtol = 0, atol = 0)
        with _use_adapter(model, "ref"):
            reference = model(input_ids = x).logits
            assert all(not r._forward_hooks for r in routers)
            with model.disable_adapter():
                disabled = model(input_ids = x).logits
            assert all(not r._forward_hooks for r in routers)
        # "ref" is a copy of "default" (LoRA B at zero): its own routing is the natural one.
        torch.testing.assert_close(reference, natural_logits, rtol = 1e-5, atol = 1e-6)
        torch.testing.assert_close(disabled, natural_logits, rtol = 1e-5, atol = 1e-6)
        again = model(input_ids = x).logits
    torch.testing.assert_close(again, policy, rtol = 0, atol = 0)
    assert tables() == hooks_before


@pytest.mark.parametrize("fails", [False, True])
def test_evaluation_keeps_the_vllm_rollout_routes(replay, fails):
    model = _moe()
    ids = [5, 6, 7, 8, 9, 10]
    forced = (_natural(model, ids)[1] + 3) % EXPERTS

    def generate(tokens):
        completion = SimpleNamespace(token_ids = tokens[2:], routed_experts = forced[:-1].numpy())
        return [SimpleNamespace(prompt_token_ids = tokens[:2], outputs = [completion])]

    model.vllm_engine = SimpleNamespace(generate = generate)
    replayed = lambda: rr.routing_replay_stats()["replayed_tokens"]

    def step(tokens):
        before = replayed()
        with torch.no_grad():
            model(input_ids = torch.tensor([tokens]))
        return replayed() - before

    def evaluation_loop():
        for batch in range(3):  # the zoo keeps two rollouts
            tokens = [20 + batch] + ids[1:]
            model.vllm_engine.generate(tokens)
            assert step(tokens) > 0
        if fails:
            raise RuntimeError("evaluation failed")

    trainer = _run_post_init(model, evaluation_loop = evaluation_loop)
    model.vllm_engine.generate(ids)
    first = step(ids)
    assert first > 0
    with pytest.raises(RuntimeError) if fails else contextlib.nullcontext():
        trainer.evaluation_loop()
    assert step(ids) == first


@pytest.mark.parametrize("evaluate", [False, True])
def test_old_policy_replay_installs_without_vllm(monkeypatch, evaluate):
    if not hasattr(rr, "old_policy_replay_requested"):
        pytest.skip("needs an unsloth_zoo with R2 routing replay")
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_GRPO_ROUTING_REPLAY_R2", "1")
    rr.reset_routing_replay()
    model = _moe()
    del model.vllm_engine
    trainer = _run_post_init(model)
    routers = [layer.mlp.gate for layer in model.model.layers]
    assert all(r._forward_hooks for r in routers), "R2 hooks were not installed"
    seen = {}
    for i, r in enumerate(routers):
        r.register_forward_hook(
            lambda m, a, out, i = i: seen.__setitem__(i, out[2].sort(-1).values.clone())
        )
    ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    with torch.no_grad():
        # HF generate (KV cache) marks the rollout; the pi_old forward after it records.
        model.generate(input_ids = ids[:, :2], max_new_tokens = 2, do_sample = False, pad_token_id = PAD)
        model(input_ids = ids, attention_mask = torch.ones_like(ids))
    old = dict(seen)
    if evaluate:
        trainer.evaluation_loop(
            input_ids = ids[:, -2:], max_new_tokens = 2, do_sample = False, pad_token_id = PAD
        )
    with torch.no_grad():
        for r in routers:
            r.weight.add_(
                torch.randn(r.weight.shape, generator = torch.Generator().manual_seed(3)) * 0.5
            )
    model(input_ids = ids, attention_mask = torch.ones_like(ids))
    assert all(torch.equal(seen[i], old[i]) for i in old)
    assert rr.routing_replay_stats()["r2_replayed_tokens"] == ids.numel()
    rr.reset_routing_replay()


def test_old_policy_replay_skips_peft_reference_forwards(monkeypatch):
    # R2 must record the policy's first forward, not a PEFT reference forward's routes.
    if not hasattr(rr, "old_policy_replay_requested"):
        pytest.skip("needs an unsloth_zoo with R2 routing replay")
    peft = pytest.importorskip("peft")
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_GRPO_ROUTING_REPLAY_R2", "1")
    rr.reset_routing_replay()
    model = peft.get_peft_model(_moe(), peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 2.0)  # an adapter that moves the routes away from the base's
    del model.get_base_model().vllm_engine
    _run_post_init(model)
    routers = [layer.mlp.gate for layer in model.base_model.model.model.layers]
    seen = {}
    for i, r in enumerate(routers):
        r.register_forward_hook(
            lambda m, a, out, i = i: seen.__setitem__(i, out[2].sort(-1).values.clone())
        )
    ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        model.generate(input_ids = ids[:, :2], max_new_tokens = 2, do_sample = False, pad_token_id = PAD)
        with model.disable_adapter():
            model(input_ids = ids, attention_mask = mask)
        reference = dict(seen)
        model(input_ids = ids, attention_mask = mask)
    policy = dict(seen)
    assert any(
        not torch.equal(reference[i], policy[i]) for i in policy
    ), "adapter does not move routes"
    with torch.no_grad():
        for r in routers:
            r.weight.add_(
                torch.randn(r.weight.shape, generator = torch.Generator().manual_seed(3)) * 0.5
            )
    model(input_ids = ids, attention_mask = mask)
    assert all(torch.equal(seen[i], policy[i]) for i in policy)
    rr.reset_routing_replay()


def test_fsdp2_sharded_router_is_primed_on_gathered_weights(replay):
    dist = pytest.importorskip("torch.distributed")
    tensor_api = pytest.importorskip("torch.distributed.tensor")
    from torch.distributed.device_mesh import init_device_mesh

    created = not dist.is_initialized()
    if created:
        from tests._rendezvous_port import free_port
        dist.init_process_group(
            "gloo", init_method = f"tcp://127.0.0.1:{free_port()}", rank = 0, world_size = 1
        )
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = _moe()
        shards = []
        for layer in model.model.layers:
            gate = layer.mlp.gate
            shard = tensor_api.distribute_tensor(gate.weight.detach(), mesh, [tensor_api.Shard(0)])
            gate.weight = torch.nn.Parameter(shard)
            shards.append(gate.weight)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _run_post_init(model)
        for layer, shard in zip(model.model.layers, shards):
            gate = layer.mlp.gate
            assert gate._forward_hooks, "the sharded router lost its replay hook"
            assert getattr(gate, "_unsloth_replay_formula", None) not in (None, False)
            assert gate.weight is shard, "priming left the gathered weight in place of the shard"
    finally:
        if created:
            dist.destroy_process_group()
