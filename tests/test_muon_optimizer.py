# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import importlib.util
import multiprocessing
import os
import sys
import types

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(_ROOT, "unsloth", "optimizers")


if multiprocessing.current_process().name != "MainProcess":
    # A worker has no conftest: `import unsloth` would look for a GPU.
    for _name in ("unsloth", "unsloth.optimizers"):
        sys.modules.setdefault(_name, types.ModuleType(_name)).__path__ = [
            os.path.join(_ROOT, *_name.split("."))
        ]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _load("unsloth.optimizers.muon_under_test", "muon.py")
COEFFS = M.DEFAULT_NS_COEFFICIENTS
needs_torch_muon = pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason = "torch < 2.9 has no Muon"
)

_SHAPES = [(48, 24)] * 4 + [(24, 48)] * 3 + [(16, 40)] * 3 + [(40, 16)] * 2 + [(64, 32)]


def _params(
    dtype,
    shapes = _SHAPES,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter((torch.randn(s, generator = g) * 0.1).to(dtype)) for s in shapes]


def _set_grads(params, step):
    g = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator = g).to(p.dtype)


def _ns64(x, steps = 5):
    a, b, c = COEFFS
    y = x.double()
    tall = y.shape[0] > y.shape[1]
    y = y.T if tall else y
    y = y / y.norm().clamp(min = 1e-7)
    for _ in range(steps):
        A = y @ y.T
        y = a * y + (b * A + c * A @ A) @ y
    return y.T if tall else y


@needs_torch_muon
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batched", [True, False])
def test_matches_torch_muon_bitwise(dtype, batched):
    ref, ours = _params(dtype), _params(dtype)
    torch_opt = torch.optim.Muon(ref, lr = 0.02, weight_decay = 0.1, adjust_lr_fn = "match_rms_adamw")
    opt = M.UnslothMuon(
        [{"params": ours, "use_muon": True}],
        lr = 0.02,
        weight_decay = 0.1,
        batched = batched,
        ns_dtype = torch.bfloat16,
    )
    for step in range(3):
        _set_grads(ref, step)
        _set_grads(ours, step)
        torch_opt.step()
        opt.step()
    for a, b in zip(ref, ours):
        assert torch.equal(a, b)
        assert torch.equal(torch_opt.state[a]["momentum_buffer"], opt.state[b]["momentum_buffer"])


def test_newton_schulz_fp64_oracle():
    g = torch.Generator().manual_seed(7)
    X = (torch.randn(6, 72, 40, generator = g) * 1e-3).bfloat16()
    batched = M.zeropower_via_newtonschulz(X, COEFFS, 5, 1e-7)
    fp32 = M.zeropower_via_newtonschulz(X, COEFFS, 5, 1e-7, dtype = torch.float32)
    fp16 = M.zeropower_via_newtonschulz(X * 1e-4, COEFFS, 5, 1e-7, dtype = torch.float16)
    for i in range(X.shape[0]):
        ref = _ns64(X[i])
        single = M.zeropower_via_newtonschulz(X[i], COEFFS, 5, 1e-7)
        err = lambda out: ((out.double() - ref).norm() / ref.norm()).item()
        assert err(single) < 0.05
        assert err(batched[i]) <= err(single) * 1.05 + 1e-6
        assert err(fp32[i]) < 1e-5
        assert err(fp16[i]) < err(single) / 3


def _muon_step64(
    p,
    g,
    buf,
    lr,
    wd,
    momentum = 0.95,
    steps = 5,
):
    buf.lerp_(g, 1 - momentum)
    update = g.lerp(buf, momentum)
    p.mul_(1 - lr * wd)
    p.add_(_ns64(update, steps), alpha = -lr * 0.2 * max(p.shape) ** 0.5)


def test_full_step_matches_fp64_recurrence():
    params = _params(torch.float32)
    ref = [p.detach().double().clone() for p in params]
    bufs = [torch.zeros_like(r) for r in ref]
    opt = M.UnslothMuon(
        [{"params": params, "use_muon": True}], lr = 0.02, weight_decay = 0.1, ns_dtype = torch.float32
    )
    for step in range(3):
        _set_grads(params, step)
        opt.step()
        for p, r, b in zip(params, ref, bufs):
            _muon_step64(r, p.grad.double(), b, 0.02, 0.1)
    for p, r, i in zip(params, ref, _params(torch.float32)):
        assert ((p.double() - r).norm() / (r - i.double()).norm()) < 1e-4


def test_expert_stack_is_one_muon_matrix_per_expert():
    stacked = torch.nn.Parameter(torch.randn(4, 24, 40) * 0.1)
    loose = [torch.nn.Parameter(stacked.detach()[e].clone()) for e in range(4)]
    opt_s = M.UnslothMuon(
        [{"params": [stacked], "use_muon": True}], lr = 0.02, ns_dtype = torch.bfloat16
    )
    opt_l = M.UnslothMuon([{"params": loose, "use_muon": True}], lr = 0.02, ns_dtype = torch.bfloat16)
    for step in range(2):
        g = torch.randn(4, 24, 40, generator = torch.Generator().manual_seed(step))
        stacked.grad = g.clone()
        for e, p in enumerate(loose):
            p.grad = g[e].clone()
        opt_s.step()
        opt_l.step()
    for e, p in enumerate(loose):
        assert torch.equal(stacked.detach()[e], p.detach())


def test_expert_stack_split_across_stacks(monkeypatch):
    stacked = torch.nn.Parameter(torch.randn(5, 24, 40) * 0.1)
    whole = torch.nn.Parameter(stacked.detach().clone())
    opt_split = M.UnslothMuon(
        [{"params": [stacked], "use_muon": True}], lr = 0.02, ns_dtype = torch.float32
    )
    opt_whole = M.UnslothMuon(
        [{"params": [whole], "use_muon": True}], lr = 0.02, ns_dtype = torch.float32
    )
    g = torch.randn(5, 24, 40)
    stacked.grad, whole.grad = g.clone(), g.clone()
    opt_whole.step()
    monkeypatch.setattr(M, "_MAX_STACK_BYTES", 2 * 24 * 40 * 4)
    opt_split.step()
    assert torch.allclose(stacked, whole, rtol = 0, atol = 1e-6)
    assert torch.allclose(
        opt_split.state[stacked]["momentum_buffer"], opt_whole.state[whole]["momentum_buffer"]
    )


def test_cpu_defaults_to_float32_newton_schulz(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_MUON_BF16_NS", raising = False)
    params = _params(torch.float32, [(32, 16)] * 3)
    opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02)
    _set_grads(params, 0)
    seen = []
    original = M._orthogonalize_owned

    def spy(holder, *args):
        seen.append(args[3])
        return original(holder, *args)

    M._orthogonalize_owned = spy
    try:
        opt.step()
    finally:
        M._orthogonalize_owned = original
    assert seen == [torch.float32]


@needs_torch_muon
def test_nesterov_off_keeps_bf16_momentum_buffer():
    p = torch.nn.Parameter(torch.randn(16, 8).bfloat16())
    opt = M.UnslothMuon(
        [{"params": [p], "use_muon": True}], nesterov = False, ns_dtype = torch.bfloat16
    )
    p.grad = torch.randn(16, 8).bfloat16()
    opt.step()
    expected = torch.zeros_like(p.grad).lerp_(p.grad, 0.05)
    assert torch.equal(opt.state[p]["momentum_buffer"], expected)


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(50, 16)
        self.positions = torch.nn.Embedding(8, 16)
        self.proj = torch.nn.Linear(16, 32)
        self.norm = torch.nn.LayerNorm(32)
        self.experts = torch.nn.Parameter(torch.randn(4, 32, 16) * 0.1)
        self.lm_head = torch.nn.Linear(32, 50, bias = False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, ids):
        h = self.norm(self.proj(self.embed_tokens(ids) + self.positions.weight[: ids.shape[1]]))
        h = h + torch.einsum("bsd,edf->bsf", h, self.experts).mean(-1, keepdim = True)
        return self.lm_head(h)


def test_routing_keeps_embeddings_norms_biases_on_adamw():
    model = _Tiny()
    groups = M.muon_param_groups(
        model, weight_decay = 0.1, decay_parameter_names = ["proj.weight", "experts", "lm_head.weight"]
    )
    names = {id(p): n for n, p in model.named_parameters()}
    routed = {names[id(p)]: (g["use_muon"], g["weight_decay"]) for g in groups for p in g["params"]}
    assert routed == {
        "proj.weight": (True, 0.1),
        "experts": (True, 0.1),
        "embed_tokens.weight": (False, 0.0),
        "positions.weight": (False, 0.0),
        "lm_head.weight": (False, 0.1),
        "proj.bias": (False, 0.0),
        "norm.weight": (False, 0.0),
        "norm.bias": (False, 0.0),
    }
    opt = M.UnslothMuon(groups, lr = 1e-3)
    ref = torch.optim.AdamW([model.embed_tokens.weight], lr = 1e-3, weight_decay = 0.0)
    before = model.embed_tokens.weight.detach().clone()
    loss = model(torch.randint(0, 50, (2, 5))).float().pow(2).mean()
    loss.backward()
    shadow = torch.nn.Parameter(before.clone())
    shadow.grad = model.embed_tokens.weight.grad.clone()
    ref.param_groups[0]["params"] = [shadow]
    opt.step()
    ref.step()
    assert torch.equal(shadow.detach(), model.embed_tokens.weight.detach())
    assert set(opt.state[model.embed_tokens.weight]) == {"step", "exp_avg", "exp_avg_sq"}
    assert set(opt.state[model.proj.weight]) == {"momentum_buffer"}


def test_constructor_routes_by_shape_and_refuses_bad_groups():
    a, b, c = (
        torch.nn.Parameter(torch.randn(8, 4)),
        torch.nn.Parameter(torch.randn(8)),
        torch.nn.Parameter(torch.randn(2, 2, 2, 2)),
    )
    opt = M.UnslothMuon([a, b, c], adamw_param_ids = ())
    assert [(g["use_muon"], len(g["params"])) for g in opt.param_groups] == [(True, 1), (False, 2)]
    with pytest.raises(ValueError, match = "2-D matrices and 3-D"):
        M.UnslothMuon([{"params": [b], "use_muon": True}])
    with pytest.raises(ValueError, match = "no trainable 2-D or 3-D"):
        M.UnslothMuon([b], require_muon = True)


@needs_torch_muon
def test_state_dict_loads_into_torch_muon():
    ours = _params(torch.float32, [(24, 12)] * 2)
    opt = M.UnslothMuon([{"params": ours, "use_muon": True}], lr = 0.02, ns_dtype = torch.bfloat16)
    _set_grads(ours, 0)
    opt.step()
    ref = [torch.nn.Parameter(p.detach().clone()) for p in ours]
    torch_opt = torch.optim.Muon(ref, lr = 0.02, adjust_lr_fn = "match_rms_adamw")
    state = copy.deepcopy(
        opt.state_dict()
    )  # deepcopy: load_state_dict would share buffers with opt
    torch_opt.load_state_dict(
        {"state": state["state"], "param_groups": torch_opt.state_dict()["param_groups"]}
    )
    _set_grads(ours, 1)
    _set_grads(ref, 1)
    opt.step()
    torch_opt.step()
    for a, b in zip(ours, ref):
        assert torch.equal(a, b)


@pytest.mark.parametrize("chunk_bytes", [1, 4096])
def test_state_offload_steps_in_chunks(chunk_bytes):
    offload = _load("_unsloth_state_offload_for_muon", "state_offload.py")
    base_params, head_params = _params(torch.float32), _params(torch.float32)
    base = M.UnslothMuon([{"params": base_params, "use_muon": True}], lr = 0.02)
    head = M.UnslothMuon([{"params": head_params, "use_muon": True}], lr = 0.02)
    assert offload._chunk_safe(head)
    offloader = offload._StateOffloader(head, chunk_bytes = chunk_bytes)
    head.register_step_pre_hook(offloader._pre_step)
    head.register_step_post_hook(offloader._post_step)
    for step in range(3):
        _set_grads(base_params, step)
        _set_grads(head_params, step)
        base.step()
        head.step()
    # Not torch.equal: a batched product of fewer matrices rounds differently on some processors.
    for a, b in zip(base_params, head_params):
        torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-6)


def _args(**kwargs):
    values = dict(
        optim = "adamw_torch",
        optim_args = None,
        learning_rate = 1e-4,
        weight_decay = 0.01,
        adam_beta1 = 0.9,
        adam_beta2 = 0.95,
        adam_epsilon = 1e-8,
    )
    values.update(kwargs)
    return types.SimpleNamespace(**values)


def test_optim_muon_marker_and_kwargs():
    args = _args(optim_args = "ns_steps=4,adjust_lr_fn=original,batched=false")
    args.optim_args = f"{M._MUON_MARKER}=1,{args.optim_args}"
    assert M.is_muon("muon") and M.is_muon_marked(args)
    assert M.is_muon_marked(_args(optim = "adamw_torch_fused", optim_args = f"{M._MUON_MARKER}=1"))
    assert not M.is_muon_marked(_args(optim = "adamw_8bit", optim_args = f"{M._MUON_MARKER}=1"))
    model = _Tiny()
    cls, kwargs = M.get_muon_cls_and_kwargs(args, model)
    assert cls is M.UnslothMuon
    assert (
        kwargs["ns_steps"] == 4
        and kwargs["adjust_lr_fn"] == "original"
        and kwargs["batched"] is False
    )
    assert kwargs["adamw_betas"] == (0.9, 0.95)
    assert id(model.embed_tokens.weight) in kwargs["adamw_param_ids"]
    assert id(model.lm_head.weight) in kwargs["adamw_param_ids"]
    opt = cls([{"params": list(model.parameters()), "weight_decay": 0.01}], **kwargs)
    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    assert muon_ids == {id(model.proj.weight), id(model.experts)}
    with pytest.raises(ValueError, match = "needs the model"):
        M.get_muon_cls_and_kwargs(args, None)
    with pytest.raises(ValueError, match = "does not understand"):
        M._parse_optim_args("lr_ratio=2")
    unmarked = M.unmark_muon(_args(optim_args = f"{M._MUON_MARKER}=1,ns_steps=4"))
    assert unmarked.optim_args == "ns_steps=4"


def test_plain_training_arguments_take_optim_muon(tmp_path):
    transformers = pytest.importorskip("transformers")
    with pytest.raises(ValueError):
        transformers.TrainingArguments(output_dir = str(tmp_path), optim = "muon")
    args = M.build_training_args(
        transformers.TrainingArguments,
        output_dir = str(tmp_path),
        optim = "muon",
        optim_args = "ns_steps=4",
        report_to = "none",
        use_cpu = True,
    )
    model = _Tiny()
    trainer = transformers.Trainer(model = model, args = args)
    opt = trainer.create_optimizer()
    opt = getattr(opt, "optimizer", opt)
    assert type(opt).__name__ == "UnslothMuon"
    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    assert muon_ids == {id(model.proj.weight), id(model.experts)}
    assert all(g["ns_steps"] == 4 for g in opt.param_groups if g["use_muon"])
    plain = M.build_training_args(
        transformers.TrainingArguments, output_dir = str(tmp_path), optim = "adamw_torch"
    )
    assert not M.is_muon_marked(plain)


def _odd_params():
    g = torch.Generator().manual_seed(3)
    return [
        torch.nn.Parameter(torch.randn(9, 17, generator = g) * 0.1),
        torch.nn.Parameter(torch.randn(17, 9, generator = g) * 0.1),
        torch.nn.Parameter(torch.randn(3, 9, 17, generator = g) * 0.1),
    ]


@pytest.mark.parametrize("chunk_bytes", [1, 9 * 17 * 4 + 1])
def test_state_offload_never_orthogonalizes_fragments(chunk_bytes):
    offload = _load("_unsloth_state_offload_for_muon_odd", "state_offload.py")
    dense, chunked = _odd_params(), _odd_params()
    base = M.UnslothMuon([{"params": dense, "use_muon": True}], lr = 0.02, ns_dtype = torch.float32)
    head = M.UnslothMuon([{"params": chunked, "use_muon": True}], lr = 0.02, ns_dtype = torch.float32)
    offloader = offload._StateOffloader(head, chunk_bytes = chunk_bytes)
    head.register_step_pre_hook(offloader._pre_step)
    head.register_step_post_hook(offloader._post_step)
    for step in range(2):
        _set_grads(dense, step)
        _set_grads(chunked, step)
        base.step()
        head.step()
    for a, b in zip(dense, chunked):
        assert torch.allclose(a, b, rtol = 0, atol = 1e-6)


def test_zero_gradient_expert_only_decays():
    p = torch.nn.Parameter(torch.randn(3, 8, 12) * 0.1)
    before = p.detach().clone()
    opt = M.UnslothMuon(
        [{"params": [p], "use_muon": True}], lr = 0.02, weight_decay = 0.1, ns_dtype = torch.float32
    )
    g = torch.randn(3, 8, 12)
    g[1] = 0
    p.grad = g
    opt.step()
    assert torch.equal(p.detach()[1], before[1] * (1 - 0.02 * 0.1))
    assert not torch.allclose(p.detach()[0], before[0] * (1 - 0.02 * 0.1))
    q = torch.nn.Parameter(torch.randn(8, 12))
    q_before = q.detach().clone()
    opt2 = M.UnslothMuon([{"params": [q], "use_muon": True}], lr = 0.02, weight_decay = 0.1)
    opt2.step()
    assert torch.equal(q.detach(), q_before) and len(opt2.state) == 0


def test_explicit_groups_keep_their_lr_and_decay():
    a, b = torch.nn.Parameter(torch.randn(8, 4)), torch.nn.Parameter(torch.randn(4))
    frozen = torch.nn.Parameter(torch.randn(8, 4), requires_grad = False)
    opt = M.UnslothMuon(
        [{"params": [a, b], "lr": 0.5, "weight_decay": 0.0}, {"params": [frozen], "lr": 0.1}],
        lr = 1e-3,
        weight_decay = 0.1,
    )
    seen = [(g["use_muon"], g["lr"], g["weight_decay"], len(g["params"])) for g in opt.param_groups]
    assert seen == [(True, 0.5, 0.0, 1), (False, 0.5, 0.0, 1), (True, 0.1, 0.1, 1)]
    a.grad, b.grad = torch.randn(8, 4), torch.randn(4)
    opt.step()
    assert frozen not in opt.state


@pytest.mark.skipif(not hasattr(torch.amp, "GradScaler"), reason = "torch.amp.GradScaler missing")
def test_overflow_step_is_skipped_by_grad_scaler():
    p = torch.nn.Parameter(torch.randn(8, 4))
    opt = M.UnslothMuon([{"params": [p], "use_muon": True}], lr = 0.02, weight_decay = 0.1)
    try:
        scaler = torch.amp.GradScaler("cpu", init_scale = 2.0**4)
    except Exception as error:
        pytest.skip(f"CPU GradScaler unavailable on this torch: {error}")
    before = p.detach().clone()
    (p.sum() * float("inf")).backward()
    scaler.scale(torch.zeros((), requires_grad = True)).backward()
    scaler.step(opt)
    scaler.update()
    assert torch.equal(p.detach(), before) and len(opt.state) == 0


def _dtensor_worker(rank, world, port, tmp):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        mesh = init_device_mesh("cpu", (world,))
        out = []
        for placement in (Shard(0), Shard(1)):
            torch.manual_seed(0)
            w, g = torch.randn(9, 17) * 0.1, torch.randn(9, 17)
            whole = torch.nn.Parameter(w.clone())
            whole.grad = g.clone()
            M.UnslothMuon([whole], lr = 0.1, ns_dtype = torch.float32).step()
            shard = torch.nn.Parameter(distribute_tensor(w.clone(), mesh, [placement]))
            shard.grad = distribute_tensor(g.clone(), mesh, [placement])
            M.UnslothMuon([shard], lr = 0.1, ns_dtype = torch.float32).step()
            update = whole.detach() - w
            out.append(
                float((shard.detach().full_tensor() - whole.detach()).norm() / update.norm())
            )
            dim = placement.dim
            local = torch.nn.Parameter(w.clone().tensor_split(world, dim)[rank].contiguous())
            local.grad = g.clone().tensor_split(world, dim)[rank].contiguous()
            M.UnslothMuon([local], lr = 0.1, ns_dtype = torch.float32).step()
            mine = whole.detach().tensor_split(world, dim)[rank]
            out.append(
                float((local.detach() - mine).norm() / update.tensor_split(world, dim)[rank].norm())
            )
        torch.save(out, os.path.join(tmp, f"r{rank}.pt"))
    finally:
        dist.destroy_process_group()


def test_dtensor_shards_step_as_whole_matrices():
    import multiprocessing
    import sys
    import tempfile

    if not hasattr(torch.distributed, "is_available") or not torch.distributed.is_available():
        pytest.skip("torch.distributed missing: DTensor shards need it")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_pp_native_gloo import _free_port

    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _dtensor_worker, args = (r, 2, port, tmp)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        assert [p.exitcode for p in procs] == [0, 0]
        row_whole, row_fragment, col_whole, col_fragment = torch.load(os.path.join(tmp, "r0.pt"))
    assert row_whole < 1e-5 and col_whole < 1e-5
    assert row_fragment > 0.05 and col_fragment > 0.05


@pytest.mark.parametrize("backend", ["_cpu_init.py", "trainer.py"])
def test_backend_imports_muon_at_module_scope(backend):
    import ast

    with open(os.path.join(_ROOT, "unsloth", backend), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    names = {a.name for node in tree.body if isinstance(node, ast.Import) for a in node.names}
    assert "unsloth.optimizers.muon" in names


@needs_torch_muon
def test_native_torch_muon_checkpoint_resumes_in_unsloth_muon():
    def make(shapes = ((24, 48), (48, 24))):
        g = torch.Generator().manual_seed(0)
        return [torch.nn.Parameter(torch.randn(s, generator = g) * 0.1) for s in shapes]

    native_params = make()
    native = torch.optim.Muon(native_params, lr = 0.02, weight_decay = 0.1)
    _set_grads(native_params, 0)
    native.step()
    saved = copy.deepcopy(native.state_dict())
    resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in native_params]
    # bfloat16 Newton-Schulz as torch runs it (UnslothMuon defaults to float32 on CPU).
    resumed = M.UnslothMuon(resumed_params, lr = 0.02, weight_decay = 0.1, ns_dtype = torch.bfloat16)
    resumed.load_state_dict(saved)
    assert resumed.param_groups[0]["use_muon"] is True
    for step in (1, 2):
        _set_grads(native_params, step)
        for a, b in zip(resumed_params, native_params):
            a.grad = b.grad.clone()
        native.step()
        resumed.step()
    for a, b in zip(resumed_params, native_params):
        torch.testing.assert_close(a, b, rtol = 1e-5, atol = 1e-6)


def test_add_param_group_routes_like_the_constructor():
    w = torch.nn.Parameter(torch.randn(16, 8) * 0.1)
    opt = M.UnslothMuon([w], lr = 1e-2)
    extra_w = torch.nn.Parameter(torch.randn(8, 16) * 0.1)
    bias = torch.nn.Parameter(torch.zeros(16))
    opt.add_param_group({"params": [extra_w, bias], "lr": 5e-3})
    routed = {id(p): g["use_muon"] for g in opt.param_groups for p in g["params"]}
    assert routed[id(extra_w)] is True and routed[id(bias)] is False
    for g in opt.param_groups:
        assert ("betas" in g) != g["use_muon"] and ("ns_steps" in g) == g["use_muon"]
    for p in (w, extra_w, bias):
        p.grad = torch.randn_like(p)
    opt.step()
    assert bias.abs().sum() > 0 and opt.state[bias]["exp_avg"].shape == bias.shape


def test_multidimensional_norm_weights_and_biases_take_adamw():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm((8, 16))
            self.proj = torch.nn.Linear(16, 8)

    class QwenLikeRMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 16))

    model = Block()
    model.extra_norm = QwenLikeRMSNorm()
    groups = M.muon_param_groups(model)
    muon = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    assert muon == {id(model.proj.weight)}


def test_alternating_optimizer_marks_do_not_grow_the_trainer_wrapper_chain():
    transformers = pytest.importorskip("transformers")
    A = _load("_test_muon_adamw_4bit", "adamw_4bit.py")
    Trainer = transformers.Trainer
    saved = Trainer.__dict__["get_optimizer_cls_and_kwargs"]
    try:
        for _ in range(20):
            M._patch_trainer_get_optimizer_cls_and_kwargs()
            A._patch_trainer_get_optimizer_cls_and_kwargs()
        fn, depth = Trainer.__dict__["get_optimizer_cls_and_kwargs"], 0
        fn = getattr(fn, "__func__", fn)
        while getattr(fn, "__wrapped__", None) is not None:
            fn, depth = fn.__wrapped__, depth + 1
        assert depth <= 4, depth
    finally:
        Trainer.get_optimizer_cls_and_kwargs = saved


def test_parallel_preflight_sees_the_muon_marker():
    import types

    PC = _load_path(
        "_test_muon_parallel_caps", os.path.join(_ROOT, "unsloth", "parallel_capabilities.py")
    )
    for placeholder in ("adamw_torch", "adamw_torch_fused"):
        args = types.SimpleNamespace(optim = placeholder, optim_args = "unsloth_muon=1,ns_steps=5")
        assert PC._optimizer_name(args) == "muon"
    assert (
        PC._optimizer_name(types.SimpleNamespace(optim = "adamw_torch", optim_args = None))
        == "adamw_torch"
    )


def _load_path(name, path):
    import sys

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_dataclass_subclass_of_translating_config_takes_optim_muon(tmp_path):
    import dataclasses

    transformers = pytest.importorskip("transformers")

    class Translating(transformers.TrainingArguments):
        _unsloth_accepts_muon = True

        def __init__(self, *args, **kwargs):
            muon = M.is_muon(kwargs.get("optim"))
            if muon:
                kwargs["optim"] = M._MUON_PLACEHOLDER
            super().__init__(*args, **kwargs)
            if muon:
                M.mark_muon(self)

    @dataclasses.dataclass
    class Child(Translating):
        diffusion_eps: float = None

    kwargs = dict(output_dir = str(tmp_path), optim = "muon", report_to = "none", use_cpu = True)
    assert M.is_muon_marked(M.build_training_args(Translating, **kwargs))
    assert M.is_muon_marked(M.build_training_args(Child, **kwargs))


def test_checkpoint_saved_before_norm_routing_still_loads():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 8, bias = False)
            self.norm = torch.nn.LayerNorm((8, 16), bias = False)

    torch.manual_seed(0)
    old, new = Block(), Block()
    new.load_state_dict(old.state_dict())
    legacy_ids = M._adamw_only_ids(old, legacy = True)
    saved = M.UnslothMuon(list(old.parameters()), lr = 0.02, adamw_param_ids = legacy_ids)
    assert [len(g["params"]) for g in saved.param_groups] == [2]
    for p in old.parameters():
        p.grad = torch.randn_like(p)
    saved.step()
    opt = M.UnslothMuon(list(new.parameters()), lr = 0.02, adamw_param_ids = M.adamw_param_ids_for(new))
    assert [len(g["params"]) for g in opt.param_groups] == [1, 1]
    opt.load_state_dict(saved.state_dict())
    assert [g["use_muon"] for g in opt.param_groups] == [True, False]
    assert torch.equal(
        opt.state[new.proj.weight]["momentum_buffer"],
        saved.state[old.proj.weight]["momentum_buffer"],
    )
    assert not opt.state.get(new.norm.weight)
    for p in new.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    assert "exp_avg" in opt.state[new.norm.weight]


def test_owned_newton_schulz_matches_and_public_call_leaves_input():
    # The step hands its scratch stack over (normalized in place); the public function must not touch its input.
    torch.manual_seed(0)
    for X, dtype in (
        (torch.randn(4, 24, 40), torch.float32),
        (torch.randn(4, 40, 24), torch.float16),
        (torch.randn(3, 24, 40).bfloat16(), torch.bfloat16),
        (torch.randn(1, 24, 40), torch.float32),
    ):
        before = X.clone()
        ref = M.zeropower_via_newtonschulz(X, COEFFS, 5, 1e-7, dtype = dtype)
        assert torch.equal(X, before)
        holder = [X.clone()]
        owned = M._orthogonalize_owned(holder, COEFFS, 5, 1e-7, dtype, False)
        assert holder == []
        assert torch.equal(owned, ref)


def test_stack_cap_is_small_on_gpus_with_few_sms(monkeypatch):
    import types

    for sms, want in ((58, 8 << 20), (108, 128 << 20), (188, 128 << 20)):
        monkeypatch.setattr(M, "_STACK_BYTES", {})
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device, sms = sms: types.SimpleNamespace(multi_processor_count = sms),
        )
        assert M._stack_bytes(torch.device("cuda", 0)) == want, sms
    monkeypatch.setattr(M, "_STACK_BYTES", {})
    assert M._stack_bytes(torch.device("cpu")) == M._MAX_STACK_BYTES
    monkeypatch.setattr(M, "_MAX_STACK_BYTES", 1 << 20)
    assert M._stack_bytes(torch.device("cpu")) == 1 << 20


def test_match_rms_adamw_unit_is_five_times_match_rms_adamw():
    for shape in ((16, 2048), (2048, 16), (1024, 1024), (4, 64, 128)):
        unit = M._adjust_lr(1e-4, "match_rms_adamw_unit", shape)
        assert unit == pytest.approx(5 * M._adjust_lr(1e-4, "match_rms_adamw", shape))
    args = _args(optim_args = "adjust_lr_fn=match_rms_adamw_unit")
    args.optim_args = f"{M._MUON_MARKER}=1,{args.optim_args}"
    _, kwargs = M.get_muon_cls_and_kwargs(args, _Tiny())
    assert kwargs["adjust_lr_fn"] == "match_rms_adamw_unit"
    assert (
        "adjust_lr_fn"
        not in M.get_muon_cls_and_kwargs(_args(optim_args = f"{M._MUON_MARKER}=1"), _Tiny())[1]
    )
