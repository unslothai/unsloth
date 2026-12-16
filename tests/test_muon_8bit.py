# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import copy
import importlib.util
import os
import sys
import types

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(_ROOT, "unsloth", "optimizers")


def _load():
    name = "_muon8_pkg"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [_OPT]
        sys.modules[name] = pkg
    out = []
    for mod in ("muon_8bit", "muon"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{mod}", os.path.join(_OPT, f"{mod}.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        out.append(module)
    return out


Q8, M = _load()
_SHAPES = [(48, 24), (24, 48), (16, 300), (300, 16), (3, 40, 70)]

GPU_DEVICES = (["cuda"] if has_real_cuda() else []) + (
    ["xpu"] if hasattr(torch, "xpu") and torch.xpu.is_available() else []
)
DEVICES = ["cpu"] + GPU_DEVICES
KERNEL_DEVICES = GPU_DEVICES if Q8.triton is not None else []


def _params(
    dtype,
    device,
    shapes = _SHAPES,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter((torch.randn(s, generator = g) * 0.1).to(dtype).to(device)) for s in shapes
    ]


def _set_grads(params, step):
    g = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator = g).to(p.dtype).to(p.device)


@pytest.fixture(autouse = True)
def _quantize_every_weight(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")


def _opt(params, **kw):
    return M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, weight_decay = 0.1, **kw)


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_error_is_within_one_level_and_unbiased(device):
    x = (
        torch.randn(4, 1000, device = device) * torch.logspace(-3, 0, 1000, device = device)
    ).contiguous()
    codes, absmax = Q8.q8_state(x)
    near = Q8.q8_quantize_(codes, absmax, x)
    deq = Q8.q8_dequantize(codes, absmax)
    assert absmax.shape == (1, (4000 + Q8.BLOCK - 1) // Q8.BLOCK)
    blocks = Q8._blocked(x, 1, 4000, absmax.shape[1])
    step = (blocks.abs().amax(-1) / 127).repeat_interleave(Q8.BLOCK, -1)[:, :4000].view(4, 1000)
    assert ((deq - x).abs() <= step * 0.5 + 1e-7).all()
    assert codes.dtype == torch.int8 and absmax.dtype == torch.float32
    del near
    total = torch.zeros_like(x)
    draws = 400
    for i in range(draws):
        gen = torch.Generator(device = device).manual_seed(i)
        Q8.q8_quantize_(codes, absmax, x, gen)
        d = Q8.q8_dequantize(codes, absmax)
        assert ((d - x).abs() <= step + 1e-7).all()
        total += d
    bias = (total / draws - x).abs() / step.clamp(min = 1e-12)
    assert float(bias.mean()) < 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batched", [True, False])
def test_8bit_momentum_tracks_full_precision(device, batched):
    ref, ours = _params(torch.float32, device), _params(torch.float32, device)
    a, b = _opt(ref, batched = batched), _opt(ours, batched = batched, momentum_8bit = True)
    for step in range(6):
        _set_grads(ref, step)
        _set_grads(ours, step)
        a.step()
        b.step()
    for p, q in zip(ref, ours):
        full = a.state[p]["momentum_buffer"]
        st = b.state[q]
        assert "momentum_buffer" not in st
        assert st["momentum_q"].dtype == torch.int8 and st["momentum_q"].shape == q.shape
        mom = Q8.q8_dequantize(st["momentum_q"], st["momentum_absmax"])
        assert float((mom - full).norm() / full.norm()) < 0.02
        assert float((p - q).detach().norm() / p.detach().norm()) < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_8bit_bf16_weights_step(device):
    ours = _params(torch.bfloat16, device)
    opt = _opt(ours, momentum_8bit = True)
    before = [p.detach().clone() for p in ours]
    for step in range(3):
        _set_grads(ours, step)
        opt.step()
    for p, b in zip(ours, before):
        assert torch.isfinite(p).all() and not torch.equal(p, b)


@pytest.mark.parametrize("device", DEVICES)
def test_8bit_checkpoint_round_trip_continues_identically(device):
    first = _params(torch.bfloat16, device)
    opt = _opt(first, momentum_8bit = True)
    for step in range(3):
        _set_grads(first, step)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    for key in ("momentum_q", "momentum_absmax"):
        assert all(key in s for s in saved["state"].values())
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in first]
    opt2 = _opt(resumed, momentum_8bit = True)
    opt2.load_state_dict(saved)
    for p in resumed:
        assert opt2.state[p]["momentum_q"].dtype == torch.int8
        assert opt2.state[p]["momentum_absmax"].dtype == torch.float32
    for p, q in zip(first, resumed):
        assert torch.equal(opt.state[p]["momentum_absmax"], opt2.state[q]["momentum_absmax"])
    for step in range(3, 5):
        _set_grads(first, step)
        _set_grads(resumed, step)
        opt.step()
        opt2.step()
    for p, q in zip(first, resumed):
        assert torch.equal(p, q)
        assert torch.equal(opt.state[p]["momentum_q"], opt2.state[q]["momentum_q"])


def test_switching_between_full_and_8bit_momentum():
    params = _params(torch.float32, "cpu")
    full = _opt(params)
    for step in range(2):
        _set_grads(params, step)
        full.step()
    saved = copy.deepcopy(full.state_dict())
    eight = _opt(params, momentum_8bit = True)
    eight.load_state_dict(saved)
    _set_grads(params, 2)
    eight.step()
    for p in params:
        st = eight.state[p]
        assert "momentum_buffer" not in st and st["momentum_q"].dtype == torch.int8
    back = _opt(params)
    back.load_state_dict(copy.deepcopy(eight.state_dict()))
    _set_grads(params, 3)
    back.step()
    for p in params:
        st = back.state[p]
        assert "momentum_q" not in st and st["momentum_buffer"].dtype == torch.float32


@pytest.mark.parametrize("device", KERNEL_DEVICES)
def test_kernel_matches_torch_route_and_split_stacks(monkeypatch, device):
    g = torch.Generator().manual_seed(0)
    grad = torch.randn(5, 40, 70, generator = g).to(device)
    for sr in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_MUON_8BIT_SR", sr)
        codes, absmax = Q8.q8_state(grad)
        codes.copy_(torch.randint(-127, 128, codes.shape, generator = g).to(torch.int8))
        absmax.copy_(torch.rand(absmax.shape, generator = g))
        c2, a2 = codes.clone(), absmax.clone()
        out = torch.empty_like(grad)
        Q8.q8_update(grad, codes, absmax, 0.95, True, 1234, out = out)
        assert Q8._kernel_ok(grad.device)
        c_cpu, a_cpu = c2.cpu(), a2.cpu()
        cpu_out = Q8.q8_update(grad.cpu(), c_cpu, a_cpu, 0.95, True, 1234)
        if sr == "0":
            assert (codes.cpu().int() - c_cpu.int()).abs().max() <= 1
            assert torch.allclose(absmax.cpu(), a_cpu, rtol = 1e-6, atol = 0)
            assert torch.allclose(out.cpu(), cpu_out, rtol = 0, atol = float(absmax.max()) / 127 + 1e-6)
        c3, a3 = c2.clone(), a2.clone()
        codes_one, absmax_one = c2.clone(), a2.clone()
        Q8.q8_update(grad, codes_one, absmax_one, 0.95, True, 77, out = torch.empty_like(grad))
        nb = a3.shape[1]
        Q8.q8_update(grad[:2], c3[:2], a3[:2], 0.95, True, 77, out = torch.empty_like(grad[:2]))
        Q8.q8_update(
            grad[2:],
            c3[2:],
            a3[2:],
            0.95,
            True,
            77,
            out = torch.empty_like(grad[2:]),
            block_offset = 2 * nb,
        )
        assert torch.equal(c3, codes_one) and torch.equal(a3, absmax_one)


class _Backend:
    """Stands in for torch.cuda / torch.xpu: records the device context and synchronize calls."""

    OutOfMemoryError = torch.cuda.OutOfMemoryError

    def __init__(self):
        self.entered, self.synced, self.current, self.capturing_on = [], [], None, None

    @contextlib.contextmanager
    def device(self, device):
        device = torch.device(device)
        self.entered.append(device)
        previous, self.current = self.current, device
        try:
            yield
        finally:
            self.current = previous

    def synchronize(self, device = None):
        self.synced.append(torch.device(device))

    def is_current_stream_capturing(self):
        return self.current is not None and self.current == self.capturing_on


class _Launcher:
    """Stands in for _q8_kernel[grid](...): writes what the real kernel writes for the probe's inputs."""

    def __init__(self):
        self.launches = 0

    def __getitem__(self, grid):
        def launch(g, q, s, x, *args, **kwargs):
            self.launches += 1
            q.fill_(127)
            s.fill_(0.5)

        return launch


@pytest.fixture
def fake_kernel(monkeypatch):
    backend, launcher = _Backend(), _Launcher()
    monkeypatch.setattr(Q8, "triton", Q8.triton or object())
    monkeypatch.setattr(Q8, "_q8_kernel", launcher, raising = False)
    monkeypatch.setattr(Q8, "_OK", {})
    monkeypatch.setattr(torch, "cuda", backend)
    monkeypatch.setattr(torch, "xpu", backend, raising = False)
    real_ones, real_empty = torch.ones, torch.empty

    def on_cpu(real):
        def alloc(
            *a,
            device = None,
            **k,
        ):
            backend.allocated.append(torch.device(device) if device is not None else None)
            return real(*a, **k)

        return alloc

    backend.allocated = []
    monkeypatch.setattr(torch, "ones", on_cpu(real_ones))
    monkeypatch.setattr(torch, "empty", on_cpu(real_empty))
    return backend, launcher


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_kernel_devices_probe_through_their_own_backend(fake_kernel, kind):
    backend, launcher = fake_kernel
    device = torch.device(kind, 1)
    assert Q8._kernel_ok(device)
    assert launcher.launches == 1
    assert backend.entered == [device] and backend.synced == [device]
    assert backend.allocated and all(d == device for d in backend.allocated)
    assert Q8._kernel_ok(device) and launcher.launches == 1


@pytest.mark.parametrize("kind", ["cpu", "mps", "meta"])
def test_other_devices_take_the_torch_route(fake_kernel, kind):
    _, launcher = fake_kernel
    assert not Q8._kernel_ok(torch.device(kind))
    assert launcher.launches == 0


def test_no_triton_takes_the_torch_route(fake_kernel, monkeypatch):
    _, launcher = fake_kernel
    monkeypatch.setattr(Q8, "triton", None)
    assert not Q8._kernel_ok(torch.device("xpu", 0))
    assert launcher.launches == 0


def _past_the_guard():
    raise LookupError


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_graph_capture_is_refused_on_kernel_devices(fake_kernel, kind):
    backend, launcher = fake_kernel
    backend.capturing_on = torch.device(kind, 0)
    grad = types.SimpleNamespace(device = torch.device(kind, 0))
    with pytest.raises(RuntimeError, match = f"{kind.upper()} graph capture"):
        Q8.q8_update(grad, None, None, 0.95, True, seed = 0)
    assert launcher.launches == 0


def test_capture_is_queried_on_the_gradient_device(fake_kernel, monkeypatch):
    backend, _ = fake_kernel
    backend.capturing_on = torch.device("xpu", 1)
    monkeypatch.setattr(Q8, "_sr_enabled", _past_the_guard)
    with backend.device(torch.device("xpu", 0)):
        with pytest.raises(RuntimeError, match = "XPU graph capture"):
            Q8.q8_update(
                types.SimpleNamespace(device = torch.device("xpu", 1)), None, None, 0.95, True, seed = 0
            )
    with backend.device(torch.device("xpu", 1)):
        with pytest.raises(LookupError):
            Q8.q8_update(
                types.SimpleNamespace(device = torch.device("xpu", 0)), None, None, 0.95, True, seed = 0
            )


def test_capture_query_missing_on_old_torch(fake_kernel, monkeypatch):
    monkeypatch.delattr(_Backend, "is_current_stream_capturing")
    monkeypatch.setattr(Q8, "_sr_enabled", _past_the_guard)
    grad = types.SimpleNamespace(device = torch.device("xpu", 0))
    with pytest.raises(LookupError):
        Q8.q8_update(grad, None, None, 0.95, True, seed = 0)


@pytest.mark.parametrize("kind", ["cuda", "xpu"])
def test_kernel_paths_work_without_get_device_module(fake_kernel, monkeypatch, kind):
    _, launcher = fake_kernel
    monkeypatch.delattr(torch, "get_device_module", raising = False)
    assert Q8._kernel_ok(torch.device(kind, 0)) and launcher.launches == 1
    monkeypatch.setattr(Q8, "_sr_enabled", _past_the_guard)
    with pytest.raises(LookupError):
        Q8.q8_update(
            types.SimpleNamespace(device = torch.device(kind, 0)), None, None, 0.95, True, seed = 0
        )


def test_optim_args_turn_on_8bit_momentum():
    assert M._parse_optim_args("momentum_8bit=true") == {"momentum_8bit": True}
    with pytest.raises(ValueError):
        M._parse_optim_args("momentum_8bit=maybe")


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(32, 16)
        self.proj = torch.nn.Linear(16, 16, bias = False)
        self.lm_head = torch.nn.Linear(16, 32, bias = False)

    def forward(
        self,
        input_ids = None,
        labels = None,
        **kwargs,
    ):
        logits = self.lm_head(self.proj(self.embed_tokens(input_ids)))
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
        return {"loss": loss, "logits": logits}


def test_optim_muon_8bit_name_builds_8bit_muon(tmp_path):
    transformers = pytest.importorskip("transformers")
    assert M.is_muon("muon_8bit") and M.is_muon_8bit("muon_8bit") and not M.is_muon_8bit("muon")
    args = M.build_training_args(
        transformers.TrainingArguments,
        output_dir = str(tmp_path),
        optim = "muon_8bit",
        optim_args = "ns_steps=4",
        report_to = "none",
        use_cpu = True,
    )
    assert M.is_muon_marked(args) and "momentum_8bit=true" in args.optim_args
    model = _Tiny()
    _, kwargs = M.get_muon_cls_and_kwargs(args, model)
    assert kwargs["momentum_8bit"] is True and kwargs["ns_steps"] == 4
    opt = M.UnslothMuon(
        M.muon_param_groups(model), **{k: v for k, v in kwargs.items() if k != "adamw_param_ids"}
    )
    ids = torch.randint(0, 32, (2, 5))
    model(input_ids = ids, labels = ids)["loss"].backward()
    opt.step()
    assert opt.state[model.proj.weight]["momentum_q"].dtype == torch.int8
    plain = M.build_training_args(
        transformers.TrainingArguments,
        output_dir = str(tmp_path),
        optim = "muon",
        report_to = "none",
        use_cpu = True,
    )
    assert "momentum_8bit" not in (plain.optim_args or "")


def test_state_pricing_counts_8bit_momentum():
    spec = importlib.util.spec_from_file_location(
        "_muon8_state_size", os.path.join(_OPT, "state_size.py")
    )
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    model = _Tiny()
    model.proj.weight.data = torch.randn(3, 300)
    full = S.state_bytes_fn("muon", model, options = {"adamw_param_ids": set()})
    eight = S.state_bytes_fn(
        "muon", model, options = {"adamw_param_ids": set(), "momentum_8bit": True}
    )
    p = model.proj.weight
    assert full(p) == 900 * 4
    assert eight(p) == 900 + 4 * 4


def test_8bit_momentum_takes_the_batched_path(monkeypatch):
    params = _params(torch.float32, "cpu", shapes = [(16, 40)] * 3)
    opt = _opt(params, momentum_8bit = True)
    stacks = []
    real = M._orthogonalize_owned

    def spy(holder, *args):
        stacks.append(holder[0].shape[0])
        return real(holder, *args)

    monkeypatch.setattr(M, "_orthogonalize_owned", spy)
    _set_grads(params, 0)
    opt.step()
    assert stacks == [3]


def test_resume_places_8bit_state_through_the_state_policy(monkeypatch):
    params = _params(torch.float32, "cpu")
    opt = _opt(params, momentum_8bit = True)
    _set_grads(params, 0)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    seen = []
    real = torch.optim.Optimizer._process_value_according_to_param_policy

    def policy(param, value, *args, **kwargs):
        out = real(param, value, *args, **kwargs)
        seen.append((kwargs.get("key", args[-1] if args else None), out))
        return out

    monkeypatch.setattr(
        torch.optim.Optimizer, "_process_value_according_to_param_policy", staticmethod(policy)
    )
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opt2 = _opt(resumed, momentum_8bit = True)
    opt2.load_state_dict(saved)
    kept = {id(t) for _, t in seen}
    for p in resumed:
        st = opt2.state[p]
        assert id(st["momentum_q"]) in kept and st["momentum_q"].dtype == torch.int8
        assert id(st["momentum_absmax"]) in kept and st["momentum_absmax"].dtype == torch.float32


def test_late_param_groups_resume_exactly():
    def build():
        first = _params(torch.float32, "cpu", shapes = [(24, 48)])
        late = _params(torch.float32, "cpu", shapes = [(16, 40), (40, 16)], seed = 2)
        opt = _opt(first, momentum_8bit = True)
        for p in late:
            opt.add_param_group({"params": [p], "use_muon": True})
        return first + late, opt

    params, opt = build()
    for step, active in enumerate(([0, 2], [0, 1, 2])):
        g = torch.Generator().manual_seed(step)
        for i, p in enumerate(params):
            p.grad = torch.randn(p.shape, generator = g) if i in active else None
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    params2, opt2 = build()
    for p, q in zip(params, params2):
        q.data.copy_(p.data)
    opt2.load_state_dict(saved)
    for which in (params, params2):
        g = torch.Generator().manual_seed(9)
        for p in which:
            p.grad = torch.randn(p.shape, generator = g)
    opt.step()
    opt2.step()
    for p, q in zip(params, params2):
        assert torch.equal(p, q)
        assert torch.equal(opt.state[p]["momentum_q"], opt2.state[q]["momentum_q"])


@pytest.mark.skipif(not has_real_cuda() or torch.version.hip is not None, reason = "CUDA graphs")
def test_capture_is_refused():
    grad = torch.randn(4, 300, device = "cuda")
    codes, absmax = Q8.q8_state(grad)
    out = torch.empty_like(grad)
    Q8.q8_update(grad, codes, absmax, 0.95, True, 1, out = out)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match = "CUDA graph"):
        with torch.cuda.graph(graph):
            Q8.q8_update(grad, codes, absmax, 0.95, True, 2, out = out)


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU")
def test_state_offload_resume_keeps_8bit_state_on_the_host():
    spec = importlib.util.spec_from_file_location(
        "_muon8_pkg.state_offload", os.path.join(_OPT, "state_offload.py")
    )
    SO = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = SO
    spec.loader.exec_module(SO)

    def build(source = None):
        params = _params(torch.float32, "cuda")
        if source is not None:
            for p, q in zip(params, source):
                p.data.copy_(q.data)
        opt = _opt(params, momentum_8bit = True)
        assert SO.offload_optimizer_state(opt) is not None
        return params, opt

    params, opt = build()
    for step in range(2):
        _set_grads(params, step)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    params2, opt2 = build(params)
    opt2.load_state_dict(saved)
    for p in params2:
        st = opt2.state[p]
        assert st["momentum_q"].device.type == "cpu" and st["momentum_q"].dtype == torch.int8
        assert (
            st["momentum_absmax"].device.type == "cpu"
            and st["momentum_absmax"].dtype == torch.float32
        )
    _set_grads(params, 2)
    _set_grads(params2, 2)
    opt.step()
    opt2.step()
    for p, q in zip(params, params2):
        assert torch.equal(p, q)
        assert opt2.state[q]["momentum_q"].device.type == "cpu"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_resume_never_widens_the_int8_momentum(monkeypatch, dtype):
    first = _params(dtype, "cpu")
    opt = _opt(first, momentum_8bit = True)
    for step in range(2):
        _set_grads(first, step)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in first]
    opt2 = _opt(resumed, momentum_8bit = True)
    real = torch.optim.Optimizer._process_value_according_to_param_policy
    widened = []

    def policy(
        param,
        value,
        param_id,
        param_groups,
        key = None,
    ):
        out = real(param, value, param_id, param_groups, key)
        if key == "momentum_q" and out.is_floating_point():
            widened.append(out.dtype)
        return out

    monkeypatch.setattr(
        torch.optim.Optimizer, "_process_value_according_to_param_policy", staticmethod(policy)
    )
    opt2.load_state_dict(saved)
    assert widened == []
    for p, q in zip(first, resumed):
        assert opt2.state[q]["momentum_q"].dtype == torch.int8
        assert torch.equal(opt.state[p]["momentum_q"], opt2.state[q]["momentum_q"])
        assert torch.equal(opt.state[p]["momentum_absmax"], opt2.state[q]["momentum_absmax"])


def test_resume_honours_a_load_pre_hook_and_keeps_unmapped_state():
    first = _params(torch.float32, "cpu")
    opt = _opt(first, momentum_8bit = True)
    for step in range(2):
        _set_grads(first, step)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    saved["state"]["metadata"] = {"momentum_q": torch.tensor([13], dtype = torch.int8)}
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in first]
    opt2 = _opt(resumed, momentum_8bit = True)

    def clear(optimizer, state_dict):
        state_dict = copy.deepcopy(state_dict)
        for i, s in state_dict["state"].items():
            if i != "metadata":
                s.pop("momentum_q", None)
                s.pop("momentum_absmax", None)
        return state_dict

    opt2.register_load_state_dict_pre_hook(clear)
    opt2.load_state_dict(saved)
    assert all("momentum_q" not in opt2.state[q] for q in resumed)
    assert torch.equal(opt2.state["metadata"]["momentum_q"], torch.tensor([13], dtype = torch.int8))


@pytest.mark.gpu
@pytest.mark.skipif(
    not has_real_cuda() or torch.version.hip is not None,
    reason = "CUDA graphs on NVIDIA GPUs",
)
def test_8bit_momentum_never_builds_a_cuda_graph(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", "1")
    params = _params(torch.float32, "cuda")
    opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, momentum_8bit = True)
    for step in range(4):
        g = torch.Generator().manual_seed(step)
        for p in params:
            p.grad = torch.randn(p.shape, generator = g).to(p.device)
        opt.step()
    assert not opt.__dict__.get("_muon_graphs")
    assert all("momentum_q" in opt.state[p] for p in params)


def test_load_post_hook_sees_the_restored_int8_momentum():
    first = _params(torch.float32, "cpu")
    opt = _opt(first, momentum_8bit = True)
    _set_grads(first, 0)
    opt.step()
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in first]
    opt2 = _opt(resumed, momentum_8bit = True)
    seen = []
    opt2.register_load_state_dict_post_hook(
        lambda o: seen.append([o.state[q].get("momentum_q") for q in resumed])
    )
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert len(seen) == 1
    for p, codes in zip(first, seen[0]):
        assert codes is not None and codes.dtype == torch.int8
        assert torch.equal(codes, opt.state[p]["momentum_q"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batched", [True, False])
def test_small_matrices_keep_full_momentum(monkeypatch, device, batched):
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "1200")
    small = [i for i, s in enumerate(_SHAPES) if torch.Size(s).numel() < 1200]
    assert 0 < len(small) < len(_SHAPES)
    ref, mixed, eight = (_params(torch.float32, device) for _ in range(3))
    a = _opt(ref, batched = batched)
    b = _opt(mixed, batched = batched, momentum_8bit = True)
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")
    c = _opt(eight, batched = batched, momentum_8bit = True)
    for step in range(4):
        for ps in (ref, mixed, eight):
            _set_grads(ps, step)
        a.step()
        c.step()
        monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "1200")
        b.step()
        monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "0")
    for i, (p, q, r) in enumerate(zip(ref, mixed, eight)):
        st = b.state[q]
        if i in small:
            assert "momentum_q" not in st and st["momentum_buffer"].dtype == torch.float32
            assert torch.equal(p, q) and torch.equal(
                a.state[p]["momentum_buffer"], st["momentum_buffer"]
            )
        else:
            assert "momentum_buffer" not in st and st["momentum_q"].dtype == torch.int8
            assert torch.equal(q, r) and torch.equal(st["momentum_q"], c.state[r]["momentum_q"])


def test_default_floor_keeps_lora_shapes_full(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", raising = False)
    assert M._muon_8bit_min_numel() == 1 << 20
    params = [
        torch.nn.Parameter(torch.randn(16, 4096) * 0.1),
        torch.nn.Parameter(torch.randn(1024, 1024) * 0.02),
    ]
    opt = _opt(params, momentum_8bit = True)
    for step in range(2):
        _set_grads(params, step)
        opt.step()
    assert opt.state[params[0]]["momentum_buffer"].dtype == torch.float32
    assert opt.state[params[1]]["momentum_q"].dtype == torch.int8
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "x")
    with pytest.raises(ValueError, match = "UNSLOTH_MUON_8BIT_MIN_NUMEL"):
        M._muon_8bit_min_numel()


def test_resume_across_floor_change(monkeypatch):
    params = _params(torch.float32, "cpu")
    opt = _opt(params, momentum_8bit = True)
    for step in range(2):
        _set_grads(params, step)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    expect = [
        Q8.q8_dequantize(opt.state[p]["momentum_q"], opt.state[p]["momentum_absmax"])
        for p in params
    ]
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", "1200")
    resumed = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opt2 = _opt(resumed, momentum_8bit = True)
    opt2.load_state_dict(saved)
    momentum = opt2.param_groups[0]["momentum"]
    _set_grads(resumed, 2)
    opt2.step()
    for p, before in zip(resumed, expect):
        st = opt2.state[p]
        if p.numel() < 1200:
            assert torch.allclose(
                st["momentum_buffer"], before.lerp(p.grad, 1 - momentum), atol = 1e-6
            )
        else:
            assert st["momentum_q"].dtype == torch.int8


def test_state_size_prices_small_matrices_full(monkeypatch):
    import importlib

    monkeypatch.delenv("UNSLOTH_MUON_8BIT_MIN_NUMEL", raising = False)
    spec = importlib.util.spec_from_file_location(
        "_muon8_pkg.state_size", os.path.join(_OPT, "state_size.py")
    )
    size = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = size
    spec.loader.exec_module(size)
    small, large = torch.zeros(16, 4096), torch.zeros(1024, 1024)
    fn = size.state_bytes_fn("muon", options = {"momentum_8bit": True})
    assert fn(small) == small.numel() * 4
    assert fn(large) == large.numel() + 4 * (large.numel() // 256)


@pytest.mark.parametrize("sr", [False, True])
def test_torch_fallback_row_absmax_matches_one_row(sr):
    # Rows of whole blocks keep one absmax row per weight row; the fallback must step them as one row would.
    g = torch.Generator().manual_seed(0)
    grad, m = torch.randn(64, 512, generator = g), torch.randn(64, 512, generator = g)
    codes, absmax = Q8.q8_state(grad)
    assert absmax.shape == (64, 2)
    Q8.q8_quantize_(codes, absmax, m)
    codes1, absmax1 = codes.clone(), absmax.reshape(1, -1).clone()
    gen = lambda: Q8._generator(grad.device, 7) if sr else None
    out = Q8._torch_update(grad, codes, absmax, 0.95, True, gen(), torch.empty_like(grad))
    out1 = Q8._torch_update(grad, codes1, absmax1, 0.95, True, gen(), torch.empty_like(grad))
    assert torch.equal(out, out1) and torch.equal(codes, codes1)
    assert torch.equal(absmax.flatten(), absmax1.flatten())


def test_dense_to_8bit_conversion_is_tiled_and_bitwise(monkeypatch):
    # Resuming a float32-momentum checkpoint with momentum_8bit=True quantizes each dense buffer in bounded tiles of
    # whole blocks (not one full-size float32 pass); codes, scales and the next steps match the one-pass encoder.
    monkeypatch.setenv("UNSLOTH_MUON_8BIT_SR", "0")
    shapes = [(64, 1024), (6, 40, 256), (30, 70), (8, 8)]

    def run(tile):
        params = _params(torch.float32, "cpu", shapes = shapes)
        full = _opt(params)
        for step in range(2):
            _set_grads(params, step)
            full.step()
        saved = copy.deepcopy(full.state_dict())
        monkeypatch.setattr(Q8, "_PACK_BLOCKS", tile)
        calls = []
        real = Q8.q8_quantize_
        monkeypatch.setattr(
            Q8, "q8_quantize_", lambda *a, **k: calls.append(a[1].numel()) or real(*a, **k)
        )
        eight = _opt(params, momentum_8bit = True)
        eight.load_state_dict(saved)
        _set_grads(params, 2)
        eight.step()
        monkeypatch.setattr(Q8, "q8_quantize_", real)
        for step in range(3, 5):
            _set_grads(params, step)
            eight.step()
        states = [(eight.state[p]["momentum_q"], eight.state[p]["momentum_absmax"]) for p in params]
        return params, states, calls

    ref_params, ref_states, ref_calls = run(16384)
    params, states, calls = run(2)
    assert len(ref_calls) == len(shapes)
    # 64x1024 (256 blocks) and 6x40x256 (240 blocks) take the tiled encoder; the ragged (30, 70) and the small
    # (8, 8) keep the one-pass q8_quantize_.
    assert calls == [9, 1]
    for p, q in zip(ref_params, params):
        assert torch.equal(p, q)
    for (c0, a0), (c1, a1) in zip(ref_states, states):
        assert torch.equal(c0, c1) and torch.equal(a0, a1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(64, 1024), (6, 40, 256), (3, 16, 32)])
def test_pack_momentum_matches_one_pass_encoder(monkeypatch, dtype, shape):
    monkeypatch.setattr(Q8, "_PACK_BLOCKS", 3)
    g = torch.Generator().manual_seed(0)
    values = (torch.randn(shape, generator = g) * torch.logspace(-4, 1, shape[-1])).to(dtype)
    values.view(-1, Q8.BLOCK)[1].zero_()
    c0, a0 = Q8.q8_state(values)
    c1, a1 = Q8.q8_state(values)
    Q8.q8_quantize_(c0, a0, values)
    Q8.q8_pack_momentum_(c1, a1, values)
    assert torch.equal(c0, c1) and torch.equal(a0, a1)
