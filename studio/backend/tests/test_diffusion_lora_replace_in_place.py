# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Another LoRA on a resident fp8 / int8 single file is merged in place, bit-equal to a load with that set."""

from __future__ import annotations

import gc
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")

import core.inference.diffusion as diff  # noqa: E402
import core.inference.diffusion_comfy_quant as cq  # noqa: E402
import core.inference.diffusion_lora as dl  # noqa: E402
from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference import diffusion_lora_quant_merge as qm  # noqa: E402
from core.inference.diffusion_convrot import _install_rotation, quantize_convrot_int8_weight  # noqa: E402

ROWS, COLS, GROUP = 32, 128, 16
LAYERS = ("q", "k", "v", "out")
KINDS = ("int8", "fp8", "fp8_rows", "fp8_unscaled")
# Which layers each LoRA adapts; "kron" is a LoKR, "te" also adapts the text encoder.
FILES = {
    "x": ("q", "k"),
    "y": ("v", "out"),
    "z": ("k", "out"),
    "kron": ("q", "v"),
    "te": ("q",),
    "wide": LAYERS,
}


class _LoraLinear(torch.nn.Module):
    """The parts of a PEFT Linear the merge reads."""

    fan_in_fan_out = False

    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A, self.lora_B = torch.nn.ModuleDict(), torch.nn.ModuleDict()
        self.scaling, self.active_adapters = {}, []

    def get_base_layer(self):
        return self.base_layer


def _factors(name, layer):
    torch.manual_seed(sum(map(ord, name + layer)))
    return torch.randn(4, COLS) * 0.05, torch.randn(ROWS, 4) * 0.05


class _Net(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.proj = torch.nn.ModuleDict()
        for i, name in enumerate(LAYERS):
            torch.manual_seed(10 + i)
            dense = torch.randn(ROWS, COLS) * 0.05
            layer = torch.nn.Linear(COLS, ROWS, bias = False)
            key = f"proj.{name}.weight"
            if name == "v":
                weight = dense.bfloat16()  # quantized files leave some layers dense
            elif kind == "int8":
                codes, scale = quantize_convrot_int8_weight(dense, GROUP)
                weight = cq._int8_tensor(key, codes, scale, torch.bfloat16)
                _install_rotation(layer, GROUP)
            else:
                scale = {
                    "fp8": dense.abs().amax() / 448.0,
                    "fp8_rows": dense.abs().amax(dim = 1, keepdim = True) / 448.0,
                    "fp8_unscaled": torch.tensor(1.0),
                }[kind]
                codes = (dense / scale).to(torch.float8_e4m3fn)
                weight = cq._fp8_tensor(key, codes, scale, torch.bfloat16)
            layer.weight = torch.nn.Parameter(weight, requires_grad = False)
            self.proj[name] = layer


class _Pipe:
    def __init__(self, kind):
        self.transformer = _Net(kind)
        self.text_encoder = torch.nn.ModuleDict({"q": torch.nn.Linear(COLS, ROWS, bias = False)})

    @property
    def components(self):
        return {"transformer": self.transformer, "text_encoder": self.text_encoder}

    def tables(self):
        return (self.transformer.proj, self.text_encoder)

    def set_adapters(
        self,
        names,
        adapter_weights = None,
    ):
        for table in self.tables():
            for layer in table.modules():
                if isinstance(layer, _LoraLinear):
                    layer.active_adapters = list(names)
                    layer.scaling = {n: 2.0 * w for n, w in zip(names, adapter_weights)}

    def unload_lora_weights(self):
        for table in self.tables():
            for name, layer in table.items():
                if isinstance(layer, _LoraLinear):
                    table[name] = layer.base_layer


def _load_adapter(pipe, path, name, _family):
    file = path.strip("/").removesuffix(".safetensors")
    if file == "foreign":
        raise ValueError("Target modules {'blocks.0'} not found in the base model.")
    if file == "broken":
        raise ValueError("bad file")
    net = pipe.transformer
    wrappers = lf._unwrap_kron(pipe) if file != "kron" else []
    for layer in FILES[file]:
        if file == "kron":
            a, b = _factors(file, layer)
            adapter = lf.KronAdapter(net, net.proj[layer], a[:4, :4], b[:8].repeat(1, 8), 1.0)
            pipe.__dict__.setdefault(lf.KRON_ATTR, {}).setdefault(name, []).append(adapter)
            pipe.__dict__.setdefault(lf.KRON_ONLY_ATTR, set()).add(name)
            continue
        for table in pipe.tables()[: 2 if file == "te" else 1]:
            if not isinstance(table[layer], _LoraLinear):
                table[layer] = _LoraLinear(table[layer])
            for side, factor in zip(
                (table[layer].lora_A, table[layer].lora_B), _factors(file, layer)
            ):
                side[name] = torch.nn.Linear(factor.shape[1], factor.shape[0], bias = False)
                side[name].weight = torch.nn.Parameter(factor)
    lf._rewrap_kron(wrappers)


@pytest.fixture(autouse = True)
def _host(monkeypatch):
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(lf, "_refresh_group_offload", lambda roots: None)
    monkeypatch.setattr(lf, "load_adapter", _load_adapter)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, dl.sanitize_alias(i), f"/{i}.safetensors", "safetensors", w)
            for i, w in specs
        ],
    )


def _load(kind, loras):
    """What ``load_pipeline`` does with the adapters of a resident quantized single file."""
    pipe = _Pipe(kind)
    baked = diff.DiffusionBackend._resolve_lora_set(loras, family = "flux.1", hf_token = None)
    for name, path, _w in baked:
        lf.load_adapter(pipe, path, name, "flux.1")
    lf.set_adapter_weights(pipe, [b[0] for b in baked], [b[2] for b in baked])
    pipe._unsloth_loras = baked
    pipe._unsloth_loras_baked = True
    pipe._unsloth_quant_file_loras_baked = True
    diff._record_baked_lora_specs(pipe, loras)
    assert qm.merge(pipe, [pipe.transformer], {b[0]: b[2] for b in baked}, "cpu")
    state = types.SimpleNamespace(
        pipe = pipe,
        transformer_quant = None,
        family = types.SimpleNamespace(name = "flux.1"),
        hf_token = None,
        cuda_graphs = (),
        offload_policy = diff.OFFLOAD_NONE,
    )
    return state


def _apply(
    state,
    loras,
    cancel = None,
):
    backend = diff.DiffusionBackend.__new__(diff.DiffusionBackend)
    backend._apply_loras(state, loras, cancel or threading.Event())


def _codes(state):
    out = {}
    for name, layer in state.pipe.transformer.proj.items():
        assert isinstance(layer, torch.nn.Linear), f"{name} still carries an adapter layer"
        for key, t in qm._tensors(layer.weight, qm._weight_kind(layer.weight)).items():
            out[f"{name}.{key}"] = t
    return out


def _snapshot(state):
    return {k: t.clone() for k, t in _codes(state).items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


CHANGES = {
    "another": ([("x", 1.0)], [("y", 1.0)]),
    "another on the same layers": ([("wide", 1.0)], [("x", 0.8)]),
    "a second": ([("x", 1.0)], [("x", 1.0), ("z", 0.6)]),
    "a second in front": ([("x", 1.0)], [("z", 0.6), ("x", 1.0)]),
    "one of two traded": ([("x", 1.0), ("y", 0.5)], [("x", 0.7), ("z", 1.2)]),
    "a LoKR": ([("x", 1.0)], [("kron", 0.9), ("y", 0.4)]),
    "one removed": ([("x", 1.0), ("y", 0.5)], [("y", 0.5)]),
    "one of three removed": ([("kron", 1.0), ("x", 1.0), ("z", 0.5)], [("kron", 1.0), ("z", 0.5)]),
    "another order": ([("x", 1.0), ("z", 0.5)], [("z", 0.5), ("x", 1.0)]),
    "another strength": ([("x", 1.0), ("y", 0.5)], [("x", 0.3), ("y", 0.5)]),
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("change", CHANGES)
def test_a_change_gives_the_weights_of_a_load_with_that_set(kind, change):
    before, after = CHANGES[change]
    state = _load(kind, before)
    _apply(state, after)
    assert _same(_codes(state), _codes(_load(kind, after)))
    assert [e for e in state.pipe._unsloth_loras if e[2]] == list(
        diff.DiffusionBackend._resolve_lora_set(after, family = "flux.1", hf_token = None)
    )


@pytest.mark.parametrize("kind", KINDS)
def test_many_changes_in_a_row_and_back_to_no_lora(kind):
    state = _load(kind, [("x", 1.0)])
    live = _codes(state)
    where = {k: t.data_ptr() for k, t in live.items()}
    for loras in (
        [("y", 1.0)],
        [("y", 0.4), ("z", 1.0)],
        [("z", 1.0)],
        [],
        [("kron", 1.0)],
        [("x", 1.0), ("kron", 0.5)],
        [("x", 1.0)],
    ):
        _apply(state, loras)
        fresh = _codes(_load(kind, loras)) if loras else _plain(kind)
        assert _same(_codes(state), fresh), loras
        # compiled code and captured graphs read these very tensors
        assert {k: t.data_ptr() for k, t in _codes(state).items()} == where


def _plain(kind):
    return _codes(types.SimpleNamespace(pipe = _Pipe(kind)))


def test_a_new_set_keeps_the_compiled_code_and_is_what_status_reports(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    events = []
    monkeypatch.setattr(diff.cuda_graph, "reset_all", lambda handles: events.append("graphs"))
    monkeypatch.setattr(diff, "invalidate_cfg_replica", lambda *a, **k: events.append("replica"))
    state = _load("fp8", [("x", 1.0)])

    class _Render(torch.nn.Module):
        def __init__(self, proj):
            super().__init__()
            self.proj = proj

        def forward(self, x):
            for layer in self.proj.values():
                x = x + layer.weight.dtype.is_floating_point
            return torch.nn.functional.linear(x, self.proj["v"].weight.float())

    torch._dynamo.reset()
    counter = CompileCounter()
    render = torch.compile(_Render(state.pipe.transformer.proj), backend = counter)
    x = torch.randn(2, COLS)
    first = render(x)
    _apply(state, [("y", 0.5), ("te", 0.0)])
    assert not torch.equal(render(x), first)
    assert counter.frame_count == 1
    torch._dynamo.reset()
    assert sorted(events) == ["graphs", "replica"]
    assert diff._baked_lora_names(state.pipe) == ["y"]
    assert diff._baked_lora_specs(state.pipe) == [{"id": "y", "weight": 0.5}]
    assert diff._load_lora_specs(state.pipe) == [{"id": "y", "weight": 0.5}]


def _refused(state, loras):
    """The reload answer, with the model exactly as before the request."""
    before, recorded = _snapshot(state), state.pipe._unsloth_loras
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, loras)
    assert _same(_codes(state), before) and state.pipe._unsloth_loras == recorded
    assert not state.pipe.__dict__.get(lf.KRON_ATTR)
    assert all(type(m) is torch.nn.Linear for m in state.pipe.text_encoder.values())


@pytest.mark.parametrize("kind", KINDS)
def test_an_error_in_the_middle_puts_the_old_set_back(monkeypatch, kind):
    state = _load(kind, [("x", 1.0), ("kron", 0.5)])
    real, calls, failed = qm._requant_, [], []

    def requant(module, kind, group, w, **kwargs):
        # the card is full: the old set needs the room of the layer that failed
        calls.append(any(ref() is not None for ref in failed))
        if len(calls) == 2:
            failed.append(weakref.ref(w))
            raise RuntimeError("CUDA out of memory")
        return real(module, kind, group, w, **kwargs)

    monkeypatch.setattr(qm, "_requant_", requant)
    _refused(state, [("wide", 1.0)])
    assert len(calls) > 2 and not any(calls)  # the old set was merged again
    _apply(state, [("wide", 1.0)])
    assert _same(_codes(state), _codes(_load(kind, [("wide", 1.0)])))


def test_when_the_old_set_cannot_be_merged_again_the_adapters_are_off(monkeypatch):
    state = _load("fp8", [("x", 1.0)])
    real = qm._requant_

    def requant(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(qm, "_requant_", requant)
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, [("y", 1.0)])
    assert _same(_codes(state), _plain("fp8"))
    assert [w for (_n, _p, w) in state.pipe._unsloth_loras] == [0.0]
    monkeypatch.setattr(qm, "_requant_", real)
    _apply(state, [("x", 1.0)])
    assert _same(_codes(state), _codes(_load("fp8", [("x", 1.0)])))


@pytest.mark.parametrize("name", ["te", "broken"])
def test_what_cannot_be_merged_in_place_asks_for_the_reload(name):
    _refused(_load("int8", [("x", 1.0)]), [("x", 1.0), (name, 1.0)])


def test_an_offloaded_or_streamed_model_asks_for_the_reload():
    state = _load("fp8", [("x", 1.0)])
    state.offload_policy = "group"
    _refused(state, [("y", 1.0)])
    state.offload_policy = diff.OFFLOAD_NONE
    state.cuda_graphs = (types.SimpleNamespace(placement = types.SimpleNamespace(mode = "group")),)
    _refused(state, [("y", 1.0)])


@pytest.mark.parametrize("kind", KINDS)
def test_a_model_hooked_for_a_large_edit_keeps_its_ram_copies_current(monkeypatch, kind):
    """The next large edit streams the layers from those copies, and they come back to the card from there."""
    from core.inference import diffusion_memory

    state = _load(kind, [("x", 1.0), ("y", 0.5)])
    weights = [layer.weight for layer in state.pipe.transformer.proj.values()]

    def ram_copy(weight):
        if type(weight.data) is torch.Tensor:
            with torch.inference_mode():
                return weight.data.clone()
        names, context = weight.__tensor_flatten__()
        with torch.inference_mode():  # made during a render
            parts = {name: getattr(weight, name).clone() for name in names}
        return type(weight).__tensor_unflatten__(parts, context, weight.size(), weight.stride())

    held = {w: ram_copy(w) for w in weights}
    group = types.SimpleNamespace(cpu_param_dict = held)
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [group])

    def current():
        return all(
            torch.equal(live, qm._tensors(held[w], qm._weight_kind(w))[key])
            for w in weights
            for key, live in qm._tensors(w, qm._weight_kind(w)).items()
        )

    for loras in ([("x", 0.3), ("y", 0.5)], [("y", 0.5)], []):
        before = _snapshot(state)
        _apply(state, loras)
        assert current() and not _same(_codes(state), before)
    _refused(state, [("wide", 1.0)])
    real, calls = qm._requant_, []

    def requant(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("CUDA out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(qm, "_requant_", requant)
    with pytest.raises(ValueError, match = "the adapters are off"):
        _apply(state, [("x", 1.0), ("y", 1.0)])
    assert current() and _same(_codes(state), _plain(kind))


def test_no_room_for_more_originals_asks_for_the_reload(monkeypatch):
    from core.inference import diffusion_memory

    state = _load("fp8", [("wide", 1.0)])
    narrow = _load("fp8", [("x", 1.0)])
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1024)
    _refused(narrow, [("y", 1.0)])
    _apply(state, [("y", 1.0)])  # every layer it needs is kept already
    assert _codes(state)


@pytest.mark.parametrize("free_mib, fits", [(8192 + 3001, True), (8192 + 2999, False)])
def test_only_the_added_layers_need_new_ram(monkeypatch, free_mib, fits):
    """In a container: the file pages a merge writes count, for the layers that have no original in RAM yet."""
    from core.inference import diffusion_memory, video_load_host_ram

    state = _load("fp8", [("x", 1.0)])
    layers = dict(state.pipe.transformer.proj.items())
    asked = []

    def mapped(modules):
        asked.append([n for n, layer in layers.items() if any(m is layer for m in modules)])
        return 1500 * len(modules)

    monkeypatch.setattr(video_load_host_ram, "mapped_host_mib", mapped)
    monkeypatch.setattr(
        diffusion_memory, "_host_memory_after_writing_mib", lambda written: free_mib - written
    )
    if fits:
        _apply(state, [("wide", 1.0)])
        _apply(state, [("y", 1.0)])  # nothing added: nothing to ask
    else:
        _refused(state, [("wide", 1.0)])
    assert [sorted(names) for names in asked] == [["out", "v"]]


def test_a_layer_whose_codes_were_shifted_for_short_sums_asks_for_the_reload():
    """The shift can drop a code's lowest bits: only a layer backed up at the load has its original."""
    from core.inference import diffusion_fp8_triton_gemm as tg

    state = _load("fp8", [("x", 1.0)])
    codes = state.pipe.transformer.proj["out"].weight.qdata
    tg._note(codes, True)
    try:
        _refused(state, [("z", 1.0)])
    finally:
        tg._STATE["shifted"].pop(int(codes.data_ptr()), None)


def _shift(state):
    """What placement does to every fp8 weight on a card whose kernel sums in fp16."""
    from core.inference import diffusion_fp8_triton_gemm as tg

    keep = qm.unmerged_weights(state.pipe)
    for layer in state.pipe.transformer.proj.values():
        if qm._weight_kind(layer.weight) == "fp8":
            tg._shift_(layer.weight.qdata, layer.weight.scale, id(layer.weight) in keep)
    return state


@pytest.mark.parametrize(
    "before, after",
    [
        ([("wide", 1.0)], [("x", 0.8)]),
        ([("wide", 1.0)], [("wide", 0.3)]),
        ([("x", 1.0), ("z", 0.5)], [("z", 0.5)]),
    ],
)
def test_shifted_weights_merge_from_the_files_own_codes(before, after):
    from core.inference import diffusion_fp8_triton_gemm as tg
    try:
        state = _shift(_load("fp8_rows", before))
        _apply(state, after)
        assert _same(_codes(state), _codes(_shift(_load("fp8_rows", after))))
    finally:
        tg._STATE["shifted"].clear()


def test_a_shifted_layer_a_change_leaves_keeps_its_original():
    """Back to a LoRA with more layers than the one between: only the kept original has the bits a shift drops."""
    from core.inference import diffusion_fp8_triton_gemm as tg
    try:
        state = _shift(_load("fp8_rows", [("wide", 1.0)]))
        for loras in (
            [("x", 1.0)],
            [("z", 0.5)],
            [("z", 0.7)],
            [("wide", 1.0)],
            [],
            [("wide", 0.4)],
        ):
            _apply(state, loras)
            fresh = (
                _load("fp8_rows", loras) if loras else types.SimpleNamespace(pipe = _Pipe("fp8_rows"))
            )
            assert _same(_codes(state), _codes(_shift(fresh))), loras
            assert len(state.pipe.__dict__[qm._MERGED_ATTR]["layers"]) <= len(LAYERS)
    finally:
        tg._STATE["shifted"].clear()


def _start_shifted():
    """A load with a LoRA of few layers; the others get wide rows with small codes, which the shift does cost bits."""
    from core.inference import diffusion_fp8_triton_gemm as tg

    state = _load("fp8_rows", [("x", 1.0)])
    keep = qm.unmerged_weights(state.pipe)
    assert keep
    files = _snapshot(state)
    _shift(state)
    assert not _same(files, _codes(state))
    assert sum(len(at) for _ref, lost in tg._STATE["lost"].values() for at, _c, _s in lost)
    return state


def test_a_lora_with_more_layers_than_the_loaded_one_brings_the_shifted_codes_back():
    from core.inference import diffusion_fp8_triton_gemm as tg
    try:
        state = _start_shifted()
        for loras in ([("wide", 1.0)], [("x", 1.0)], [("z", 0.5)], [("wide", 0.4)]):
            _apply(state, loras)
            assert _same(_codes(state), _codes(_shift(_load("fp8_rows", loras)))), loras
    finally:
        tg._STATE["shifted"].clear()
        tg._STATE["lost"].clear()


@pytest.mark.parametrize("step", ["_host_room", "_back_up", "_apply"])
def test_an_error_after_the_codes_came_back_shifts_them_again(monkeypatch, step):
    from core.inference import diffusion_fp8_triton_gemm as tg
    try:
        state, real, calls = _start_shifted(), getattr(qm, step), []

        def once(*args):
            calls.append(1)
            if len(calls) > 1:
                return real(*args)
            if step == "_host_room":
                return False
            real(*args)
            raise RuntimeError("card")

        monkeypatch.setattr(qm, step, once)
        _refused(state, [("wide", 1.0)])
        assert calls
        calls.clear()
        _refused(state, [("wide", 1.0)])
        _apply(state, [("wide", 1.0)])
        assert _same(_codes(state), _codes(_shift(_load("fp8_rows", [("wide", 1.0)]))))
    finally:
        tg._STATE["shifted"].clear()
        tg._STATE["lost"].clear()


def test_the_kept_codes_go_with_a_full_copy_and_with_the_model():
    from core.inference import diffusion_fp8_triton_gemm as tg
    try:
        state, other = _start_shifted(), _start_shifted()
        held = len(tg._STATE["lost"])
        assert held and not held % 2
        _apply(state, [("wide", 1.0)])
        assert len(tg._STATE["lost"]) == held // 2
        assert _same(_codes(state), _codes(_shift(_load("fp8_rows", [("wide", 1.0)]))))
        gc.collect()
        assert len(tg._STATE["lost"]) == held // 2
        del other
        gc.collect()
        assert not tg._STATE["lost"]
    finally:
        tg._STATE["shifted"].clear()
        tg._STATE["lost"].clear()


def test_a_shifted_weight_that_was_moved_since_asks_for_the_reload(monkeypatch):
    """A large request streams a resident denoiser and brings it back in new memory, still with the shifted codes."""
    from core.inference import diffusion_fp8_triton_gemm as tg
    from core.inference import diffusion_fp8_unit_scale as us

    monkeypatch.setitem(us._STATE, "triton_acc16", frozenset({None}))  # the index of the CPU
    try:
        state = _start_shifted()
        weight = state.pipe.transformer.proj["out"].weight
        weight.qdata, weight.scale = weight.qdata.clone(), weight.scale.clone()
        _refused(state, [("wide", 1.0)])
    finally:
        tg._STATE["shifted"].clear()
        tg._STATE["lost"].clear()


def test_no_codes_are_kept_when_ram_is_short(monkeypatch):
    state = _load("fp8_rows", [("x", 1.0)])
    assert qm.unmerged_weights(state.pipe) == {id(state.pipe.transformer.proj["out"].weight)}
    monkeypatch.setattr(qm, "_host_room", lambda layers, share: False)
    assert qm.unmerged_weights(state.pipe) == set()
    assert qm.unmerged_weights(types.SimpleNamespace()) == set()


def test_a_layer_replaced_since_the_load_asks_for_the_reload():
    """A key of the file would miss a renamed layer without an error."""
    state = _load("fp8", [("x", 1.0)])
    proj = state.pipe.transformer.proj
    inner = proj["out"]
    proj["out"] = torch.nn.Sequential(inner)
    with pytest.raises(dl.LoraReloadRequiredError):
        _apply(state, [("y", 1.0)])


def test_a_lora_of_another_model_is_named_and_the_old_set_stays():
    state = _load("fp8", [("x", 1.0)])
    before = _snapshot(state)
    with pytest.raises(dl.LoraSelectionError, match = "foreign was made for another model") as caught:
        _apply(state, [("foreign", 1.0)])
    assert not isinstance(caught.value, dl.LoraReloadRequiredError)
    assert _same(_codes(state), before)


def test_a_cancel_puts_the_old_set_back():
    state = _load("fp8", [("x", 1.0)])
    before = _snapshot(state)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match = diff.DIFFUSION_CANCELLED_MSG):
        _apply(state, [("y", 1.0)], cancel)
    assert _same(_codes(state), before)
    assert [n for (n, _p, _w) in state.pipe._unsloth_loras] == ["x"]


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_through_the_real_loaders(monkeypatch, tmp_path, kind):
    """diffusers and PEFT attach and detach the adapters, on a real transformer."""
    pytest.importorskip("peft")
    pytest.importorskip("diffusers")
    from diffusers import FluxPipeline, FluxTransformer2DModel
    from safetensors.torch import save_file
    from torch._dynamo.testing import CompileCounter

    from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard

    monkeypatch.undo()
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
    install_peft_torchao_dispatch_guard()

    def flux():
        torch.manual_seed(0)
        net = FluxTransformer2DModel(
            in_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 32,
            pooled_projection_dim = 32,
            axes_dims_rope = (4, 4, 8),
        ).requires_grad_(False)
        for name, m in net.named_modules():
            if not isinstance(m, torch.nn.Linear) or "attn" not in name:
                continue
            dense = m.weight.detach().float()
            if kind == "int8":
                codes, scale = quantize_convrot_int8_weight(dense, GROUP)
                weight = cq._int8_tensor(name + ".weight", codes, scale, torch.bfloat16)
                _install_rotation(m, GROUP)
            else:
                scale = dense.abs().amax() / 448.0
                codes = (dense / scale).to(torch.float8_e4m3fn)
                weight = cq._fp8_tensor(name + ".weight", codes, scale, torch.bfloat16)
            m.weight = torch.nn.Parameter(weight, requires_grad = False)
        return FluxPipeline(None, None, None, None, None, None, net)

    def file(name, layers):
        net = flux().transformer
        tensors = {}
        for i, layer in enumerate(layers):
            m = net.get_submodule(layer)
            torch.manual_seed(100 + i + len(name))
            tensors[f"transformer.{layer}.lora_A.weight"] = torch.randn(2, m.in_features) * 0.1
            tensors[f"transformer.{layer}.lora_B.weight"] = torch.randn(m.out_features, 2) * 0.1
        save_file(tensors, str(tmp_path / f"{name}.safetensors"))

    double, single = "transformer_blocks.0.attn.", "single_transformer_blocks.0."
    file("a", [double + "to_q", double + "to_k"])
    file("bb", [double + "to_k", single + "attn.to_v", single + "proj_out"])
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(i, i, str(tmp_path / f"{i}.safetensors"), "safetensors", w)
            for i, w in specs
        ],
    )
    monkeypatch.setitem(globals(), "_Pipe", lambda _kind: flux())

    def weights(state):
        out = {}
        for name, m in state.pipe.transformer.named_modules():
            assert not hasattr(m, "lora_A")
            if isinstance(m, torch.nn.Linear):
                for key, t in qm._tensors(m.weight, qm._weight_kind(m.weight)).items():
                    out[f"{name}.{key}"] = t
        return out

    inputs = {
        "hidden_states": torch.randn(1, 4, 4),
        "encoder_hidden_states": torch.randn(1, 3, 32),
        "pooled_projections": torch.randn(1, 32),
        "timestep": torch.tensor([0.5]),
        "img_ids": torch.zeros(4, 3),
        "txt_ids": torch.zeros(3, 3),
        "return_dict": False,
    }

    def render(state):
        with torch.no_grad():
            return state.pipe.transformer(**inputs)[0]

    state = _load(kind, [("a", 1.0)])
    torch._dynamo.reset()
    counter = CompileCounter()
    # torch's CPU fp8 kernel takes one scale per tensor only: the fp8 forward runs on a GPU
    if kind == "int8":
        for name in ("transformer_blocks", "single_transformer_blocks"):
            getattr(state.pipe.transformer, name)[0].compile(backend = counter)
        render(state)
        assert counter.frame_count == 2
    for loras in ([("bb", 0.8)], [("a", 0.5), ("bb", 1.0)], [("bb", 1.0)], [("a", 1.0)]):
        _apply(state, loras)
        fresh = _load(kind, loras)
        assert _same(weights(state), weights(fresh)), loras
        if kind == "int8":
            assert torch.equal(render(state), render(fresh)), loras
    assert counter.frame_count == (2 if kind == "int8" else 0)
    torch._dynamo.reset()
