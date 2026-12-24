# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARALLEL=auto: DDP when the model and its training state fit on every rank, else native FSDP2.

* parsing: `auto` is its own value, an explicit layout parses and translates exactly as before, and what
  already fixes the layout (UNSLOTH_FSDP2, tp / pp / cp, an accelerate FSDP config) is refused;
* sizing: the safetensors headers of a tiny checkpoint, 16-bit vs 4-bit on load;
* on a gloo CPU world of 2: fits -> ddp, does not fit -> fsdp2, ranks disagree -> fsdp2 on every rank;
* end to end: a Trainer under auto trains exactly like the explicit layout it picked (UNSLOTH_FSDP2=0 / 1)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators

    hide_accelerators()
    # Windows ROCm ignores CUDA_VISIBLE_DEVICES="" once torchao imports: use HIP. Offline so ranks don't race on TINY.
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"

import importlib  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import REPO, _load_native  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
STEPS = 2
_ENV = (
    "UNSLOTH_PARALLEL",
    "UNSLOTH_PARALLEL_AUTO_RESOLVED",
    "UNSLOTH_PARALLEL_AUTO_GB",
    "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED",
    "UNSLOTH_FSDP2",
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_CP_SIZE",
    "UNSLOTH_EP_SIZE",
    "UNSLOTH_PARALLEL_AUTO_EP",
    "ACCELERATE_USE_FSDP",
    "FSDP_VERSION",
    "WORLD_SIZE",
)


def _modules():
    """unsloth.parallel_env / unsloth.parallel_auto from this tree without importing the GPU package."""
    for name, path in (("unsloth", ("unsloth",)), ("unsloth.models", ("unsloth", "models"))):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [os.path.join(REPO, *path)]
            sys.modules[name] = pkg
    env = importlib.import_module("unsloth.parallel_env")
    auto = importlib.import_module("unsloth.parallel_auto")
    assert os.path.dirname(auto.__file__) == os.path.join(REPO, "unsloth"), auto.__file__
    return env, auto


def _architecture_skip_modules():
    """_architecture_skip_modules, taken verbatim from its source file (no package import)."""
    import ast

    path = os.path.join(REPO, "unsloth", "models", "_quantization_skip.py")
    tree = ast.parse(open(path, encoding = "utf-8").read())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_architecture_skip_modules"
    )
    ns = {"_mamba_ssm_importable": lambda: False}
    exec(compile(ast.Module(body = [fn], type_ignores = []), path, "exec"), ns)
    return ns["_architecture_skip_modules"]


def _real_quant_skip_modules(model_types):
    """parallel_auto._quant_skip_modules with the real lists: unsloth_zoo's and _quantization_skip.py's (from source)."""
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
    return list(SKIP_QUANTIZATION_MODULES) + list(_architecture_skip_modules()(model_types))


def _stub_loader_facts(
    auto,
    setattr,
    model_types = ("llama",),
    supports_bf16 = True,
    force_float32 = (),
):
    """What the loaders know about the GPU and the architecture, without importing them (GPU package)."""
    setattr(auto, "_loader_precision", lambda: (supports_bf16, list(force_float32)), raising = False)
    setattr(auto, "_model_types", lambda name, call, revision: list(model_types), raising = False)
    setattr(auto, "_hidden_size", lambda name, call, revision: None, raising = False)
    setattr(auto, "_quant_skip_modules", _real_quant_skip_modules, raising = False)


def _stub_device_type(allow_bitsandbytes = True):
    module = types.ModuleType("unsloth.device_type")
    module.ALLOW_BITSANDBYTES = allow_bitsandbytes
    return module


def _stub_name_mapping(mapping = None, calls = None):
    """unsloth.models.loader_utils stand-in: the real one needs the GPU package. Identity unless mapped."""
    module = types.ModuleType("unsloth.models.loader_utils")

    def get_model_name(
        model_name,
        load_in_4bit = True,
        **kwargs,
    ):
        if calls is not None:
            calls.append((model_name, load_in_4bit))
        return (mapping or {}).get((model_name, load_in_4bit), model_name)

    module.get_model_name = get_model_name
    return module


@pytest.fixture
def clean(monkeypatch):
    # setenv first: delenv on an unset name records nothing, so a value auto writes during the test
    # (os.environ["UNSLOTH_EP_SIZE"] = "2") would leak to the rest of the xdist worker.
    for key in _ENV:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    env, auto = _modules()
    auto._STATE.update(choice = None, reason = None)
    monkeypatch.setitem(sys.modules, "unsloth.models.loader_utils", _stub_name_mapping())
    monkeypatch.setitem(sys.modules, "unsloth.device_type", _stub_device_type())
    # Hub names in these tests are fake: no PeftConfig probe over the network (the PEFT test restores it).
    monkeypatch.setattr(auto, "_peft_base_real", getattr(auto, "_peft_base", None), raising = False)
    monkeypatch.setattr(auto, "_peft_base", lambda name, call, revision: None, raising = False)
    _stub_loader_facts(auto, monkeypatch.setattr)
    monkeypatch.setattr(
        auto, "_discrete_cuda_why_real", getattr(auto, "_discrete_cuda_why", None), raising = False
    )
    monkeypatch.setattr(auto, "_gpu_link_real", getattr(auto, "_gpu_link", None), raising = False)
    # Host independent: no streamed DDP layout unless a test asks for one (a PCIe CUDA host would offer it).
    monkeypatch.setattr(
        auto,
        "_discrete_cuda_why",
        lambda: "the test host is not sized for block swap",
        raising = False,
    )
    yield monkeypatch, env, auto
    auto._STATE.update(choice = None, reason = None, offload = False, offload_pending = False)


def _snapshot():
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(TINY, allow_patterns = ["*.json", "*.safetensors"])
    except Exception as exc:  # offline host without the cached tiny repo
        pytest.skip(f"{TINY} unavailable: {exc}")


def test_auto_parses_and_explicit_layouts_are_unchanged(clean):
    mp, env, auto = clean
    assert env.parse_parallel_spec("auto") == {"auto": True}
    assert env.parse_parallel_spec("  AUTO ") == {"auto": True}
    assert env.parse_parallel_spec("fsdp=1") == {"fsdp": True}
    assert env.parse_parallel_spec("fsdp=0") == {"fsdp": False}
    assert env.parse_parallel_spec("dp_shard=2") == {"dp": 2, "fsdp": True}
    assert env.translate(env.parse_parallel_spec("fsdp=1"), {"WORLD_SIZE": "2"}) == {
        "UNSLOTH_FSDP2": "1"
    }
    with pytest.raises(ValueError, match = "is not key=value"):
        env.parse_parallel_spec("auto,tp=2")
    # auto at import writes nothing: the decision waits for the model.
    environ = {"UNSLOTH_PARALLEL": "auto", "WORLD_SIZE": "2"}
    assert env.apply_parallel_env(environ) == {"auto": True}
    assert environ == {"UNSLOTH_PARALLEL": "auto", "WORLD_SIZE": "2"}
    assert auto.auto_requested(environ) and not auto.auto_requested({"UNSLOTH_PARALLEL": "fsdp=1"})


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"UNSLOTH_FSDP2": "1"}, "UNSLOTH_FSDP2=1 already does"),
        ({"UNSLOTH_FSDP2": "0"}, "UNSLOTH_FSDP2=0 already does"),
        ({"UNSLOTH_TP_SIZE": "2"}, "UNSLOTH_TP_SIZE=2 asks for another axis"),
        ({"UNSLOTH_CP_SIZE": "2"}, "UNSLOTH_CP_SIZE=2 asks for another axis"),
        ({"ACCELERATE_USE_FSDP": "true"}, "accelerate launch"),
        ({"UNSLOTH_PARALLEL_AUTO_GB": "lots"}, "number of GiB"),
    ],
)
def test_auto_refuses_a_layout_already_fixed(clean, extra, match):
    _, env, _ = clean
    with pytest.raises(ValueError, match = match):
        env.apply_parallel_env({"UNSLOTH_PARALLEL": "auto", "WORLD_SIZE": "2", **extra})


def test_child_process_inherits_the_decision(clean):
    _, env, auto = clean
    environ = {
        "UNSLOTH_PARALLEL": "auto",
        "UNSLOTH_FSDP2": "0",
        "UNSLOTH_PARALLEL_AUTO_RESOLVED": "ddp",
        "WORLD_SIZE": "2",
    }
    env.apply_parallel_env(environ)
    assert auto.resolved_choice() == "ddp"
    auto._STATE.update(choice = None)
    with pytest.raises(ValueError):  # a marker that disagrees with UNSLOTH_FSDP2 is not inherited
        env.apply_parallel_env({**environ, "UNSLOTH_PARALLEL_AUTO_RESOLVED": "fsdp2"})


@pytest.mark.parametrize(
    "axis", ["UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "UNSLOTH_CP_SIZE", "UNSLOTH_EP_SIZE"]
)
def test_inherited_decision_still_refuses_another_axis(clean, axis, monkeypatch):
    _, _, auto = clean
    monkeypatch.delenv(axis, raising = False)
    environ = {
        "UNSLOTH_PARALLEL": "auto",
        "UNSLOTH_FSDP2": "0",
        "UNSLOTH_PARALLEL_AUTO_RESOLVED": "ddp",
        "WORLD_SIZE": "2",
        axis: "2",
    }
    with pytest.raises(ValueError, match = axis):
        auto.check_auto_env(environ)


def test_inherited_fsdp2_keeps_the_accelerate_env_its_parent_exported(clean):
    _, _, auto = clean
    environ = {
        "UNSLOTH_PARALLEL": "auto",
        "UNSLOTH_FSDP2": "1",
        "UNSLOTH_PARALLEL_AUTO_RESOLVED": "fsdp2",
        "ACCELERATE_USE_FSDP": "true",
        "FSDP_VERSION": "2",
        "WORLD_SIZE": "2",
    }
    auto.check_auto_env(environ)
    assert auto.resolved_choice() == "fsdp2"


def test_decision_and_state_arithmetic(clean):
    _, _, auto = clean
    gib = 1024**3
    # 5 GiB weights + 1 GiB state + 20% of 14 GiB = 8.8 GiB: fits 14 GiB, not 8 GiB.
    assert auto.decide(5 * gib, 1 * gib, 14 * gib)[0] is True
    assert auto.decide(5 * gib, 1 * gib, 8 * gib, total = 14 * gib)[0] is False
    assert auto.decide(0, 0, 0)[0] is False  # nothing sized: never DDP
    assert auto.training_state_bytes(10, 4, "adamw_torch") == 10 * (8 + 8)
    assert auto.training_state_bytes(10, 2, "adamw_8bit") == 10 * (4 + 2)
    assert auto.training_state_bytes(10, 2, "adamw_8bit", bucket_copy = False) == 10 * (2 + 2)


def test_full_finetune_bucket_copy_follows_lazy_buckets(clean):
    """Full finetuning drops the DDP bucket copy exactly when _ddp_defaults turns lazy buckets on (torch >= 2.15)
    with gradient_as_bucket_view; either kill switch keeps it."""
    mp, _, auto = clean
    import inspect

    has_lazy = (
        "lazy_bucket_allocation"
        in inspect.signature(torch.nn.parallel.DistributedDataParallel.__init__).parameters
    )
    mp.delenv("UNSLOTH_DDP_LAZY_BUCKETS", raising = False)
    mp.delenv("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", raising = False)
    assert auto._full_finetune_bucket_copy() is (not has_lazy)
    mp.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "0")
    assert auto._full_finetune_bucket_copy() is True
    mp.delenv("UNSLOTH_DDP_LAZY_BUCKETS")
    mp.setenv("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "0")
    assert auto._full_finetune_bucket_copy() is True
    mp.delenv("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW")

    def init(
        self,
        module,
        lazy_bucket_allocation = False,
    ):
        pass

    mp.setattr(torch.nn.parallel.DistributedDataParallel, "__init__", init)
    assert auto._full_finetune_bucket_copy() is False
    # A full-finetuning model sized by the Trainer: gradient once (bf16) + 8-bit moments.
    _auto_env(mp, auto, budget_mib = 1 << 20)
    model = torch.nn.Linear(1000, 1000, bias = False).to(torch.bfloat16)
    assert auto.resolve_for_trainer(model, types.SimpleNamespace(optim = "adamw_8bit")) == "ddp"
    assert "training state 3.8 MiB" in auto._STATE["reason"], auto._STATE["reason"]


def test_checkpoint_headers_size_the_load(clean):
    _, _, auto = clean
    tensors = auto._checkpoint_tensors(_snapshot())
    assert tensors and all(len(t) == 3 for t in tensors)
    raw16 = sum(
        __import__("math").prod(shape) * min(auto._DTYPE_BYTES[dt], 2) for _, dt, shape in tensors
    )
    w16, lora16 = auto.checkpoint_estimate(tensors)
    # Quantizing on load takes the loader's skip modules (none for this generic check).
    takes_skip = (
        "skip_modules" in __import__("inspect").signature(auto.checkpoint_estimate).parameters
    )
    w4, lora4 = auto.checkpoint_estimate(
        tensors, load_in_4bit = True, **({"skip_modules": []} if takes_skip else {})
    )
    wfull, train_full = auto.checkpoint_estimate(tensors, full_finetuning = True, load_in_4bit = True)
    assert w16 == raw16
    assert w4 < w16 and lora4 == lora16 > 0
    assert wfull == w16  # full finetuning does not quantize
    assert train_full == sum(__import__("math").prod(s) for _, _, s in tensors)


def test_load_sizing_reads_the_repo_the_loader_maps_to(clean):
    """unsloth/mistral-7b-bnb-4bit with load_in_4bit = False loads unsloth/mistral-7b in 16-bit: size that one."""
    mp, _, auto = clean
    calls, fetched = [], []
    mapping = {("unsloth/mistral-7b-bnb-4bit", False): "unsloth/mistral-7b"}
    mp.setitem(sys.modules, "unsloth.models.loader_utils", _stub_name_mapping(mapping, calls))
    headers = {
        # 4096 x 4096 linear: 8 MiB packed 4-bit codes vs 32 MiB in 16-bit
        "unsloth/mistral-7b-bnb-4bit": [("model.layers.0.mlp.up_proj.weight", "U8", (8388608, 1))],
        "unsloth/mistral-7b": [("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))],
    }

    def tensors(name, **kwargs):
        fetched.append(name)
        return headers[name]

    _auto_env(mp, auto, budget_mib = 25)
    mp.setattr(auto, "_checkpoint_tensors", tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(
        from_pretrained, ("unsloth/mistral-7b-bnb-4bit",), {"load_in_4bit": False}
    )
    assert calls == [("unsloth/mistral-7b-bnb-4bit", False)] and fetched == ["unsloth/mistral-7b"]
    assert got == "fsdp2", auto._STATE["reason"]  # 32 MiB of 16-bit weights do not fit 25 MiB


def test_peft_adapter_dir_sizes_its_base(clean, tmp_path):
    """A local adapter dir loads peft_config.base_model_name_or_path too: size the base plus the adapter."""
    pytest.importorskip("peft")
    from peft import LoraConfig
    from safetensors.torch import save_file

    mp, _, auto = clean
    mp.setattr(auto, "_peft_base", auto._peft_base_real)
    adapter = tmp_path / "adapter"
    LoraConfig(r = 4, target_modules = ["up_proj"], base_model_name_or_path = "org/base").save_pretrained(
        adapter
    )
    save_file(
        {"base_model.model.up_proj.lora_A.weight": torch.zeros(4, 4096)},
        adapter / "adapter_model.safetensors",
    )
    real, fetched = auto._checkpoint_tensors, []

    def tensors(name, **kwargs):
        fetched.append(name)
        if name == "org/base":
            return [("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))]  # 32 MiB in 16-bit
        return real(name, **kwargs)

    _auto_env(mp, auto, budget_mib = 25)
    mp.setattr(auto, "_checkpoint_tensors", tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, (str(adapter),), {"load_in_4bit": False})
    assert fetched == [str(adapter), "org/base"], fetched
    assert got == "fsdp2", auto._STATE["reason"]


def test_no_bitsandbytes_turns_4bit_off_before_mapping(clean):
    """ALLOW_BITSANDBYTES false: the loaders clear load_in_4bit first, so a -bnb-4bit name loads its float repo."""
    mp, _, auto = clean
    calls, fetched = [], []
    mapping = {("unsloth/mistral-7b-bnb-4bit", False): "unsloth/mistral-7b"}
    mp.setitem(sys.modules, "unsloth.models.loader_utils", _stub_name_mapping(mapping, calls))
    mp.setitem(sys.modules, "unsloth.device_type", _stub_device_type(allow_bitsandbytes = False))
    headers = {
        "unsloth/mistral-7b-bnb-4bit": [("model.layers.0.mlp.up_proj.weight", "U8", (8388608, 1))],
        "unsloth/mistral-7b": [("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))],
    }
    _auto_env(mp, auto, budget_mib = 25)
    mp.setattr(auto, "_checkpoint_tensors", lambda name, **k: fetched.append(name) or headers[name])

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("unsloth/mistral-7b-bnb-4bit",), {})
    assert calls == [("unsloth/mistral-7b-bnb-4bit", False)] and fetched == ["unsloth/mistral-7b"]
    assert got == "fsdp2", auto._STATE["reason"]


def test_gather_uses_gloo_on_cuda_without_nccl(clean, monkeypatch):
    """A Windows CUDA build has no NCCL: the decision's process group falls back to gloo."""
    import torch.distributed as dist

    for name in ("unsloth.fsdp2_launch", "unsloth.models.fsdp2_native"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    _load_native()
    created = []
    monkeypatch.setattr(dist, "is_initialized", lambda: bool(created))
    monkeypatch.setattr(dist, "is_nccl_available", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **k: created.append((a, k)))
    monkeypatch.setattr(dist, "get_world_size", lambda *a: 1)
    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, obj, *a, **k: out.__setitem__(0, obj)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setenv("LOCAL_RANK", "0")
    _, _, auto = clean
    assert auto._gather({"fits": True}) == [{"fits": True}]
    ((args, kwargs),) = created
    assert (args[0] if args else kwargs.get("backend")) == "gloo", created


def test_full_finetuning_counts_float32_master_weights(clean):
    """Full finetuning on a float16 GPU keeps float32 master weights, grads and DDP buckets: 20 bytes per parameter."""
    mp, _, auto = clean
    _stub_loader_facts(auto, mp.setattr, supports_bf16 = False)  # a T4
    tensors = [("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))]  # 16 Mi parameters
    # 16-bit sizing: 32 MiB + 192 MiB state fits 350 MiB (280 after the margin); float32 master: 64 + 256 does not.
    _auto_env(mp, auto, budget_mib = 350)
    mp.setenv(
        "UNSLOTH_DDP_LAZY_BUCKETS", "0"
    )  # keeps the bucket copy on every torch (see the test below)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        full_finetuning = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("org/model",), {"full_finetuning": True})
    assert got == "fsdp2", auto._STATE["reason"]
    assert "weights 64.0 MiB + training state 0.25 GiB" in auto._STATE["reason"], auto._STATE[
        "reason"
    ]


def test_full_finetuning_a_prequantized_checkpoint_declines(clean):
    """Full finetuning dequantizes a packed bitsandbytes checkpoint before training: not sized from its packed bytes."""
    mp, _, auto = clean
    _stub_loader_facts(auto, mp.setattr)
    tensors = [("model.layers.0.mlp.up_proj.weight", "U8", (2048, 1))]
    _auto_env(mp, auto, budget_mib = 4096)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        full_finetuning = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("org/model-bnb-4bit",), {"full_finetuning": True})
    assert got == "fsdp2", auto._STATE["reason"]
    assert "dequantizes" in auto._STATE["reason"], auto._STATE["reason"]


def test_fresh_lora_counts_its_adapter_parameters(clean):
    """A fresh r = 16 adapter's float32 parameters are resident memory, not only their gradients and moments."""
    mp, _, auto = clean
    _stub_loader_facts(auto, mp.setattr)
    tensors = [
        ("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))
    ]  # 32 MiB, LoRA 131072 params
    _auto_env(mp, auto, budget_mib = 4096)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = False,
        **kwargs,
    ):
        return model_name

    auto.resolve_for_load(from_pretrained, ("org/model",), {"load_in_4bit": False})
    assert "weights 32.5 MiB" in auto._STATE["reason"], auto._STATE["reason"]


def test_packed_lora_uses_the_hidden_size_side():
    """A packed rectangular layer (18944 x 3584) sizes its r = 16 adapter from hidden_size, not a square guess."""
    from unsloth import parallel_auto as auto

    tensors = [("model.layers.0.mlp.up_proj.weight", "U8", (18944 * 3584 // 2, 1))]
    _, square = auto.checkpoint_estimate(tensors)
    _, exact = auto.checkpoint_estimate(tensors, hidden_size = 3584)
    assert exact == 16 * (18944 + 3584) == 360448
    assert square < exact


def test_trainer_sizing_keeps_each_trainable_dtype(clean):
    """Mixed trainable dtypes: a float32 parameter keeps 4-byte grads and buckets even when a float16 one follows."""
    mp, _, auto = clean
    mp.setenv("UNSLOTH_DDP_LAZY_BUCKETS", "0")  # keeps the bucket copy on every torch
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.zeros(1_000_000, dtype = torch.float32))
    model.b = torch.nn.Parameter(torch.zeros(1, dtype = torch.float16))
    captured = {}

    def fake_resolve(estimate, install_trainer_init):
        captured["value"] = estimate()
        return "ddp"

    import unittest.mock as um

    with (
        um.patch.object(auto, "_resolve", fake_resolve),
        um.patch.object(auto, "auto_requested", lambda: True),
    ):
        auto.resolve_for_trainer(model)
    assert captured["value"][1] == 1_000_000 * (2 * 4 + 8) + 1 * (2 * 2 + 8)


def test_quantize_on_load_keeps_the_loaders_dense_modules(clean):
    """WavLM's attention projections stay dense under load_in_4bit (vision._architecture_skip_modules)."""
    mp, _, auto = clean
    _stub_loader_facts(auto, mp.setattr, model_types = ("wavlm",))
    tensors = [
        ("encoder.layers.0.attention.q_proj.weight", "BF16", (4096, 4096))
    ]  # 32 MiB dense, ~8.5 MiB 4-bit
    _auto_env(mp, auto, budget_mib = 25)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("org/wavlm",), {})
    assert got == "fsdp2", auto._STATE["reason"]
    assert "weights 32.5 MiB" in auto._STATE["reason"], auto._STATE["reason"]


def test_unmodelled_loads_decline_with_a_reason(clean):
    """Conservative by construction: what the estimate does not model picks FSDP2 and says why."""
    mp, _, auto = clean
    _auto_env(mp, auto, budget_mib = 1024)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: [("a.weight", "BF16", (64, 64))])

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        **kwargs,
    ):
        return model_name

    cases = [
        ({"fast_inference": True}, {}, "fast_inference"),
        ({"dtype": "int8"}, {}, "dtype 'int8' is not sized"),
        ({}, {"UNSLOTH_FORCE_FLOAT32": "1"}, "UNSLOTH_FORCE_FLOAT32"),
    ]
    for kwargs, env, why in cases:
        auto._STATE.update(choice = None, reason = None)
        for key, value in env.items():
            mp.setenv(key, value)
        assert auto.resolve_for_load(from_pretrained, ("org/model",), kwargs) == "fsdp2"
        assert why in auto._STATE["reason"], auto._STATE["reason"]
        for key in env:
            mp.delenv(key)
    auto._STATE.update(choice = None, reason = None)
    _stub_loader_facts(
        auto, mp.setattr, model_types = ("gemma3",), supports_bf16 = False, force_float32 = ("gemma3",)
    )
    assert (
        auto.resolve_for_load(from_pretrained, ("org/model",), {"load_in_4bit": False}) == "fsdp2"
    )
    assert "forced float32" in auto._STATE["reason"], auto._STATE["reason"]


def test_float_weights_count_at_the_loaded_dtype(clean):
    _, _, auto = clean
    n = 4096 * 4096
    bf16 = [("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))]
    fp32 = [("model.layers.0.mlp.up_proj.weight", "F32", (4096, 4096))]
    assert (
        auto.checkpoint_estimate(bf16, dtype_bytes = 4)[0] == 4 * n
    )  # bf16 checkpoint, float32 load
    assert auto.checkpoint_estimate(bf16, dtype_bytes = 2)[0] == 2 * n
    assert auto.checkpoint_estimate(fp32, dtype_bytes = 2)[0] == 2 * n  # fp32 checkpoint, 16-bit load
    # bitsandbytes quant state beside packed codes keeps its stored float32
    packed = [("a.weight", "U8", (1024, 1)), ("a.weight.absmax", "F32", (256,))]
    assert auto.checkpoint_estimate(packed, dtype_bytes = 2)[0] == 1024 + 4 * 256


def _loader_unc_guard_module():
    """unsloth.models.loader with only the real network-share guard: importing the whole loader would need the
    _utils module _auto_env stubs out, so the guard is taken from the loader's source instead."""
    import ast

    source = open(os.path.join(REPO, "unsloth", "models", "loader.py"), encoding = "utf-8").read()
    fn = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_refuse_network_share_adapter_base"
    )
    module = types.ModuleType("unsloth.models.loader")
    module.os = os
    exec(compile(ast.Module(body = [fn], type_ignores = []), "loader.py", "exec"), module.__dict__)
    return module


def _auto_env(mp, auto, budget_mib):
    mp.setattr(auto, "_world", lambda environ: 2)
    mp.setattr(auto, "_gather", lambda entry: [entry, entry])
    utils = types.ModuleType("unsloth.models._utils")
    utils.patch_gradient_accumulation_fix = lambda cls: None
    mp.setitem(sys.modules, "unsloth.models._utils", utils)
    mp.setitem(sys.modules, "unsloth.models.loader", _loader_unc_guard_module())
    for key in ("UNSLOTH_FSDP2", "UNSLOTH_PARALLEL_AUTO_RESOLVED"):
        mp.setenv(key, "")
        mp.delenv(key)
    mp.setenv("UNSLOTH_PARALLEL", "auto")
    mp.setenv("UNSLOTH_PARALLEL_AUTO_GB", str(budget_mib / 1024))
    mp.setenv("WORLD_SIZE", "2")


def test_budget_measures_the_local_rank_gpu(clean, monkeypatch):
    """Rank 1 sizes cuda:1, not the current device (cuda:0), and leaves the current device alone."""
    _, _, auto = clean
    gib, calls = 1024**3, []
    free = {0: 2 * gib, 1: 9 * gib}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d = None: (free[d], 16 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d = None: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: calls.append(d))
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert auto._budget() == (9 * gib, 16 * gib)
    assert calls == []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)  # one visible GPU per rank
    assert auto._budget() == (2 * gib, 16 * gib)


def test_budget_excludes_live_unrelated_allocations(clean, monkeypatch):
    """Reserved memory holding other live tensors is not available; free cache + the model's own bytes are."""
    _, _, auto = clean
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d = None: (4 * gib, 16 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d = None: 10 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d = None: 9 * gib)
    monkeypatch.delenv("LOCAL_RANK", raising = False)
    assert auto._budget() == (5 * gib, 16 * gib)
    assert auto._budget(9 * gib, 9 * gib) == (14 * gib, 16 * gib)


def test_import_installs_the_trainer_wrapper_while_auto_is_unresolved(clean, monkeypatch):
    """`import unsloth` then a plain transformers model: the wrapper that resolves auto must be installed."""
    from transformers import Trainer

    from test_fsdp2_native_trainer_init_any_loader_gloo import _load_launch

    _, _, auto = clean
    for name in ("unsloth", "unsloth.models", "unsloth.models._utils", "unsloth.fsdp2_launch"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    monkeypatch.setattr(Trainer, "__init__", Trainer.__init__)
    monkeypatch.setattr(Trainer, "_test_wrapped", False, raising = False)
    monkeypatch.setenv("UNSLOTH_PARALLEL", "auto")
    monkeypatch.setenv("WORLD_SIZE", "2")
    calls = []
    launch = _load_launch(calls)
    launch.install_native_fsdp2_trainer_init()
    assert calls == [Trainer]
    assert Trainer.__init__.__name__ == "_unsloth_trainer_init"
    auto._STATE.update(choice = "ddp")
    calls.clear()
    launch.install_native_fsdp2_trainer_init()
    auto._STATE.update(choice = None)
    monkeypatch.setenv("WORLD_SIZE", "1")
    launch.install_native_fsdp2_trainer_init()
    assert calls == []


@pytest.mark.parametrize(
    "name, extra, expected",
    [
        ("org/model", {}, "ddp"),  # 4-bit on load fits the budget
        ("org/model-bf16", {}, "fsdp2"),  # the loader loads a -bf16 repo in 16bit: does not fit
        (
            "org/model",
            {"quantization_config": object()},
            "fsdp2",
        ),  # precision not known here: not sized
    ],
)
def test_load_sizing_follows_the_loaders_precision(clean, name, extra, expected):
    mp, _, auto = clean
    # One 4096 x 4096 linear: ~8.5 MiB in 4-bit, 32 MiB in 16-bit; 25 MiB per rank (80% after the margin).
    tensors = [("model.layers.0.mlp.up_proj.weight", "BF16", (4096, 4096))]
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)
    mp.setattr(auto, "_world", lambda environ: 2)
    mp.setattr(auto, "_gather", lambda entry: [entry, entry])
    utils = types.ModuleType("unsloth.models._utils")
    utils.patch_gradient_accumulation_fix = lambda cls: None
    mp.setitem(sys.modules, "unsloth.models._utils", utils)
    for key in ("UNSLOTH_FSDP2", "UNSLOTH_PARALLEL_AUTO_RESOLVED"):
        mp.setenv(key, "")
        mp.delenv(key)
    mp.setenv("UNSLOTH_PARALLEL", "auto")
    mp.setenv("UNSLOTH_PARALLEL_AUTO_GB", str(25 / 1024))
    mp.setenv("WORLD_SIZE", "2")

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    assert auto.resolve_for_load(from_pretrained, (name,), dict(extra)) == expected, auto._STATE[
        "reason"
    ]


def _init(rank, world, port):
    import datetime

    import torch.distributed as dist

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    for key in ("UNSLOTH_FSDP2", "UNSLOTH_PARALLEL_AUTO_RESOLVED"):
        os.environ.pop(key, None)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )


def _decision_worker(rank, world, port, out, snapshot):
    """resolve_for_load on a from_pretrained-shaped loader, one case after another in one process group."""
    _init(rank, world, port)
    import torch.distributed as dist

    try:
        _load_native()
        # FSDP2 installs the Trainer wrapper through models._utils, which needs the GPU package.
        utils = types.ModuleType("unsloth.models._utils")
        utils.patch_gradient_accumulation_fix = lambda cls: None
        sys.modules["unsloth.models._utils"] = utils
        sys.modules["unsloth.models.loader_utils"] = _stub_name_mapping()
        sys.modules["unsloth.device_type"] = _stub_device_type()
        _, auto = _modules()
        _stub_loader_facts(auto, lambda obj, name, value, raising = False: setattr(obj, name, value))

        def from_pretrained(
            model_name = "unused",
            load_in_4bit = True,
            full_finetuning = False,
            **kwargs,
        ):
            return model_name

        res = {}
        for case, budgets in (
            ("fits", ("64", "64")),
            ("tight", ("1e-6", "1e-6")),
            ("split", ("64", "1e-6")),
        ):
            auto._STATE.update(choice = None, reason = None)
            os.environ.pop("UNSLOTH_FSDP2", None)
            os.environ.update(UNSLOTH_PARALLEL = "auto", UNSLOTH_PARALLEL_AUTO_GB = budgets[rank])
            if case == "fits":
                # Through the decorator every Unsloth from_pretrained carries (DDP: a plain load follows).
                load = importlib.import_module("unsloth.models.fsdp2_load")
                res["loaded"] = load.sharded_load_env(from_pretrained)(snapshot, load_in_4bit = False)
                choice = auto.resolved_choice()
            else:
                choice = auto.resolve_for_load(
                    from_pretrained, (snapshot,), {"load_in_4bit": False}
                )
            again = auto.resolve_for_load(from_pretrained, (snapshot,), {})  # once per process
            res[case] = dict(
                choice = choice,
                again = again,
                fsdp2_env = os.environ.get("UNSLOTH_FSDP2"),
                marker = os.environ.get("UNSLOTH_PARALLEL_AUTO_RESOLVED"),
                reason = auto._STATE["reason"],
            )
        out.put((rank, res))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        dist.destroy_process_group()


_SPAWN_TIMEOUT_S = 300


def _spawn(fn, *args):
    import torch.multiprocessing as mp

    from test_fsdp2_native_trainer_ckpt_gloo import _free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = mp.start_processes(
        fn, args = (2, _free_port(), out, *args), nprocs = 2, join = False, start_method = "spawn"
    )
    # Drain results while ranks run: a full result pipe blocks each rank's exit, so joining first hangs on Windows.
    results = {}
    deadline = time.monotonic() + _SPAWN_TIMEOUT_S
    while True:
        try:
            rank, r = out.get(timeout = 1)
            results[rank] = r
        except queue.Empty:
            pass
        if procs.join(timeout = 1 if len(results) == 2 else 0):
            break
        if time.monotonic() > deadline:
            for p in procs.processes:
                if p.is_alive():
                    p.kill()
            pytest.fail(
                f"gloo ranks still running after {_SPAWN_TIMEOUT_S} s: {sorted(results)} reported"
            )
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for r in results.values():
        assert "crash" not in r, r["crash"]
    return results


def test_ranks_agree_fits_ddp_tight_fsdp2_split_fsdp2():
    snapshot = _snapshot()
    results = _spawn(_decision_worker, snapshot)
    for rank, r in results.items():
        print("AUTO_DECISION", rank, r)
        assert r["loaded"] == snapshot, r  # the decorated load ran after the decision
        assert r["fits"]["choice"] == r["fits"]["again"] == "ddp", r
        assert r["fits"]["fsdp2_env"] == "0" and r["fits"]["marker"] == "ddp", r
        assert r["tight"]["choice"] == "fsdp2" and r["tight"]["fsdp2_env"] == "1", r
        assert r["split"]["choice"] == r["split"]["again"] == "fsdp2", r
        assert r["split"]["fsdp2_env"] == "1" and "disagree" in r["split"]["reason"], r
        assert "rank 1 needs" in r["split"]["reason"], r


def _rows():
    g = torch.Generator().manual_seed(0)
    rows = []
    for _ in range(8):
        ids = torch.randint(3, 100, (16,), generator = g)
        rows.append(
            {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
        )
    return rows


def _lora_model():
    import transformers
    from peft import LoraConfig, get_peft_model

    config = transformers.AutoConfig.from_pretrained(TINY)
    config.pad_token_id = None
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config, torch_dtype = torch.float32)
    model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.normal_(0, 0.02, generator = g)
    return model


def _e2e_worker(rank, world, port, out, tmp, budget_gb, expected):
    _init(rank, world, port)
    import torch.distributed as dist
    try:
        native = _load_native()
        from test_fsdp2_native_trainer_ckpt_gloo import _stub_unsloth_save
        from test_fsdp2_native_trainer_init_any_loader_gloo import _load_launch

        _stub_unsloth_save()
        _, auto = _modules()
        from torch.distributed.tensor import DTensor
        from torch.nn.parallel import DistributedDataParallel
        from transformers import Trainer, TrainingArguments

        res = {}
        for mode in ("auto", "explicit"):
            auto._STATE.update(choice = None, reason = None)
            for key in ("UNSLOTH_FSDP2", "UNSLOTH_PARALLEL", "UNSLOTH_PARALLEL_AUTO_GB"):
                os.environ.pop(key, None)
            if mode == "auto":
                os.environ.update(UNSLOTH_PARALLEL = "auto", UNSLOTH_PARALLEL_AUTO_GB = budget_gb)
            else:
                os.environ["UNSLOTH_FSDP2"] = "1" if expected == "fsdp2" else "0"
            # What `import unsloth` runs: the Trainer wrapper (the real _unsloth_trainer_init source) installs
            # under native FSDP2, and under auto while it is unresolved (a plain transformers model, no Unsloth load).
            installed = []
            _load_launch(installed).install_native_fsdp2_trainer_init()
            args = TrainingArguments(
                output_dir = os.path.join(tmp, mode),
                report_to = [],
                use_cpu = True,
                per_device_train_batch_size = 2,
                max_steps = STEPS,
                learning_rate = 1e-2,
                lr_scheduler_type = "constant",
                optim = "adamw_torch",
                weight_decay = 0.0,
                max_grad_norm = 1.0,
                save_strategy = "no",
                logging_steps = 1,
                disable_tqdm = True,
                dataloader_drop_last = True,
                seed = 0,
            )
            trainer = Trainer(model = _lora_model(), args = args, train_dataset = _rows())
            trainer.train()
            params = {
                n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
                for n, p in trainer.model.named_parameters()
                if "lora_" in n
            }
            res[mode] = dict(
                fsdp2_env = os.environ.get("UNSLOTH_FSDP2"),
                sharded = bool(native.is_native_fsdp2(trainer.model)),
                ddp = isinstance(trainer.model_wrapped, DistributedDataParallel),
                losses = [h["loss"] for h in trainer.state.log_history if "loss" in h],
                params = params,
                choice = auto._STATE["choice"],
                installed = bool(installed),
            )
        a, b = res["auto"], res["explicit"]
        out.put(
            (
                rank,
                dict(
                    auto = {k: v for k, v in a.items() if k != "params"},
                    explicit = {k: v for k, v in b.items() if k != "params"},
                    n_params = len(a["params"]),
                    max_diff = max(
                        (a["params"][n] - b["params"][n]).abs().max().item() for n in a["params"]
                    ),
                ),
            )
        )
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("budget_gb, expected", [("64", "ddp"), ("1e-6", "fsdp2")])
def test_auto_trains_like_the_explicit_layout_it_picked(tmp_path, budget_gb, expected):
    pytest.importorskip("peft")
    _snapshot()
    results = _spawn(_e2e_worker, str(tmp_path), budget_gb, expected)
    for rank, r in results.items():
        print("AUTO_E2E", rank, r)
        a, b = r["auto"], r["explicit"]
        assert a["installed"] and a["choice"] == expected, r
        assert a["fsdp2_env"] == b["fsdp2_env"] == ("1" if expected == "fsdp2" else "0"), r
        assert a["sharded"] == b["sharded"] == (expected == "fsdp2"), r
        assert a["ddp"] == b["ddp"] == (expected == "ddp"), r
        assert len(a["losses"]) == STEPS and a["losses"] == b["losses"], r
        assert r["n_params"] > 0 and r["max_diff"] == 0.0, r


@pytest.mark.parametrize("base", [r"\\evil.example\share\model", "//evil.example/share/model"])
def test_hub_adapter_network_share_base_is_refused_before_any_probe(clean, base):
    """A Hub adapter's UNC base_model_name_or_path must not reach get_model_name / a filesystem probe while
    sizing (Windows: SMB + NTLM to a host the repo chose); the loaders refuse it the same way."""
    mp, _, auto = clean
    windows_share = lambda p: p.replace("\\", "/").startswith(
        "//"
    )  # the Windows answer, on any host
    mp.setitem(
        sys.modules,
        "unsloth_zoo.vision_utils",
        types.SimpleNamespace(_is_network_share = windows_share),
    )
    calls, fetched = [], []
    mp.setitem(sys.modules, "unsloth.models.loader_utils", _stub_name_mapping(calls = calls))
    mp.setattr(auto, "_peft_base", lambda name, call, revision: base)

    def tensors(name, **kwargs):
        fetched.append(name)
        return [("model.layers.0.mlp.up_proj.weight", "BF16", (64, 64))]

    _auto_env(mp, auto, budget_mib = 25)
    mp.setattr(auto, "_checkpoint_tensors", tensors)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("someone/adapter",), {"load_in_4bit": False})
    assert base not in fetched and all(name != base for name, _ in calls), (fetched, calls)
    assert got == "fsdp2" and "network share" in auto._STATE["reason"], auto._STATE["reason"]


_MOE_TINY = (
    "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "hf-internal-testing/tiny-random-OlmoeForCausalLM",
    "hf-internal-testing/tiny-random-MixtralForCausalLM",
    "trl-internal-testing/tiny-GptOssForCausalLM",
)


def _meta_checkpoint(repo):
    """(name, "BF16", shape) for every tensor of `repo`'s config built on the meta device: the layout a
    checkpoint saved by this transformers has (3-D expert stacks on 5.x, and gpt-oss on 4.x too)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from tests._tiny_fixture_revisions import revision

    config = AutoConfig.from_pretrained(repo, revision = revision(repo))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, torch_dtype = torch.bfloat16)
    return [(k, "BF16", tuple(v.shape)) for k, v in model.state_dict().items()]


@pytest.mark.parametrize("repo", _MOE_TINY, ids = lambda r: r.split("tiny-")[-1])
def test_fused_expert_stacks_size_like_per_expert_linears(clean, repo):
    """A 3-D expert stack [E, a, b] is E linears: it quantizes on a 4-bit load and its expert LoRA is
    r * E * (a + b), exactly what the same checkpoint saved as E 2-D weights is sized at. It was priced at
    2 bytes per element in 4-bit (about 3.6x a Qwen3-30B-A3B-like checkpoint) with no LoRA."""
    _, _, auto = clean
    fused = _meta_checkpoint(repo)
    stacks = {k for k, _, s in fused if len(s) == 3 and "expert" in k.lower()}
    if not stacks:
        pytest.skip(f"{repo} has per-expert 2-D weights under this transformers")
    split = []
    for key, dt, shape in fused:
        if key in stacks:
            stem = key[: -len(".weight")] if key.endswith(".weight") else key
            split += [(f"{stem}.{e}.weight", dt, shape[1:]) for e in range(shape[0])]
        else:
            split.append((key, dt, shape))
    for kwargs in (
        {},
        {"load_in_4bit": True, "skip_modules": []},
        # bnb 8-bit replaces nn.Linear only: a fused stack stays dense, like split experts it skips.
        {"load_in_8bit": True, "skip_modules": []},
    ):
        w_fused, lora_fused = auto.checkpoint_estimate(fused, **kwargs)
        split_kwargs = dict(kwargs)
        if kwargs.get("load_in_8bit"):
            split_kwargs["skip_modules"] = sorted(stacks)
        w_split, lora_split = auto.checkpoint_estimate(split, **split_kwargs)
        assert lora_fused == lora_split > 0, kwargs
        # int() per tensor: at most one byte per expert apart.
        assert abs(w_fused - w_split) <= sum(1 for k, _, _ in split if k not in dict.fromkeys(
            k for k, _, _ in fused)), (kwargs, w_fused, w_split)  # fmt: skip


def test_fp8_and_int8_checkpoints_count_their_stored_bytes(clean):
    """F8_* weights load as FP8 (1 byte) and keep their own quantization on a 4-bit request; an explicit
    16-bit or full finetuning load dequantizes them. I8 (bitsandbytes 8-bit) holds one code per byte."""
    _, _, auto = clean
    n = 4096 * 4096
    fp8 = [
        ("model.layers.0.mlp.down_proj.weight", "F8_E4M3", (4096, 4096)),
        ("model.layers.0.mlp.down_proj.weight_scale_inv", "F32", (32, 32)),
        ("model.layers.0.self_attn.q_proj.weight", "BF16", (4096, 4096)),
    ]
    scale = 4 * 32 * 32  # the block scales stay float32
    w16, lora = auto.checkpoint_estimate(fp8)
    assert w16 == n + scale + 2 * n
    assert lora == 2 * 16 * (4096 + 4096)
    # bitsandbytes is off for an FP8 checkpoint: the BF16 linear is not quantized either.
    assert auto.checkpoint_estimate(fp8, load_in_4bit = True, skip_modules = [])[0] == w16
    assert auto.checkpoint_estimate(fp8, fp8 = "dequantized")[0] == 2 * n + 2 * 32 * 32 + 2 * n
    # A dequantizing device keeps bitsandbytes off too: nothing is NF4.
    assert (
        auto.checkpoint_estimate(fp8, fp8 = "dequantized", load_in_4bit = True, skip_modules = [])[0]
        == 2 * n + 2 * 32 * 32 + 2 * n
    )
    # fp8 -> NF4: the FP8 linear quantizes, the checkpoint's BF16 linear stays dense unless "nf4_all".
    nf4 = dict(load_in_4bit = True, skip_modules = [])
    assert auto.checkpoint_estimate(fp8, fp8 = "nf4", **nf4)[0] == int(n * 0.53) + 2 * 32 * 32 + 2 * n
    assert auto.checkpoint_estimate(fp8, fp8 = "nf4_all", **nf4)[0] == 2 * int(n * 0.53) + 2 * 32 * 32
    # A 3-D FP8 expert stack: its block scales are float32 tensors, not linears with LoRA.
    stack = [
        ("model.layers.0.mlp.experts.down_proj", "F8_E4M3", (8, 256, 128)),
        ("model.layers.0.mlp.experts.down_proj_scale_inv", "F32", (8, 2, 1)),
    ]
    w_stack, lora_stack = auto.checkpoint_estimate(stack, load_in_4bit = True, skip_modules = [])
    assert w_stack == 8 * 256 * 128 + 4 * 8 * 2
    assert lora_stack == 16 * 8 * (256 + 128)
    int8 = [
        ("model.layers.0.mlp.up_proj.weight", "I8", (4096, 4096)),
        ("model.layers.0.mlp.up_proj.SCB", "F32", (4096,)),
    ]
    w8, lora8 = auto.checkpoint_estimate(int8, hidden_size = 4096)
    assert w8 == n + 4 * 4096
    assert lora8 == 16 * (4096 + 4096)
    assert auto.checkpoint_estimate(int8, full_finetuning = True)[1] == n + 4096


@pytest.mark.parametrize(
    "kept, extra, want",
    [
        (True, {}, "ddp"),  # FP8 compute: 16 MiB of FP8 weights fit 25 MiB
        (False, {}, "fsdp2"),  # below sm89 / CPU: transformers dequantizes to 32 MiB of 16-bit
        (True, {"load_in_16bit": True}, "fsdp2"),  # an explicit 16-bit load dequantizes
    ],
    ids = ["fp8_device", "dequantizing_device", "load_in_16bit"],
)
def test_fp8_load_sizing_follows_the_device(clean, kept, extra, want):
    mp, _, auto = clean
    _auto_env(mp, auto, budget_mib = 25)
    mp.setattr(
        auto,
        "_checkpoint_tensors",
        lambda name, **kwargs: [("model.layers.0.mlp.up_proj.weight", "F8_E4M3", (4096, 4096))],
    )
    mp.setattr(auto, "_fp8_kept_on_load", lambda: kept, raising = False)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(
        from_pretrained, ("org/model-fp8",), {"load_in_4bit": False, **extra}
    )
    assert got == want, auto._STATE["reason"]


@pytest.mark.parametrize(
    "kwargs, env, want",
    [
        ({"load_in_4bit": True}, None, "ddp"),  # explicit 4bit: fp8 -> NF4, 17 MiB fits 30 MiB
        ({}, None, "fsdp2"),  # the default 4bit flag keeps the 32 MiB of FP8 weights
        ({}, "1", "ddp"),  # UNSLOTH_FP8_TO_NF4=1 arms it without an explicit flag
        ({"load_in_4bit": True}, "0", "fsdp2"),  # turned off: FP8 kept
        ({"load_in_4bit": True, "_kept": False}, None, "ddp"),  # NF4 needs no FP8 compute (A100)
        (
            {"load_in_4bit": True, "_quant": None},
            None,
            "fsdp2",
        ),  # not block FP8: the loader keeps FP8
        (
            {"load_in_4bit": True, "_quant": {"expert_dtype": "mxfp4"}},
            None,
            "fsdp2",
        ),  # packed experts
    ],
    ids = [
        "explicit_4bit",
        "default_flag",
        "env_force",
        "env_off",
        "no_fp8_compute",
        "not_block_fp8",
        "packed_experts",
    ],
)
def test_fp8_to_nf4_load_is_sized_in_4bit(clean, kwargs, env, want):
    mp, _, auto = clean
    _auto_env(mp, auto, budget_mib = 30)
    if env is None:
        mp.delenv("UNSLOTH_FP8_TO_NF4", raising = False)
    else:
        mp.setenv("UNSLOTH_FP8_TO_NF4", env)
    mp.setattr(
        auto,
        "_checkpoint_tensors",
        lambda name, **kw: [("model.layers.0.mlp.up_proj.weight", "F8_E4M3", (4096, 8192))],
    )
    mp.setattr(auto, "_fp8_kept_on_load", lambda: kept, raising = False)
    kwargs = dict(kwargs)
    quant = kwargs.pop("_quant", {"quant_method": "fp8", "weight_block_size": [128, 128]})
    kept = kwargs.pop("_kept", True)
    stub = types.ModuleType("unsloth.models.fp8_to_nf4")
    stub.fp8_to_nf4_unavailable_reason = lambda: None
    stub.fp8_block_quantization_config = lambda config: quant
    stub._PACKED_EXPERT_DTYPES = ("fp4", "mxfp4", "nvfp4", "int4")
    stub._checkpoint_expert_dtype = lambda config, quant: str(
        quant.get("expert_dtype") or ""
    ).lower()
    mp.setitem(sys.modules, "unsloth.models.fp8_to_nf4", stub)
    mistral = types.ModuleType("unsloth.models.mistral_format")
    mistral.mistral_format_conversions_active = lambda: False
    mp.setitem(sys.modules, "unsloth.models.mistral_format", mistral)
    mp.setattr(auto, "_config", lambda name, call, revision: object())

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kw,
    ):
        return model_name

    got = auto.resolve_for_load(from_pretrained, ("org/model-fp8",), kwargs)
    assert got == want, auto._STATE["reason"]


# DDP + offload_layers = "auto" instead of sharded FSDP2 for a LoRA load that does not fit one GPU.
_GiB = 1024**3
# One 8 GiB 16-bit linear (plus its fresh r = 16 adapter): with the 20% margin it fits a 10.1 GiB budget.
_BIG = [("model.layers.0.mlp.up_proj.weight", "BF16", (32768, 131072))]


def _offload_env(
    mp,
    auto,
    budget_gib = 7.5,
    nvlink = False,
    host_gib = 64,
    cuda = None,
    local_world = 2,
    quant_method = None,
):
    _auto_env(mp, auto, budget_mib = budget_gib * 1024)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: _BIG)
    mp.setattr(auto, "_discrete_cuda_why", lambda: cuda, raising = False)
    mp.setattr(auto, "_nvlink_active", lambda: nvlink, raising = False)
    # Host-independent: answer as a CUDA host; on a ROCm test host the real probe reads KFD.
    mp.setattr(auto, "_gpu_link", lambda: (nvlink, "NVLink", "NVML"), raising = False)
    mp.setattr(auto, "_host_share", lambda: int(host_gib * _GiB), raising = False)
    mp.setattr(auto, "_local_world", lambda: local_world, raising = False)
    mp.setattr(
        auto, "_checkpoint_quant_method", lambda name, call, revision: quant_method, raising = False
    )
    mp.delenv("UNSLOTH_PARALLEL_AUTO_OFFLOAD", raising = False)


class _DefaultDeviceMap(str):
    """Stands in for loader_utils.DEFAULT_DEVICE_MAP, the loaders' own device_map default."""


def _from_pretrained(
    model_name = "x",
    load_in_4bit = True,
    full_finetuning = False,
    fast_inference = False,
    device_map = _DefaultDeviceMap("sequential"),
    **kwargs,
):
    return model_name


def test_tight_lora_load_streams_under_ddp_instead_of_fsdp2(clean):
    """About 2 GiB over a 7.5 GiB budget, no NVLink, host RAM to spare: DDP with offload_layers = "auto"
    (Kaggle 2x T4, Qwen3-8B 16-bit LoRA: 12.3 s/step vs 18.8 s/step for sharded FSDP2)."""
    mp, _, auto = clean
    _offload_env(mp, auto)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp", auto._STATE[
        "reason"
    ]
    assert kwargs["offload_layers"] == "auto", kwargs
    assert (
        os.environ["UNSLOTH_FSDP2"] == "0" and os.environ["UNSLOTH_PARALLEL_AUTO_RESOLVED"] == "ddp"
    )
    assert "offload_layers = 'auto'" in auto._STATE["reason"] and "PCIe" in auto._STATE["reason"]
    # A caller's own "auto" is kept, and nothing is added to a load that fits.
    auto._STATE.update(choice = None, reason = None)
    kwargs = {"load_in_4bit": False, "offload_layers": "auto"}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp"
    assert kwargs["offload_layers"] == "auto"
    auto._STATE.update(choice = None, reason = None)
    _offload_env(mp, auto, budget_gib = 64)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp"
    assert "offload_layers" not in kwargs and "fits on every rank" in auto._STATE["reason"]


@pytest.mark.parametrize(
    "setup, kwargs, why",
    [
        ({"nvlink": True}, {}, "NVLink"),
        ({"nvlink": None}, {}, "NVML could not tell"),
        ({"host_gib": 4}, {}, "host RAM per local rank"),
        ({"budget_gib": 4}, {}, "over half"),
        ({"local_world": 1}, {}, "the launch spans more than one node"),
        ({"cuda": "block swap here needs an NVIDIA CUDA GPU"}, {}, "NVIDIA CUDA GPU"),
        ({}, {"offload_layers": 0}, "offload_layers = 0 was passed"),
        ({}, {"device_map": "balanced"}, "device_map = 'balanced'"),
        ({"budget_gib": 3.5}, {"load_in_8bit": True}, "load_in_8bit"),  # 4.1 GiB in 8-bit
        ({}, {"state_dict": {}}, "state_dict"),
        ({"env": True}, {}, "UNSLOTH_PARALLEL_AUTO_OFFLOAD=0"),
        # What the loaders refuse or do not plan, so offload_layers = "auto" would load every layer on the GPU.
        ({}, {"num_labels": 3}, "num_labels"),
        ({}, {"config": object()}, "caller-supplied config"),
        ({}, {"auto_model": object()}, "auto_model"),
        ({}, {"text_only": True}, "text_only"),
        ({}, {"qat_scheme": "int4"}, "qat_scheme"),
        ({"quant_method": "gptq"}, {}, "gptq checkpoints"),
        ({"quant_method": "compressed-tensors"}, {}, "compressed-tensors checkpoints"),
    ],
)
def test_streamed_ddp_is_refused_where_fsdp2_is_the_safer_layout(clean, setup, kwargs, why):
    mp, _, auto = clean
    setup = dict(setup)
    env = setup.pop("env", False)
    _offload_env(mp, auto, **setup)
    if env:
        mp.setenv("UNSLOTH_PARALLEL_AUTO_OFFLOAD", "0")
    kwargs = {"load_in_4bit": False, **kwargs}
    before = dict(kwargs)
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "fsdp2", auto._STATE[
        "reason"
    ]
    assert kwargs == before, kwargs  # nothing injected
    assert os.environ["UNSLOTH_FSDP2"] == "1"
    assert why in auto._STATE["reason"], auto._STATE["reason"]


def test_explicit_offload_count_takes_ddp_since_fsdp2_refuses_block_swap(clean):
    mp, _, auto = clean
    _offload_env(mp, auto, budget_gib = 4, nvlink = True)
    kwargs = {"load_in_4bit": False, "offload_layers": 6}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp", auto._STATE[
        "reason"
    ]
    assert kwargs["offload_layers"] == 6 and "native FSDP2 refuses" in auto._STATE["reason"]


def test_offload_plan_arithmetic(clean, monkeypatch):
    _, _, auto = clean
    monkeypatch.setattr(auto, "_host_share", lambda: 16 * _GiB)
    monkeypatch.setattr(auto, "_nvlink_active", lambda: False)
    monkeypatch.setattr(auto, "_gpu_link", lambda: (False, "NVLink", "NVML"), raising = False)
    monkeypatch.setattr(auto, "_local_world", lambda: 1)
    monkeypatch.setattr(auto, "_world", lambda environ: 1)
    # 4 GiB over of 10 GiB of weights: 1.5 x 4 + 4 = 10 GiB of host RAM, 16 available.
    assert auto._offload_plan(10 * _GiB, 20 * _GiB, 16 * _GiB, None)[0] is True
    assert auto._offload_plan(10 * _GiB, 22 * _GiB, 16 * _GiB, None)[0] is False  # 6 GiB > half
    monkeypatch.setattr(auto, "_host_share", lambda: 9 * _GiB)
    assert auto._offload_plan(10 * _GiB, 20 * _GiB, 16 * _GiB, None)[0] is False
    assert auto._offload_plan(10 * _GiB, 20 * _GiB, 16 * _GiB, "why") == (False, "why")


def test_nvlink_probe_answers_without_raising():
    _, auto = _modules()
    assert auto._nvlink_active() in (True, False, None)
    assert auto._gpu_link()[0] in (True, False, None)


def _offload_worker(rank, world, port, out, nvlink_by_rank):
    """Through the decorator every Unsloth from_pretrained carries: what the loader receives under auto."""
    _init(rank, world, port)
    import torch.distributed as dist

    try:
        _load_native()
        utils = types.ModuleType("unsloth.models._utils")
        utils.patch_gradient_accumulation_fix = lambda cls: None
        sys.modules["unsloth.models._utils"] = utils
        sys.modules["unsloth.models.loader_utils"] = _stub_name_mapping()
        sys.modules["unsloth.device_type"] = _stub_device_type()
        _, auto = _modules()
        _stub_loader_facts(auto, lambda obj, name, value, raising = False: setattr(obj, name, value))
        auto._checkpoint_tensors = lambda *a, **k: _BIG
        auto._discrete_cuda_why = lambda: None
        auto._host_share = lambda: 64 * _GiB
        auto._nvlink_active = lambda: nvlink_by_rank[rank]
        auto._gpu_link = lambda: (nvlink_by_rank[rank], "NVLink", "NVML")
        auto._checkpoint_quant_method = lambda name, call, revision: None
        auto._STATE.update(choice = None, reason = None)
        os.environ.update(UNSLOTH_PARALLEL = "auto", UNSLOTH_PARALLEL_AUTO_GB = "7.5")
        seen = {}

        def from_pretrained(
            model_name = "x",
            load_in_4bit = True,
            **kwargs,
        ):
            seen.update(kwargs)
            return model_name

        load = importlib.import_module("unsloth.models.fsdp2_load")
        load.sharded_load_env(from_pretrained)("org/model", load_in_4bit = False)
        out.put(
            (
                rank,
                dict(
                    choice = auto.resolved_choice(),
                    loader_kwargs = dict(seen),
                    fsdp2_env = os.environ.get("UNSLOTH_FSDP2"),
                    reason = auto._STATE["reason"],
                ),
            )
        )
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "nvlink_by_rank, expected",
    [((False, False), "ddp"), ((False, None), "fsdp2")],
)
def test_ranks_agree_on_the_streamed_ddp_layout(nvlink_by_rank, expected):
    results = _spawn(_offload_worker, nvlink_by_rank)
    for rank, r in results.items():
        print("AUTO_OFFLOAD", rank, r)
        assert r["choice"] == expected, r
        assert r["fsdp2_env"] == ("0" if expected == "ddp" else "1"), r
        assert r["loader_kwargs"].get("offload_layers") == (
            "auto" if expected == "ddp" else None
        ), r
    if expected == "fsdp2":
        assert "NVML could not tell" in results[0]["reason"], results[0]["reason"]


def test_fp8_and_int32_packed_checkpoints_are_not_streamed(clean):
    _, _, auto = clean
    fp8 = [("a.weight", "F8_E4M3", (8, 8))]
    gptq = [("a.qweight", "I32", (8, 8))]
    assert "FP8" in auto._checkpoint_block_swap_refusal("x", {}, None, fp8, ["llama"])
    assert "GPTQ" in auto._checkpoint_block_swap_refusal("x", {}, None, gptq, ["llama"])


def test_child_inherits_the_streamed_ddp_layout(clean):
    """A parent that streamed its load exports the marker; the child's first load streams too, once."""
    mp, env, auto = clean
    _offload_env(mp, auto)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp"
    assert os.environ.get("UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED") == "1"
    environ = {
        "UNSLOTH_PARALLEL": "auto",
        "UNSLOTH_FSDP2": "0",
        "UNSLOTH_PARALLEL_AUTO_RESOLVED": "ddp",
        "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED": "1",
        "WORLD_SIZE": "2",
    }
    auto._STATE.update(choice = None, reason = None, offload = False)
    env.apply_parallel_env(environ)
    child = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), child) == "ddp"
    assert child["offload_layers"] == "auto"
    second = {"load_in_4bit": False}
    auto.resolve_for_load(_from_pretrained, ("org/model",), second)
    assert "offload_layers" not in second  # only the first load
    # Without the marker an inherited DDP adds nothing.
    auto._STATE.update(choice = None, reason = None, offload = False)
    env.apply_parallel_env({**environ, "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED": ""})
    plain = {"load_in_4bit": False}
    auto.resolve_for_load(_from_pretrained, ("org/model",), plain)
    assert "offload_layers" not in plain


def test_streamed_ddp_refuses_loads_without_checkpointing(clean):
    """Block swap needs gradient checkpointing: a load that turns it off keeps FSDP2."""
    _, _, auto = clean
    for off in (False, 0):
        why = auto._block_swap_refusal({"use_gradient_checkpointing": off})
        assert why is not None and "gradient checkpointing" in why, why
    for on in ("unsloth", True):
        why = auto._block_swap_refusal({"use_gradient_checkpointing": on})
        assert why is None or "gradient checkpointing" not in why, why


def test_streamed_ddp_needs_the_zoo_streaming_functions(clean, tmp_path, monkeypatch):
    """A zoo that ships block_swap.py without load_layers_to_host / plan_block_swap would load every layer."""
    _, _, auto = clean
    pkg = tmp_path / "unsloth_zoo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "block_swap.py").write_text("def swap():\n    pass\n")
    (pkg / "device_map_planner.py").write_text("def plan_block_swap(*a):\n    pass\n")
    spec = types.SimpleNamespace(origin = str(pkg / "__init__.py"))
    monkeypatch.setattr(auto.importlib.util, "find_spec", lambda name: spec)
    assert "load_layers_to_host" in auto._block_swap_refusal({})
    (pkg / "block_swap.py").write_text("def load_layers_to_host(n):\n    pass\n")
    (pkg / "device_map_planner.py").write_text("x = 1\n")
    assert "plan_block_swap" in auto._block_swap_refusal({})
    (pkg / "device_map_planner.py").write_text("def plan_block_swap(*a):\n    pass\n")
    why = auto._block_swap_refusal({})
    assert why is None or "unsloth_zoo" not in why, why


def test_streamed_ddp_refuses_an_explicit_null_device_map(clean):
    """device_map = None is not replaced with the rank's GPU, so block swap would plan zero layers."""
    _, _, auto = clean
    why = auto._block_swap_refusal({"device_map": None})
    assert why is not None and "device_map" in why, why


_MOE_CONFIGS = {
    "Qwen/Qwen3-30B-A3B": dict(
        model_type = "qwen3_moe", layers = 48, hidden = 2048, heads = 32, kv = 4, head_dim = 128,
        vocab = 151936, experts = 128, inter = 768, key = "num_experts", mlp = "mlp",
        w = ("gate_proj", "up_proj", "down_proj"), qk_norm = 128,
    ),
    "allenai/OLMoE-1B-7B-0125-Instruct": dict(
        model_type = "olmoe", layers = 16, hidden = 2048, heads = 16, kv = 16, head_dim = 128,
        vocab = 50304, experts = 64, inter = 1024, key = "num_experts", mlp = "mlp",
        w = ("gate_proj", "up_proj", "down_proj"), qk_norm = 2048,
    ),
    "mistralai/Mixtral-8x7B-v0.1": dict(
        model_type = "mixtral", layers = 32, hidden = 4096, heads = 32, kv = 8, head_dim = 128,
        vocab = 32000, experts = 8, inter = 14336, key = "num_local_experts", mlp = "block_sparse_moe",
        w = ("w1", "w3", "w2"), qk_norm = 0,
    ),
}  # fmt: skip


def _moe_header(c):
    h, out = c["hidden"], []
    out += [
        ("model.embed_tokens.weight", "BF16", (c["vocab"], h)),
        ("lm_head.weight", "BF16", (c["vocab"], h)),
    ]
    out.append(("model.norm.weight", "BF16", (h,)))
    q, kv = c["heads"] * c["head_dim"], c["kv"] * c["head_dim"]
    for i in range(c["layers"]):
        p = f"model.layers.{i}"
        out += [
            (f"{p}.self_attn.q_proj.weight", "BF16", (q, h)),
            (f"{p}.self_attn.k_proj.weight", "BF16", (kv, h)),
            (f"{p}.self_attn.v_proj.weight", "BF16", (kv, h)),
            (f"{p}.self_attn.o_proj.weight", "BF16", (h, q)),
            (f"{p}.input_layernorm.weight", "BF16", (h,)),
            (f"{p}.post_attention_layernorm.weight", "BF16", (h,)),
            (f"{p}.{c['mlp']}.gate.weight", "BF16", (c["experts"], h)),
        ]
        if c["qk_norm"]:
            out += [(f"{p}.self_attn.q_norm.weight", "BF16", (c["qk_norm"],))] * 2
        gate, up, down = c["w"]
        for e in range(c["experts"]):
            x = f"{p}.{c['mlp']}.experts.{e}"
            out += [
                (f"{x}.{gate}.weight", "BF16", (c["inter"], h)),
                (f"{x}.{up}.weight", "BF16", (c["inter"], h)),
                (f"{x}.{down}.weight", "BF16", (h, c["inter"])),
            ]
    return out


def _ep_env(
    mp,
    auto,
    repo,
    budget_gib = 15,
    model_type = None,
    local_world = 2,
):
    _auto_env(mp, auto, budget_mib = budget_gib * 1024)
    for key in ("UNSLOTH_EP_SIZE", "UNSLOTH_PARALLEL_AUTO_EP"):
        mp.setenv(key, "")
        mp.delenv(key)
    if repo in _MOE_CONFIGS:
        c = _MOE_CONFIGS[repo]
        header = _moe_header(c)
        config = types.SimpleNamespace(**{c["key"]: c["experts"]}, quantization_config = None)
        model_type = model_type or c["model_type"]
    else:
        header, config, model_type = _BIG, types.SimpleNamespace(quantization_config = None), "llama"
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: header)
    mp.setattr(auto, "_config", lambda name, call, revision: config, raising = False)
    _stub_loader_facts(auto, mp.setattr, model_types = (model_type,))
    mp.setattr(auto, "_local_world", lambda: local_world, raising = False)
    mp.setattr(auto, "_fused_experts_transformers", lambda: True, raising = False)


def _ep_load(auto, repo, **kwargs):
    kwargs = {"load_in_4bit": True, **kwargs}
    return auto.resolve_for_load(_from_pretrained, (repo,), kwargs), auto._STATE["reason"]


def test_ep_headers_size_like_the_hub_checkpoints(clean):
    _, _, auto = clean
    want = {"Qwen/Qwen3-30B-A3B": 15.94, "allenai/OLMoE-1B-7B-0125-Instruct": 3.70,
            "mistralai/Mixtral-8x7B-v0.1": 23.41}  # fmt: skip
    for repo, gib in want.items():
        w, _ = auto.checkpoint_estimate(
            _moe_header(_MOE_CONFIGS[repo]), load_in_4bit = True,
            skip_modules = _real_quant_skip_modules([_MOE_CONFIGS[repo]["model_type"]]),
        )  # fmt: skip
        assert abs(w / _GiB - gib) < 0.05, (repo, w / _GiB)


def test_ep_picked_when_ddp_does_not_fit_and_half_the_experts_do(clean):
    mp, env, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24)
    got, reason = _ep_load(auto, "Qwen/Qwen3-30B-A3B")
    assert got == "ep", reason
    assert os.environ["UNSLOTH_EP_SIZE"] == "2" and os.environ["UNSLOTH_FSDP2"] == "0"
    assert os.environ["UNSLOTH_PARALLEL_AUTO_RESOLVED"] == "ep"
    assert "picked expert parallel ep=2" in reason and "64 of the 128 routed experts" in reason
    assert "UNSLOTH_PARALLEL_AUTO_EP=0" in reason, reason
    environ = {k: os.environ[k] for k in ("UNSLOTH_PARALLEL", "UNSLOTH_FSDP2", "UNSLOTH_EP_SIZE",
                                         "UNSLOTH_PARALLEL_AUTO_RESOLVED", "WORLD_SIZE")}  # fmt: skip
    auto._STATE.update(choice = None, reason = None)
    env.apply_parallel_env(environ)
    assert auto.resolved_choice() == "ep"
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: pytest.fail("the child sized again"))
    assert _ep_load(auto, "Qwen/Qwen3-30B-A3B")[0] == "ep"
    for bad in ({"UNSLOTH_EP_SIZE": ""}, {"UNSLOTH_FSDP2": "1"}):
        auto._STATE.update(choice = None, reason = None)
        with pytest.raises(ValueError):
            env.apply_parallel_env({**environ, **bad})


def test_ep_preferred_over_streamed_ddp(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24)
    mp.setattr(auto, "_discrete_cuda_why", lambda: None, raising = False)
    mp.setattr(auto, "_nvlink_active", lambda: False, raising = False)
    mp.setattr(auto, "_host_share", lambda: 512 * _GiB, raising = False)
    mp.setattr(auto, "_block_swap_refusal", lambda call: None, raising = False)
    kwargs = {"load_in_4bit": True}
    assert auto.resolve_for_load(_from_pretrained, ("Qwen/Qwen3-30B-A3B",), kwargs) == "ep"
    assert (
        "offload_layers" not in kwargs
        and "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED" not in os.environ
    )


def test_ep_not_picked_when_half_the_experts_still_do_not_fit(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 15)
    got, reason = _ep_load(auto, "Qwen/Qwen3-30B-A3B")
    assert got == "fsdp2" and "UNSLOTH_EP_SIZE" not in os.environ, reason
    assert "no expert parallel: expert parallel ep=2 would still need" in reason, reason


def test_moe_that_fits_stays_ddp(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, "allenai/OLMoE-1B-7B-0125-Instruct", budget_gib = 15)
    got, reason = _ep_load(auto, "allenai/OLMoE-1B-7B-0125-Instruct")
    assert got == "ddp" and "UNSLOTH_EP_SIZE" not in os.environ, reason
    assert "expert parallel" not in reason


@pytest.mark.parametrize("budget_gib", [15, 24])
def test_moe_without_an_ep_parity_run_keeps_todays_choice(clean, budget_gib):
    mp, _, auto = clean
    _ep_env(mp, auto, "mistralai/Mixtral-8x7B-v0.1", budget_gib = budget_gib, model_type = "jetmoe")
    got, reason = _ep_load(auto, "mistralai/Mixtral-8x7B-v0.1")
    assert got == "fsdp2" and "UNSLOTH_EP_SIZE" not in os.environ, reason
    assert "no expert parallel parity run covers jetmoe" in reason


def test_every_auto_family_has_a_parity_run():
    """The list Automatic picks from and the gloo runs that compare expert parallel with one process."""
    import ast

    from unsloth import parallel_auto, parallel_capabilities

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_ep_moe_families_gloo.py")
    with open(path, encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    ran = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "FAMILIES":
            ran |= {k.value for k in node.value.keys}
        elif isinstance(target, ast.Subscript) and target.value.id == "FAMILIES":
            ran.add(target.slice.value)
    auto = set(parallel_auto._EP_AUTO_FAMILIES)
    assert auto <= ran, auto - ran
    assert not auto & set(parallel_capabilities._EP_BLOCKED_FAMILIES)


@pytest.mark.parametrize("model_type", ["gemma4", "qwen4_moe", "qwen4_exp", "mixtral"])
def test_ep_picked_for_families_whose_parity_run_came_later(clean, model_type):
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24, model_type = model_type)
    got, reason = _ep_load(auto, "Qwen/Qwen3-30B-A3B")
    assert got == "ep" and os.environ["UNSLOTH_EP_SIZE"] == "2", reason


def test_ep_estimate_has_no_ddp_bucket_for_the_expert_lora(clean):
    mp, _, auto = clean
    header = _moe_header(_MOE_CONFIGS["Qwen/Qwen3-30B-A3B"])
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24)
    sizing = dict(load_in_4bit = True, load_in_8bit = False, full_finetuning = False, dtype_bytes = 2,
                  skip_modules = [], hidden_size = 2048, fp8 = "kept")  # fmt: skip
    weights, trainable = auto.checkpoint_estimate(header, **sizing)
    probe = {}
    auto._ep_probe(
        probe,
        {},
        "Qwen/Qwen3-30B-A3B",
        None,
        header,
        ["qwen3_moe"],
        None,
        sizing,
        weights,
        trainable,
    )
    _, lora = auto.checkpoint_estimate(
        [t for t in header if auto._is_routed_expert(t[0])], **sizing
    )
    rest, local = trainable - lora, lora // 2
    moments = auto.optimizer_state_bytes()
    assert probe["ep"]["state"] == rest * (8 + moments) + local * (4 + moments)


def test_dense_model_is_unchanged(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, "org/dense", budget_gib = 7.5)
    got, reason = _ep_load(auto, "org/dense", load_in_4bit = False)
    assert (
        got == "fsdp2" and "expert parallel" not in reason and "UNSLOTH_EP_SIZE" not in os.environ
    )


def test_ep_kill_switch(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24)
    mp.setenv("UNSLOTH_PARALLEL_AUTO_EP", "0")
    got, reason = _ep_load(auto, "Qwen/Qwen3-30B-A3B")
    assert (
        got == "fsdp2" and "UNSLOTH_EP_SIZE" not in os.environ and "expert parallel" not in reason
    )


@pytest.mark.parametrize(
    "setup, kwargs, why",
    [
        ({}, {"offload_layers": "auto"}, "offload_layers = 'auto' asks for block swap"),
        ({}, {"full_finetuning": True}, "full finetuning is not sized"),
        ({}, {"load_in_8bit": True}, "expert parallel does not load load_in_8bit"),
        ({}, {"float8_training": True}, "expert parallel does not train float8_training"),
        ({}, {"qat_scheme": "int4"}, "qat_scheme was passed"),
        ({"local_world": 1}, {}, "the launch spans more than one node"),
        ({"model_type": "jetmoe"}, {}, "no expert parallel parity run covers jetmoe"),
    ],
)
def test_ep_blockers_keep_todays_choice(clean, setup, kwargs, why):
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24, **setup)
    got, reason = _ep_load(auto, "Qwen/Qwen3-30B-A3B", **kwargs)
    assert got == "fsdp2" and "UNSLOTH_EP_SIZE" not in os.environ, reason
    assert f"no expert parallel: {why}" in reason, reason


def test_ep_not_picked_on_transformers_4(clean):
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = 24)
    mp.setattr(auto, "_fused_experts_transformers", lambda: False)
    choice, reason = _ep_load(auto, "Qwen/Qwen3-30B-A3B")
    assert choice != "ep" and "UNSLOTH_EP_SIZE" not in os.environ, reason
    assert "transformers 4.x" in reason, reason


def test_ep_load_refusal_reasons(clean):
    _, _, auto = clean
    assert "vLLM" in auto._ep_load_refusal({"fast_inference": True}, None)
    assert "PEFT adapter" in auto._ep_load_refusal({}, "org/base")
    assert "device_mesh" in auto._ep_load_refusal({"device_mesh": object()}, None)


def test_tp_env_load_resolves_auto_before_reading_the_ep_size(clean, monkeypatch):
    mp, _, auto = clean
    tp_env = importlib.import_module("unsloth.models.tp_env")
    ep_native = importlib.import_module("unsloth.models.ep_native")
    seen = []
    mp.setattr(
        auto,
        "resolve_for_load",
        lambda loader, a, k: os.environ.__setitem__("UNSLOTH_EP_SIZE", "2"),
    )
    mp.setenv("UNSLOTH_PARALLEL", "auto")
    mp.setenv("UNSLOTH_EP_SIZE", "")
    mp.delenv("UNSLOTH_EP_SIZE")
    mp.setattr(tp_env, "env_layout", lambda: None)
    mp.setattr(
        ep_native,
        "ep_env_load",
        lambda fn, a, k, sharded: seen.append(ep_native.ep_env_size()) or "m",
    )
    mp.setattr(ep_native, "ep_refuse_per_expert_lists", lambda model: None)
    load = tp_env.tensor_parallel_env_load(_from_pretrained)
    assert load("org/moe") == "m" and seen == [2]


def _kfd_tree(root, gpus, links):
    for node in range(gpus + 1):
        path = root / str(node)
        (path / "io_links").mkdir(parents = True)
        (path / "properties").write_text(
            f"cpu_cores_count {0 if node else 16}\nsimd_count {256 if node else 0}\nmem_banks_count 1\n",
            encoding = "ascii",
        )
    counts = {}
    for src, dst, kind_type, kind in links:
        index = counts[(src, kind)] = counts.get((src, kind), -1) + 1
        path = root / str(src) / kind / str(index)
        path.mkdir(parents = True)
        (path / "properties").write_text(
            f"type {kind_type}\nversion_major 0\nnode_from {src}\nnode_to {dst}\nweight 20\n",
            encoding = "ascii",
        )
    return str(root)


PCIE, XGMI = 2, 11


@pytest.mark.parametrize(
    "gpus, links, expected",
    [
        (
            2,
            [
                (1, 0, PCIE, "io_links"),
                (2, 0, PCIE, "io_links"),
                (1, 2, PCIE, "p2p_links"),
                (2, 1, PCIE, "p2p_links"),
            ],
            False,
        ),
        (
            2,
            [
                (1, 0, PCIE, "io_links"),
                (2, 0, PCIE, "io_links"),
                (1, 2, XGMI, "io_links"),
                (2, 1, XGMI, "io_links"),
            ],
            True,
        ),
        (2, [(1, 0, PCIE, "io_links"), (1, 2, XGMI, "p2p_links")], True),
        (1, [(1, 0, XGMI, "io_links")], False),
        (0, [], None),
    ],
)
def test_xgmi_probe_reads_kfd_topology(tmp_path, gpus, links, expected):
    _, auto = _modules()
    assert auto._xgmi_active(_kfd_tree(tmp_path / "nodes", gpus, links)) is expected


def test_xgmi_probe_without_kfd_cannot_tell(tmp_path):
    _, auto = _modules()
    assert auto._xgmi_active(str(tmp_path / "missing")) is None


def _rocm_pcie_host(mp, auto, tmp_path, link_type):
    _offload_env(mp, auto, nvlink = None)
    mp.setattr(auto, "_discrete_cuda_why", auto._discrete_cuda_why_real, raising = False)
    mp.setattr(auto, "_gpu_link", auto._gpu_link_real, raising = False)
    mp.setattr(torch.version, "hip", "7.2.0", raising = False)
    mp.setattr(torch.cuda, "is_available", lambda: True)
    # Patch the call, not UNSLOTH_FORCE_UMA: the probe is lru_cached per process.
    uma = importlib.import_module("unsloth.models._uma_safetensors")
    mp.setattr(uma, "is_integrated_unified_memory_gpu", lambda: False)
    tree = _kfd_tree(
        tmp_path / "nodes",
        2,
        [(1, 0, PCIE, "io_links"), (2, 0, PCIE, "io_links"), (1, 2, link_type, "p2p_links")],
    )
    mp.setattr(auto, "_KFD_TOPOLOGY", tree, raising = False)


def test_rocm_pcie_pair_streams_under_ddp_like_a_cuda_pcie_pair(clean, tmp_path):
    mp, _, auto = clean
    _rocm_pcie_host(mp, auto, tmp_path, PCIE)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp", auto._STATE[
        "reason"
    ]
    assert kwargs["offload_layers"] == "auto", kwargs
    assert "PCIe" in auto._STATE["reason"], auto._STATE["reason"]


def test_rocm_xgmi_pair_keeps_fsdp2(clean, tmp_path):
    mp, _, auto = clean
    _rocm_pcie_host(mp, auto, tmp_path, XGMI)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "fsdp2"
    assert kwargs == {"load_in_4bit": False}
    assert "XGMI" in auto._STATE["reason"], auto._STATE["reason"]


def test_rocm_unknown_topology_keeps_fsdp2(clean, tmp_path):
    mp, _, auto = clean
    _rocm_pcie_host(mp, auto, tmp_path, PCIE)
    mp.setattr(auto, "_KFD_TOPOLOGY", str(tmp_path / "missing"), raising = False)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "fsdp2"
    assert "could not tell" in auto._STATE["reason"], auto._STATE["reason"]


def test_xgmi_probe_skips_gpus_the_device_cgroup_hides(tmp_path, monkeypatch):
    _, auto = _modules()
    root = _kfd_tree(
        tmp_path / "nodes",
        3,
        [(1, 2, PCIE, "p2p_links"), (2, 1, PCIE, "p2p_links"), (3, 1, XGMI, "io_links")],
    )
    hidden = os.path.join(root, "3")
    real_open = open

    def guarded_open(path, *args, **kwargs):
        if str(path).startswith(hidden + os.sep):
            raise PermissionError(1, "Operation not permitted", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)
    assert auto._xgmi_active(root) is False
