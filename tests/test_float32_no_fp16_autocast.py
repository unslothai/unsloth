# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_PY = REPO_ROOT / "unsloth" / "models" / "rl.py"


def _mixed_precision_source() -> str:
    src = RL_PY.read_text(encoding = "utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "mixed_precision" not in targets:
            continue
        if isinstance(node.value, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            pass
        try:
            return ast.literal_eval(node.value)
        except ValueError:
            continue
    raise AssertionError("mixed_precision block not found in rl.py")


MP_SRC = _mixed_precision_source()


def _get_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    return getattr(torch, str(dtype).replace("torch.", ""))


class _Args:
    def __init__(
        self,
        fp16 = False,
        bf16 = False,
    ):
        self.fp16 = fp16
        self.bf16 = bf16


def _run(
    model_dtype,
    bf16_supported,
    fp16 = False,
    bf16 = False,
    force_float32 = "0",
    full_finetuning = "0",
    mixed_precision = "float32",
    user_float32 = None,
    device_type = "cuda",
    forced_stamp = None,
    embed_dtype = None,
    cpu_autocast_dtype = None,
    printed = None,
    float32_training = None,
    args = None,
):
    config = types.SimpleNamespace(dtype = model_dtype, torch_dtype = model_dtype)
    # from_pretrained records this only for an explicit dtype = torch.float32.
    model = types.SimpleNamespace(
        config = config,
        _unsloth_user_float32 = (
            (model_dtype is torch.float32) if user_float32 is None else user_float32 == "1"
        ),
    )
    if embed_dtype is not None:
        embedding = types.SimpleNamespace(weight = torch.empty(0, dtype = embed_dtype))
        model.get_input_embeddings = lambda: embedding
    # The trainer reads the model's stamp, not UNSLOTH_FORCE_FLOAT32 (#19442).
    if forced_stamp is None:
        model._unsloth_forced_float32 = force_float32 == "1"
    elif forced_stamp != "none":
        model._unsloth_forced_float32 = forced_stamp == "1"
    args = _Args(fp16 = fp16, bf16 = bf16) if args is None else args
    env = {
        "UNSLOTH_FORCE_FLOAT32": force_float32,
        "UNSLOTH_ENABLE_FULL_FINETUNING": full_finetuning,
        "UNSLOTH_MIXED_PRECISION": mixed_precision,
    }
    if float32_training is not None:
        env["UNSLOTH_FLOAT32_TRAINING"] = float32_training
    fake_os = types.SimpleNamespace(environ = env)

    ns = {
        "torch": torch,
        "os": fake_os,
        "args": args,
        "model": model,
        "print": lambda *a, **k: None if printed is None else printed.append(" ".join(map(str, a))),
    }
    real_cuda = torch.cuda
    torch.cuda = types.SimpleNamespace(is_bf16_supported = lambda: bf16_supported)
    import sys

    # A raising unsloth_zoo __init__ would hit the torch.cuda fallback, so stub the parent.
    mod = types.ModuleType("unsloth_zoo.device_type")
    mod.device_is_bf16_supported = lambda: bf16_supported
    mod.DEVICE_TYPE = device_type
    utils = types.ModuleType("unsloth_zoo.utils")
    utils._get_dtype = _get_dtype
    parent = types.ModuleType("unsloth_zoo")
    parent.__path__ = []
    parent.device_type = mod
    parent.utils = utils
    cpu = types.ModuleType("unsloth_zoo.cpu")
    cpu.__path__ = []
    runtime = types.ModuleType("unsloth_zoo.cpu.runtime")
    runtime.cpu_autocast_dtype = lambda: cpu_autocast_dtype
    names = (
        "unsloth_zoo",
        "unsloth_zoo.device_type",
        "unsloth_zoo.utils",
        "unsloth_zoo.cpu",
        "unsloth_zoo.cpu.runtime",
    )
    saved = {k: sys.modules.get(k) for k in names}
    sys.modules["unsloth_zoo"] = parent
    sys.modules["unsloth_zoo.device_type"] = mod
    sys.modules["unsloth_zoo.utils"] = utils
    sys.modules["unsloth_zoo.cpu"] = cpu
    sys.modules["unsloth_zoo.cpu.runtime"] = runtime
    try:
        exec(MP_SRC, ns)
    finally:
        torch.cuda = real_cuda
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert ns["_bf16_supported"] is mod.device_is_bf16_supported
    return args, env


def test_float32_model_on_t4_stays_float32():
    args, env = _run(torch.float32, bf16_supported = False)
    assert args.fp16 is False, "float32 model must not get float16 autocast"
    assert args.bf16 is False
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"


def test_float32_full_finetuning_on_t4_stays_float32():
    args, env = _run(torch.float32, bf16_supported = False, full_finetuning = "1")
    assert (args.fp16, args.bf16) == (False, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"


def test_float32_model_on_bf16_gpu_still_autocasts():
    args, env = _run(torch.float32, bf16_supported = True)
    assert args.bf16 is True and args.fp16 is False
    assert env["ACCELERATE_MIXED_PRECISION"] == "bf16"


def test_float16_model_on_t4_still_gets_fp16_autocast():
    args, env = _run(torch.float16, bf16_supported = False)
    assert args.fp16 is True and args.bf16 is False
    assert env["ACCELERATE_MIXED_PRECISION"] == "fp16"


def test_bfloat16_model_on_bf16_gpu_unchanged():
    args, env = _run(torch.bfloat16, bf16_supported = True)
    assert args.bf16 is True and args.fp16 is False
    assert env["ACCELERATE_MIXED_PRECISION"] == "bf16"


def test_explicit_fp16_on_a_float32_model_is_obeyed():
    args, env = _run(torch.float32, bf16_supported = False, fp16 = True)
    assert args.fp16 is True
    assert env["ACCELERATE_MIXED_PRECISION"] == "fp16"


def test_explicit_bf16_on_a_float32_model_is_obeyed():
    args, env = _run(torch.float32, bf16_supported = True, bf16 = True)
    assert args.bf16 is True
    assert env["ACCELERATE_MIXED_PRECISION"] == "bf16"


def test_force_float32_models_take_the_earlier_branch():
    args, env = _run(torch.float32, bf16_supported = False, force_float32 = "1")
    assert (args.fp16, args.bf16) == (False, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"


def test_force_float32_full_finetuning_on_bf16_gpu_keeps_bf16_autocast():
    args, env = _run(torch.float32, bf16_supported = True, force_float32 = "1", full_finetuning = "1")
    assert args.bf16 is True and args.fp16 is False
    assert env["ACCELERATE_MIXED_PRECISION"] == "bf16"


def test_bfloat16_mixed_precision_mode_unchanged():
    args, env = _run(torch.bfloat16, bf16_supported = True, mixed_precision = "bfloat16")
    assert (args.fp16, args.bf16) == (False, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"


def test_upcast_float32_on_a_v100_still_gets_fp16_autocast():
    """An upcast to float32 keeps fp16 autocast; only an explicit float32 load opts out."""
    args, env = _run(torch.float32, bf16_supported = False, full_finetuning = "1", user_float32 = "0")
    assert (args.fp16, args.bf16) == (True, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "fp16"


def test_loaders_record_the_explicit_request():
    for rel in ("unsloth/models/loader.py", "unsloth/models/vision.py"):
        src = (REPO_ROOT / rel).read_text(encoding = "utf-8")
        assert "_requested_float32(dtype)" in src, rel
        assert "_mark_requested_float32(" in src, rel


def test_the_legacy_language_model_path_records_it_too():
    src = (REPO_ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "FastLanguageModel"
    )
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained")
    body = ast.unparse(fn)
    assert "_requested_float32(dtype)" in body
    # Every return must mark, else a 4bit-derived dtype is recorded.
    returns = [
        ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None
    ]
    assert returns, "expected the loader to return a model"
    for statement in returns:
        assert "_mark_requested_float32(" in statement, statement


def test_the_text_diffusion_path_records_it_too():
    """_dispatch_diffusion skips the end-of-load stamp, so records the request itself."""
    src = (REPO_ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_dispatch_diffusion"
    )
    returns = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Return)]
    assert returns, "expected the diffusion dispatch to return a model"
    for statement in returns:
        assert "_mark_requested_float32(model, user_float32)" in statement, statement


def test_the_direct_diffusion_loader_records_it_too():
    src = (REPO_ROOT / "unsloth" / "models" / "diffusion.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "FastDiffusionModel"
    )
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained")
    first = ast.unparse(fn.body[0])
    assert first == "user_float32 = _requested_float32(dtype)", first
    returns = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Return)]
    assert returns, "expected the diffusion loader to return a model"
    for statement in returns:
        assert "_mark_requested_float32(model, user_float32)" in statement, statement


def test_the_request_is_read_from_the_model_not_the_environment():
    assert "_unsloth_user_float32" in MP_SRC
    assert "UNSLOTH_USER_FLOAT32" not in MP_SRC


def test_a_model_without_the_marker_keeps_the_old_behaviour():
    args, _ = _run(torch.float32, bf16_supported = False, user_float32 = "0")
    assert (args.fp16, args.bf16) == (True, False)


def test_float32_load_of_bf16_checkpoint_on_cpu_stays_float32():
    args, env = _run(
        torch.bfloat16,
        bf16_supported = False,
        user_float32 = "1",
        device_type = "cpu",
        embed_dtype = torch.float32,
    )
    assert (args.fp16, args.bf16) == (False, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"


def test_bf16_checkpoint_without_float32_request_unchanged():
    args, _ = _run(torch.bfloat16, bf16_supported = True, user_float32 = "0", embed_dtype = torch.float32)
    assert (args.fp16, args.bf16) == (False, True)
    args, _ = _run(
        torch.bfloat16, bf16_supported = True, user_float32 = "1", embed_dtype = torch.bfloat16
    )
    assert (args.fp16, args.bf16) == (False, True)
    args, _ = _run(torch.float16, bf16_supported = False, user_float32 = "0", embed_dtype = torch.float32)
    assert (args.fp16, args.bf16) == (True, False)


@pytest.mark.parametrize(
    "model_dtype, native, expected",
    [
        (torch.bfloat16, torch.bfloat16, "bf16"),
        # Emulated bf16 is slow, and fp16 autocast over bf16 skipped GRPO's first step.
        (torch.bfloat16, None, "no"),
        (torch.bfloat16, torch.float16, "no"),
        (torch.float32, torch.bfloat16, "bf16"),
        (torch.float32, torch.float16, "fp16"),
        (torch.float32, None, "no"),
        (torch.float16, None, "fp16"),
    ],
)
def test_cpu_uses_only_the_autocast_the_cpu_has(model_dtype, native, expected):
    args, env = _run(
        model_dtype,
        bf16_supported = False,
        user_float32 = "0",
        device_type = "cpu",
        cpu_autocast_dtype = native,
    )
    assert (args.bf16, args.fp16) == (expected == "bf16", expected == "fp16")
    assert env["ACCELERATE_MIXED_PRECISION"] == expected


@pytest.mark.parametrize("bf16_supported, picked", [(True, "bf16"), (False, "fp16")])
def test_the_picked_precision_is_printed_only_when_no_flag_is_set(bf16_supported, picked):
    printed = []
    _run(torch.bfloat16, bf16_supported = bf16_supported, printed = printed)
    assert [line for line in printed if "Neither bf16 nor fp16 is set" in line] == [
        f"Unsloth: Neither bf16 nor fp16 is set, so training uses {picked} mixed precision."
    ]
    printed = []
    _run(torch.float32, bf16_supported = bf16_supported, fp16 = True, printed = printed)
    assert not printed


def test_a_float32_load_that_trains_under_bf16_says_so_and_names_the_switch():
    printed = []
    args, _ = _run(torch.float32, bf16_supported = True, printed = printed)
    assert args.bf16 is True
    assert sum("UNSLOTH_FLOAT32_TRAINING" in line for line in printed) == 1, printed
    for kwargs in (dict(user_float32 = "0"), dict(bf16 = True)):
        printed = []
        _run(torch.float32, bf16_supported = True, printed = printed, **kwargs)
        assert not any("UNSLOTH_FLOAT32_TRAINING" in line for line in printed), printed


@pytest.mark.parametrize("model_dtype", [torch.float32, torch.bfloat16])
def test_the_switch_trains_a_float32_load_in_float32(model_dtype):
    kwargs = dict(bf16_supported = True, user_float32 = "1", embed_dtype = torch.float32)
    args, env = _run(model_dtype, float32_training = "1", **kwargs)
    assert (args.fp16, args.bf16) == (False, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"
    args, _ = _run(model_dtype, float32_training = "0", **kwargs)
    assert args.bf16 is True


def test_the_switch_changes_only_a_float32_load_without_flags():
    for dtype, kwargs in (
        (torch.bfloat16, dict(user_float32 = "0")),
        (torch.float32, dict(user_float32 = "0")),
        (torch.float32, dict(bf16 = True)),
    ):
        args, _ = _run(dtype, bf16_supported = True, float32_training = "1", **kwargs)
        assert (args.fp16, args.bf16) == (False, True), (dtype, kwargs)


def test_the_switch_works_on_a_config_an_earlier_trainer_used():
    args, _ = _run(torch.float32, bf16_supported = True)
    assert args.bf16 is True
    args.bf16_full_eval = True
    args, env = _run(torch.float32, bf16_supported = True, float32_training = "1", args = args)
    assert (args.fp16, args.bf16, args.bf16_full_eval) == (False, False, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "no"
    args, env = _run(torch.float32, bf16_supported = True, args = args)
    assert args.bf16 is True
    assert env["ACCELERATE_MIXED_PRECISION"] == "bf16"


def test_the_switch_says_when_an_explicit_flag_overrides_it():
    for kwargs, count in (
        (dict(bf16 = True, float32_training = "1"), 1),
        (dict(bf16 = True), 0),
        (dict(bf16 = True, float32_training = "1", user_float32 = "0"), 0),
    ):
        printed = []
        _run(torch.float32, bf16_supported = True, printed = printed, **kwargs)
        assert sum("has no effect" in line for line in printed) == count, (kwargs, printed)


@pytest.mark.parametrize(
    "before, switch, kept", [("bf16", "1", False), ("no", None, False), ("bf16", None, True)]
)
def test_accelerate_forgets_the_precision_of_the_last_trainer_only_when_it_differs(
    monkeypatch, before, switch, kept
):
    from accelerate.state import AcceleratorState

    state = {"_mixed_precision": before, "distributed_type": "NO"}
    monkeypatch.setattr(AcceleratorState, "_shared_state", state)
    _run(torch.bfloat16, bf16_supported = True, user_float32 = "0")
    assert bool(state) is (
        before == "bf16"
    )  # Accelerate refuses this trainer's bf16 after another precision
    state.update(_mixed_precision = before, distributed_type = "NO")
    _run(torch.float32, bf16_supported = True, float32_training = switch)
    assert bool(state) is kept
    state.update(_mixed_precision = "no", distributed_type = "DEEPSPEED")
    _run(torch.bfloat16, bf16_supported = True, user_float32 = "0")
    assert state


def test_block_still_compiles():
    compile(MP_SRC, "mixed_precision", "exec")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_explicit_bf16_model_on_emulated_xpu_autocasts_bf16():
    """XPU keeps an explicit bf16 load; fp16 autocast over bf16 weights would overflow."""
    args, env = _run(torch.bfloat16, bf16_supported = False, device_type = "xpu")
    assert (args.bf16, args.fp16) == (True, False)
    assert env["ACCELERATE_MIXED_PRECISION"] == "bf16"
    args, _ = _run(torch.float16, bf16_supported = False, device_type = "xpu")
    assert (args.bf16, args.fp16) == (False, True)
    args, _ = _run(torch.bfloat16, bf16_supported = False, device_type = "cuda")
    assert (args.bf16, args.fp16) == (False, True)
