import ast
import inspect
import types
from pathlib import Path

import pytest

from unsloth.device_type import arch_lacks_bf16


REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_INIT = REPO_ROOT / "unsloth" / "_gpu_init.py"
MODEL_UTILS = REPO_ROOT / "unsloth" / "models" / "_utils.py"


@pytest.mark.parametrize(
    "arch",
    ["gfx1010", "gfx1012", "gfx1030", "gfx1031", "gfx1032:sramecc-:xnack-", "GFX1036", " gfx1030 "],
)
def test_gfx10_lacks_bf16(arch):
    assert arch_lacks_bf16(arch) is True


@pytest.mark.parametrize(
    "arch",
    ["gfx1100", "gfx1101", "gfx1151", "gfx1200", "gfx1201", "gfx90a", "gfx942", "gfx908"],
)
def test_newer_rdna_and_cdna_keep_bf16(arch):
    assert arch_lacks_bf16(arch) is False


@pytest.mark.parametrize("arch", ["", None, "unknown"])
def test_unreadable_arch_does_not_disable_bf16(arch):
    assert arch_lacks_bf16(arch) is False


def test_one_unreadable_device_keeps_the_others(monkeypatch):
    """Only an unreadable device COUNT may empty the list; a wedged device must not (#7922)."""
    import types

    import unsloth.device_type as dt

    if not hasattr(dt, "torch"):
        pytest.skip("device_type stub or MLX host; the real HIP probe is not loaded")

    class _Props:
        gcnArchName = "gfx1032"

    def _props(i):
        if i == 1:
            raise RuntimeError("device wedged")
        return _Props()

    monkeypatch.setattr(
        dt,
        "torch",
        types.SimpleNamespace(
            cuda = types.SimpleNamespace(device_count = lambda: 2, get_device_properties = _props)
        ),
    )
    assert dt.hip_visible_archs() == ["gfx1032"]

    def _count_raises():
        raise RuntimeError("no HIP runtime")

    monkeypatch.setattr(
        dt,
        "torch",
        types.SimpleNamespace(cuda = types.SimpleNamespace(device_count = _count_raises)),
    )
    assert dt.hip_visible_archs() == []


def test_gpu_init_gates_on_every_visible_device():
    source = GPU_INIT.read_text(encoding = "utf-8")
    hip_branch = source.split('elif DEVICE_TYPE == "hip":', 1)[1].split("\nelif ", 1)[0]
    assert "arch_lacks_bf16" in hip_branch
    assert "hip_visible_archs()" in hip_branch
    assert "get_device_properties(0)" not in hip_branch


def test_model_utils_uses_the_patched_hip_probe():
    source = MODEL_UTILS.read_text(encoding = "utf-8")
    hip_branch = source.split('elif DEVICE_TYPE == "hip":', 1)[1].split("\nelif ", 1)[0]
    assert "SUPPORTS_BFLOAT16 = torch.cuda.is_bf16_supported()" in hip_branch
    assert "SUPPORTS_BFLOAT16 = True" not in hip_branch


_CHAIN_START = 'if DEVICE_TYPE == "cuda" and not torch.cuda.is_available():'
_CHAIN_END = "\n# For Gradio HF Spaces?"


def _fake_torch(
    archs,
    base_bf16 = True,
    count_raises = False,
    props_raises_on = (),
    current = None,
):
    def device_count():
        if count_raises:
            raise RuntimeError("no HIP runtime")
        return len(archs)

    def get_device_properties(i):
        if i in props_raises_on:
            raise RuntimeError("device wedged")
        return types.SimpleNamespace(gcnArchName = archs[i])

    # Not *args: the cuda branch inspects this signature and would fall back.
    def is_bf16_supported(including_emulation = True):
        return base_bf16

    cuda = types.SimpleNamespace(
        device_count = device_count,
        get_device_properties = get_device_properties,
        is_bf16_supported = is_bf16_supported,
        is_available = lambda: True,
        get_device_capability = lambda *a, **k: (9, 0),
    )
    # current=None leaves current_device out, as an unreadable current device.
    if current is not None:
        cuda.current_device = lambda: cuda._current
        cuda._current = current
    return types.SimpleNamespace(
        version = types.SimpleNamespace(hip = "6.2.4", cuda = None),
        cuda = cuda,
        xpu = types.SimpleNamespace(is_bf16_supported = lambda: True),
    )


def _device_type_imports() -> list[str]:
    """What _gpu_init.py imports from .device_type, read from its source, so a name the chain
    starts using (#11615's arch_lacks_buffer_ops) reaches this namespace without a hand edit."""
    tree = ast.parse(GPU_INIT.read_text(encoding = "utf-8"))
    return [
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "device_type"
        for alias in node.names
    ]


def _namespace(fake_torch, device_type, workarounds):
    import unsloth.device_type as dt

    overrides = {
        "torch": fake_torch,
        "inspect": inspect,
        "DEVICE_TYPE": device_type,
        "apply_gfx101x_triton_workaround": lambda *a, **k: workarounds.append((a, k)),
    }
    # hip_visible_archs uses unsloth.device_type's own torch, so the caller must monkeypatch it.
    namespace = {
        name: getattr(dt, name) for name in _device_type_imports() if name not in overrides
    }
    namespace.update(overrides)
    return namespace


def test_the_conftest_stub_carries_every_name_gpu_init_imports():
    """tests/conftest.py installs a stub unsloth.device_type when the real one cannot load, and
    `import unsloth` then imports these names from it. #11615 added two it did not have."""
    tree = ast.parse((REPO_ROOT / "tests" / "conftest.py").read_text(encoding = "utf-8"))
    stub = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_install_device_type_stub"
    )
    provided = {
        target.attr
        for node in ast.walk(stub)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "stub"
    }
    missing = sorted(set(_device_type_imports()) - provided)
    assert not missing, f"the device_type stub lacks {missing}, so import unsloth fails under it"


def _run_chain(monkeypatch, fake_torch, device_type):
    import unsloth.device_type as dt

    monkeypatch.setattr(dt, "torch", fake_torch, raising = False)
    source = GPU_INIT.read_text(encoding = "utf-8")
    body = _CHAIN_START + source.split(_CHAIN_START, 1)[1].split(_CHAIN_END, 1)[0]
    workarounds = []
    namespace = _namespace(fake_torch, device_type, workarounds)
    exec(compile(body, str(GPU_INIT), "exec"), namespace)
    namespace["_workarounds"] = workarounds
    return namespace


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((), {}),
        ((True,), {}),
        ((False,), {}),
        ((), {"including_emulation": True}),
        ((), {"including_emulation": False}),
        ((), {"a_future_kwarg": 1}),
    ],
)
@pytest.mark.parametrize("archs,expected", [(["gfx1032"], False), (["gfx1100"], True)])
def test_patched_probe_accepts_every_call_form(monkeypatch, archs, expected, args, kwargs):
    """including_emulation=False must not reopen the gate: ROCm torch returns True regardless."""
    fake = _fake_torch(archs)
    namespace = _run_chain(monkeypatch, fake, "hip")
    assert namespace["SUPPORTS_BFLOAT16"] is expected
    assert fake.cuda.is_bf16_supported(*args, **kwargs) is expected


@pytest.mark.parametrize(
    "archs,expected",
    [
        (["gfx1030", "gfx1100"], False),
        (["gfx1100", "gfx1030"], False),
        (["gfx1100", "gfx1101"], True),
    ],
)
def test_mixed_host_without_a_readable_current_device_judges_every_card(
    monkeypatch, archs, expected
):
    """No current device to judge, so one gfx10 anywhere must still disable bf16 (#7922)."""
    namespace = _run_chain(monkeypatch, _fake_torch(archs), "hip")
    assert namespace["SUPPORTS_BFLOAT16"] is expected


@pytest.mark.parametrize(
    "archs,kwargs",
    [
        ([], {}),
        (["gfx1032"], {"count_raises": True}),
        (["gfx1032"], {"props_raises_on": (0,)}),
    ],
)
def test_an_unreadable_probe_leaves_torchs_answer_alone(monkeypatch, archs, kwargs):
    """Fail-open on purpose: guessing False would drop bf16 on any CDNA host whose probe hiccups."""
    namespace = _run_chain(monkeypatch, _fake_torch(archs, **kwargs), "hip")
    assert namespace["SUPPORTS_BFLOAT16"] is True


def test_one_wedged_device_does_not_discard_the_gfx10_beside_it(monkeypatch):
    namespace = _run_chain(
        monkeypatch, _fake_torch(["gfx1032", "gfx1100"], props_raises_on = (1,)), "hip"
    )
    assert namespace["SUPPORTS_BFLOAT16"] is False


def test_torch_saying_no_is_still_respected(monkeypatch):
    namespace = _run_chain(monkeypatch, _fake_torch(["gfx1100"], base_bf16 = False), "hip")
    assert namespace["SUPPORTS_BFLOAT16"] is False


@pytest.mark.parametrize("device_type", ["cuda", "xpu"])
def test_the_gate_does_not_leak_off_hip(monkeypatch, device_type):
    fake = _fake_torch(["gfx1032"])
    namespace = _run_chain(monkeypatch, fake, device_type)
    assert namespace["SUPPORTS_BFLOAT16"] is True
    if device_type == "cuda":
        assert fake.cuda.is_bf16_supported(including_emulation = False) is True


def test_importing_unsloth_twice_is_stable(monkeypatch):
    """The second pass captures the already-patched probe, which must not recurse."""
    fake = _fake_torch(["gfx1032"])
    _run_chain(monkeypatch, fake, "hip")
    namespace = _run_chain(monkeypatch, fake, "hip")
    assert namespace["SUPPORTS_BFLOAT16"] is False
    assert fake.cuda.is_bf16_supported() is False


@pytest.mark.parametrize(
    "archs,device_type,applied",
    [
        (["gfx1010"], "hip", True),
        (["gfx1100", "gfx1012:xnack-"], "hip", True),
        (["gfx1030"], "hip", False),
        (["gfx1100"], "hip", False),
        (["gfx1010"], "cuda", False),
    ],
)
def test_the_chain_turns_triton_buffer_ops_off_only_for_a_visible_gfx101x(
    monkeypatch, archs, device_type, applied
):
    """#11615 put the RDNA1 buffer-op workaround inside this chain; RDNA2 (gfx103x) must not match."""
    namespace = _run_chain(monkeypatch, _fake_torch(archs), device_type)
    assert len(namespace["_workarounds"]) == (1 if applied else 0)


_R9700_HOST = ["gfx1201", "gfx1201", "gfx1036"]  # two RDNA4 cards plus a Ryzen gfx10 iGPU


@pytest.mark.parametrize(
    "archs,current,world_size,expected",
    [
        (_R9700_HOST, 0, None, True),
        (_R9700_HOST, 1, None, True),
        (_R9700_HOST, 2, None, False),
        (_R9700_HOST, 0, "2", False),
        (["gfx1030", "gfx1036"], 0, None, False),
        (["gfx1030", "gfx1036"], 1, None, False),
    ],
)
def test_one_process_judges_the_card_in_use(monkeypatch, archs, current, world_size, expected):
    """An unused gfx10 iGPU must not cost the RDNA4 card bf16 (#18403); a distributed launch keeps
    every visible card so ranks agree, and a current gfx10 still loses it (#7922)."""
    if world_size is None:
        monkeypatch.delenv("WORLD_SIZE", raising = False)
    else:
        monkeypatch.setenv("WORLD_SIZE", world_size)
    fake = _fake_torch(archs, current = current)
    namespace = _run_chain(monkeypatch, fake, "hip")
    assert namespace["SUPPORTS_BFLOAT16"] is expected
    assert fake.cuda.is_bf16_supported() is expected


def test_the_patched_probe_follows_set_device_after_import(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    fake = _fake_torch(_R9700_HOST, current = 0)
    _run_chain(monkeypatch, fake, "hip")
    assert fake.cuda.is_bf16_supported() is True
    fake.cuda._current = 2
    assert fake.cuda.is_bf16_supported() is False
    fake.cuda._current = 1
    assert fake.cuda.is_bf16_supported() is True


def _model_utils_is_bfloat16_supported(namespace):
    tree = ast.parse(MODEL_UTILS.read_text(encoding = "utf-8"))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "is_bfloat16_supported"
    )
    exec(compile(ast.Module(body = [fn], type_ignores = []), str(MODEL_UTILS), "exec"), namespace)
    return namespace["is_bfloat16_supported"]


def test_is_bfloat16_supported_follows_set_device_on_hip(monkeypatch):
    """The import-time constant alone would keep the first card's answer after a set_device."""
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    fake = _fake_torch(_R9700_HOST, current = 0)
    chain = _run_chain(monkeypatch, fake, "hip")
    is_bf16 = _model_utils_is_bfloat16_supported(
        {
            "torch": fake,
            "DEVICE_TYPE": "hip",
            "SUPPORTS_BFLOAT16": chain["SUPPORTS_BFLOAT16"],
            "_BF16_BY_DEVICE": None,
            "zoo_shares_xpu_bf16": lambda: False,
            "xpu_supports_native_bf16": lambda *a, **k: True,
        }
    )
    assert is_bf16() is True
    fake.cuda._current = 2
    assert is_bf16() is False


class _FakeQKV:
    def __init__(self, index, dtype):
        self.dtype = dtype
        self.device = types.SimpleNamespace(index = index)

    def to(self, dtype):
        return dtype


@pytest.mark.parametrize("index, expected", [(0, "bfloat16"), (2, "float16"), (None, "bfloat16")])
def test_fp32_attention_downcast_keeps_fp16_on_a_gfx10_card(monkeypatch, index, expected):
    """Import on an RDNA4 card leaves SUPPORTS_BFLOAT16 True; a tensor on the gfx10 iGPU must still get fp16 (#7922)."""
    torch = pytest.importorskip("torch")
    ad = pytest.importorskip("unsloth.utils.attention_dispatch")
    monkeypatch.setattr(ad, "_SHARED_BF16", False)
    monkeypatch.setattr(ad, "SUPPORTS_BFLOAT16", True)
    monkeypatch.setattr(ad, "_BF16_LACKING_DEVICES", frozenset({2}))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **k: False)
    q = _FakeQKV(index, torch.float32)
    assert ad._downcast_fp32_qkv(q, q, q) == (getattr(torch, expected),) * 3


@pytest.mark.parametrize(
    "device_type, by_device, index, expected",
    [
        ("hip", None, 0, "bfloat16"),  # imported on the gfx10 card, then set_device to an RDNA4 one
        ("hip", None, 2, "float16"),
        ("cuda", {0: False, 1: True}, 1, "bfloat16"),  # imported on a Turing card, tensor on Ampere
        ("cuda", {0: False, 1: True}, 0, "float16"),
        ("cuda", None, 1, "float16"),  # identical cards: SUPPORTS_BFLOAT16 holds
    ],
)
def test_fp32_attention_downcast_follows_the_tensors_card(
    monkeypatch, device_type, by_device, index, expected
):
    """SUPPORTS_BFLOAT16 False at import must not force fp16 on a bf16 card picked later (#7922)."""
    torch = pytest.importorskip("torch")
    ad = pytest.importorskip("unsloth.utils.attention_dispatch")
    monkeypatch.setattr(ad, "_SHARED_BF16", False)
    monkeypatch.setattr(ad, "SUPPORTS_BFLOAT16", False)
    monkeypatch.setattr(ad, "DEVICE_TYPE", device_type)
    monkeypatch.setattr(ad, "_BF16_BY_DEVICE", by_device)
    monkeypatch.setattr(
        ad, "_BF16_LACKING_DEVICES", frozenset({2}) if device_type == "hip" else frozenset()
    )
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **k: False)
    q = _FakeQKV(index, torch.float32)
    assert ad._downcast_fp32_qkv(q, q, q) == (getattr(torch, expected),) * 3


@pytest.mark.parametrize("device_type", ["hip", "cuda"])
@pytest.mark.parametrize("index", [0, 1])
def test_fp32_attention_downcast_agrees_across_ranks(monkeypatch, device_type, index):
    """A distributed gfx12 + gfx10 pair: both ranks keep the shared fp16 answer, not one bf16 each."""
    torch = pytest.importorskip("torch")
    ad = pytest.importorskip("unsloth.utils.attention_dispatch")
    monkeypatch.setattr(ad, "_SHARED_BF16", True)
    monkeypatch.setattr(ad, "SUPPORTS_BFLOAT16", False)
    monkeypatch.setattr(ad, "DEVICE_TYPE", device_type)
    monkeypatch.setattr(
        ad, "_BF16_BY_DEVICE", {0: True, 1: False} if device_type == "cuda" else None
    )
    monkeypatch.setattr(
        ad, "_BF16_LACKING_DEVICES", frozenset({1}) if device_type == "hip" else frozenset()
    )
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **k: False)
    q = _FakeQKV(index, torch.float32)
    assert ad._downcast_fp32_qkv(q, q, q) == (torch.float16,) * 3
