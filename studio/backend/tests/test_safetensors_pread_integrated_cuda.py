# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import contextlib
import functools
import sys
import types
from pathlib import Path

import pytest
from torch.torch_version import TorchVersion
import torch

import core.inference.safetensors_pread as sp
from core.inference import host_pinning

transformers = pytest.importorskip("transformers")
import transformers.modeling_utils as modeling_utils  # noqa: E402

# Import before any test stubs the device: diffusers reads properties the stub lacks.
mlu = pytest.importorskip("diffusers.models.model_loading_utils")
import safetensors  # noqa: E402
import safetensors.torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
MMAP = {None, "mmap"}

requires_backend = pytest.mark.skipif(
    not sp._supports_backend(modeling_utils.safe_open),
    reason = "installed safetensors has no backend keyword",
)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(sp.PREAD_ENV, raising = False)
    host_pinning.reset_cache()
    yield
    host_pinning.reset_cache()
    assert sp._depth == 0 and sp._original is None and not sp._active_rules()
    assert not getattr(sp, "_diffusers_original", {})


def _stub_cuda(
    monkeypatch,
    integrated = (True,),
    rocm = False,
):
    def props(index = None):
        i = 0 if index is None else int(getattr(index, "index", index) or 0)
        flag = 1 if integrated[i] else 0
        return types.SimpleNamespace(
            is_integrated = flag, integrated = flag, name = "Fake GPU", gcnArchName = ""
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(integrated))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    monkeypatch.setattr(torch.version, "hip", "6.4.0" if rocm else None)
    # is_rocm_torch also reads the build tag in __version__.
    monkeypatch.setattr(
        torch, "__version__", TorchVersion("2.11.0+rocm7.13.0" if rocm else "2.11.0+cu130")
    )


@pytest.mark.parametrize(
    "integrated, rocm, device, expected",
    [
        ((True,), False, "cuda", True),
        ((True,), False, "cuda:0", True),
        ((True,), False, None, True),  # the current device
        ((False,), False, "cuda", False),
        ((True,), True, "cuda", False),  # ROCm APU: classified apart
        ((True,), False, "cpu", False),
        ((True,), False, "mps", False),
        ((False, True), False, "cuda:1", True),  # the load's own card, not the current one
        ((False, True), False, "cuda:0", False),
    ],
)
def test_cuda_is_integrated(monkeypatch, integrated, rocm, device, expected):
    _stub_cuda(monkeypatch, integrated, rocm)
    assert host_pinning.cuda_is_integrated(device) is expected


def test_cuda_is_integrated_never_raises(monkeypatch):
    def boom(*a):
        raise RuntimeError("no driver")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", boom)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", TorchVersion("2.11.0+cu130"))
    assert host_pinning.cuda_is_integrated("cuda") is False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert host_pinning.cuda_is_integrated("cuda") is False


@pytest.mark.parametrize(
    "platform, env, integrated_cuda, wanted",
    [
        ("linux", None, True, True),
        ("win32", None, True, True),
        ("linux", None, False, False),
        ("win32", None, False, True),
        ("linux", "0", True, False),  # explicit off wins
        ("win32", "0", True, False),
    ],
)
def test_pread_wanted_integrated_cuda(monkeypatch, platform, env, integrated_cuda, wanted):
    monkeypatch.setattr(sys, "platform", platform)
    if env is not None:
        monkeypatch.setenv(sp.PREAD_ENV, env)
    assert sp.pread_wanted(integrated_cuda) is wanted


def _spy_backends(monkeypatch):
    """(library, backend) per shard open."""
    seen = []
    real_tf = modeling_utils.safe_open

    @functools.wraps(real_tf)
    def tf_spy(*args, **kwargs):
        seen.append(("transformers", kwargs.get("backend")))
        return real_tf(*args, **kwargs)

    real_st = safetensors.safe_open

    @functools.wraps(real_st)
    def st_spy(*args, **kwargs):
        seen.append(("diffusers", kwargs.get("backend")))
        return real_st(*args, **kwargs)

    monkeypatch.setattr(modeling_utils, "safe_open", tf_spy)
    monkeypatch.setattr(safetensors, "safe_open", st_spy)
    monkeypatch.setattr(safetensors.torch, "safe_open", st_spy)
    return seen


def _shards(tmp_path, dtype = torch.bfloat16):
    out = {}
    for comp in ("text_encoder", "transformer"):
        d = tmp_path / comp
        d.mkdir()
        path = d / "model.safetensors"
        save_file(
            {"w": torch.arange(64 * 64, dtype = torch.float32).reshape(64, 64).to(dtype)}, str(path)
        )
        out[comp] = path
    return out


def _load_both(shards):
    with modeling_utils.safe_open(
        str(shards["text_encoder"]), framework = "pt", device = "cpu"
    ) as handle:
        te = handle.get_slice("w")[...]
    dit = mlu.load_state_dict(str(shards["transformer"]))
    return te, dit["w"]


def _image_scope(
    device,
    dtype = torch.bfloat16,
    small_host = None,
):
    return diffusion._converted_shards_pread(dtype, small_host, device)


@requires_backend
@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_integrated_cuda_reads_every_shard_through_pread(monkeypatch, tmp_path, platform):
    shards = _shards(tmp_path)
    monkeypatch.setattr(sys, "platform", platform)
    _stub_cuda(monkeypatch, (True,))
    seen = _spy_backends(monkeypatch)
    with _image_scope("cuda") as engaged:
        assert engaged is True
        te, dit = _load_both(shards)
    assert seen == [("transformers", "pread"), ("diffusers", "pread")]
    expected = torch.arange(64 * 64, dtype = torch.float32).reshape(64, 64).to(torch.bfloat16)
    assert torch.equal(te, expected) and torch.equal(dit, expected)
    assert mlu.load_state_dict.__module__ == "diffusers.models.model_loading_utils"
    assert not hasattr(mlu.load_state_dict, "__wrapped__")


@requires_backend
@pytest.mark.parametrize(
    "platform, integrated, rocm, env",
    [
        ("linux", (False,), False, None),
        ("win32", (False,), False, None),
        ("linux", (True,), True, None),  # ROCm APU with plenty of memory keeps mmap
        ("linux", (True,), False, "0"),  # explicit off wins
        ("win32", (True,), False, "0"),
    ],
)
def test_other_targets_keep_their_backend(monkeypatch, tmp_path, platform, integrated, rocm, env):
    shards = _shards(tmp_path)
    monkeypatch.setattr(sys, "platform", platform)
    if env is not None:
        monkeypatch.setenv(sp.PREAD_ENV, env)
    _stub_cuda(monkeypatch, integrated, rocm)
    monkeypatch.setattr(sp, "host_memory", lambda: (100 * sp.GiB, 128 * sp.GiB))
    seen = _spy_backends(monkeypatch)
    with _image_scope("cuda"):
        _load_both(shards)
    assert [lib for lib, _ in seen] == ["transformers", "diffusers"]
    assert {backend for _, backend in seen} <= MMAP


@requires_backend
@pytest.mark.parametrize("device", ["cpu", "mps", None])
def test_non_cuda_targets_unchanged(monkeypatch, tmp_path, device):
    shards = _shards(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    _stub_cuda(monkeypatch, (True,))
    seen = _spy_backends(monkeypatch)
    with _image_scope(device) as engaged:
        assert engaged is False
        _load_both(shards)
    assert {backend for _, backend in seen} <= MMAP


@requires_backend
def test_small_host_kept_component_stays_mapped(monkeypatch, tmp_path):
    shards = _shards(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    _stub_cuda(monkeypatch, (True,))
    seen = _spy_backends(monkeypatch)
    small_host = types.SimpleNamespace(engaged = True, storage_dtypes = {"transformer": "bfloat16"})
    with _image_scope("cuda", small_host = small_host):
        _load_both(shards)
    assert seen[0] == ("transformers", "pread")
    assert seen[1][0] == "diffusers" and seen[1][1] in MMAP and len(seen) == 2


@requires_backend
def test_diffusers_shard_untouched_on_windows_discrete_converting_load(monkeypatch, tmp_path):
    # Windows converting rule is transformers-only: diffusers is rerouted only on integrated GPUs.
    shards = _shards(tmp_path, dtype = torch.float32)
    monkeypatch.setattr(sys, "platform", "win32")
    _stub_cuda(monkeypatch, (False,))
    seen = _spy_backends(monkeypatch)
    with _image_scope("cuda", dtype = torch.bfloat16):
        _load_both(shards)
    assert seen[0] == ("transformers", "pread")
    assert seen[1][0] == "diffusers" and seen[1][1] in MMAP and len(seen) == 2


def test_safetensors_without_backend_stays_mapped(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    _stub_cuda(monkeypatch, (True,))

    def old_safe_open(
        filename,
        framework = None,
        device = "cpu",
    ):
        raise AssertionError("not reached")

    monkeypatch.setattr(modeling_utils, "safe_open", old_safe_open)
    before = mlu.load_state_dict
    with _image_scope("cuda") as engaged:
        assert engaged is False
        assert modeling_utils.safe_open is old_safe_open
        assert mlu.load_state_dict is before


def test_diffusers_without_backend_stays_mapped(monkeypatch):
    # Only transformers' safe_open takes the keyword here, so diffusers is not patched.
    monkeypatch.setattr(sys, "platform", "linux")
    _stub_cuda(monkeypatch, (True,))

    def old_safe_open(
        filename,
        framework = None,
        device = "cpu",
    ):
        raise AssertionError("not reached")

    monkeypatch.setattr(safetensors, "safe_open", old_safe_open)
    before = mlu.load_state_dict
    with _image_scope("cuda"):
        assert mlu.load_state_dict is before


def test_every_media_scope_passes_its_target():
    sites = {}
    for rel in (
        "core/inference/diffusion.py",
        "core/inference/video.py",
        "core/inference/diffusion_hidream.py",
    ):
        tree = ast.parse((BACKEND / rel).read_text(encoding = "utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in (
                "pread_safetensors",
                "_converted_shards_pread",
            ):
                if isinstance(node.func, ast.Name) and node.func.id == "_converted_shards_pread":
                    ok = len(node.args) == 3
                else:
                    ok = any(k.arg == "integrated_cuda" for k in node.keywords)
                sites.setdefault(rel, []).append(ok)
    assert set(sites) == {
        "core/inference/diffusion.py",
        "core/inference/video.py",
        "core/inference/diffusion_hidream.py",
    }
    assert all(all(v) for v in sites.values()), sites


@requires_backend
@pytest.mark.parametrize(
    "call, rerouted",
    [
        ({}, True),
        ({"dduf_entries": None, "disable_mmap": False}, True),  # diffusers 0.40's own call
        ({"disable_mmap": True}, False),  # read-whole-file mode
        ({"dduf_entries": {"x": 1}}, False),  # DDUF archive entry
        ({"map_location": "meta"}, False),
    ],
)
def test_diffusers_wrapper_reroutes_only_the_plain_shard_read(
    monkeypatch, tmp_path, call, rerouted
):
    # diffusers 0.40 takes (file, dduf_entries, disable_mmap, map_location); 0.42 drops dduf_entries.
    path = _shards(tmp_path)["transformer"]
    stock = []

    def load_state_dict_040(
        checkpoint_file,
        dduf_entries = None,
        disable_mmap = False,
        map_location = "cpu",
    ):
        stock.append(checkpoint_file)
        return {"stock": True}

    seen = _spy_backends(monkeypatch)
    wrapped = sp._with_pread_state_dict(load_state_dict_040)
    monkeypatch.setattr(sp._local, "rules", ((None, frozenset(), True, True),), raising = False)
    got = wrapped(str(path), **call)
    monkeypatch.setattr(sp._local, "rules", (), raising = False)
    if rerouted:
        assert seen == [("diffusers", "pread")] and not stock and set(got) == {"w"}
    else:
        assert seen == [] and stock == [str(path)] and got == {"stock": True}


@requires_backend
@pytest.mark.parametrize("rocm", [False, True])
@pytest.mark.parametrize("header", [None, {"format": "pt", "alpha": "4"}])
def test_diffusers_pread_keeps_the_file_metadata(monkeypatch, tmp_path, rocm, header):
    monkeypatch.setenv(sp.PREAD_ENV, "pread")
    path = str(tmp_path / "model.safetensors")
    save_file({"w": torch.ones(8)}, path, metadata = header)
    stock = mlu.load_state_dict(path)
    seen = _spy_backends(monkeypatch)
    with sp.pread_safetensors(integrated_cuda = not rocm, integrated_rocm = rocm):
        state = mlu.load_state_dict(path)
    assert seen == [("diffusers", "pread")]
    assert type(state) is type(stock)
    assert state["w"].equal(stock["w"])
    if hasattr(stock, "metadata"):
        assert state.metadata == stock.metadata == (header or {})


_FRESH = """
import os
import sys

import core.inference.safetensors_pread as sp

target, first = sys.argv[1], sys.argv[2]
# the scope below runs before diffusers is imported, as a first load does
assert not any(name in sys.modules for name in sp._DIFFUSERS_LOADERS)
seen = []
import safetensors
real = safetensors.safe_open


def spy(filename, *args, **kwargs):
    seen.append(kwargs.get("backend"))
    return real(filename, *args, **kwargs)


spy.__text_signature__ = "(filename, framework, device, backend)"
safetensors.safe_open = spy
outer = sp.pread_safetensors() if first == "nested" else None
if outer is not None:
    os.environ[sp.PREAD_ENV] = "pread"
    outer.__enter__()
with sp.pread_safetensors(integrated_cuda = target == "integrated"):
    imported = all(name in sys.modules for name in sp._DIFFUSERS_LOADERS)
    from diffusers.models.model_loading_utils import load_state_dict
    state = load_state_dict(sys.argv[3])
    print("RESULT", imported, seen)
    if target == "integrated" and first == "alone":
        from diffusers.loaders.single_file_utils import load_single_file_checkpoint
        checkpoint = load_single_file_checkpoint(sys.argv[3])
        assert checkpoint["w"].equal(state["w"])
        assert seen == ["pread", "pread"]
if outer is not None:
    outer.__exit__(None, None, None)
from diffusers.models import modeling_utils, model_loading_utils
assert not hasattr(modeling_utils.load_state_dict, "__wrapped__")
assert not hasattr(model_loading_utils.load_state_dict, "__wrapped__")
"""


@pytest.mark.parametrize(
    "target, first, want",
    [
        ("integrated", "alone", "RESULT True ['pread']"),
        ("integrated", "nested", "RESULT True ['pread']"),
        ("discrete", "alone", "RESULT False ["),
    ],
)
def test_the_first_load_of_a_process_reads_diffusers_shards_through_pread(
    tmp_path, target, first, want
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from safetensors.torch import save_file

    shard = tmp_path / "diffusion_pytorch_model.safetensors"
    save_file({"w": torch.ones(8, dtype = torch.bfloat16)}, str(shard))
    backend = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != sp.PREAD_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(backend), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", _FRESH, target, first, str(shard)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(backend),
        timeout = 600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert want in done.stdout, done.stdout[-2000:]
    if target == "discrete":
        assert "pread" not in done.stdout


@pytest.mark.parametrize("nested", [True, False])
def test_a_loader_module_imported_inside_a_scope_is_put_back(monkeypatch, nested):
    import sys
    from types import ModuleType

    def stock(checkpoint_file, map_location = "cpu"):
        return {}

    first, late = (ModuleType(name) for name in sp._DIFFUSERS_LOADERS)
    first.load_state_dict = stock
    monkeypatch.setattr(sp, "_import_diffusers_loaders", lambda: None)
    monkeypatch.setattr(sp, "_supports_backend", lambda _fn: True)
    monkeypatch.setitem(sys.modules, sp._DIFFUSERS_LOADERS[0], first)
    monkeypatch.delitem(sys.modules, sp._DIFFUSERS_LOADERS[1], raising = False)
    with sp.pread_safetensors(integrated_cuda = True):
        assert first.load_state_dict.__wrapped__ is stock
        late.load_state_dict = first.load_state_dict
        monkeypatch.setitem(sys.modules, sp._DIFFUSERS_LOADERS[1], late)
        if nested:
            with sp.pread_safetensors(integrated_cuda = True):
                assert late.load_state_dict.__wrapped__ is stock
    assert first.load_state_dict is stock and late.load_state_dict is stock


@requires_backend
@pytest.mark.parametrize("integrated", [True, False])
def test_every_image_trainer_reads_its_shards_into_memory_on_a_shared_memory_chip(
    monkeypatch, tmp_path, integrated
):
    from core.training import diffusion_lora_trainer as trainers

    _stub_cuda(monkeypatch, integrated = (integrated,))
    shard = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(4, 4, dtype = torch.bfloat16)}, str(shard))
    seen = _spy_backends(monkeypatch)

    def trainer(cfg, *, on_event, should_stop):
        with modeling_utils.safe_open(str(shard), framework = "pt", device = "cpu") as handle:
            assert torch.equal(handle.get_tensor("w"), torch.ones(4, 4, dtype = torch.bfloat16))
        assert mlu.load_state_dict(str(shard))["w"].shape == (4, 4)

    monkeypatch.setattr(trainers, "get_trainer", lambda family: trainer)
    events: list = []
    trainers.run_diffusion_training_process(
        event_queue = types.SimpleNamespace(put = events.append),
        stop_queue = None,
        config = {"base_model": "x/y", "data_dir": str(tmp_path), "output_dir": str(tmp_path / "o")},
    )
    assert not [e for e in events if e.get("type") == "error"], events
    libraries = [library for library, backend in seen if backend == "pread"]
    assert libraries == (["transformers", "diffusers"] if integrated else [])


@requires_backend
@pytest.mark.parametrize("integrated", [True, False])
def test_lora_and_ideogram_files_are_read_into_memory_on_a_shared_memory_chip(
    monkeypatch, tmp_path, integrated
):
    from core.inference import diffusion_ideogram4, diffusion_lora_files, diffusion_minimax_h3_image

    _stub_cuda(monkeypatch, integrated = (integrated,))
    seen = _spy_backends(monkeypatch)
    path = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(2, 2)}, str(path))
    want = "pread" if integrated else "mmap"

    assert torch.equal(diffusion_lora_files.read_lora_file(str(path))["w"], torch.ones(2, 2))
    assert (seen.pop()[1] or "mmap") == want
    with contextlib.ExitStack() as stack:
        diffusion_ideogram4._open_shards(stack, [str(path)], lambda: None)
    assert (seen.pop()[1] or "mmap") == want
    stem = "blocks.0.attn.o_proj.lora_"
    lora = {f"{stem}A.weight": torch.ones(2, 4), f"{stem}B.weight": torch.ones(4, 2)}
    save_file(lora, str(path))
    seen.clear()
    deltas = diffusion_minimax_h3_image.read_lora_deltas([(str(path), 1.0)])
    assert torch.equal(deltas["blocks.0.attn.o_proj"][0][0], torch.ones(2, 4))
    assert (seen[0][1] or "mmap") == want


@requires_backend
@pytest.mark.parametrize("integrated", [True, False])
def test_a_lora_loaded_by_path_leaves_its_mapped_file(monkeypatch, tmp_path, integrated):
    from core.inference import diffusion_lora_files as lora_files

    _stub_cuda(monkeypatch, integrated = (integrated,))
    path = tmp_path / "plain.safetensors"
    stem = "transformer.blocks.0.to_q.lora_"
    save_file({f"{stem}A.weight": torch.ones(2, 4), f"{stem}B.weight": torch.ones(4, 2)}, str(path))

    class Pipe:
        def lora_state_dict(self, source, **_kwargs):
            self.mapped = safetensors.torch.load_file(source)
            return dict(self.mapped), {"r": 2}

        def load_lora_weights(self, source, adapter_name):
            self.state, self.metadata = self.lora_state_dict(source)

    pipe = Pipe()
    lora_files._load_lora_weights(pipe, str(path), "a")
    assert pipe.metadata == {"r": 2} and "lora_state_dict" not in vars(pipe)
    for key, tensor in pipe.mapped.items():
        assert torch.equal(pipe.state[key], tensor)
        assert pipe.state[key].data_ptr() != tensor.data_ptr()


def test_audio_models_and_assembled_pipelines_use_the_mapped_upload(monkeypatch):
    from core.inference import diffusion_fast_load as fast_load
    from core.inference.native_audio import NativeAudioBackend

    seen = []

    def upload(
        modules,
        device,
        logger = None,
    ):
        seen.append((list(modules), device))
        return contextlib.nullcontext()

    monkeypatch.setattr(fast_load, "mapped_upload", upload)
    model = torch.nn.Linear(2, 2)
    backend = types.SimpleNamespace(device = "cpu")
    backend._to_device = functools.partial(NativeAudioBackend._to_device, backend)
    assert NativeAudioBackend._move(backend, model) is model
    pipe = types.SimpleNamespace(components = {"vae": model, "x": None}, to = lambda device: None)
    fast_load.move_pipeline(pipe, "cpu")
    assert seen == [([model], "cpu"), ([model, None], "cpu")]
