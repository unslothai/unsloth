# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Smart App Control refuses a library with error 4551, often only on its first load. Simulated here: no Windows."""

import ctypes
import importlib
import importlib.util
import os
import subprocess
import sys
import textwrap
import time
from importlib.machinery import ExtensionFileLoader, ModuleSpec
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_windows_refused_libraries.py"
GERMAN = "Diese Datei wurde durch eine Anwendungssteuerungsrichtlinie blockiert."


class _Clock:
    time = staticmethod(time.time)

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _load():
    spec = importlib.util.spec_from_file_location("_refused_libraries_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = _Clock()
    return module


@pytest.fixture
def windows(monkeypatch):
    """Installs the module over a loader that follows `plan`: extension or file name -> errors still to raise."""
    plan, calls = {}, []

    def load(name):
        calls.append(name)
        errors = plan.get(name) or []
        if errors:
            raise errors.pop(0)
        return f"loaded {name}"

    def cdll(
        self,
        name = None,
        *args,
        **kwargs,
    ):
        load(name)

    mode = SimpleNamespace(value = 0x8000)
    kernel32 = SimpleNamespace(
        GetErrorMode = lambda: mode.value, SetErrorMode = lambda new: setattr(mode, "value", new)
    )
    loader = [lambda self, spec: load(spec.name)]
    monkeypatch.setattr(
        ExtensionFileLoader, "create_module", lambda self, spec: loader[0](self, spec)
    )
    monkeypatch.setattr(ctypes.CDLL, "__init__", cdll)
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: kernel32, raising = False)
    monkeypatch.setattr(
        ctypes, "FormatError", lambda code: GERMAN if code == 4551 else "?", raising = False
    )
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, "_unsloth_windows_error_mode", raising = False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils._runtime", None)
    del sys.modules["huggingface_hub.utils._runtime"]
    module = _load()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        assert module.install() is True
        assert _load().install() is False  # a second copy, as Studio and unsloth have
    yield SimpleNamespace(module = module, plan = plan, calls = calls, mode = mode, load = loader)
    sys.modules.pop("_unsloth_windows_error_mode", None)


def _refusal(name, text = GERMAN):
    return ImportError(
        f"DLL load failed while importing {name.rpartition('.')[2]}: {text}", name = name
    )


def _open(name):
    file = f"C:\\env\\Lib\\site-packages\\{name}.pyd"
    return ExtensionFileLoader(name, file).create_module(ModuleSpec(name, None, origin = file))


def test_does_nothing_off_windows():
    before = ExtensionFileLoader.create_module, ctypes.CDLL.__init__, list(sys.meta_path)
    if sys.platform != "win32":
        assert _load().install() is False
        assert before == (
            ExtensionFileLoader.create_module,
            ctypes.CDLL.__init__,
            list(sys.meta_path),
        )


@pytest.mark.parametrize("text", [GERMAN, "An Application Control policy has blocked this file."])
def test_refused_once_then_allowed(windows, capsys, text):
    windows.plan["regex._regex"] = [_refusal("regex._regex", text) for _ in range(3)]
    assert _open("regex._regex") == "loaded regex._regex"
    assert windows.calls == ["regex._regex"] * 4
    said = capsys.readouterr().err.splitlines()
    assert len(said) == 2 and "_regex.pyd" in said[1] and "allowed it after 12.0 s" in said[1]
    # Said before the wait, once per process.
    assert "is checking" in said[0] and "_regex.pyd" in said[0] and "up to 30 seconds" in said[0]
    windows.plan["numpy.a"] = [_refusal("numpy.a", text)]
    assert _open("numpy.a") == "loaded numpy.a"
    assert "is checking" not in capsys.readouterr().err


def test_refused_for_good_is_explained_and_waited_for_once(windows, capsys):
    first = _refusal("regex._regex")
    windows.plan["regex._regex"] = [first] + [_refusal("regex._regex") for _ in range(99)]
    with pytest.raises(ImportError) as caught:
        _open("regex._regex")
    text = str(caught.value)
    assert "Smart App Control" in text and "regex._regex.pyd" in text
    assert "not a broken install" in text and "try again" in text and GERMAN in text
    assert caught.value.__cause__ is first and caught.value.name == "regex._regex"
    waited = windows.module.time.now
    assert waited == sum(windows.module.WAITS) == 27 and len(windows.calls) == 5
    assert len(capsys.readouterr().err.splitlines()) == 2

    calls = len(windows.calls)
    with pytest.raises(ImportError):
        _open("regex._regex")
    assert windows.module.time.now == waited and len(windows.calls) == calls + 1


def test_other_errors_are_not_tried_again(windows):
    missing = ImportError(
        "DLL load failed while importing a: The specified module could not be found."
    )
    windows.plan["a"] = [missing]
    with pytest.raises(ImportError) as caught:
        _open("a")
    assert caught.value is missing
    not_found = FileNotFoundError(2, "Could not find module 'b.dll'")
    windows.plan["b.dll"] = [not_found]
    with pytest.raises(FileNotFoundError) as caught:
        ctypes.CDLL("b.dll")
    assert caught.value is not_found
    assert windows.calls == ["a", "b.dll"] and windows.module.time.now == 0


def test_all_files_share_one_budget(windows):
    module = windows.module
    for index in range(20):
        name = f"other{index}._c"
        windows.plan[name] = [_refusal(name) for _ in range(99)]
        with pytest.raises(ImportError):
            _open(name)
    assert module.time.now == 0 and len(windows.calls) == 40  # optional: one more try, at once
    for name in ("tokenizers.a", "tokenizers.b", "tokenizers.c", "tokenizers.d"):
        windows.plan[name] = [_refusal(name) for _ in range(99)]
        with pytest.raises(ImportError):
            _open(name)
    assert module.time.now <= module.SECONDS_PER_PROCESS
    windows.plan["regex._regex"] = [_refusal("regex._regex")]
    assert _open("regex._regex") == "loaded regex._regex"  # one more try is free
    assert module.time.now <= module.SECONDS_PER_PROCESS


def test_ctypes_refusal(windows):
    def refused():
        error = OSError(22, GERMAN)
        error.winerror = 4551
        return error

    file = "C:\\env\\Lib\\site-packages\\scipy.libs\\openblas.dll"
    windows.plan[file] = [refused()]
    ctypes.CDLL(file)
    assert windows.calls == [file] * 2
    errors = [refused() for _ in range(99)]
    windows.plan[file] = list(errors)
    with pytest.raises(OSError) as caught:
        ctypes.CDLL(file)
    assert caught.value is errors[0]
    assert windows.module._still_refused == [("scipy", file, None)]


@pytest.mark.parametrize("times", [2, 99])
def test_torch_dll_refusal(windows, monkeypatch, tmp_path, times):
    """torch/__init__.py loads its DLLs through kernel32, out of reach of the two wrappers."""
    package = tmp_path / "torch"
    package.mkdir()
    package.joinpath("__init__.py").write_text(
        "import plan_of_torch\nplan_of_torch.load()\nready = True\n", encoding = "utf-8"
    )
    left = [times]

    def load():
        if left[0]:
            left[0] -= 1
            error = OSError(
                22, GERMAN + ' Error loading "C:\\torch\\lib\\c10.dll" or one of its dependencies.'
            )
            error.winerror = 4551
            raise error

    for name in [name for name in sys.modules if name.partition(".")[0] == "torch"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "plan_of_torch", SimpleNamespace(load = load))
    monkeypatch.syspath_prepend(str(tmp_path))
    if times == 2:
        assert importlib.import_module("torch").ready
    else:
        with pytest.raises(OSError, match = "Smart App Control blocked .*c10.dll") as caught:
            importlib.import_module("torch")
        assert caught.value.winerror == 4551 and "torch" not in sys.modules
    sys.modules.pop("torch", None)


@pytest.mark.parametrize("refused", [True, False])
def test_hf_xet_is_switched_off_only_when_it_cannot_load(windows, monkeypatch, refused):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    monkeypatch.delitem(sys.modules, "hf_xet", raising = False)
    constants = SimpleNamespace(HF_HUB_DISABLE_XET = False)
    runtime = SimpleNamespace(is_package_available = lambda name: True, constants = constants)

    def import_module(name):
        if refused:
            raise _refusal(name)
        raise ImportError("something else")

    monkeypatch.setattr(windows.module, "importlib", SimpleNamespace(import_module = import_module))
    windows.module._check_hf_xet(runtime)
    assert runtime.is_package_available("numpy") is True
    assert runtime.is_package_available("hf_xet") is not refused
    assert constants.HF_HUB_DISABLE_XET is refused
    assert os.environ.get("HF_HUB_DISABLE_XET") == ("1" if refused else None)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)


def test_error_boxes_stay_closed_together_with_studio(windows):
    assert windows.mode.value == 0x8001
    path = ROOT / "studio" / "backend" / "utils" / "subprocess_compat.py"
    spec = importlib.util.spec_from_file_location("_subprocess_compat_under_test", path)
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    assert studio._ERROR_MODE is sys.modules["_unsloth_windows_error_mode"]
    assert studio._ERROR_MODE.before == 1


@pytest.mark.parametrize("name", ["hip_utils", "cuda_utils"])
def test_triton_compiles_its_refused_helper_again(windows, monkeypatch, tmp_path, name):
    """Triton's own cache repair: a cached helper that cannot load is compiled once more, in place."""
    build = pytest.importorskip("triton.runtime.build")
    file = tmp_path / f"{name}.pyd"
    file.write_bytes(b"old")
    os.utime(file, (1, 1))
    built, tried = [], []

    def load(self, spec):
        tried.append(file.read_bytes())
        if tried[-1] == b"old" or tried.count(b"new") < 3:  # the new file is refused at first too
            raise _refusal(name)
        return SimpleNamespace(__name__ = name)

    def compile_again(name, src, folder, *args, **kwargs):
        built.append(name)
        Path(folder, "out").write_bytes(b"new")
        return os.path.join(folder, "out")

    cache = SimpleNamespace(
        get_file = lambda name: str(file),
        put = lambda data, name, binary: (file.write_bytes(data), str(file))[1],
    )
    monkeypatch.setattr(build, "_get_cache_manager", lambda *args, **kwargs: cache)
    monkeypatch.setattr(build, "_build", compile_again)
    windows.load[0] = load
    monkeypatch.setattr(ExtensionFileLoader, "exec_module", lambda self, module: None)
    monkeypatch.setattr(
        build,
        "_load_module_from_path",
        lambda name, path: ExtensionFileLoader(name, path).create_module(
            ModuleSpec(name, None, origin = path)
        ),
    )
    module = build._compile_so(b"", "", name, [], [], [], [], load_module = True, language = "c")
    assert module.__name__ == name and built == [name]


# Runs in a new process: refuses the files matching REFUSE, the first TIMES loads of each, and makes the module under
# test (only it) believe this is Windows. The clock is fake, so nothing waits.
_SIMULATION = r"""
import ctypes, importlib.machinery as m, os, re, sys, time, types
refuse, times, seen = os.environ["REFUSE"], int(os.environ["TIMES"]), {}
real = m.ExtensionFileLoader.create_module
def create_module(self, spec):
    if re.search(refuse, spec.name):
        seen[spec.name] = seen.get(spec.name, 0) + 1
        if seen[spec.name] <= times:
            raise ImportError("DLL load failed while importing " + spec.name.rpartition(".")[2]
                + ": An Application Control policy has blocked this file.", name = spec.name, path = spec.origin)
    return real(self, spec)
m.ExtensionFileLoader.create_module = create_module
class Windows:
    platform = "win32"
    def __getattr__(self, name): return getattr(sys, name)
class Clock:
    now = 0.0
    def monotonic(self): return self.now
    def sleep(self, seconds): self.now += seconds
class Finder:
    def find_spec(self, name, path = None, target = None):
        if name != "unsloth._windows_refused_libraries": return None
        spec = m.PathFinder.find_spec(name, path, target)
        run = spec.loader.exec_module if spec else None
        def exec_module(module):
            run(module)
            module.sys, module.time = Windows(), Clock()
        if spec: spec.loader.exec_module = exec_module
        return spec
sys.meta_path.insert(0, Finder())
import unsloth
print("IMPORTED", seen)
"""

_TRAIN = r"""
from datasets import Dataset
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from tokenizers import Tokenizer, models, pre_tokenizers
from trl import SFTConfig, SFTTrainer
words = {w: i for i, w in enumerate(["<pad>", "</s>", "<unk>", "hello", "world"])}
core = Tokenizer(models.WordLevel(words, unk_token = "<unk>"))
core.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, pad_token = "<pad>", eos_token = "</s>", unk_token = "<unk>")
model = Qwen2ForCausalLM(Qwen2Config(vocab_size = 8, hidden_size = 16, intermediate_size = 16, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2, pad_token_id = 0, eos_token_id = 1, bos_token_id = 1))
trainer = SFTTrainer(model = model, processing_class = tokenizer,
    train_dataset = Dataset.from_dict({"text": ["hello world hello world"] * 8}),
    args = SFTConfig(output_dir = os.environ["OUT"], max_steps = 2, per_device_train_batch_size = 2, report_to = "none",
        dataset_text_field = "text", use_cpu = True, bf16 = False, fp16 = False))
print("TRAINED", trainer.train().global_step)
"""


def _needs(package):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"{package} is not installed")


def _run(
    tmp_path,
    refuse,
    times,
    code = "",
):
    env = dict(
        os.environ,
        REFUSE = refuse,
        TIMES = str(times),
        OUT = str(tmp_path),
        PYTHONPATH = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        OMP_NUM_THREADS = "2",
    )
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    return subprocess.run(
        [sys.executable, "-c", _SIMULATION + textwrap.dedent(code)],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        env = env,
        cwd = tmp_path,
        timeout = 600,
    )


def test_import_unsloth_with_regex_refused_once(tmp_path):
    _needs("unsloth_zoo")
    done = _run(tmp_path, r"^regex\.", 1)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "IMPORTED {'regex._regex': 2}" in done.stdout
    assert "allowed it after" in done.stderr


def test_import_unsloth_with_regex_refused_for_good(tmp_path):
    _needs("unsloth_zoo")
    done = _run(tmp_path, r"^regex\.", 999)
    assert done.returncode != 0
    assert "Windows Smart App Control blocked" in done.stderr.strip().splitlines()[-1]


@pytest.mark.parametrize("package", ["scipy", "sklearn", "PIL"])
def test_cpu_training_with_an_optional_library_refused_for_good(tmp_path, package):
    _needs("unsloth_zoo")
    _needs(package)
    done = _run(tmp_path, rf"^{package}\.", 999, _TRAIN)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "TRAINED 2" in done.stdout
    if package != "sklearn":  # transformers 5 imports scikit-learn only for assisted generation
        assert f"going on without {package}" in done.stderr
