# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Smart App Control refuses a library with error 4551, often only on its first load. Simulated here: no Windows."""

import ctypes
import hashlib
import importlib
import importlib.resources
import importlib.util
import inspect
import os
import pickle
import re
import subprocess
import sys
import textwrap
import time
import types
import zipfile
from importlib.machinery import ExtensionFileLoader, ModuleSpec, SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from zipimport import zipimporter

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


class _Function:
    def __init__(self, run):
        self.run = run

    def __call__(self, *args):
        return self.run(*args)


def _load():
    spec = importlib.util.spec_from_file_location("_refused_libraries_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = _Clock()
    return module


@pytest.fixture
def windows(monkeypatch):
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
    # On Windows `import unsloth` has installed the real one already.
    others = [finder for finder in sys.meta_path if type(finder).__name__ != "_Finder"]
    monkeypatch.setattr(sys, "meta_path", others)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils._runtime", None)
    del sys.modules["huggingface_hub.utils._runtime"]
    monkeypatch.delitem(sys.modules, "triton.runtime.build", raising = False)
    module = _load()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        assert module.install() is True
        assert _load().install() is False
    yield SimpleNamespace(module = module, plan = plan, calls = calls, mode = mode, load = loader)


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
    assert "is checking" in said[0] and "_regex.pyd" in said[0] and "up to 30 seconds" in said[0]
    windows.plan["numpy.a"] = [_refusal("numpy.a", text)]
    assert _open("numpy.a") == "loaded numpy.a"
    assert "is checking" not in capsys.readouterr().err


def test_refused_for_good_is_explained_and_waited_for_once(windows, capsys):
    windows.plan["regex._regex"] = [_refusal("regex._regex") for _ in range(99)]
    with pytest.raises(ImportError) as caught:
        _open("regex._regex")
    text = str(caught.value)
    assert "Smart App Control" in text and "regex._regex.pyd" in text
    assert "not a broken install" in text and "try again" in text and GERMAN in text
    assert caught.value.name == "regex._regex" and windows.module.came_from_refusal(caught.value)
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
    assert _open("regex._regex") == "loaded regex._regex"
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
    assert caught.value is errors[0] and caught.value.winerror == 4551
    assert "not a broken install" in str(caught.value) and GERMAN in str(caught.value)
    assert windows.module._still_refused == [("scipy", file, None)]


_ONE_START = """
import sys
if getattr(sys, "_torch_import_started", False):
    raise ImportError("`torch` can only be initialized once per process")
sys._torch_import_started = True
"""


@pytest.mark.parametrize("one_start", ["", _ONE_START])
@pytest.mark.parametrize("times", [2, 99])
def test_torch_dll_refusal(windows, monkeypatch, tmp_path, times, one_start):
    monkeypatch.setattr(sys, "_torch_import_started", False, raising = False)
    package = tmp_path / "torch"
    package.mkdir()
    package.joinpath("__init__.py").write_text(
        f"{one_start}import plan_of_torch\nplan_of_torch.load()\nready = True\n", encoding = "utf-8"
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
        starts = left[0]
        for _ in range(3):
            with pytest.raises(OSError, match = "Smart App Control blocked .*c10.dll"):
                importlib.import_module("torch")
        assert left[0] == starts
        left[0] = 0
        windows.module.time.now += 60
        assert importlib.import_module("torch").ready
    sys.modules.pop("torch", None)


def test_each_large_torch_dll_gets_its_signed_copy_in_one_start(windows, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "_torch_import_started", False, raising = False)
    package = tmp_path / "torch"
    package.mkdir()
    package.joinpath("__init__.py").write_text(
        f"{_ONE_START}import plan_of_torch\nplan_of_torch.load()\nready = True\n", encoding = "utf-8"
    )
    unsigned = ["torch_cpu.dll", "torch_cuda.dll"]

    def load():
        if unsigned:
            error = OSError(22, f'{GERMAN} Error loading "C:\\torch\\lib\\{unsigned[0]}".')
            error.winerror = 4551
            raise error

    def sign(file, refused = False):
        name = file.rpartition("\\")[2]
        if not refused or name not in unsigned:
            return False
        unsigned.remove(name)
        return True

    monkeypatch.setattr(windows.module, "_signed_copy", sign)
    monkeypatch.setattr(windows.module, "_try_again", lambda *a: pytest.fail("waited"))
    for name in [name for name in sys.modules if name.partition(".")[0] == "torch"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "plan_of_torch", SimpleNamespace(load = load))
    monkeypatch.syspath_prepend(str(tmp_path))
    assert importlib.import_module("torch").ready and not unsigned
    sys.modules.pop("torch", None)


def test_a_refused_dll_that_the_named_one_imports_gets_its_signed_copy(
    windows, monkeypatch, tmp_path
):
    monkeypatch.setattr(sys, "_torch_import_started", False, raising = False)
    lib = tmp_path / "torch" / "lib"
    lib.mkdir(parents = True)
    names = ["cublas64_12.dll", "cublasLt64_12.dll", "cufft64_11.dll", "shm.dll", "torch_cuda.dll"]
    for name in names:
        (lib / name).touch()
    lib.parent.joinpath("__init__.py").write_text(
        f"{_ONE_START}import plan_of_torch\nplan_of_torch.load()\nready = True\n", encoding = "utf-8"
    )
    unsigned = {"cublasLt64_12.dll", "cufft64_11.dll", "torch_cuda.dll"}
    refused = {"cublasLt64_12.dll": "cublas64_12.dll", "torch_cuda.dll": "shm.dll"}
    signed, freed = [], []

    def load():
        for name, asked in refused.items():
            if name in unsigned:
                error = OSError(
                    22, f'{GERMAN} Error loading "{lib / asked}" or one of its dependencies.'
                )
                error.winerror = 4551
                raise error

    def sign(file, refused = False):
        name = os.path.basename(file)
        if not refused or name not in unsigned:
            return False
        unsigned.remove(name)
        signed.append(name)
        return True

    def map_alone(file, _, flags):
        assert flags == 1
        return None if os.path.basename(file) in refused else 7

    kernel32 = SimpleNamespace(
        LoadLibraryExW = _Function(map_alone), FreeLibrary = _Function(freed.append)
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error: kernel32, raising = False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 4551, raising = False)
    is_unsigned = lambda file: os.path.basename(file) in unsigned  # noqa: E731
    monkeypatch.setattr(windows.module, "_signed_files", SimpleNamespace(is_unsigned = is_unsigned))
    monkeypatch.setattr(windows.module, "_signed_copy", sign)
    monkeypatch.setattr(windows.module, "_try_again", lambda *a: pytest.fail("waited"))
    for name in [name for name in sys.modules if name.partition(".")[0] == "torch"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "plan_of_torch", SimpleNamespace(load = load))
    monkeypatch.syspath_prepend(str(tmp_path))
    assert importlib.import_module("torch").ready
    assert signed == ["cublasLt64_12.dll", "torch_cuda.dll"] and freed == [7]
    sys.modules.pop("torch", None)


@pytest.mark.parametrize(
    "package, python, named",
    [("torch", (3, 12), True), ("torch", (3, 13), False), ("scipy", (3, 12), False)],
)
def test_refused_torch_names_python_313_only_where_it_helps(
    windows, monkeypatch, package, python, named
):
    file = f"C:\\env\\Lib\\site-packages\\{package}\\lib\\some.dll"
    error = OSError(22, GERMAN)
    error.winerror = 4551
    windows.plan[file] = [error] * 99
    with monkeypatch.context() as patch:
        patch.setattr(sys, "version_info", (*python, 1, "final", 0))
        with pytest.raises(OSError, match = "try again in a while") as caught:
            ctypes.CDLL(file)
    assert ("environment with Python 3.13" in str(caught.value)) is named
    assert GERMAN in str(caught.value)


@pytest.mark.parametrize(
    "body, first",
    [
        ("raise ImportError('no numpy')", "no numpy"),
        (f"import torch._C\nraise ImportError({GERMAN!r})", GERMAN),
    ],
)
def test_a_second_start_of_torch_stays_forbidden(windows, monkeypatch, tmp_path, body, first):
    monkeypatch.setattr(sys, "_torch_import_started", False, raising = False)
    package = tmp_path / "torch"
    package.mkdir()
    package.joinpath("__init__.py").write_text(f"{_ONE_START}{body}\n", encoding = "utf-8")
    package.joinpath("_C.py").touch()
    for name in [name for name in sys.modules if name.partition(".")[0] == "torch"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    for message in (first, "once per process"):
        with pytest.raises(ImportError, match = message):
            importlib.import_module("torch")
        windows.module.time.now += 60  # a refusal is repeated until then
    sys.modules.pop("torch._C", None)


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


RUNTIME = "constants = None\ndef is_package_available(name):\n    return True\n"
ANSWER = "def answer():\n    return 42\n"
FILES = {
    "huggingface_hub/__init__.py": "",
    "huggingface_hub/utils/__init__.py": "",
    "huggingface_hub/utils/_runtime.py": RUNTIME,
    "huggingface_hub/utils/_second.py": "value = 2\n",
    "transformers/__init__.py": "",
    "transformers/models/__init__.py": ANSWER,
    "transformers/models/data.txt": "data",
}


@pytest.fixture
def small_packages():
    """Room for the packages in FILES; the real ones come back afterwards."""

    def ours():
        roots = ("huggingface_hub", "transformers")
        return {n: m for n, m in sys.modules.items() if n.partition(".")[0] in roots}

    real = ours()
    for name in real:
        del sys.modules[name]
    yield
    for name in ours():
        del sys.modules[name]
    sys.modules.update(real)


def test_one_loader_object_for_many_modules(windows, small_packages):
    """pytest's assertion rewriting hook is one loader for every module it rewrites."""

    class Shared:
        def find_spec(
            self,
            name,
            path = None,
            target = None,
        ):
            file = name.replace(".", "/")
            for file, package in ((f"{file}/__init__.py", True), (f"{file}.py", False)):
                if file in FILES:
                    spec = importlib.util.spec_from_loader(name, self, is_package = package)
                    spec.loader_state = FILES[file]
                    return spec

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            exec(module.__spec__.loader_state, vars(module))

    shared = Shared()
    sys.meta_path.insert(1, shared)
    first = importlib.import_module("huggingface_hub.utils._runtime")
    assert first.is_package_available.__module__ == windows.module.__name__
    assert importlib.import_module("huggingface_hub.utils._second").value == 2
    assert vars(shared) == {}
    assert first.__loader__ is first.__spec__.loader is shared


@pytest.mark.parametrize("zipped", [True, False])
def test_the_original_loader_still_answers(windows, monkeypatch, tmp_path, small_packages, zipped):
    """A zip file has one loader per folder. What asks a loader or a spec something must not notice ours."""
    place = tmp_path / "packages.zip"
    if zipped:
        with zipfile.ZipFile(place, "w") as file:
            for name, text in FILES.items():
                file.writestr(name, text)
    else:
        for name, text in FILES.items():
            (place / name).parent.mkdir(parents = True, exist_ok = True)
            (place / name).write_text(text, encoding = "utf-8", newline = "")
    monkeypatch.syspath_prepend(str(place))
    importlib.import_module("huggingface_hub.utils._runtime")
    assert importlib.import_module("huggingface_hub.utils._second").value == 2

    name = "transformers.models"

    found = importlib.util.find_spec(name)  # not run yet
    assert found.loader.get_source(name) == ANSWER and found.loader.is_package(name)
    assert found.loader.get_filename(name) == found.origin
    assert found.loader.get_data(found.origin) == ANSWER.encode()
    assert pickle.loads(pickle.dumps(found)).loader.get_source(name) == ANSWER

    models = importlib.import_module(name)
    assert models.answer() == 42 and inspect.getsource(models.answer) == ANSWER
    assert importlib.resources.files(models).joinpath("data.txt").read_text() == "data"
    assert type(models.__loader__) is (zipimporter if zipped else SourceFileLoader)
    assert models.__spec__.loader is models.__loader__
    assert pickle.loads(pickle.dumps(models.__spec__)).origin == models.__spec__.origin
    assert importlib.reload(models).answer() == 42


@pytest.mark.parametrize("loader", [None, SimpleNamespace(load_module = None)])
def test_a_loader_without_exec_module_is_left_alone(windows, loader):
    spec = ModuleSpec("trl.old", loader)
    sys.meta_path.insert(1, SimpleNamespace(find_spec = lambda *asked: spec))
    assert sys.meta_path[0].find_spec("trl.old") is spec and spec.loader is loader


def test_error_boxes_stay_closed(windows):
    assert windows.mode.value == 0x8001


@pytest.mark.parametrize("name", ["hip_utils", "cuda_utils"])
def test_triton_compiles_its_refused_helper_again(windows, monkeypatch, tmp_path, name):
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


def test_the_next_start_does_not_wait_again_for_a_refused_triton_helper(
    windows, monkeypatch, tmp_path
):
    def start(
        folder,
        build,
        allowed = (),
    ):
        """A new process: Triton tries its cached file, then builds a new one, whose bytes always differ."""
        module = windows.module
        module._spent, module._still_refused[:], module.time.now = 0.0, [], 0.0
        file = tmp_path / folder / "cuda_utils.pyd"
        file.parent.mkdir(exist_ok = True)

        def load(self, spec):
            if file.read_bytes() not in allowed:
                raise _refusal("cuda_utils")
            return "loaded"

        windows.load[0] = load
        loaded = None
        for data in (None, build):
            if data is not None:
                file.write_bytes(data)
            elif file.exists():
                os.utime(file, (1, 1))
            else:
                continue
            try:
                loaded = ExtensionFileLoader("cuda_utils", str(file)).create_module(
                    ModuleSpec("cuda_utils", None, origin = str(file))
                )
                break
            except ImportError as error:
                assert "Smart App Control" in str(error)
        return loaded, module.time.now

    assert start("a", b"1") == (None, 27.0)
    assert start("a", b"2") == (None, 0.0)
    assert start("a", b"3", allowed = [b"2"]) == (
        "loaded",
        0.0,
    )  # Windows allowed the last build since
    assert start("a", b"4", allowed = [b"4"]) == ("loaded", 0.0)
    assert start("b", b"5") == (None, 27.0)  # another Triton has another folder


# Refuses files matching REFUSE on their first TIMES loads; the module under test sees Windows and a fake clock.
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
    if package == "PIL" and importlib.util.find_spec("vllm") is not None:
        pytest.skip("vLLM needs Pillow, and there is no vLLM on Windows")
    done = _run(tmp_path, rf"^{package}\.", 999, _TRAIN)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "TRAINED 2" in done.stdout
    if package != "sklearn":  # transformers 5 imports scikit-learn only for assisted generation
        assert f"going on without {package}" in done.stderr


_NVIDIA, _AMD = "int cuda;\n", 'hipLibSearchPaths[] = {"%s"};\n'
_ENTRIES = {
    "3.8": "def _compile_so(src, src_path, name, load_module = True):\n    return 'built here', name\n",
    "3.7": "def compile_module_from_src(src, name, library_dirs = None):\n    return 'built here', name\n",
}


def _triton_loads(tmp_path, monkeypatch, entry, sources):
    module = _load()
    monkeypatch.setattr(importlib.machinery, "EXTENSION_SUFFIXES", [".py"])
    for folder, body in (("triton", ""), ("triton/runtime", ""), ("unsloth_triton_helper", "")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "__init__.py").write_text(body)
    (tmp_path / "triton" / "runtime" / "build.py").write_text(_ENTRIES[entry])
    for name, source in (
        ("cuda_utils", _NVIDIA),
        ("hip_utils", _AMD % "/*py_libhip_search_path*/"),
    ):
        folder = (
            tmp_path / "unsloth_triton_helper" / hashlib.sha256(source.encode()).hexdigest()[:16]
        )
        folder.mkdir()
        (folder / f"{name}.py").write_text(
            "import os\nlibhip = os.environ.get('UNSLOTH_TRITON_LIBHIP')\nsigned = True\n"
        )
    for name in ("triton", "triton.runtime", "triton.runtime.build", "unsloth_triton_helper"):
        monkeypatch.delitem(sys.modules, name, raising = False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", [module._Finder(), *sys.meta_path])
    monkeypatch.delenv("UNSLOTH_TRITON_LIBHIP", raising = False)
    build = importlib.import_module("triton.runtime.build")
    if entry == "3.8":
        return [build._compile_so(src = s.encode(), src_path = "x.c", name = n) for n, s in sources]
    return [build.compile_module_from_src(src = s, name = n) for n, s in sources]


@pytest.mark.parametrize("entry", _ENTRIES)
def test_triton_loads_the_signed_helper_and_builds_only_what_is_missing(
    tmp_path, monkeypatch, entry
):
    hip = _AMD % r"C:\\venv\\torch\\lib\\amdhip64_7.dll"
    cuda, amd, newer, other = _triton_loads(
        tmp_path,
        monkeypatch,
        entry,
        [
            ("cuda_utils", _NVIDIA.replace("\n", "\r\n")),
            ("hip_utils", hip),
            ("cuda_utils", "int a_newer_triton;\n"),
            ("something_else", _NVIDIA),
        ],
    )
    assert cuda.signed and amd.signed
    assert amd.libhip == r"C:\venv\torch\lib\amdhip64_7.dll"
    assert newer == ("built here", "cuda_utils") and other == ("built here", "something_else")


def test_a_triton_imported_before_unsloth_gets_the_signed_helper_too(windows, monkeypatch):
    build = SimpleNamespace(_compile_so = lambda src, **kwargs: "built here")
    monkeypatch.setitem(sys.modules, "triton.runtime.build", build)
    monkeypatch.setattr(ExtensionFileLoader, "create_module", lambda self, spec: None)
    monkeypatch.setattr(sys, "platform", "win32")
    assert _load().install() is True
    assert getattr(build._compile_so, windows.module._MARK, False)


def test_triton_builds_its_own_helper_when_the_signed_one_does_not_load(
    tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "site"
    folder.mkdir()
    sources = [("cuda_utils", _NVIDIA)]
    monkeypatch.setattr(
        importlib.util,
        "module_from_spec",
        _raise_for("cuda_utils", importlib.util.module_from_spec),
    )
    assert _triton_loads(folder, monkeypatch, "3.8", sources) == [("built here", "cuda_utils")]
    assert "the signed one does not load" in capsys.readouterr().err


def _raise_for(name, original):
    def module_from_spec(spec):
        if spec.name == name:
            raise ImportError("DLL load failed")
        return original(spec)

    return module_from_spec


_CLOUD_LIBRARIES = {
    "pyarrow._azurefs": "arrow_azure",
    "pyarrow._gcsfs": "arrow_gcs",
    "pyarrow._s3fs": "arrow_s3",
}
_CLOUD = """
import importlib.util, os, pickle, sys
import pyarrow as pa
spec = importlib.util.spec_from_file_location("refused", os.environ["MODULE"])
refused = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refused)
refused._smart_app_control_is_on = lambda: os.environ["SAC"] == "1"
sys.meta_path.insert(0, refused._Finder())
import pyarrow.parquet as pq, pyarrow.dataset as ds, pyarrow.fs as fs
pq.write_table(pa.table({"a": [1, 2]}), "a.parquet")
print("READ", pq.read_table("a.parquet")["a"].to_pylist(), ds.dataset("a.parquet").count_rows(), fs.LocalFileSystem().type_name)
print("AT IMPORT", *sorted(name for name in sys.modules if name in ("pyarrow._azurefs", "pyarrow._gcsfs", "pyarrow._s3fs")))
"""
_S3_USES = {
    "nothing": "",
    "attribute": """
from pyarrow.fs import S3FileSystem, S3LogLevel
assert S3FileSystem(anonymous = True, region = "us-east-1").type_name == "s3"
assert fs.S3FileSystem is S3FileSystem
try:
    fs.nothing_of_this_name
except AttributeError as error:
    assert "nothing_of_this_name" in str(error)
""",
    # pickle, and PyArrow for an s3:// address, load the module without pyarrow.fs
    "module": """
from pyarrow._s3fs import S3FileSystem
pickle.loads(pickle.dumps(S3FileSystem(anonymous = True, region = "us-east-1")))
""",
    # S3 starts inside arrow.dll, then the address turns out to be wrong
    "address": """
try:
    fs.FileSystem.from_uri("s3://bucket/key?no_such_option=1")
except pa.ArrowInvalid:
    pass
""",
}


@pytest.mark.parametrize("use", _S3_USES)
@pytest.mark.parametrize("enforced", [True, False])
def test_pyarrow_loads_cloud_storage_only_when_it_is_used(tmp_path, enforced, use):
    """Smart App Control refuses arrow_s3.dll and arrow_gcs.dll; reading a local file needs neither."""
    _needs("pyarrow")
    _needs("pyarrow._s3fs")
    folder = Path(importlib.util.find_spec("pyarrow").origin).parent
    at_import = [
        part
        for part, library in _CLOUD_LIBRARIES.items()
        if importlib.util.find_spec(part) and not (enforced and any(folder.glob(f"*{library}.*")))
    ]
    done = subprocess.run(
        [sys.executable, "-c", _CLOUD + _S3_USES[use]],
        env = dict(os.environ, MODULE = str(MODULE), SAC = str(int(enforced))),
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    # S3 that is not shut down crashes the process at its end.
    assert done.returncode == 0 and "FinalizeS3" not in done.stderr, done.stderr[-3000:]
    assert done.stdout.splitlines() == [
        "READ [1, 2] 2 local",
        " ".join(["AT IMPORT", *at_import]),
    ]


@pytest.mark.parametrize(
    "files, waiting",
    [
        (["arrow.dll"], []),  # 23 to 25: all of it is in arrow.dll
        (["arrow.dll", "arrow_s3.dll", "arrow_s3.lib"], ["pyarrow._s3fs"]),  # 26
        (["arrow_azure.dll", "arrow_gcs.dll", "arrow_s3.dll"], sorted(_CLOUD_LIBRARIES)),  # 27
    ],
)
def test_only_a_cloud_library_of_its_own_waits(windows, monkeypatch, tmp_path, files, waiting):
    for file in files:
        (tmp_path / file).touch()
    for part in _CLOUD_LIBRARIES:
        monkeypatch.setitem(sys.modules, part, None)
        del sys.modules[part]
    at_exit = []
    monkeypatch.setattr(windows.module.atexit, "register", at_exit.append)
    fs = types.ModuleType("pyarrow.fs")
    fs.__file__ = str(tmp_path / "fs.py")
    fs.__getattr__ = own = lambda name: name
    seen = []
    windows.module._load_cloud_storage_on_first_use(
        lambda module: seen.extend(part for part in _CLOUD_LIBRARIES if part in sys.modules), fs
    )
    assert seen == waiting and not sys.modules.keys() & _CLOUD_LIBRARIES.keys()
    assert (fs.__getattr__ is own) is (not waiting) and fs.anything_else == "anything_else"
    assert len(at_exit) == ("pyarrow._s3fs" in waiting)
    for shut_down in at_exit:
        shut_down()  # S3 was never used
        done = []
        sys.modules["pyarrow._s3fs"] = SimpleNamespace(ensure_s3_finalized = lambda: done.append(1))
        shut_down()
        assert done == [1]
        del sys.modules["pyarrow._s3fs"]

    def refuse(name):
        raise _refusal(name)

    monkeypatch.setattr(windows.module.importlib, "import_module", refuse)
    for part in waiting:
        with pytest.raises(ImportError, match = part.rpartition(".")[2]):
            getattr(fs, windows.module._CLOUD_STORAGE[part][1][0])


@pytest.mark.parametrize("devel", (False, True))
@pytest.mark.parametrize("imported_before", (False, True))
def test_triton_never_starts_the_unsigned_rocm_sdk(
    windows, monkeypatch, tmp_path, devel, imported_before
):
    started = []

    class _Refused(OSError):
        winerror = 4551

    def check_output(command, **kwargs):
        started.append(command)
        if command[0] == "rocm-sdk":
            raise _Refused("refused")
        return b"C:/rocm"

    monkeypatch.setattr(subprocess, "check_output", check_output)
    amd = tmp_path / "triton" / "backends" / "amd"
    amd.mkdir(parents = True)
    for folder in (amd, amd.parent, amd.parent.parent):
        (folder / "__init__.py").write_text("")
    (amd / "driver.py").write_text(
        "import subprocess\n"
        "def root():\n"
        "    try:\n"
        "        return subprocess.check_output(['rocm-sdk', 'path', '--root'], stderr = -3)\n"
        "    except (subprocess.CalledProcessError, FileNotFoundError):\n"
        "        return None\n"
        "ROOT = root() if not __import__('os').environ.get('LATER') else None\n"
    )
    for name in ("rocm_sdk", *(("rocm_sdk_devel",) if devel else ())):
        (tmp_path / f"{name}.py").write_text("")
    for name in [each for each in sys.modules if each.partition(".")[0] == "triton"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    if imported_before:
        monkeypatch.setenv("LATER", "1")
        importlib.import_module("triton.backends.amd.driver")
        monkeypatch.setattr(ExtensionFileLoader, "create_module", lambda self, spec: None)
        monkeypatch.setattr(sys, "platform", "win32")
        assert _load().install() is True
    driver = importlib.import_module("triton.backends.amd.driver")
    for name in [each for each in sys.modules if each.partition(".")[0] == "triton"]:
        monkeypatch.delitem(sys.modules, name)

    assert driver.root() == (b"C:/rocm" if devel else None)
    assert bool(started) is devel and all(command[0] == sys.executable for command in started)


def test_a_refused_rocm_sdk_of_another_python_counts_as_missing(windows, monkeypatch):
    class _Refused(OSError):
        winerror = 4551

    def check_output(command, **kwargs):
        raise _Refused(command[0])

    monkeypatch.setattr(subprocess, "check_output", check_output)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    windows.module._ask_rocm_sdk_without_its_exe()
    with pytest.raises(FileNotFoundError):
        subprocess.check_output(["rocm-sdk", "path", "--root"], stderr = subprocess.DEVNULL)
    with pytest.raises(_Refused):
        subprocess.check_output(["rocm-sdk", "version"])


@pytest.mark.parametrize("enforced", [True, False])
def test_web_packages_are_plain_python_only_with_smart_app_control(windows, monkeypatch, enforced):
    module = windows.module
    monkeypatch.setattr(module, "_smart_app_control_is_on", lambda: enforced)
    switches = [f"{package}_NO_EXTENSIONS" for package in module._PLAIN_BY_SWITCH]
    for switch in switches:
        monkeypatch.setenv(switch, "")
        monkeypatch.delenv(switch)
    monkeypatch.setenv("YARL_NO_EXTENSIONS", "")  # the user's own choice stays
    module._use_plain_web_packages()
    assert [os.environ.get(switch) for switch in switches[:-1]] == ["1" if enforced else None] * 4
    assert os.environ["YARL_NO_EXTENSIONS"] == ""
    for name in sorted(module._PLAIN_BY_IMPORT_ERROR):
        if enforced:
            with pytest.raises(ImportError) as caught:
                _open(name)
            assert not module.came_from_refusal(caught.value)
        else:
            assert _open(name) == f"loaded {name}"
    assert windows.calls == ([] if enforced else sorted(module._PLAIN_BY_IMPORT_ERROR))


def test_the_web_packages_work_without_their_compiled_files():
    """The real packages: a renamed switch or a dropped fallback shows up here."""
    for package in ("aiohttp", "markupsafe", "websockets"):
        pytest.importorskip(package)
    code = """
import asyncio, ctypes, sys
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("refused", sys.argv[1])
refused = module_from_spec(spec)
spec.loader.exec_module(refused)
refused._smart_app_control_is_on = lambda: True
platform, sys.platform = sys.platform, "win32"
assert refused.install()
sys.platform = platform

import aiohttp
import markupsafe
import websockets.frames
from aiohttp import web
from multidict import CIMultiDict
from yarl import URL


async def answer(request):
    return web.json_response({"word": request.query["word"], "got": await request.text()})


async def main():
    app = web.Application()
    app.router.add_post("/say", answer)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    url = URL(f"http://127.0.0.1:{port}/say").with_query(word = "h\u00e9 llo")
    async with aiohttp.ClientSession(headers = CIMultiDict(a = "b")) as session:
        async with session.post(url, data = "x" * 100000) as response:
            body = await response.json()
    await runner.cleanup()
    assert body == {"word": "h\u00e9 llo", "got": "x" * 100000}


asyncio.run(main())
assert markupsafe.escape("<a>") == "&lt;a&gt;"
assert websockets.frames.apply_mask(b"abcde", b"1234") == bytes(a ^ b for a, b in zip(b"abcde", b"12341"))
plain = ("aiohttp", "frozenlist", "markupsafe", "multidict", "propcache", "websockets", "yarl")
print(sorted(name for name, module in sys.modules.items() if name.partition(".")[0] in plain
             and isinstance(getattr(getattr(module, "__spec__", None), "loader", None), ExtensionFileLoader)))
"""
    run = subprocess.run(
        [sys.executable, "-c", code, str(MODULE)], capture_output = True, text = True, timeout = 120
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "[]"


_JSONSCHEMA = """
import pickle, sys
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("refused", sys.argv[1])
refused = module_from_spec(spec)
spec.loader.exec_module(refused)
refused._smart_app_control_is_on = lambda: sys.argv[2] == "on"
platform, sys.platform = sys.platform, "win32"
assert refused.install()
sys.platform = platform

import jsonschema
import rpds

tree = {"type": "object", "properties": {"x": {"type": "integer"}, "next": {"$ref": "#/$defs/tree"}}}
validator = jsonschema.Draft202012Validator({"$defs": {"tree": tree}, "$ref": "#/$defs/tree"})
print([error.message for error in validator.iter_errors({"x": 1, "next": {"next": {"x": "a"}}})])
small = jsonschema.Draft202012Validator.TYPE_CHECKER.remove("integer").redefine("even", lambda c, n: n % 2 == 0)
print(small.is_type(4, "even"), sorted(small._type_checkers))
one = rpds.HashTrieMap({"a": 1})
two = one.insert("b", 2)
print(dict(one), sorted(two.items()), dict(two.remove("a")), two.discard("c") == two, one == {"a": 1}, hash(one) == hash(two.remove("b")))
print(rpds.HashTrieMap.convert(one) is one, one.update(two, {"c": 3}).get("c"), pickle.loads(pickle.dumps(two)) == two)
some = rpds.HashTrieSet({1, 2})
print(sorted(some.insert(3)), sorted(some.update([4], [5])), sorted(some.discard(1)), sorted(some | rpds.HashTrieSet({9})), some == rpds.HashTrieSet([2, 1]), bool(rpds.HashTrieSet()))
print(list(rpds.List([1, 2]).push_front(0)), list(rpds.List(1, 2).rest), len(rpds.List()), rpds.List([1]) == rpds.List([1]))
for missing in (lambda: one["z"], lambda: one.remove("z"), lambda: some.remove(9)):
    try:
        missing()
    except KeyError as error:
        print(error)
print(rpds.__spec__.origin.endswith("_plain_rpds.py"), file = sys.stderr)
"""


def test_jsonschema_works_the_same_without_the_library_of_rpds():
    pytest.importorskip("jsonschema")
    runs = [
        subprocess.run(
            [sys.executable, "-c", _JSONSCHEMA, str(MODULE), switch], capture_output = True, text = True
        )
        for switch in ("on", "off")
    ]
    assert [run.returncode for run in runs] == [0, 0], runs
    assert [run.stderr.strip() for run in runs] == ["True", "False"]
    assert runs[0].stdout == runs[1].stdout
    assert "'a' is not of type 'integer'" in runs[0].stdout


def test_both_files_read_the_same_switch():
    """_windows_refused_libraries.py cannot import import_fixes.py, which loads torch."""
    bodies = [
        re.search(
            r"def _smart_app_control_is_on\(\):\n    \"\"\".*?\"\"\"\n(.*?)\n\n\n",
            path.read_text("utf-8"),
            re.S,
        )[1]
        for path in (MODULE, ROOT / "unsloth" / "import_fixes.py")
    ]
    assert bodies[0] == bodies[1]
