# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
from importlib.metadata import distribution as importlib_distribution
from importlib.metadata import version as importlib_version
from importlib.metadata import PackageNotFoundError
from packaging.version import Version as TrueVersion
import re
import bisect
import math
import json
import logging
import textwrap
import warnings
import platform
import sys
import sysconfig
import threading
import functools
import gc
import inspect
import itertools
import types

# Values of UNSLOTH_ENABLE_LOGGING that turn verbose output on, everywhere in Unsloth.
_UNSLOTH_LOGGING_ON = ("1", "True", "true")


def unsloth_logging_enabled():
    """UNSLOTH_ENABLE_LOGGING read now (the module constant below is read once at import)."""
    return os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") in _UNSLOTH_LOGGING_ON


# We cannot do from unsloth_zoo.log import logger since FBGEMM might cause seg faults.
UNSLOTH_ENABLE_LOGGING = unsloth_logging_enabled()
logger = logging.getLogger(__name__)
if UNSLOTH_ENABLE_LOGGING:
    logging.basicConfig(level = logging.INFO, format = "[%(name)s|%(levelname)s]%(message)s")
    logger.setLevel(logging.INFO)
else:
    logging.basicConfig(level = logging.WARNING, format = "[%(name)s|%(levelname)s]%(message)s")
    logger.setLevel(logging.WARNING)

_AMDGPU_IDS_MISSING_TEXT = "amdgpu.ids: No such file or directory"


def Version(version):
    try:
        new_version = str(version)
        new_version = re.match(r"[0-9\.]{1,}", new_version)
        if new_version is None:
            raise ValueError(f"Could not parse version: {version}")
        new_version = new_version.group(0).rstrip(".")
        if new_version != version:
            new_version += ".1"
        return TrueVersion(new_version)
    except:
        from inspect import getframeinfo, stack
        caller = getframeinfo(stack()[1][0])
        raise RuntimeError(
            f"Unsloth: Could not get version for `{version}`\n"
            f"File name = [{caller.filename}] Line number = [{caller.lineno}]"
        )


class HideLoggingMessage(logging.Filter):
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text

    def filter(self, x):
        return not (self.text in x.getMessage())


class HidePrintMessage:
    def __init__(self, original_stream):
        self._original_stream = original_stream
        self._hidden_texts = []

    def add_filter(self, text):
        self._hidden_texts.append(text)

    def write(self, message):
        if not any(text in message for text in self._hidden_texts):
            self._original_stream.write(message)

    def flush(self):
        self._original_stream.flush()

    def __getattr__(self, name):
        return getattr(self._original_stream, name)


import contextlib
import ctypes

try:
    _libc = ctypes.CDLL(None)
except Exception:
    _libc = None


@contextlib.contextmanager
def suppress_cuda_printf():
    """Suppress CUDA device-side printf by redirecting stdout/stderr fds to /dev/null.

    CUDA device printf (e.g. CUTLASS "Arch conditional MMA" errors on Blackwell)
    writes to fd 1 at the C level, bypassing Python's sys.stdout, so the
    HidePrintMessage filter can't catch it. Redirect fd 1 and 2 at the OS level,
    sync CUDA, then restore.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds = {}
    try:
        for fd in (1, 2):
            saved_fds[fd] = os.dup(fd)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, fd)
            os.close(devnull)
        yield
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
        if _libc is not None:
            try:
                _libc.fflush(None)
            except Exception:
                pass
        for fd, saved in saved_fds.items():
            os.dup2(saved, fd)
            os.close(saved)


if not UNSLOTH_ENABLE_LOGGING:
    import sys

    sys.stderr = HidePrintMessage(sys.stderr)
    # https://github.com/pytorch/FBGEMM/blob/d99cd96490ec4aabac2ee95b1e76ea4dcfcfa628/fbgemm_gpu/experimental/gemm/triton_gemm/utils.py#L43-L52
    sys.stderr.add_filter("TMA benchmarks will be running")
    # CUTLASS/FBGEMM MMA instruction error on SM90 vs SM100 (Blackwell) GPUs: https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp
    sys.stderr.add_filter("Arch conditional MMA instruction used without targeting")
    # CUTLASS arch conditional errors for various architectures
    sys.stderr.add_filter("CUTE_INVALID_CONTROL_PATH")
    sys.stderr.add_filter("Trying to use tma without CUTE_ARCH_TMA")
    # Drop only torchao's cosmetic cpp-extension warning rather than raising its logger level.
    logging.getLogger("torchao").addFilter(
        HideLoggingMessage("Skipping import of cpp extensions due to incompatible torch version")
    )
    # torch >= 2.11: torchao logs failed _C*.so loads (ABI tag/arch) then falls back; harmless.
    logging.getLogger("torchao").addFilter(HideLoggingMessage("Failed to load "))
    # transformers 5 wrongly says "eetq" when bnb skips every nn.Linear (MoE experts); harmless.
    logging.getLogger("transformers.integrations.bitsandbytes").addFilter(
        HideLoggingMessage("You are loading your model using eetq but no linear modules were found")
    )
    # SyntaxWarning: invalid escape sequence '\.'
    warnings.filterwarnings("ignore", message = "invalid escape sequence", category = SyntaxWarning)
    # PYTORCH_CUDA_ALLOC_CONF is deprecated warning from torch
    warnings.filterwarnings("ignore", message = "PYTORCH_CUDA_ALLOC_CONF is deprecated")
    warnings.filterwarnings("ignore", message = "Please use the new API settings to control TF32")
    # Deprecation warnings from torchao
    warnings.filterwarnings("ignore", message = "`int4_weight_only` is deprecated")
    warnings.filterwarnings("ignore", message = "`int8_weight_only` is deprecated")
    # torch._check_is_size FutureWarning (called by bitsandbytes 4-bit dequant)
    warnings.filterwarnings(
        "ignore", message = r"_check_is_size will be removed", category = FutureWarning
    )

    # TorchAO deprecated import paths (https://github.com/pytorch/ao/issues/2752)
    warnings.filterwarnings(
        "ignore",
        message = r"Importing.*from torchao\.dtypes.*is deprecated",
        category = DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message = r"Importing BlockSparseLayout from torchao\.dtypes is deprecated",
        category = DeprecationWarning,
    )

    warnings.filterwarnings(
        "ignore",
        message = r"builtin type Swig.*has no __module__ attribute",
        category = DeprecationWarning,
    )

    # Triton autotuner deprecation (https://github.com/triton-lang/triton/pull/4496)
    warnings.filterwarnings(
        "ignore",
        message = r"warmup, rep, and use_cuda_graph parameters are deprecated",
        category = DeprecationWarning,
    )

    # Python 3.12+ multiprocessing fork warning in multi-threaded processes
    warnings.filterwarnings(
        "ignore",
        message = r".*multi-threaded.*use of fork\(\) may lead to deadlocks",
        category = DeprecationWarning,
    )

    warnings.filterwarnings("ignore", message = r"unclosed.*socket", category = ResourceWarning)
    warnings.filterwarnings("ignore", message = r"unclosed file.*dev/null", category = ResourceWarning)

    # torch 2.9+ pin_memory/is_pinned device arg deprecation
    warnings.filterwarnings(
        "ignore",
        message = r"The `device` argument is deprecated",
        category = DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message = r".*pin_memory.*device.*deprecated",
        category = DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message = r".*is_pinned.*device.*deprecated",
        category = DeprecationWarning,
    )

    # vllm "Level is deprecated" stderr noise
    sys.stderr.add_filter("Level is deprecated")

    warnings.filterwarnings(
        "ignore",
        message = r".*PydanticSerializationUnexpectedValue",
    )
    warnings.filterwarnings(
        "ignore",
        message = r"Expected.*but got.*with value.*is not.*subclass",
    )

    # Triton "df: No such file or directory" stderr noise
    sys.stderr.add_filter("df: No such file")
    # ROCm/libdrm missing ids table stderr noise on some AMD setups
    sys.stderr.add_filter(_AMDGPU_IDS_MISSING_TEXT)
    # Apex ROCm fused RoPE backend selection warning when Aiter is enabled.
    warnings.filterwarnings(
        "ignore",
        message = r"^Aiter backend is selected for fused RoPE\.?",
        category = UserWarning,
        module = r"^apex\.transformer\.functional\.fused_rope$",
    )


def fix_torch_compiler_disable_unless_decode():
    """torch < 2.8 marks `fn` itself in `compiler.disable(fn, recursive = False)`, so zoo's
    decode-aware disable disabled the function it runs: hand it a copy to disable."""
    import functools
    import types

    try:
        import torch
        import unsloth_zoo.temporary_patches.utils as zoo_utils
    except Exception:
        return
    current = getattr(zoo_utils, "torch_compiler_disable_unless_decode", None)
    if current is None or getattr(current, "_unsloth_disable_copy", False):
        return

    def _probe(x):
        return x

    try:
        if torch.compiler.disable(_probe, recursive = False) is not _probe:
            return
    except Exception:
        return
    real_disable = torch.compiler.disable

    def _copy(fn):
        clone = types.FunctionType(
            fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
        )
        clone.__kwdefaults__ = fn.__kwdefaults__
        clone.__dict__.update(fn.__dict__)
        clone.__qualname__ = fn.__qualname__
        clone.__module__ = fn.__module__
        return clone

    def disable_copy(
        fn = None,
        *args,
        **kwargs,
    ):
        if isinstance(fn, types.FunctionType):
            fn = _copy(fn)
        return real_disable(fn, *args, **kwargs)

    @functools.wraps(current)
    def torch_compiler_disable_unless_decode(func = None, *, recursive = False):
        if func is None:
            return functools.partial(torch_compiler_disable_unless_decode, recursive = recursive)
        torch.compiler.disable = disable_copy
        try:
            return current(func, recursive = recursive)
        finally:
            torch.compiler.disable = real_disable

    torch_compiler_disable_unless_decode._unsloth_disable_copy = True
    zoo_utils.torch_compiler_disable_unless_decode = torch_compiler_disable_unless_decode


def fix_torch_check_is_size():
    """Shim torch._check_is_size if a future torch removes it (bitsandbytes 4-bit
    dequant calls it). The FutureWarning is silenced in suppress_cuda_printf."""
    try:
        import torch

        if hasattr(torch, "_check_is_size"):
            return

        def _check_is_size(
            i,
            message = None,
            *,
            max = None,
        ):
            torch._check(i >= 0, message)
            if max is not None:
                torch._check(i <= max, message)

        torch._check_is_size = _check_is_size
    except Exception:
        return


def settle_mkl_vector_math():
    """One element on one thread: several threads making the first vector math call can pick a low accuracy kernel (pytorch/pytorch#188792)."""
    try:
        import torch
        if torch.backends.mkl.is_available():
            torch.sqrt(torch.ones(1, dtype = torch.float32, device = "cpu"))
    except Exception:
        return


# Fix MessageFactory.GetPrototype AttributeError (caused by tensorflow) first.
def fix_message_factory_issue():
    try:
        import google.protobuf.message_factory

        class MessageFactory:
            def CreatePrototype(self, *args, **kwargs):
                return

            def GetMessages(self, *args, **kwargs):
                return

            def GetPrototype(self, *args, **kwargs):
                return

        if not hasattr(google.protobuf.message_factory, "MessageFactory"):
            logger.info("Unsloth: Patching protobuf.MessageFactory as it doesn't exist")
            google.protobuf.message_factory.MessageFactory = MessageFactory
        elif (
            hasattr(google.protobuf.message_factory, "MessageFactory")
            and not hasattr(google.protobuf.message_factory.MessageFactory, "GetPrototype")
            and not hasattr(google.protobuf.message_factory, "GetMessageClass")
        ):
            google.protobuf.message_factory.MessageFactory = MessageFactory
            logger.info("Unsloth: Patching protobuf.MessageFactory as it doesn't exist")
        elif (
            hasattr(google.protobuf.message_factory, "MessageFactory")
            and not hasattr(google.protobuf.message_factory.MessageFactory, "GetPrototype")
            and hasattr(google.protobuf.message_factory, "GetMessageClass")
        ):
            GetMessageClass = google.protobuf.message_factory.GetMessageClass

            def GetPrototype(self, descriptor):
                return GetMessageClass(descriptor)

            google.protobuf.message_factory.MessageFactory.GetPrototype = GetPrototype
            logger.info("Unsloth: Patching protobuf.MessageFactory.GetPrototype")
        pass
    except:
        pass


# Fix xformers performance issues since 0.0.25; see facebookresearch/xformers#1176 (comment 2545829591).
def fix_xformers_performance_issue():
    spec = importlib.util.find_spec("xformers")
    if spec is None:
        return
    try:
        xformers_version = importlib_version("xformers")
    except Exception:
        # Studio's Windows ROCm xformers stub: in sys.modules, not installed.
        return
    if Version(xformers_version) < Version("0.0.29"):
        xformers_location = spec.origin
        if xformers_location is None:
            xformers_location = spec.submodule_search_locations[0]
        else:
            xformers_location = os.path.split(xformers_location)[0]
        cutlass = Path(xformers_location) / "ops" / "fmha" / "cutlass.py"
        try:
            if cutlass.exists():
                with open(cutlass, "r+", encoding = "utf-8") as f:
                    text = f.read()
                    # See https://github.com/facebookresearch/xformers/issues/1176#issuecomment-2545829591
                    if "num_splits_key=-1," in text:
                        text = text.replace(
                            "num_splits_key=-1,",
                            "num_splits_key=None,",
                        )
                        f.seek(0)
                        f.write(text)
                        f.truncate()
                        logger.info("Unsloth: Patching Xformers to fix some performance issues.")
        except Exception as e:
            logger.info(f"Unsloth: Failed patching Xformers with error = {str(e)}")


# flash-attn 4 makes flash_attn a namespace package without flash_attn_interface, which breaks
# `import xformers.ops`; import xformers once with flash_attn hidden from find_spec.
_FLASH_ATTN_INTERFACE_NAME = "flash_attn_interface"
_FA4_NAMESPACE_WARNED = [False]


def _flash_attn_submodule_exists(name):
    """True iff `flash_attn.<name>` exists on disk, WITHOUT importing `flash_attn`.

    `importlib.util.find_spec("flash_attn.x")` looks cheap but is not: resolving a dotted name
    IMPORTS the parent package first, so on every machine with a real flash-attn 2 it would run
    `flash_attn/__init__.py` (and load `flash_attn_2_cuda`) during `import unsloth`, for users
    who never asked for flash attention. Probing the package's own search locations answers the
    same question with a stat() and no side effects.
    """
    try:
        spec = importlib.util.find_spec("flash_attn")
        if spec is None:
            return False
        locations = list(spec.submodule_search_locations or ())
    except Exception:
        return False
    for location in locations:
        base = os.path.join(location, name)
        if os.path.isdir(base):
            return True
        for suffix in importlib.machinery.all_suffixes():
            if os.path.isfile(base + suffix):
                return True
    return False


def _flash_attn_layout():
    """Classify the installed `flash_attn` module tree.

    Returns ``"absent"`` (no `flash_attn` at all), ``"flash_attn_2"`` (a real flash-attn 2/3
    layout -- `flash_attn.flash_attn_interface` is present, which is precisely what xformers
    imports, so it works whether or not flash-attn 4 is installed ALONGSIDE it), or
    ``"flash_attn_4_only"`` (importable `flash_attn` with no FA2 entry points).

    Never imports `flash_attn`. A real flash-attn 2 whose extension fails to load is still
    classified as FA2 here and is left completely alone -- that breakage is separate and
    already reported by `models/_utils.py`.
    """
    try:
        if importlib.util.find_spec("flash_attn") is None:
            return "absent"
    except Exception:
        # A parent package that explodes on import is not something to second-guess.
        return "absent"
    if _flash_attn_submodule_exists(_FLASH_ATTN_INTERFACE_NAME):
        return "flash_attn_2"
    return "flash_attn_4_only"


def _flash_attn_4_present():
    return _flash_attn_submodule_exists("cute")


def _warn_flash_attn_4_shadow_once(detail):
    if _FA4_NAMESPACE_WARNED[0]:
        return
    _FA4_NAMESPACE_WARNED[0] = True
    if _flash_attn_4_present():
        head = (
            "Unsloth: flash-attn 4 is installed as the namespace package `flash_attn` (only "
            "`flash_attn.cute`), which has no `flash_attn_func` / `flash_attn_varlen_func` and "
            "no `flash_attn.flash_attn_interface`."
        )
    else:
        head = (
            "Unsloth: `flash_attn` resolves to a namespace package with no "
            "`flash_attn.flash_attn_interface` (a partial or shadowed flash-attn install)."
        )
    logger.warning(
        head + "\n"
        f"xFormers imports that module unconditionally, so it is unusable here ({detail}), and "
        "Unsloth has fallen back to PyTorch SDPA. Measured cost on a B200 at seq_len 8192 "
        "(Qwen3-0.6B + LoRA): 547 ms/step -> 2154 ms/step (3.9x slower) and 2.69 GB -> 19.02 GB "
        "peak (7x more memory).\n"
        "Unsloth cannot use flash-attn 4 either: its entry point is "
        "`from flash_attn.cute import flash_attn_func` and it returns a (out, softmax_lse) "
        "tuple rather than a tensor.\n"
        "To get the fast path back, install a flash-attn 2 that xFormers accepts (it enforces "
        '>=2.7.1: `pip install --no-build-isolation "flash-attn>=2.7.1"`) or uninstall '
        "flash-attn 4 (`pip uninstall flash-attn-4`) so xFormers can load."
    )


def fix_flash_attn_4_namespace_shadow():
    """Keep xFormers importable when only flash-attn 4 is installed."""
    if _flash_attn_layout() != "flash_attn_4_only":
        return
    if importlib.util.find_spec("xformers") is None:
        # No xformers means SDPA anyway; FA4's dist name means is_flash_attn_2_available() is False.
        return
    if "xformers.ops.fmha.flash" in sys.modules:
        # A failed import leaves nothing in sys.modules, so this does not mask the bug.
        return

    real_find_spec = importlib.util.find_spec

    def _find_spec_without_flash_attn(name, package = None):
        if name == "flash_attn" or name.startswith("flash_attn."):
            return None
        return real_find_spec(name, package)

    # Process-global swap restored in finally; concurrent find_spec(flash_attn*) sees it absent.
    importlib.util.find_spec = _find_spec_without_flash_attn
    try:
        import xformers.ops  # noqa: F401
    except Exception as error:
        _warn_flash_attn_4_shadow_once(f"xFormers still failed to import: {error}")
        return
    finally:
        importlib.util.find_spec = real_find_spec

    logger.info(
        "Unsloth: Hid the flash-attn 4 namespace package from xFormers' import so xFormers "
        "keeps working. Unsloth cannot use flash-attn 4 itself."
    )


def patch_vllm_for_notebooks():
    import sys

    ipython = None
    try:
        from IPython import get_ipython as _get_ipython
    except Exception:
        _get_ipython = None

    if _get_ipython is not None:
        try:
            ipython = _get_ipython()
        except Exception:
            ipython = None

    if ipython is None:
        try:
            import builtins
            _get_ipython = getattr(builtins, "get_ipython", None)
            if callable(_get_ipython):
                ipython = _get_ipython()
        except Exception:
            ipython = None

    if ipython is None:
        return

    try:
        shell = ipython.__class__.__name__
        is_notebook = shell == "ZMQInteractiveShell" or "google.colab" in str(type(ipython))
    except Exception:
        return

    if not is_notebook:
        return

    if not hasattr(sys.stdout, "fileno"):
        return

    needs_patch = False
    try:
        fd = sys.stdout.fileno()
        if not isinstance(fd, int) or fd < 0:
            needs_patch = True
    except Exception:
        needs_patch = True

    if not needs_patch:
        return

    logger.info(
        "Unsloth: Notebook detected - Patching sys.stdout.fileno for newer `vllm>=0.12.0` versions"
    )
    sys.stdout.fileno = lambda: 1


# TypeError: non-default argument 'vision_config' follows default argument
_UNSLOTH_DC_BACKFILL_FLAG = "__unsloth_dc_defaults_backfilled__"


def _backfill_dataclass_defaults(cls):
    """Give class-local bare annotations a ``None`` default.

    transformers 5.x dataclass-ifies every ``PretrainedConfig`` subclass, so a
    bare annotation after an inherited default trips "non-default argument
    follows default argument". Skips names resolving anywhere in the MRO, and
    ``ClassVar`` / ``InitVar``, matched textually as annotations may be strings.
    """
    if cls.__dict__.get(_UNSLOTH_DC_BACKFILL_FLAG):
        return []
    own_annotations = cls.__dict__.get("__annotations__") or {}
    backfilled = []
    for name, annotation in own_annotations.items():
        text = (
            annotation
            if isinstance(annotation, str)
            else (getattr(annotation, "__name__", "") or repr(annotation))
        )
        if "ClassVar" in text or "InitVar" in text:
            continue
        # dataclass reads defaults with getattr, so the MRO already counts.
        if hasattr(cls, name):
            continue
        try:
            setattr(cls, name, None)
            backfilled.append(name)
        except Exception:
            pass
    try:
        setattr(cls, _UNSLOTH_DC_BACKFILL_FLAG, True)
    except Exception:
        pass
    return backfilled


def _transformers_configs_are_kw_only(PretrainedConfig):
    """Does this transformers already build config dataclasses `kw_only`?

    `kw_only=True` (5.5.1 on the 5.5 branch, 5.6.0 on main) removes the ordering
    rule this fix exists for. Read the source, not the version, since it was
    backported; where the source is unreadable (stripped or frozen installs),
    probe instead, as a wrong False gives required fields a `None` default.
    """
    import inspect

    hook = PretrainedConfig.__dict__.get("__init_subclass__")
    hook = getattr(hook, "__func__", hook)
    if hook is None:
        return False
    try:
        return re.search(r"\bkw_only\s*=\s*True", inspect.getsource(hook)) is not None
    except Exception:
        pass
    return not _transformers_needs_bare_annotation_fix()


def _transformers_needs_bare_annotation_fix():
    """Does defining a bare-annotation config subclass actually raise here?

    Answered by trying it: the rule (5.4.0) and `kw_only=True` (5.5.1) were both
    backported, so a version window mislabels distros carrying them early or
    late. Absent positive evidence answer False: a loud `TypeError` beats a
    config quietly accepting a missing required field.
    """
    try:
        from transformers.configuration_utils import PretrainedConfig
    except Exception:
        return False
    try:
        # Exactly the shape vLLM defines: a default, then a bare annotation.
        type(
            "_UnslothProbeConfig",
            (PretrainedConfig,),
            {"__annotations__": {"a": int, "b": int}, "a": 0},
        )
    except TypeError:
        return True
    except Exception:
        return False
    return False


def fix_transformers5_bare_annotation_configs():
    """Stop transformers 5.x from breaking third-party config classes.

    vLLM's ``configs/deepseek_vl2.py`` declares a bare ``vision_config``, which
    raises ``TypeError`` while importing ``vllm.transformers_utils.configs`` and
    takes ``import unsloth`` down with it. Patching
    ``PretrainedConfig.__init_subclass__`` rather than vLLM's source covers every
    affected class in any vLLM version. No-ops outside the 5.4.0 to 5.5.0
    window: below it configs are not dataclasses, above ``kw_only=True`` leaves
    no ordering rule to break.
    """
    try:
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return
        from transformers.configuration_utils import PretrainedConfig
    except Exception as e:
        logger.info(f"Unsloth: Skipping transformers-5 config fix ({e})")
        return

    if _transformers_configs_are_kw_only(PretrainedConfig):
        return

    if getattr(PretrainedConfig, "_unsloth_patched_init_subclass", False):
        return

    original = PretrainedConfig.__dict__.get("__init_subclass__")
    if original is None:
        return
    # __init_subclass__ is an implicit classmethod; unwrap to the function.
    original_func = getattr(original, "__func__", original)

    def __init_subclass__(cls, *args, **kwargs):
        try:
            _backfill_dataclass_defaults(cls)
        except Exception as e:
            logger.info(f"Unsloth: dataclass default backfill skipped ({e})")
        return original_func(cls, *args, **kwargs)

    # Keep the original reachable, so the patch can be tested and undone.
    __init_subclass__.__wrapped__ = original_func
    try:
        PretrainedConfig.__init_subclass__ = classmethod(__init_subclass__)
        PretrainedConfig._unsloth_patched_init_subclass = True
        logger.info(
            "Unsloth: Patching transformers `PretrainedConfig.__init_subclass__` "
            "so vLLM config classes with bare annotations still import"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching PretrainedConfig ({e})")


# 4.51 defaulted attn_temperature_tuning to 4, only ever read for truthiness; 4.52 made it True.
_LEGACY_TRUTHY_BOOL_FIELDS = {
    "attn_temperature_tuning": frozenset({"llama4_text"}),
}
# Identity, not a marker attribute: functools.wraps copies attributes onto whatever wraps us.
_legacy_config_wrappers = set()
_legacy_config_ready = set()
_LEGACY_CONFIG_NOT_COERCED = object()
_legacy_config_field_types = {}
_legacy_config_coercions_logged = set()


def _legacy_config_accepted_types(annotation):
    import typing
    import types as _types

    if annotation is typing.Any or isinstance(annotation, (str, typing.ForwardRef)):
        return None
    origin = typing.get_origin(annotation)
    if origin is typing.Union or (
        hasattr(_types, "UnionType") and origin is getattr(_types, "UnionType")
    ):
        accepted = set()
        for argument in typing.get_args(annotation):
            inner = _legacy_config_accepted_types(argument)
            if inner is None:
                return None
            accepted |= inner
        return frozenset(accepted)
    if annotation is None or annotation is type(None):
        return frozenset({type(None)})
    if origin is typing.Literal:
        return frozenset({typing.Literal})
    if origin is not None:
        return frozenset({origin})
    if isinstance(annotation, type):
        return frozenset({annotation})
    return None


def _legacy_config_fields(cls):
    # Read from the class owning __validators__: non-strict dataclass subclasses validate nothing.
    cached = _legacy_config_field_types.get(cls)
    if cached is not None:
        return cached
    import dataclasses

    table = {}
    owner = next(
        (
            k
            for k in getattr(cls, "__mro__", ())
            if isinstance(k.__dict__.get("__validators__"), dict)
        ),
        None,
    )
    try:
        if owner is not None:
            validated = owner.__dict__["__validators__"]
            for field in dataclasses.fields(owner):
                if field.name not in validated:
                    continue
                accepted = _legacy_config_accepted_types(field.type)
                if accepted is not None:
                    table[field.name] = (field.type, accepted)
    except TypeError:
        pass
    _legacy_config_field_types[cls] = table
    return table


def _legacy_truthy_bool_field(cls, name):
    model_types = _LEGACY_TRUTHY_BOOL_FIELDS.get(name)
    if not model_types:
        return False
    return any(
        klass.__dict__.get("model_type") in model_types for klass in getattr(cls, "__mro__", ())
    )


def _legacy_config_coerced_value(cls, name, value, accepted):
    import math

    wants_bool = bool in accepted
    wants_int = int in accepted
    wants_float = float in accepted
    kind = type(value)
    if kind is int:
        if wants_bool and not wants_int and not wants_float:
            if value in (0, 1) or _legacy_truthy_bool_field(cls, name):
                return bool(value)
            return _LEGACY_CONFIG_NOT_COERCED
        if wants_float and not wants_int:
            converted = float(value)
            if math.isfinite(converted) and converted == value:
                return converted
        return _LEGACY_CONFIG_NOT_COERCED
    if kind is float:
        if wants_bool and not wants_int and not wants_float and value in (0.0, 1.0):
            return bool(value)
        if wants_int and not wants_float and math.isfinite(value) and value.is_integer():
            return int(value)
        return _LEGACY_CONFIG_NOT_COERCED
    if kind is list and tuple in accepted and list not in accepted:
        return tuple(value)
    return _LEGACY_CONFIG_NOT_COERCED


def _coerce_legacy_config_kwargs(cls, kwargs):
    """Convert only values the real validator rejects and accepts once converted."""
    fields = _legacy_config_fields(cls)
    if not fields:
        return kwargs
    try:
        from huggingface_hub.dataclasses import type_validator
    except Exception:
        type_validator = None

    def valid(name, value, annotation):
        if type_validator is None:
            return False
        try:
            type_validator(name, value, annotation)
            return True
        except TypeError:
            return False
        except Exception:
            return True

    updated = None
    for name, value in kwargs.items():
        entry = fields.get(name)
        if entry is None or isinstance(value, (str, dict)) or value is None:
            continue
        annotation, accepted = entry
        converted = _legacy_config_coerced_value(cls, name, value, accepted)
        if converted is _LEGACY_CONFIG_NOT_COERCED:
            continue
        if valid(name, value, annotation):
            continue
        if type_validator is not None and not valid(name, converted, annotation):
            continue
        if updated is None:
            updated = dict(kwargs)
        updated[name] = converted
        key = (cls.__name__, name, type(value).__name__)
        if key not in _legacy_config_coercions_logged:
            _legacy_config_coercions_logged.add(key)
            logger.warning(
                f"Unsloth: `{cls.__name__}.{name}` is {value!r} ({type(value).__name__}), written by "
                f"an older transformers; using {converted!r} since transformers 5 expects "
                f"`{getattr(annotation, '__name__', None) or annotation}`."
            )
    return kwargs if updated is None else updated


def _legacy_config_init_is_generated(init):
    # Only the dataclass-generated __init__ (exec'd as <string>) coerces arguments.
    depth = 0
    while hasattr(init, "__wrapped__") and depth < 32:
        init, depth = init.__wrapped__, depth + 1
    code = getattr(init, "__code__", None)
    return code is not None and code.co_filename == "<string>"


def _patch_config_init_for_legacy_types(cls):
    init = cls.__dict__.get("__init__")
    if (
        init is None
        or init in _legacy_config_wrappers
        or not _legacy_config_init_is_generated(init)
    ):
        return

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        if kwargs:
            try:
                kwargs = _coerce_legacy_config_kwargs(type(self), kwargs)
            except Exception as e:
                logger.info(f"Unsloth: legacy config type coercion skipped ({e})")
        return init(self, *args, **kwargs)

    _legacy_config_wrappers.add(__init__)
    try:
        cls.__init__ = __init__
    except Exception:
        pass


def fix_transformers5_legacy_config_types():
    """Coerce 4.x-era config values (e.g. Llama 4 attn_temperature_tuning: 4) that 5.x @strict rejects."""
    try:
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return
        from transformers.configuration_utils import PretrainedConfig as _BaseConfig
    except Exception as e:
        logger.info(f"Unsloth: Skipping legacy config type fix ({e})")
        return
    if not isinstance(getattr(_BaseConfig, "__validators__", None), dict):
        return
    previous = _BaseConfig.__dict__.get("__new__")
    previous = getattr(previous, "__func__", previous)
    if previous in _legacy_config_wrappers:
        return

    # Patch lazily, after every class decorator has run: @strict(accept_kwargs=True) swaps in an __init__ that never calls the original.
    def __new__(cls, *args, **kwargs):
        if cls not in _legacy_config_ready:
            for klass in cls.__mro__:
                if isinstance(klass, type) and issubclass(klass, _BaseConfig):
                    try:
                        _patch_config_init_for_legacy_types(klass)
                    except Exception as e:
                        logger.info(
                            f"Unsloth: legacy config type patch skipped for {klass.__name__} ({e})"
                        )
            _legacy_config_ready.add(cls)
        if previous is not None:
            return previous(cls, *args, **kwargs)
        return object.__new__(cls)

    _legacy_config_wrappers.add(__new__)
    try:
        _BaseConfig.__new__ = staticmethod(__new__)
    except Exception as e:
        logger.info(f"Unsloth: Failed patching PretrainedConfig.__new__ ({e})")
        return
    logger.info("Unsloth: Patched transformers config classes to accept legacy 4.x value types.")


def fix_transformers_config_commit_hash():
    """transformers 5.18 stopped stamping `config._commit_hash` (huggingface/transformers#47611 resolves the revision
    once per load and passes it around instead), so a loaded config no longer says which commit it was read at.
    Unsloth pins remote code, text-only probes, exports and drafts to that commit; restore the stamp."""
    import os

    try:
        from transformers import configuration_utils as cu
        from transformers.utils import hub as tf_hub
    except Exception as e:
        logger.info(f"Unsloth: Skipping config commit hash fix ({e})")
        return
    resolve_revision = getattr(tf_hub, "resolve_revision", None)
    base = getattr(cu, "PreTrainedConfig", None) or getattr(cu, "PretrainedConfig", None)
    if resolve_revision is None or base is None:
        return  # transformers <= 5.17 records the commit itself.
    if getattr(base, "_unsloth_commit_hash_patched", False):
        return
    probe = "0" * 40
    try:
        if getattr(base(_commit_hash = probe), "_commit_hash", None) == probe:
            return
    except Exception:
        pass
    get_config_dict = getattr(base.__dict__.get("get_config_dict"), "__func__", None)
    from_dict = getattr(base.__dict__.get("from_dict"), "__func__", None)
    if get_config_dict is None or from_dict is None:
        return
    pinned = getattr(tf_hub, "_pinned_commit_hash", None)
    extract = getattr(tf_hub, "extract_commit_hash", None)

    def _commit_of(name, revision, subfolder):
        commit = None
        try:
            if pinned is not None:
                commit = pinned(revision)
            else:
                commit = getattr(revision, "resolved", None)
        except Exception:
            commit = None
        if commit is None and extract is not None and os.path.isdir(str(name)):
            # A local snapshot folder of the Hub cache: 5.17 read the commit off the path.
            try:
                path = os.path.join(str(name), subfolder or "", cu.CONFIG_NAME)
                commit = extract(path, None)
            except Exception:
                commit = None
        return commit if isinstance(commit, str) and commit else None

    def patched_get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        # Resolve exactly as transformers does; an already resolved revision is returned as is.
        try:
            kwargs["revision"] = resolve_revision(
                pretrained_model_name_or_path,
                kwargs.get("revision"),
                token = kwargs.get("token"),
                local_files_only = kwargs.get("local_files_only", False),
                cache_dir = kwargs.get("cache_dir"),
            )
        except Exception:
            pass
        revision = kwargs.get("revision")
        subfolder = kwargs.get("subfolder", "")
        config_dict, unused = get_config_dict(cls, pretrained_model_name_or_path, **kwargs)
        if isinstance(config_dict, dict):
            # As 5.17 did: the commit read now, never a stale one saved inside config.json.
            config_dict["_commit_hash"] = _commit_of(
                pretrained_model_name_or_path, revision, subfolder
            )
        return config_dict, unused

    def patched_from_dict(cls, config_dict, **kwargs):
        commit = kwargs.get("_commit_hash")
        if commit is None and isinstance(config_dict, dict):
            commit = config_dict.get("_commit_hash")
        output = from_dict(cls, config_dict, **kwargs)
        config = output[0] if isinstance(output, tuple) else output
        if isinstance(commit, str) and getattr(config, "_commit_hash", None) is None:
            try:
                config._commit_hash = commit
            except Exception:
                pass
        return output

    patched_get_config_dict.__wrapped__ = get_config_dict
    patched_from_dict.__wrapped__ = from_dict
    try:
        base.get_config_dict = classmethod(patched_get_config_dict)
        base.from_dict = classmethod(patched_from_dict)
        base._unsloth_commit_hash_patched = True
    except Exception as e:
        logger.info(f"Unsloth: Failed patching config commit hash ({e})")
        return
    logger.info("Unsloth: Patched transformers configs to record the commit they were loaded at.")


# Image modules first so their `resize` wins; transformers.utils last, it can shadow names.
_IMAGE_PROCESSING_SYMBOL_HOMES = (
    "transformers.image_transforms",
    "transformers.image_utils",
    "transformers.image_processing_utils",
    "transformers.feature_extraction_utils",
    "transformers.utils",
)

# Image-processing modules that third-party remote code imports as a namespace (`import ... as siglip2_ips`), then reads helpers off.
_IMAGE_PROCESSING_MODULES = (
    "transformers.models.siglip2.image_processing_siglip2",
    "transformers.models.siglip.image_processing_siglip",
)

_IMAGE_REEXPORT_FLAG = "_unsloth_legacy_image_reexports"

# Tracks names the forwarder cached via setattr so undo can remove them too.
_IMAGE_REEXPORT_BOUND = "_unsloth_legacy_image_bound"

# One probe name per module that transformers 5 stopped re-exporting, used to decide if this environment is affected.
_IMAGE_REEXPORT_PROBE = "filter_out_non_signature_kwargs"

# Set on the wrapper AND on the module. The wrapper's copy is the one the guard reads.
_GET_CLASS_PATCH_FLAG = "_unsloth_patched_get_class_in_module"


def _image_processing_reexports_are_missing(module):
    """Is this module missing the helpers remote code expects on it?

    Asked of the live module rather than of a transformers version, because the
    re-export lists were trimmed per model over several releases and a version
    window would mislabel builds that lost them early or kept them late.
    """
    return not hasattr(module, _IMAGE_REEXPORT_PROBE)


def _image_reexports_are_installed(module):
    """Are the live bindings ours, right now?

    Asked of the FUNCTIONS rather than of a flag on the module, for the reason
    spelled out in `_sdpa_mask_is_patched`: `importlib.reload` re-runs the module
    body in the EXISTING namespace, so every name the source assigns goes back to
    upstream while anything we merely added survives. Measured on
    `image_processing_siglip2`: the module-level `__getattr__` survives a reload
    because the source never assigns it, but `convert_image_to_patches` and
    `pad_along_first_dim` do not, so the numpy dispatch is silently gone while the
    flag that would gate reinstalling it is still True.

    Both halves must be live, so a half-installed module re-runs.
    """
    if not getattr(getattr(module, "__getattr__", None), _IMAGE_REEXPORT_FLAG, False):
        return False
    for name in _LEGACY_NUMPY_IMAGE_HELPERS:
        current = getattr(module, name, None)
        if current is not None and not getattr(current, "_unsloth_numpy_dispatch", False):
            return False
    return True


def _install_legacy_image_reexports(module_name):
    """Resolve dropped image helpers off `module_name` from their current homes.

    A module-level ``__getattr__`` (PEP 562) rather than a fixed list of names:
    the set that was dropped differs per transformers release, and a list
    written today would miss the next one. Only names transformers still
    defines somewhere resolve, so a genuine typo in remote code keeps raising
    ``AttributeError`` instead of turning into a confusing failure later.
    """
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return False
    if _image_reexports_are_installed(module):
        return False
    # A surviving forwarder fools the probe below; reinstall the numpy half that reload wiped.
    if getattr(getattr(module, "__getattr__", None), _IMAGE_REEXPORT_FLAG, False):
        try:
            _install_legacy_numpy_image_helpers(module)
        except Exception as e:
            logger.info(f"Unsloth: Skipping numpy image helper shim for {module_name} ({e})")
        return True
    if not _image_processing_reexports_are_missing(module):
        return False

    previous = getattr(module, "__getattr__", None)
    bound = set()

    def __getattr__(name):
        # Private names are never re-exports, and dunders go through the type for real modules, so __getattr__ skips both.
        if not name.startswith("_"):
            for home in _IMAGE_PROCESSING_SYMBOL_HOMES:
                try:
                    source = importlib.import_module(home)
                except Exception:
                    continue
                if hasattr(source, name):
                    value = getattr(source, name)
                    # Bind it so later reads skip this lookup entirely.
                    setattr(module, name, value)
                    bound.add(name)
                    return value
        if previous is not None:
            return previous(name)
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    # Keep the original reachable, so the patch can be tested and undone.
    __getattr__.__wrapped__ = previous
    # On the function, so the guard above survives a reload of the module.
    setattr(__getattr__, _IMAGE_REEXPORT_FLAG, True)
    module.__getattr__ = __getattr__
    setattr(module, _IMAGE_REEXPORT_FLAG, True)
    setattr(module, _IMAGE_REEXPORT_BOUND, bound)
    # Names that still resolve never reach __getattr__, so the ones whose contract changed from numpy to torch are handled separately.
    try:
        _install_legacy_numpy_image_helpers(module)
    except Exception as e:
        logger.info(f"Unsloth: Skipping numpy image helper shim for {module_name} ({e})")
    return True


# Helpers transformers 5 kept but switched from numpy channel-last to torch channel-first;
# __getattr__ never fires for them, so they must be replaced (e.g. Phi-4-reasoning-vision).
_IMAGE_REEXPORT_LEGACY_BOUND = "_unsloth_legacy_image_numpy_bound"


def _legacy_convert_image_to_patches(image, patch_size):
    """transformers 4.x semantics: (height, width, channels) numpy in."""
    image_height, image_width, num_channels = image.shape
    num_patches_height = image_height // patch_size
    num_patches_width = image_width // patch_size
    patched_image = image.reshape(
        num_patches_height, patch_size, num_patches_width, patch_size, num_channels
    )
    patched_image = patched_image.transpose(0, 2, 1, 3, 4)
    return patched_image.reshape(num_patches_height * num_patches_width, -1)


def _legacy_pad_along_first_dim(
    array,
    target_length,
    pad_value = 0,
):
    """transformers 4.x semantics: numpy in, numpy array and mask out."""
    import numpy as np

    current_length = array.shape[0]
    padding_length = target_length - current_length
    mask = np.ones((target_length,), dtype = np.int32)
    if padding_length > 0:
        paddings = [(0, padding_length)] + [(0, 0)] * (array.ndim - 1)
        array = np.pad(array, paddings, mode = "constant", constant_values = pad_value)
        mask[-padding_length:] = 0
    return array, mask


# transformers renamed pad_along_first_dim's first param from `array` to `tensor`.
_LEGACY_NUMPY_IMAGE_HELPERS = {
    "convert_image_to_patches": (_legacy_convert_image_to_patches, ("image",)),
    "pad_along_first_dim": (_legacy_pad_along_first_dim, ("array", "tensor")),
}


def _install_legacy_numpy_image_helpers(module):
    """Dispatch the retained helpers on the argument type.

    A numpy array takes the 4.x implementation, anything else (a torch tensor)
    goes to whatever the module already had, so transformers' OWN
    Siglip2ImageProcessor keeps calling the current code unchanged. Replacing
    them outright would fix the remote checkpoint by breaking the model the
    module is named after.
    """
    import numpy as np

    bound = []
    for name, (legacy, first_names) in _LEGACY_NUMPY_IMAGE_HELPERS.items():
        current = getattr(module, name, None)
        if current is None or getattr(current, "_unsloth_numpy_dispatch", False):
            continue

        def make(
            current = current,
            legacy = legacy,
            first_names = first_names,
        ):
            @functools.wraps(current)
            def dispatch(*args, **kwargs):
                # The first argument may arrive positionally or under either era's keyword, so check every spelling before deciding.
                first = args[0] if args else None
                if first is None:
                    for key in first_names:
                        if key in kwargs:
                            first = kwargs[key]
                            break
                if isinstance(first, np.ndarray):
                    # Rewrite the current-era keyword to the 4.x name the legacy function takes, so either spelling works.
                    if not args:
                        for key in first_names[1:]:
                            if key in kwargs:
                                kwargs = dict(kwargs)
                                kwargs[first_names[0]] = kwargs.pop(key)
                                break
                    return legacy(*args, **kwargs)
                return current(*args, **kwargs)

            dispatch.__wrapped__ = current
            dispatch._unsloth_numpy_dispatch = True
            return dispatch

        setattr(module, name, make())
        bound.append(name)
    if bound:
        setattr(module, _IMAGE_REEXPORT_LEGACY_BOUND, bound)
    return bound


def _remove_legacy_numpy_image_helpers(module):
    for name in getattr(module, _IMAGE_REEXPORT_LEGACY_BOUND, ()):
        current = getattr(module, name, None)
        original = getattr(current, "__wrapped__", None)
        if original is not None:
            setattr(module, name, original)
    try:
        delattr(module, _IMAGE_REEXPORT_LEGACY_BOUND)
    except AttributeError:
        pass


# transformers 5 methods reject numpy; rescale silently gives float64, so patch unconditionally
_IMAGE_METHOD_PATCH_FLAG = "_unsloth_numpy_image_method"

# Names installed on a class, so the patch can be fully undone.
_IMAGE_METHOD_BOUND = "_unsloth_numpy_image_methods"

# Where transformers puts every module it builds out of a checkpoint's own code.
_REMOTE_IMAGE_MODULE_PREFIX = "transformers_modules."

# Matched by name on the loaded MRO so classifying configs and models imports nothing.
_IMAGE_PROCESSOR_BASE_NAMES = frozenset(
    (
        "ImageProcessingMixin",
        "BaseImageProcessor",
        "BaseImageProcessorFast",
    )
)


def _legacy_rescale(
    self,
    image,
    scale,
    data_format = None,
    input_data_format = None,
    **kwargs,
):
    """transformers 4.x `BaseImageProcessor.rescale`, which was this and nothing else.

    BY KEYWORD: the function's 4th positional is `dtype` and the method's was
    `input_data_format`, so a positional splat crosses them.
    """
    from transformers.image_transforms import rescale
    return rescale(
        image,
        scale = scale,
        data_format = data_format,
        input_data_format = input_data_format,
        **kwargs,
    )


def _legacy_normalize(
    self,
    image,
    mean,
    std,
    data_format = None,
    input_data_format = None,
    **kwargs,
):
    """transformers 4.x `BaseImageProcessor.normalize`, which was this and nothing else."""
    from transformers.image_transforms import normalize
    return normalize(
        image,
        mean = mean,
        std = std,
        data_format = data_format,
        input_data_format = input_data_format,
        **kwargs,
    )


# Only rescale/normalize are thin 4.x passthroughs; resize/center_crop/pad convert dict size.
_LEGACY_NUMPY_IMAGE_METHODS = {
    "rescale": (_legacy_rescale, {"scale": 1.0 / 255.0}),
    "normalize": (_legacy_normalize, {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}),
}


def _is_remote_image_processor_class(obj):
    """Is this an image processor defined by a checkpoint's own code?

    Names and module strings off the in-memory MRO, no imports, since every
    config and model class comes through the same hook. The `transformers.`
    exclusion is the hard guarantee that a base class is never touched.
    """
    if not isinstance(obj, type):
        return False
    module = getattr(obj, "__module__", "") or ""
    if module == "transformers" or module.startswith("transformers."):
        return False
    try:
        mro = obj.__mro__
    except Exception:
        return False
    for base in mro:
        base_module = getattr(base, "__module__", "") or ""
        if base_module.startswith("transformers.") and base.__name__ in _IMAGE_PROCESSOR_BASE_NAMES:
            return True
    return False


def _resolved_image_method(cls, name):
    """The class that owns `name`, and the function it owns.

    Where it came from is the rule: a method the remote code wrote itself is
    never ours to replace, and `getattr` alone cannot tell.
    """
    try:
        mro = cls.__mro__
    except Exception:
        return None, None
    for base in mro:
        if name in base.__dict__:
            return base, base.__dict__[name]
    return None, None


def _numpy_image_method_needs_legacy(cls, name, legacy, probe_kwargs):
    """Does the live method still behave like transformers 4.x on numpy?

    The gate, and the only reason this is a no-op on 4.57.6. Equivalence, not
    acceptance, and by CALLING both on a real array rather than comparing
    versions: the backend arrived per model over several releases. `object.__new__`
    gives a receiver without `__init__`, which could read files; the probed
    methods are pure.
    """
    import numpy as np

    image = np.arange(2 * 2 * 3, dtype = np.uint8).reshape(2, 2, 3)
    kwargs = dict(probe_kwargs)
    # Stated rather than inferred, so the two calls cannot disagree about layout.
    kwargs["input_data_format"] = "channels_last"
    try:
        probe_self = object.__new__(cls)
    except Exception:
        return False
    try:
        expected = legacy(probe_self, image.copy(), **kwargs)
    except Exception:
        return False  # no 4.x contract available here, so there is nothing to restore
    try:
        actual = getattr(cls, name)(probe_self, image.copy(), **kwargs)
    except Exception:
        return True  # rejects numpy outright: the loud half
    if not isinstance(actual, np.ndarray):
        return True
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return True  # the quiet half: right numbers, wrong dtype
    try:
        return not np.allclose(actual, expected, rtol = 1e-5, atol = 1e-6)
    except Exception:
        return True


def _install_legacy_numpy_image_methods(cls):
    """Dispatch ONE remote class's backend methods on the argument type.

    Set on the remote subclass only: numpy takes the 4.x implementation,
    anything else goes to whatever the class resolved before, so transformers'
    own Siglip2ImageProcessor is unreachable from here rather than merely
    unpatched.
    """
    import numpy as np

    if not _is_remote_image_processor_class(cls):
        return []

    bound = []
    for name, (legacy, probe_kwargs) in _LEGACY_NUMPY_IMAGE_METHODS.items():
        owner, current = _resolved_image_method(cls, name)
        if current is None:
            continue
        # Read the live descriptor: a class flag outlives what it describes.
        if getattr(current, _IMAGE_METHOD_PATCH_FLAG, False):
            continue
        owner_module = getattr(owner, "__module__", "") or ""
        if not owner_module.startswith("transformers."):
            continue  # the remote code wrote this one itself
        if not _numpy_image_method_needs_legacy(cls, name, legacy, probe_kwargs):
            continue  # transformers 4.x, or a transformers 5 that already honours numpy

        def make(current = current, legacy = legacy):
            @functools.wraps(current)
            def dispatch(self, image, *args, **kwargs):
                # `image` is the parameter name in both eras, so keyword calls like self.normalize(image=...) bind here too.
                if isinstance(image, np.ndarray):
                    return legacy(self, image, *args, **kwargs)
                return current(self, image, *args, **kwargs)

            # Keep the original reachable, so the patch can be tested and undone.
            dispatch.__wrapped__ = current
            # After functools.wraps, which copies __dict__ and could drop the mark. Do not reorder.
            setattr(dispatch, _IMAGE_METHOD_PATCH_FLAG, True)
            return dispatch

        try:
            setattr(cls, name, make())
        except Exception as e:
            logger.info(f"Unsloth: Could not shim {cls.__name__}.{name} ({e})")
            continue
        bound.append(name)

    if bound:
        try:
            setattr(cls, _IMAGE_METHOD_BOUND, tuple(bound))
        except Exception:
            pass
        logger.info(
            "Unsloth: Restoring transformers 4.x numpy image processing on "
            f"{cls.__module__}.{cls.__qualname__} ({', '.join(bound)})"
        )
    return bound


def _remove_legacy_numpy_image_methods(cls):
    """Undo `_install_legacy_numpy_image_methods`.

    `delattr`, not a restoring `setattr`: the method was always inherited, so
    putting it back on the subclass would leave the class owning its base's
    function and the next install would refuse to touch it.
    """
    removed = []
    for name in tuple(cls.__dict__.get(_IMAGE_METHOD_BOUND, ())):
        current = cls.__dict__.get(name)
        if not getattr(current, _IMAGE_METHOD_PATCH_FLAG, False):
            continue
        try:
            delattr(cls, name)
        except AttributeError:
            continue
        removed.append(name)
    try:
        delattr(cls, _IMAGE_METHOD_BOUND)
    except AttributeError:
        pass
    return removed


def _install_legacy_numpy_image_methods_on_module(module):
    """Patch every remote image processor a freshly executed module defines.

    Only classes this module itself defined, so a remote file that imports
    `Siglip2ImageProcessor` to subclass it does not get the base patched.
    """
    bound = []
    for value in list(vars(module).values()):
        if not isinstance(value, type):
            continue
        if getattr(value, "__module__", None) != getattr(module, "__name__", None):
            continue
        try:
            bound.extend(_install_legacy_numpy_image_methods(value))
        except Exception as e:
            logger.info(f"Unsloth: numpy image method shim skipped for {value!r} ({e})")
    return bound


def _install_legacy_numpy_image_methods_now(loaded = None):
    """Patch the module `loaded` came from, and every remote module alongside it.

    The class itself is not enough: an image processor is usually defined beside
    the model and read off the module, so it never comes through the hook. Both
    halves are needed -- the sweep catches a sibling imported earlier in the same
    load, `loaded` catches code placed outside `transformers_modules`.
    """
    seen = set()
    bound = []
    targets = []
    loaded_module = sys.modules.get(getattr(loaded, "__module__", None) or "")
    if loaded_module is not None:
        targets.append(loaded_module)
    for module_name, module in list(sys.modules.items()):
        if module is not None and module_name.startswith(_REMOTE_IMAGE_MODULE_PREFIX):
            targets.append(module)
    for module in targets:
        if id(module) in seen:
            continue
        seen.add(id(module))
        try:
            bound.extend(_install_legacy_numpy_image_methods_on_module(module))
        except Exception as e:
            logger.info(f"Unsloth: numpy image method shim skipped for {module!r} ({e})")
    return bound


def _remove_legacy_image_reexports(module_name):
    """Undo `_install_legacy_image_reexports`, including the cached bindings."""
    module = sys.modules.get(module_name)
    if module is None or not getattr(module, _IMAGE_REEXPORT_FLAG, False):
        return False
    _remove_legacy_numpy_image_helpers(module)
    for name in getattr(module, _IMAGE_REEXPORT_BOUND, ()):  # drop cached hits
        try:
            delattr(module, name)
        except AttributeError:
            pass
    previous = getattr(module.__getattr__, "__wrapped__", None)
    if previous is None:
        try:
            del module.__getattr__
        except AttributeError:
            pass
    else:
        module.__getattr__ = previous
    for attr in (_IMAGE_REEXPORT_FLAG, _IMAGE_REEXPORT_BOUND):
        try:
            delattr(module, attr)
        except AttributeError:
            pass
    return True


def _install_legacy_image_reexports_now():
    """Patch every target module, importing the ones not yet loaded."""
    patched = []
    for module_name in _IMAGE_PROCESSING_MODULES:
        try:
            if _install_legacy_image_reexports(module_name):
                patched.append(module_name.rsplit(".", 1)[-1])
        except Exception as e:
            logger.info(f"Unsloth: Skipping image re-export fix for {module_name} ({e})")
    if patched:
        logger.info(
            "Unsloth: Restoring transformers 4.x image processing re-exports on "
            + ", ".join(patched)
        )
    return patched


_REMOTE_IMAGE_FINDER_SENTINEL = "_unsloth_remote_image_processor_finder"


class _RemoteImageProcessorLoader:
    """Wraps the real loader so a remote module is patched as soon as it executes."""

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        if create is None:
            return None
        return create(spec)

    def exec_module(self, module):
        # Before delegating: checkpoint class bodies read the dropped re-exports during exec_module.
        try:
            _install_legacy_image_reexports_now()
        except Exception:
            pass
        self._loader.exec_module(module)
        # After, because the classes do not exist until the body has run.
        try:
            _install_legacy_numpy_image_methods_on_module(module)
        except Exception:
            pass

    def __getattr__(self, attribute):
        return getattr(self._loader, attribute)


class _RemoteImageProcessorFinder(importlib.abc.MetaPathFinder):
    """Inserted at the FRONT of sys.meta_path: the module really exists on disk.

    The one path `get_class_in_module` cannot cover: pickle stores a processor by
    (module, qualname), so a spawn worker IMPORTS the remote module to rebuild
    the class. A string compare per import, then out of the way.
    """

    __slots__ = (_REMOTE_IMAGE_FINDER_SENTINEL, "_finding")

    def __init__(self):
        setattr(self, _REMOTE_IMAGE_FINDER_SENTINEL, True)
        # Thread-local reentrancy flag: a shared one lets concurrent imports return an unpatched module.
        self._finding = threading.local()

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if getattr(self._finding, "active", False):
            return None
        if not fullname.startswith(_REMOTE_IMAGE_MODULE_PREFIX):
            return None
        self._finding.active = True
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            return None
        finally:
            self._finding.active = False
        if spec is None or spec.loader is None:
            return None
        if not hasattr(spec.loader, "exec_module"):
            return None  # a loader from before PEP 451; leave the import entirely alone
        try:
            spec.loader = _RemoteImageProcessorLoader(spec.loader)
        except Exception:
            return None
        return spec


def _install_remote_image_processor_finder():
    """Install the unpickle-path finder once.

    At `import unsloth` time, not on first patch: in a spawn child nothing is
    patched before the unpickle import, so a lazy finder would not yet exist.
    """
    for finder in sys.meta_path:
        if getattr(finder, _REMOTE_IMAGE_FINDER_SENTINEL, False):
            return False
    sys.meta_path.insert(0, _RemoteImageProcessorFinder())
    return True


def fix_transformers5_image_processing_reexports():
    """Let remote-code image processors keep reading helpers off siglip modules.

    transformers 5 stopped re-exporting the generic image helpers
    (``filter_out_non_signature_kwargs``, ``resize``, ``to_numpy_array``,
    ``ChannelDimension`` and friends) from each model's ``image_processing_*``
    module. Remote code pinned to the 4.x layout does
    ``import transformers.models.siglip2.image_processing_siglip2 as siglip2_ips``
    and then uses ``@siglip2_ips.filter_out_non_signature_kwargs()`` at class
    definition time, so the import raises ``AttributeError`` and the model
    cannot be loaded at all. microsoft/Phi-4-reasoning-vision-15B is one such
    checkpoint.

    The helpers themselves were not removed, only the re-exports, so this
    forwards attribute reads to wherever transformers keeps them now. No-op on
    transformers 4.x, where the names are still there.

    Applied when remote code is about to run rather than at import: plain
    ``import transformers`` does not pull in the siglip2 image-processing
    module, and importing it eagerly to patch it costs every user about three
    seconds of PIL and torchvision setup for a checkpoint they may never load.
    """
    try:
        import transformers
        if Version(transformers.__version__) < Version("5.0.0"):
            return
        from transformers import dynamic_module_utils
    except Exception as e:
        logger.info(f"Unsloth: Skipping image processing re-export fix ({e})")
        return

    # First: pickle in a child process imports the remote module directly, not via get_class_in_module.
    try:
        _install_remote_image_processor_finder()
    except Exception as e:
        logger.info(f"Unsloth: Skipping remote image processor finder ({e})")

    # Anything already imported can be fixed right now for free.
    for module_name in _IMAGE_PROCESSING_MODULES:
        if module_name in sys.modules:
            try:
                _install_legacy_image_reexports(module_name)
            except Exception as e:
                logger.info(f"Unsloth: Skipping image re-export fix for {module_name} ({e})")

    # Check the live function, not a module flag: importlib.reload restores upstream but keeps attrs.
    original = getattr(dynamic_module_utils, "get_class_in_module", None)
    if original is None:
        return
    if getattr(original, _GET_CLASS_PATCH_FLAG, False):
        return

    @functools.wraps(original)
    def get_class_in_module(*args, **kwargs):
        # Runs right before a checkpoint's modeling file executes, the only place the missing re-exports are read.
        try:
            _install_legacy_image_reexports_now()
        except Exception as e:
            logger.info(f"Unsloth: image re-export fix skipped ({e})")
        loaded = original(*args, **kwargs)
        # Sweep modules, not just `loaded`: image processors are usually read off the module.
        try:
            _install_legacy_numpy_image_methods_now(loaded)
        except Exception as e:
            logger.info(f"Unsloth: numpy image method shim skipped ({e})")
        return loaded

    # Keep the original reachable, so the patch can be tested and undone.
    get_class_in_module.__wrapped__ = original
    # On the function, so the guard above survives a reload of the module.
    setattr(get_class_in_module, _GET_CLASS_PATCH_FLAG, True)
    try:
        dynamic_module_utils.get_class_in_module = get_class_in_module
        setattr(dynamic_module_utils, _GET_CLASS_PATCH_FLAG, True)
    except Exception as e:
        logger.info(f"Unsloth: Failed patching get_class_in_module ({e})")


_UNTRUSTED_CONFIG_PATCH_FLAG = "_unsloth_patched_untrusted_config_fields"
# to_dict never writes these, so a config.json carrying them was crafted.
_INTERNAL_IMPLEMENTATION_KEYS = (
    "_attn_implementation_internal",
    "_experts_implementation_internal",
)


def _strip_untrusted_config_fields(config_dict, strip_internal, strip_lightglue):
    if not isinstance(config_dict, dict):
        return config_dict
    cleaned = None
    for key, value in config_dict.items():
        drop = (strip_internal and key in _INTERNAL_IMPLEMENTATION_KEYS) or (
            strip_lightglue
            and key == "trust_remote_code"
            and config_dict.get("model_type") == "lightglue"
        )
        new_value = _strip_untrusted_config_fields(value, strip_internal, strip_lightglue)
        if drop or new_value is not value:
            if cleaned is None:
                cleaned = dict(config_dict)
            if drop:
                cleaned.pop(key, None)
            else:
                cleaned[key] = new_value
    return config_dict if cleaned is None else cleaned


def fix_transformers_untrusted_config_fields():
    """Drop config.json fields that run repo code without trust_remote_code: a Hub kernel named by
    `_attn_implementation_internal` (< 5.3.0) and LightGlue's nested `trust_remote_code`
    (< 5.5.0). Keyword arguments apply after from_dict, so explicit ones still work."""
    try:
        import transformers

        # PEP 440 order: Version() ranks 5.3.0rc1 above 5.3.0, which would skip the fix on an rc.
        version = TrueVersion(transformers.__version__)
        strip_internal = version < TrueVersion("5.3.0")
        strip_lightglue = version < TrueVersion("5.5.0")
        if not (strip_internal or strip_lightglue):
            return
        from transformers.configuration_utils import PretrainedConfig
    except Exception as e:
        logger.info(f"Unsloth: Skipping the untrusted config field fix ({e})")
        return

    def clean(cls, config_dict):
        config_dict = _strip_untrusted_config_fields(config_dict, strip_internal, strip_lightglue)
        # The class being built decides, not the model_type the file claims.
        if (
            strip_lightglue
            and getattr(cls, "model_type", None) == "lightglue"
            and isinstance(config_dict, dict)
            and "trust_remote_code" in config_dict
        ):
            config_dict = {k: v for k, v in config_dict.items() if k != "trust_remote_code"}
        return config_dict

    def wrap_from_dict(original):
        @functools.wraps(original)
        def from_dict(cls, config_dict, *args, **kwargs):
            return original(cls, clean(cls, config_dict), *args, **kwargs)

        return from_dict

    def wrap_json_reader(original):
        # from_json_file builds cls(**dict) without from_dict, so its reader is cleaned too.
        @functools.wraps(original)
        def _dict_from_json_file(cls, *args, **kwargs):
            return clean(cls, original(cls, *args, **kwargs))

        return _dict_from_json_file

    for name, wrap in (("from_dict", wrap_from_dict), ("_dict_from_json_file", wrap_json_reader)):
        current = PretrainedConfig.__dict__.get(name)
        if not isinstance(current, classmethod) or getattr(
            current.__func__, _UNTRUSTED_CONFIG_PATCH_FLAG, False
        ):
            continue
        wrapped = wrap(current.__func__)
        setattr(wrapped, _UNTRUSTED_CONFIG_PATCH_FLAG, True)
        try:
            setattr(PretrainedConfig, name, classmethod(wrapped))
        except Exception as e:
            logger.info(f"Unsloth: Failed patching PretrainedConfig.{name} ({e})")


_CHAT_TEMPLATE_NAME_PATCH_FLAG = "_unsloth_patched_chat_template_names"


def _chat_template_name_escapes(template_name):
    # Upstream's check (#46191), plus drive prefixes: Windows `C:evil` lands on another drive.
    if os.path.splitdrive(template_name)[0]:
        return True
    base = os.path.abspath(os.path.join(os.sep, "unsloth_chat_templates"))
    target = os.path.normpath(os.path.join(base, f"{template_name}.jinja"))
    return os.path.dirname(target) != base


def _check_chat_template_names(obj, kwargs):
    chat_template = getattr(obj, "chat_template", None)
    # Regardless of save_jinja_files: processor save_pretrained ignores it.
    if not isinstance(chat_template, dict):
        return
    for template_name in chat_template:
        if template_name != "default" and _chat_template_name_escapes(str(template_name)):
            raise ValueError(f"Invalid chat template name: {template_name!r}")


def fix_transformers_chat_template_path_traversal():
    """transformers < 5.10.0: a repo-supplied chat template name like `../../x` is written outside
    the save directory; raise upstream's ValueError before anything is written."""
    try:
        import transformers
        if TrueVersion(transformers.__version__) >= TrueVersion("5.10.0"):
            return
    except Exception as e:
        logger.info(f"Unsloth: Skipping the chat template name fix ({e})")
        return
    targets = []
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        targets.append(PreTrainedTokenizerBase)
    except Exception:
        pass
    try:
        from transformers.processing_utils import ProcessorMixin
        targets.append(ProcessorMixin)
    except Exception:
        pass

    def wrap(original):
        @functools.wraps(original)
        def checked(self, *args, **kwargs):
            _check_chat_template_names(self, kwargs)
            return original(self, *args, **kwargs)

        setattr(checked, _CHAT_TEMPLATE_NAME_PATCH_FLAG, True)
        return checked

    # save_chat_templates is public too, and writes the same files.
    for target in targets:
        for name in ("save_pretrained", "save_chat_templates"):
            original = target.__dict__.get(name)
            if original is None or getattr(original, _CHAT_TEMPLATE_NAME_PATCH_FLAG, False):
                continue
            try:
                setattr(target, name, wrap(original))
            except Exception as e:
                logger.info(f"Unsloth: Failed patching {target.__name__}.{name} ({e})")


_GEMMA4_TOOL_ARGUMENTS_PATCH_FLAG = "_unsloth_patched_gemma4_tool_arguments"


def _object_arguments(function):
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return arguments
    try:
        parsed = json.loads(arguments)
    # RecursionError: deeply nested input.
    except (ValueError, RecursionError):
        return arguments
    return parsed if isinstance(parsed, dict) else arguments


def _with_arguments(conversations, convert):
    changed = False
    result = []
    for conversation in conversations:
        new_conversation = conversation
        # transformers also accepts objects that hold the list in .messages.
        messages = getattr(conversation, "messages", conversation)
        for i, message in enumerate(messages if isinstance(messages, (list, tuple)) else ()):
            calls = message.get("tool_calls") if isinstance(message, dict) else None
            if not isinstance(calls, list):
                continue
            new_calls = None
            for j, call in enumerate(calls):
                function = call.get("function") if isinstance(call, dict) else None
                # Some datasets store {"name", "arguments"} without the "function" level.
                nested = isinstance(function, dict)
                if not nested:
                    function = call if isinstance(call, dict) else {}
                arguments = convert(function)
                if arguments is function.get("arguments"):
                    continue
                if new_calls is None:
                    new_calls = list(calls)
                function = {**function, "arguments": arguments}
                new_calls[j] = {**call, "function": function} if nested else function
            if new_calls is not None:
                if new_conversation is conversation:
                    new_conversation = list(messages)
                new_conversation[i] = {**message, "tool_calls": new_calls}
                changed = True
        result.append(new_conversation)
    return result if changed else conversations


@functools.lru_cache(maxsize = 64)
def _template_misreads_string_arguments(chat_template, render):
    import json

    arguments = {"city": "Paris", "days": 2}
    properties = {"city": {"type": "string"}, "days": {"type": "integer"}}
    parameters = {"type": "object", "properties": properties, "required": ["city"]}
    function = {"name": "weather", "description": "Weather of a city", "parameters": parameters}

    def rendered(value):
        # Mistral wants call ids of nine letters or digits.
        call = {
            "id": "call00001",
            "type": "function",
            "function": {"name": "weather", "arguments": value},
        }
        answer = {"tool_call_id": "call00001", "name": "weather", "content": "18"}
        conversation = [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", **answer},
            {"role": "assistant", "content": "18 degrees."},
        ]
        for tools in ([{"type": "function", "function": function}], None):
            try:
                result = render(
                    [conversation],
                    tools = tools,
                    chat_template = chat_template,
                    bos_token = "",
                    eos_token = "",
                    pad_token = "",
                    unk_token = "",
                )
            except Exception:
                continue
            return "".join((result[0] if isinstance(result, tuple) else result)[0].split())
        return None

    from_object = rendered(arguments)
    if from_object is None or "Paris" not in from_object:
        return False
    if "".join(str(arguments).split()) in from_object:  # {'city': 'Paris'}: it expects a string
        return False
    return rendered(json.dumps(arguments)) != from_object


def _without_null_keys(schema, names = False):
    """Keeps literal values, whose nulls the author may have written. names: keys are parameter names."""
    if isinstance(schema, dict):
        cleaned = {}
        for key, value in schema.items():
            if not names and key in ("default", "const", "enum", "examples"):
                if value is not None or key in ("default", "const"):
                    cleaned[key] = value
            elif value is not None:
                cleaned[key] = _without_null_keys(value, not names and key == "properties")
        return cleaned
    return [_without_null_keys(item) for item in schema] if isinstance(schema, list) else schema


def _with_clean_parameters(tool):
    if not isinstance(tool, dict):
        return tool
    if isinstance(tool.get("function"), dict):
        return {**tool, "function": _with_clean_parameters(tool["function"])}
    if "parameters" not in tool:
        return tool
    return {**tool, "parameters": _without_null_keys(tool["parameters"])}


def _without_left_out(value, schema):
    schema = schema if isinstance(schema, dict) else {}
    if any(schema.get(key) for key in ("$ref", "anyOf", "oneOf", "allOf")):
        return value  # what it requires is written elsewhere

    def part(name, kind):
        found = schema.get(name)
        return found if isinstance(found, kind) else kind()

    if isinstance(value, dict):
        return {
            key: _without_left_out(item, part("properties", dict).get(key))
            for key, item in value.items()
            if item is not None or key in part("required", list)
        }
    if isinstance(value, list):
        return [_without_left_out(item, part("items", dict)) for item in value]
    return value


def _function_and_properties(tool):
    function = tool.get("function", tool) if isinstance(tool, dict) else None
    function = function if isinstance(function, dict) else {}
    schema = function.get("parameters")
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return function, properties if isinstance(properties, dict) else None


def _without_dataset_nulls(conversations, tools):
    """Drops the Nones datasets add to tools and calls; other Nones stay, as the author may mean them."""
    schemas, declared = {}, {}

    def convert(function):
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(arguments, dict) or all(
            value is not None for value in arguments.values()
        ):
            return arguments
        if not schemas:
            for tool in tools:
                definition, properties = _function_and_properties(tool)
                if not definition:
                    continue
                schemas[definition.get("name")] = definition.get("parameters")
                if properties is not None:
                    declared[definition.get("name")] = {
                        key for key, value in properties.items() if value is not None
                    }
        if name not in schemas:
            return arguments
        schema = schemas[name]
        if isinstance(schema, dict) and schema.get("additionalProperties") not in (None, False):
            return arguments
        nulls = {key for key, value in arguments.items() if value is None}
        if not schema:
            foreign = nulls
        elif name not in declared:
            foreign = nulls & set().union(*declared.values())
        else:
            foreign = nulls - declared[name]
        return _without_left_out(arguments, schema) if foreign else arguments

    conversations = _with_arguments(conversations, convert)
    for tool in tools:
        properties = _function_and_properties(tool)[1]
        if properties and None in properties.values():
            return conversations, [_with_clean_parameters(tool) for tool in tools]
    return conversations, tools


# Reasoning field names datasets use, in the order transformers >= 5.22 prefers them.
_REASONING_FIELDS = ("reasoning_content", "thinking", "reasoning")


@functools.lru_cache(maxsize = 64)
def _reasoning_fields_read_by(chat_template):
    return tuple(
        name for name in _REASONING_FIELDS if re.search(rf"""[.'"]{name}\b""", chat_template)
    )


def _has_inline_reasoning(content):
    if isinstance(content, str):
        return "</think>" in content
    return isinstance(content, (list, tuple)) and any(
        isinstance(part, dict) and "</think>" in str(part.get("text") or "") for part in content
    )


@functools.lru_cache(maxsize = 64)
def _turns_with_a_second_think_block(chat_template, render):
    """Qwen3.8, Qwen3-VL Thinking and DeepSeek V4.1 write <think></think> from reasoning_content before a reply, so
    reasoning inside the content comes out as <think></think><think>...</think>; Qwen3 and 3.5 take it from the content.
    None, "last" (only replies after the last user turn) or "all"."""
    if "reasoning_content" not in chat_template or "<think>" not in chat_template:
        return None

    def shown(first, *more):
        row = [{"role": "user", "content": "Q"}, {"role": "assistant", **first}, *more]
        text = render([row], chat_template = chat_template, bos_token = "", eos_token = "")[0][0]
        return "".join(text.split())

    inline = {"content": "<think>R</think>A"}
    later = ({"role": "user", "content": "Q"}, {"role": "assistant", "content": "B"})
    try:
        if "<think></think><think>R</think>A" not in shown(inline):
            return None
        if "<think>R</think>A" not in shown({"content": "A", "reasoning_content": "R"}):
            return None
        return "all" if "</think><think>R</think>A" in shown(inline, *later) else "last"
    except Exception:
        return None


def _split_inline_reasoning(content):
    """(reasoning, answer) of a content that opens with its reasoning, else None. The opening tag may be missing, as in
    replies whose prompt already held it."""
    if isinstance(content, (list, tuple)):
        part = content[0] if content else None
        split = _split_inline_reasoning(part.get("text")) if isinstance(part, dict) else None
        return split and (split[0], [{**part, "text": split[1]}, *content[1:]])
    if not isinstance(content, str) or "</think>" not in content:
        return None
    reasoning, answer = content.split("</think>", 1)
    reasoning = reasoning.strip().removeprefix("<think>")
    if "<think>" in reasoning:
        return None
    # Only blank lines or one space go: other leading whitespace can be the indentation of code.
    return reasoning.strip(), re.sub(r"\A(?:\s*(?:\n|\Z)| (?=\S))", "", answer)


def _inline_reasoning_as_field(conversations, turns):
    def separate(message):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            return message
        if any(message.get(name) for name in _REASONING_FIELDS):
            return message
        split = _split_inline_reasoning(message.get("content"))
        return {**message, "reasoning_content": split[0], "content": split[1]} if split else message

    result = []
    for conversation in conversations:
        if isinstance(conversation, (list, tuple)):
            start = 0
            if turns == "last":
                users = [
                    i
                    for i, m in enumerate(conversation)
                    if isinstance(m, dict) and m.get("role") == "user"
                ]
                # Without a user turn the template writes every reply as it is and drops the field.
                start = users[-1] + 1 if users else len(conversation)
            conversation = [*conversation[:start], *map(separate, conversation[start:])]
        result.append(conversation)
    return result


def _reasoning_under_template_names(conversations, fields):
    changed = False
    result = []
    for conversation in conversations:
        new_conversation = conversation
        messages = conversation if isinstance(conversation, (list, tuple)) else ()
        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            reasoning = None
            for name in _REASONING_FIELDS:
                value = message.get(name)
                if value and isinstance(value, str):
                    reasoning = value
                    break
            if reasoning is None:
                continue
            missing = [name for name in fields if not message.get(name)]
            # gpt-oss refuses a tool call that has both content and thinking.
            if "thinking" in missing and message.get("tool_calls") and message.get("content"):
                missing.remove("thinking")
            if not missing or _has_inline_reasoning(message.get("content")):
                continue
            if new_conversation is conversation:
                new_conversation = list(conversation)
            new_conversation[i] = {**message, **dict.fromkeys(missing, reasoning)}
            changed = True
        result.append(new_conversation)
    return result if changed else conversations


def _without_null_tool_fields(conversations):
    """Drops None tool_calls / tool_call_id that datasets fills in, and empty call lists: Llama 3, Mistral v0.3 and
    gpt-oss test only key presence."""

    def clean(message):
        nulls = isinstance(message, dict) and [
            key
            for key in ("tool_calls", "tool_call_id")
            if key in message
            and (message[key] is None or (isinstance(message[key], list) and not message[key]))
        ]
        return {k: v for k, v in message.items() if k not in nulls} if nulls else message

    return [
        [clean(message) for message in conversation]
        if isinstance(conversation, (list, tuple))
        else conversation
        for conversation in conversations
    ]


_TEXT_PROBE = "unsloth_probe"


@functools.lru_cache(maxsize = 256)
def _text_block_format(
    chat_template,
    render,
    role,
    key,
    with_tools = False,
):
    """How a template reads [{"type": "text", key: ...}] of this role ("call" is an answer with tool calls): "same" (as
    it is), "text" (under that key), "string" when it only reads strings and stops at a list, or "silent" when it drops
    or prints the list instead."""
    function = {"name": "f", "arguments": {}}
    calls = {"tool_calls": [{"id": "abcdefghi", "type": "function", "function": function}]}
    schema = {"type": "object", "properties": {}}
    tool = {"type": "function", "function": {"name": "f", "description": "D", "parameters": schema}}
    user = {"role": "user", "content": "Q"}

    def reads(content):
        row = [user, {"role": role, "content": content}]
        if role == "user":
            row = row[1:]
        elif role in ("system", "developer"):
            row = row[::-1]
        elif role == "call":
            row[1].update(role = "assistant", **calls)
        elif role == "tool":
            row.insert(1, {"role": "assistant", "content": "", **calls})
            row[2].update(name = "f", tool_call_id = "abcdefghi")
        try:
            text = render(
                [row],
                tools = [tool] if with_tools else None,
                chat_template = chat_template,
                bos_token = "",
                eos_token = "",
            )[0][0]
        except Exception:
            return None
        printed = re.search(f"""['"](text|value)['"]: *['"]{_TEXT_PROBE}""", text)
        return _TEXT_PROBE in text and not printed

    as_it_is = reads([{"type": "text", key: _TEXT_PROBE}])
    if as_it_is:
        return "same"
    if key != "text" and reads([{"type": "text", "text": _TEXT_PROBE}]):
        return "text"
    if not reads(_TEXT_PROBE):
        return "same"
    return "string" if as_it_is is None else "silent"


def _text_blocks(content):
    """(key, texts) of a list that holds nothing but text blocks, else None. Datasets fills other keys with None."""
    first = content[0]
    key = "text" if isinstance(first, dict) and isinstance(first.get("text"), str) else "value"
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            return None
        if not isinstance(block.get(key), str):
            return None
        if any(v is not None for k, v in block.items() if k not in ("type", key)):
            return None
    return key, [block[key] for block in content]


def _text_blocks_as_the_template_reads(conversations, chat_template, render, with_tools):
    """Templates that only read strings: with a content like [{"type": "text", "text": ...}] Llama 3 prints the Python
    list, Qwen's own Qwen3 template writes an empty turn and most others stop. Chats with pictures and templates that read
    the list stay as they are."""

    def adapted(message):
        if not has_blocks(message):
            return message
        key, texts = _text_blocks(message["content"])
        role = message.get("role")
        role = "call" if role == "assistant" and message.get("tool_calls") else role
        form = _text_block_format(chat_template, render, role, key, with_tools)
        if form == "same":
            return message
        if form == "text":
            return {**message, "content": [{"type": "text", "text": text} for text in texts]}
        # vLLM joins the blocks of an OpenAI message like this. "value" blocks are pieces of one text.
        return {**message, "content": ("\n" if key == "text" else "").join(texts)}

    def has_blocks(message):
        content = message.get("content") if isinstance(message, dict) else None
        return isinstance(content, (list, tuple)) and len(content) > 0

    result = []
    for conversation in conversations:
        if isinstance(conversation, (list, tuple)):
            lists = [message["content"] for message in conversation if has_blocks(message)]
            if lists and all(map(_text_blocks, lists)):
                conversation = [adapted(message) for message in conversation]
        result.append(conversation)
    return result


# Mistral v0.3 / Nemo take ids of exactly 9 characters, Small 3.2 of at least 9.
_CALL_ID_CHECK = re.compile(r"tool_call(?:\.id|_id)\s*\|\s*length\s*(!=|<)\s*9\b")
_RESULT_ROLES = ("tool", "tool_results")


def _with_nine_character_call_ids(turns, exact):
    """New ids for the calls whose id the template refuses, and the same id for their results. Other ids stay. A call
    without content gets an empty one: Small 3.2 stops when it is missing or null."""

    def usable(value):
        return isinstance(value, str) and (len(value) == 9 if exact else len(value) >= 9)

    if not isinstance(turns, (list, tuple)) or not all(isinstance(turn, dict) for turn in turns):
        return turns
    turns = [
        {**turn, "content": ""}
        if turn.get("tool_calls") is not None and turn.get("content") is None
        else turn
        for turn in turns
    ]
    calls_of = [turn.get("tool_calls") for turn in turns]
    calls_of = [
        calls if isinstance(calls, list) and all(isinstance(c, dict) for c in calls) else ()
        for calls in calls_of
    ]
    ids = [call.get("id") for calls in calls_of for call in calls]
    ids += [turn.get("tool_call_id") for turn in turns if turn.get("role") in _RESULT_ROLES]
    if all(map(usable, ids)):
        return turns
    new_ids = (new for new in map("call{:05d}".format, itertools.count(1)) if new not in ids)
    for i, calls in enumerate(calls_of):
        if not calls:
            continue
        waiting, numbered = [], []
        for call in calls:
            new = call["id"] if usable(call.get("id")) else next(new_ids)
            function = call.get("function")
            name = function.get("name") if isinstance(function, dict) else call.get("name")
            waiting.append((call.get("id"), name, new))
            numbered.append({**call, "id": new})
        turns[i] = {**turns[i], "tool_calls": numbered}
        end = i + 1
        while end < len(turns) and turns[end].get("role") in _RESULT_ROLES:
            end += 1
        results = list(range(i + 1, end))
        in_order = len(results) == len(calls)
        # A later rule only gets what the earlier ones left, or results of parallel calls are swapped.
        for rule in ("id", "name", "position"):
            for j in list(results):
                old, name = turns[j].get("tool_call_id"), turns[j].get("name")
                if rule == "id":
                    match = [w for w in waiting if old and w[0] == old]
                else:
                    match = [w for w in waiting if not old or not w[0]]
                    if rule == "name":
                        match = [w for w in match if name and w[1] == name]
                if len(match) == 1 or (match and in_order):
                    waiting.remove(match[0])
                    results.remove(j)
                    turns[j] = {**turns[j], "tool_call_id": match[0][2]}
        if not all(usable(call.get("id")) for call in calls):
            # Without an id the template stops, instead of accepting a result that belongs to no call.
            for j in results:
                turns[j] = {k: v for k, v in turns[j].items() if k != "tool_call_id"}
    return turns


def _one_call_per_turn(conversations):
    result = []
    for conversation in conversations:
        if not isinstance(conversation, (list, tuple)):
            result.append(conversation)
            continue
        turns, i = [], 0
        while i < len(conversation):
            message = conversation[i]
            i += 1
            calls = message.get("tool_calls") if isinstance(message, dict) else None
            if not isinstance(calls, list) or len(calls) < 2:
                turns.append(message)
                continue
            answers = []
            while i < len(conversation) and conversation[i].get("role") == "tool":
                answers.append(conversation[i])
                i += 1
            by_id = {answer.get("tool_call_id"): answer for answer in answers}
            ids = [call.get("id") for call in calls]
            paired = len(answers) == len(calls)
            if paired and set(ids) == set(by_id) and len(by_id) == len(calls):
                answers = [by_id[id] for id in ids]
            for j, call in enumerate(calls):
                before = message if j == 0 else {"role": message.get("role"), "content": ""}
                turns.append({**before, "tool_calls": [call]})
                if paired:
                    turns.append(answers[j])
            if not paired:
                turns.extend(answers)
        result.append(turns)
    return result


@functools.lru_cache(maxsize = 64)
def _template_needs_one_call_per_turn(chat_template, render):
    """gpt-oss renders only the first of several calls, Llama 3 refuses them."""
    calls, answers = [], []
    for i in "12":
        function = {"name": f"unslothname{i}", "arguments": {"key": f"unslothvalue{i}"}}
        calls.append({"id": f"call0000{i}", "type": "function", "function": function})
        answers.append(
            {"role": "tool", "tool_call_id": f"call0000{i}", "content": f"unslothresult{i}"}
        )
    markers = [f"unsloth{kind}{i}" for kind in ("name", "value", "result") for i in "12"]

    def shows_all(split, encode):
        turn = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": encode(call["function"]["arguments"]),
                    },
                }
                for call in calls
            ],
        }
        conversations = [[{"role": "user", "content": "a"}, turn, *answers]]
        try:
            text = render(
                _one_call_per_turn(conversations) if split else conversations,
                chat_template = chat_template,
                bos_token = "",
                eos_token = "",
                pad_token = "",
                unk_token = "",
            )
        except Exception:
            return False
        text = (text[0] if isinstance(text, tuple) else text)[0]
        return all(marker in text for marker in markers)

    forms = (dict, json.dumps)
    return not any(shows_all(False, form) for form in forms) and any(
        shows_all(True, form) for form in forms
    )


def _has_several_calls(conversations):
    return any(
        isinstance(message, dict)
        and isinstance(message.get("tool_calls"), list)
        and len(message["tool_calls"]) > 1
        for conversation in conversations
        if isinstance(conversation, (list, tuple))
        for message in conversation
    )


def _with_empty_call_content(conversations):
    """The conversations with "" as the content of tool calls that have none, or None when there is no such call."""

    def empty(turn):
        return isinstance(turn, dict) and turn.get("tool_calls") and turn.get("content") is None

    if not isinstance(conversations, (list, tuple)):
        return None
    if not any(empty(t) for c in conversations if isinstance(c, (list, tuple)) for t in c):
        return None
    return [
        [{**t, "content": ""} if empty(t) else t for t in c] if isinstance(c, (list, tuple)) else c
        for c in conversations
    ]


@functools.lru_cache(maxsize = 64)
def _template_writes_calls(chat_template, render):
    # DeepSeek and Apertus join the arguments as a string, Qwen and Mistral also read a dict.
    for arguments in ({}, "{}"):
        call = {"name": "unsloth_probe", "arguments": arguments}
        row = [
            {"role": "user", "content": "Q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "abcdefghi", "type": "function", "function": call}],
            },
        ]
        try:
            text = render([row], chat_template = chat_template, bos_token = "", eos_token = "")
        except Exception:
            continue
        if "unsloth_probe" in text[0][0]:
            return True
    return False


def _wrapped_tool(tool):
    """A flat {"name", "parameters"} definition inside {"type": "function", "function": ...}, which
    chat templates read. None when it is no function definition."""
    if not isinstance(tool, dict) or tool.get("type", "function") != "function":
        return None
    if "function" not in tool:
        tool = {"function": {key: value for key, value in tool.items() if key != "type"}}
    function = tool["function"]
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    return {"type": "function", **tool}


def _decode_tool_schemas(tools):
    """Decodes JSON-string tools; anything unreadable is returned as is so transformers raises its own error."""
    if isinstance(tools, str):
        try:
            decoded = [_wrapped_tool(tool) for tool in json.loads(tools)]
        except (TypeError, ValueError, RecursionError):
            return tools
        return tools if None in decoded else decoded
    if not isinstance(tools, (list, tuple)) or not any(isinstance(tool, str) for tool in tools):
        return tools
    decoded = []
    for tool in tools:
        if isinstance(tool, str):
            try:
                tool = _wrapped_tool(json.loads(tool))
            except (ValueError, RecursionError):
                return tools
            if tool is None:
                return tools
        decoded.append(tool)
    return decoded


_MISTRAL_SYSTEM_GUARD = "loop.last and system_message is defined"
_MISTRAL_TURNS_LOOP = "{%- for message in loop_messages %}"


@functools.lru_cache(maxsize = 64)
def _mistral_system_in_last_user_turn(template):
    """Put the system message in the last user turn even when the chat ends in an answer, as training rows do."""
    start = template.rfind(_MISTRAL_TURNS_LOOP, 0, max(template.find(_MISTRAL_SYSTEM_GUARD), 0))
    if start < 0 or template.count(_MISTRAL_SYSTEM_GUARD) != 1:
        return template
    find_last_user = (
        "{%- if system_message is defined %}\n"
        "    {%- set last_user = namespace(index = -1) %}\n"
        "    {%- for message in loop_messages %}\n"
        "        {%- if message['role'] == 'user' %}{%- set last_user.index = loop.index0 %}{%- endif %}\n"
        "    {%- endfor %}\n"
        "{%- endif %}\n"
    )
    return (template[:start] + find_last_user + template[start:]).replace(
        _MISTRAL_SYSTEM_GUARD, "system_message is defined and loop.index0 == last_user.index"
    )


def fix_gemma4_string_tool_arguments():
    try:
        from jinja2.exceptions import UndefinedError
        from transformers.utils import chat_template_utils
    except Exception as e:
        logger.info(f"Unsloth: Skipping the Gemma 4 tool argument fix ({e})")
        return
    original = getattr(chat_template_utils, "render_jinja_template", None)
    if original is None or getattr(original, _GEMMA4_TOOL_ARGUMENTS_PATCH_FLAG, False):
        return

    @functools.wraps(original)
    def render_jinja_template(*args, **kwargs):
        tools = _decode_tool_schemas(args[1] if len(args) > 1 else kwargs.get("tools"))
        if len(args) > 1:
            args = (args[0], tools, *args[2:])
        elif tools is not None:
            kwargs["tools"] = tools
        chat_template = kwargs.get("chat_template", args[3] if len(args) > 3 else None)
        if isinstance(chat_template, str) and _MISTRAL_SYSTEM_GUARD in chat_template:
            # Caller- or trainer-supplied templates skip the load-time repair.
            chat_template = _mistral_system_in_last_user_turn(chat_template)
            if len(args) > 3:
                args = (*args[:3], chat_template, *args[4:])
            else:
                kwargs["chat_template"] = chat_template
        conversations = args[0] if args else kwargs.get("conversations")
        if isinstance(conversations, (list, tuple)):
            conversations = _without_null_tool_fields(conversations)
            if isinstance(chat_template, str):
                conversations = _text_blocks_as_the_template_reads(
                    conversations, chat_template, original, bool(tools)
                )
            check = isinstance(chat_template, str) and _CALL_ID_CHECK.search(chat_template)
            if check:
                conversations = [
                    _with_nine_character_call_ids(turns, check[1] == "!=")
                    for turns in conversations
                ]
            if (
                isinstance(chat_template, str)
                and _has_several_calls(conversations)
                and _template_needs_one_call_per_turn(chat_template, original)
            ):
                conversations = _one_call_per_turn(conversations)
            if args:
                args = (conversations,) + args[1:]
            else:
                kwargs["conversations"] = conversations
        if isinstance(tools, list) and conversations is not None:
            tools = [
                chat_template_utils.get_json_schema(tool)
                if not isinstance(tool, dict)
                and (inspect.isfunction(tool) or inspect.ismethod(tool))
                else tool
                for tool in tools
            ]
            conversations, tools = _without_dataset_nulls(conversations, tools)
            args = (conversations, tools)[: len(args)] + args[2:]
            for name, value in (("conversations", conversations), ("tools", tools)):
                if name in kwargs:
                    kwargs[name] = value
        if isinstance(chat_template, str) and conversations is not None:
            decoded = _with_arguments(conversations, _object_arguments)
            if decoded is not conversations and _template_misreads_string_arguments(
                chat_template, original
            ):
                if args:
                    args = (decoded,) + args[1:]
                else:
                    kwargs["conversations"] = decoded
        turns = isinstance(chat_template, str) and _turns_with_a_second_think_block(
            chat_template, original
        )
        if turns:
            if args:
                args = (_inline_reasoning_as_field(args[0], turns),) + args[1:]
            elif "conversations" in kwargs:
                kwargs["conversations"] = _inline_reasoning_as_field(kwargs["conversations"], turns)
        fields = _reasoning_fields_read_by(chat_template) if isinstance(chat_template, str) else ()
        if fields:
            if args:
                args = (_reasoning_under_template_names(args[0], fields),) + args[1:]
            elif "conversations" in kwargs:
                kwargs["conversations"] = _reasoning_under_template_names(
                    kwargs["conversations"], fields
                )
        filled = _with_empty_call_content(args[0] if args else kwargs.get("conversations"))
        if filled is not None:
            # OpenAI writes a tool call with "content": null; Qwen3, QwQ and Devstral stop on it but accept "".
            try:
                return original(*args, **kwargs)
            except Exception:
                # A template without tool calls would drop the call in silence: there the error is right.
                if isinstance(chat_template, str) and _template_writes_calls(
                    chat_template, original
                ):
                    if args:
                        args = (filled, *args[1:])
                    else:
                        kwargs["conversations"] = filled
        try:
            return original(*args, **kwargs)
        except UndefinedError:
            # Mistral, Gemma and gpt-oss templates read tool.function, which a flat definition lacks.
            if not isinstance(tools, (list, tuple)):
                raise
            wrapped = [_wrapped_tool(tool) or tool for tool in tools]
            if wrapped == list(tools):
                raise
        if len(args) > 1:
            args = (args[0], wrapped, *args[2:])
        else:
            kwargs["tools"] = wrapped
        return original(*args, **kwargs)

    setattr(render_jinja_template, _GEMMA4_TOOL_ARGUMENTS_PATCH_FLAG, True)
    # Tokenizers and processors call the name they imported, not the module attribute.
    modules = [chat_template_utils]
    try:
        from transformers import tokenization_utils_base
        modules.append(tokenization_utils_base)
    except Exception:
        pass
    try:
        from transformers import processing_utils
        modules.append(processing_utils)
    except Exception:
        pass
    for module in modules:
        if getattr(module, "render_jinja_template", None) is original:
            module.render_jinja_template = render_jinja_template


_TOKENIZER_VOCAB_PATH_PATCH_FLAG = "_unsloth_patched_tokenizer_config_vocab_paths"
# Resolved files _from_pretrained reads itself; every other one it hands to the tokenizer class.
_TOKENIZER_FILES_READ_BY_LOADER = (
    "tokenizer_config_file",
    "added_tokens_file",
    "special_tokens_map_file",
)


_TOKENIZER_HOST_PATH_PATCH_FLAG = "_unsloth_refuses_tokenizer_host_paths"
# Loader bookkeeping keys; a locally saved legacy config can hold a real path here.
_TOKENIZER_CONFIG_PATH_KEYS_IGNORED = frozenset(
    ("name_or_path", "tokenizer_config_file", "special_tokens_map_file", "added_tokens_file")
)
# A string `"vocab": "..."` / `"merges": "..."` in tokenizer.json; real files hold a dict or list.
_TOKENIZER_JSON_STRING_MODEL_FILE = re.compile(rb'"(?:vocab|merges)"\s*:\s*"')


def _tokenizer_value_names_host_file(value, repo_dirs):
    """True when a config string names an existing file outside the repo folder."""
    if not isinstance(value, str) or not value or len(value) > 4096 or "\n" in value:
        return False
    if not (os.path.isabs(value) or "/" in value or os.sep in value):
        return False
    try:
        if not os.path.isfile(value):
            return False
        candidates = {os.path.abspath(value), os.path.realpath(value)}
    except (OSError, ValueError):
        return False
    for repo_dir in repo_dirs:
        for candidate in candidates:
            try:
                if os.path.commonpath([candidate, repo_dir]) == repo_dir:
                    return False
            except ValueError:
                continue
    return True


def _tokenizer_files_naming_host_paths(resolved_vocab_files, caller_kwargs):
    """Entries of tokenizer_config.json, special_tokens_map.json and tokenizer.json naming a host
    file outside the repo. Repo-resolved files and caller kwargs are skipped."""
    files = {k: v for k, v in dict(resolved_vocab_files or {}).items() if isinstance(v, str)}
    repo_dirs = set()
    for path in files.values():
        parent = os.path.dirname(os.path.abspath(path))
        repo_dirs.update((parent, os.path.realpath(parent)))
    if not repo_dirs:
        return []
    skip = set(_TOKENIZER_CONFIG_PATH_KEYS_IGNORED) | set(resolved_vocab_files or {})
    skip.update(k for k, v in (caller_kwargs or {}).items() if v is not None)
    found = []
    for file_key in ("tokenizer_config_file", "special_tokens_map_file"):
        path = files.get(file_key)
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, encoding = "utf-8") as handle:
                data = json.load(handle)
        except Exception:
            continue  # transformers reports the broken file itself
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            # *_file keys reach the class only when resolved in the repo (skipped above).
            if key in skip or key.endswith("_file"):
                continue
            values = value if isinstance(value, (list, tuple)) else [value]
            if any(_tokenizer_value_names_host_file(v, repo_dirs) for v in values):
                found.append(f"{os.path.basename(path)}:{key}")
    path = files.get("tokenizer_file")
    if path and os.path.isfile(path):
        try:
            with open(path, "rb") as handle:
                raw = handle.read()
            if _TOKENIZER_JSON_STRING_MODEL_FILE.search(raw):
                model = json.loads(raw).get("model") or {}
                for key in ("vocab", "merges"):
                    if _tokenizer_value_names_host_file(model.get(key), repo_dirs):
                        found.append(f"{os.path.basename(path)}:model.{key}")
        except Exception:
            pass
    return found


def fix_transformers_tokenizer_config_host_paths():
    """Refuse a tokenizer whose own JSON names a host file outside its folder: transformers 5.x
    opens a string vocab / merges / init_inputs / special token entry or tokenizer.json
    model.vocab as a path, so a repo could read any host file back as tokens. Idempotent."""
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase

        current = PreTrainedTokenizerBase.__dict__["_from_pretrained"]
        if not isinstance(current, classmethod):
            return
        original = current.__func__
        function = original
        while function is not None:
            if getattr(function, _TOKENIZER_HOST_PATH_PATCH_FLAG, False):
                return
            function = getattr(function, "__wrapped__", None)
        params = list(inspect.signature(original).parameters)
        if params[1:2] != ["resolved_vocab_files"]:
            logger.info("Unsloth: Skipping the tokenizer host path guard (unknown signature)")
            return
    except Exception as e:
        logger.info(f"Unsloth: Skipping the tokenizer host path guard ({e})")
        return

    @functools.wraps(original)
    def _from_pretrained(cls, resolved_vocab_files, *args, **kwargs):
        found = _tokenizer_files_naming_host_paths(resolved_vocab_files, kwargs)
        if found:
            raise ValueError(
                "Unsloth: Refusing to load this tokenizer: "
                + ", ".join(found)
                + " names a file outside the tokenizer folder. Remove that entry from the file."
            )
        return original(cls, resolved_vocab_files, *args, **kwargs)

    setattr(_from_pretrained, _TOKENIZER_HOST_PATH_PATCH_FLAG, True)
    try:
        PreTrainedTokenizerBase._from_pretrained = classmethod(_from_pretrained)
    except Exception as e:
        logger.info(f"Unsloth: Failed installing the tokenizer host path guard ({e})")


def fix_transformers_tokenizer_config_vocab_file_override():
    """Back-port of the 5.17.0 vocab file precedence: below it `_from_pretrained` keeps a
    `vocab_file` / `merges_file` / `tokenizer_file` from tokenizer_config.json over the file it
    resolved inside the repo, and the tokenizer opens that path as given, even outside the repo.
    save_pretrained never writes these keys. Hand the resolved paths over as keyword arguments,
    which apply after the config, so only an explicit caller path overrides them.
    Also installs the host path guard for the keys not covered here."""
    fix_transformers_tokenizer_config_host_paths()
    try:
        import transformers

        if TrueVersion(transformers.__version__) >= TrueVersion("5.17.0"):
            return
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase

        current = PreTrainedTokenizerBase.__dict__["_from_pretrained"]
        if not isinstance(current, classmethod):
            return
        original = current.__func__
        if getattr(original, _TOKENIZER_VOCAB_PATH_PATCH_FLAG, False):
            return
        # The wrapper reads the resolved files from the first argument after cls.
        params = list(inspect.signature(original).parameters)
        if params[1:2] != ["resolved_vocab_files"]:
            logger.info("Unsloth: Skipping the tokenizer vocab path fix (unknown signature)")
            return
    except Exception as e:
        logger.info(f"Unsloth: Skipping the tokenizer vocab path fix ({e})")
        return

    @functools.wraps(original)
    def _from_pretrained(cls, resolved_vocab_files, *args, **kwargs):
        for args_name, file_path in dict(resolved_vocab_files or {}).items():
            # chat_template_file and chat_template_<name> are read by the loader as well.
            read_by_loader = args_name in _TOKENIZER_FILES_READ_BY_LOADER
            if read_by_loader or args_name.startswith("chat_template"):
                continue
            if kwargs.get(args_name) is None:
                kwargs[args_name] = file_path
        return original(cls, resolved_vocab_files, *args, **kwargs)

    setattr(_from_pretrained, _TOKENIZER_VOCAB_PATH_PATCH_FLAG, True)
    try:
        PreTrainedTokenizerBase._from_pretrained = classmethod(_from_pretrained)
    except Exception as e:
        logger.info(f"Unsloth: Failed patching PreTrainedTokenizerBase._from_pretrained ({e})")


_MISTRAL_REGEX_HUB_PATCH_FLAG = "_unsloth_mistral_regex_hub_guard"


def _raised_in_frame(exc, name):
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name == name:
            return True
        tb = tb.tb_next
    return False


def fix_transformers_mistral_regex_hub_error():
    """Back-port of the 5.6.0 guard: below it every tokenizer with a vocab over 100k loaded by repo id
    asks the Hub for its tags (an anonymous model_info) to spot a Mistral base, and a 429 or outage
    there fails the load even with the files cached. Treat that failure as not Mistral, as 5.6 does."""
    try:
        import transformers  # noqa: F401
    except Exception:
        return
    owners = []
    for module_name, class_name in (
        ("transformers.tokenization_utils_base", "PreTrainedTokenizerBase"),
        ("transformers.tokenization_utils_tokenizers", "TokenizersBackend"),
    ):
        try:
            module = importlib.import_module(module_name)
            owner = getattr(module, class_name)
            current = owner.__dict__.get("_patch_mistral_regex")
            if not isinstance(current, classmethod):
                continue
            original = current.__func__
            if getattr(original, _MISTRAL_REGEX_HUB_PATCH_FLAG, False):
                continue
            source = inspect.getsource(original)
            start = source.find("def is_base_mistral")
            if start < 0 or "try:" in source[start : start + 120]:
                continue
            owners.append((owner, original))
        except Exception as e:
            logger.info(f"Unsloth: Skipping the Mistral regex Hub guard for {class_name} ({e})")

    for owner, original in owners:

        def _patch_mistral_regex(
            cls,
            tokenizer,
            *args,
            _unsloth_original = original,
            **kwargs,
        ):
            try:
                return _unsloth_original(cls, tokenizer, *args, **kwargs)
            except Exception as exc:
                if not _raised_in_frame(exc, "is_base_mistral"):
                    raise
                return tokenizer

        functools.update_wrapper(_patch_mistral_regex, original)
        setattr(_patch_mistral_regex, _MISTRAL_REGEX_HUB_PATCH_FLAG, True)
        try:
            owner._patch_mistral_regex = classmethod(_patch_mistral_regex)
        except Exception as e:
            logger.info(f"Unsloth: Failed patching {owner.__name__}._patch_mistral_regex ({e})")


_SDPA_MASK_PATCH_FLAG = "_unsloth_patched_sdpa_mask"


def _sdpa_mask_is_patched(masking_utils):
    """Are the live bindings ours, right now?

    Asked of the FUNCTIONS rather than of a flag on the module. A module-level
    flag outlives what it describes: `importlib.reload(masking_utils)` re-runs
    the module body in the existing namespace, so `sdpa_mask` and the registry
    entry go back to upstream while any attribute we added survives. Gating on
    that flag would then refuse to re-patch a build that is once again
    vulnerable, which is the opposite of what an idempotence guard is for.

    Both bindings must carry the mark, so a half-installed state re-runs.
    """
    flagged = lambda fn: bool(getattr(fn, _SDPA_MASK_PATCH_FLAG, False))
    if not flagged(getattr(masking_utils, "sdpa_mask", None)):
        return False
    interface = getattr(masking_utils, "ALL_MASK_ATTENTION_FUNCTIONS", None)
    if interface is None:
        return True
    try:
        return flagged(interface["sdpa"])
    except Exception:
        return False


def _unmask_rows_attending_to_nothing(
    mask,
    *,
    cache_position = None,
    q_offset = None,
    kv_offset = 0,
):
    """Let a query row that attends to no key attend to its own position only.

    Separated from the wrapper so it can be tested directly on every dtype the
    mask can arrive as, rather than only through a live transformers.

    Only its own key, not every key: in a left-padded training row the last pad
    query predicts the first real token, so a pad query opened to every key
    reads that token and the ones after it and the loss sees them. Its own key
    is causal and always present, so the row is never empty (no NaN) and
    carries no information from later tokens. Same rule as the fast path's
    `_pad_queries_attend_self` in models/llama.py.

    The own key is the query's absolute position in the mask's key columns:
    column `position - kv_offset`, the coordinates `sdpa_mask` itself builds
    the mask from (`cache_position` on 4.57, `q_offset` on 5.x). Not "the last
    q_len keys": a preallocated cache (StaticCache, sliding static layers,
    Unsloth's growable cache) has more key columns than filled slots, so the
    tail columns are unfilled slots or other positions. Only a direct call with
    no coordinates falls back to the tail (prefill on top of a dynamic cache).
    A column outside the key range is clamped into it: the row still gets one
    key and is never empty.

    `None` means transformers chose `is_causal` over a materialised mask. A
    FLOATING mask is left alone: `eager_mask` converts the corrected boolean
    mask itself. Bool is the normal sdpa result; int is what a caller who passed
    an int `attention_mask` gets back, and the correction is right for both.
    One dense result (the scatter); the per-row work is [..., q_len, 1].
    """
    if mask is None or mask.is_floating_point() or mask.dim() < 2:
        return mask
    import torch

    q_len, kv_len = mask.shape[-2], mask.shape[-1]
    if kv_len == 0:
        return mask
    attends_to_nothing = ~mask.bool().any(dim = -1, keepdim = True)
    positions = None
    if (
        isinstance(cache_position, torch.Tensor)
        and cache_position.dim() == 1
        and cache_position.shape[0] == q_len
    ):
        positions = cache_position.to(device = mask.device, dtype = torch.long)
    else:
        if q_offset is None:
            # A direct call with no coordinates: queries are the last q_len keys.
            if q_len > kv_len:
                # No key per query to call its own; any key is still better than NaN.
                return mask | attends_to_nothing
            q_offset, kv_offset = kv_len - q_len, 0
        if isinstance(q_offset, torch.Tensor):
            q_offset = q_offset.to(device = mask.device, dtype = torch.long)
        positions = torch.arange(q_len, device = mask.device) + q_offset
    if isinstance(kv_offset, torch.Tensor):
        kv_offset = kv_offset.to(device = mask.device, dtype = torch.long)
    if isinstance(kv_offset, torch.Tensor) and kv_offset.dim() == 1 and kv_offset.numel() > 1:
        columns = (positions - kv_offset[0]).remainder(kv_len)
    else:
        columns = (positions - kv_offset).clamp(0, kv_len - 1)
    index = columns.view(q_len, 1).expand(*mask.shape[:-1], 1)
    own = mask.gather(-1, index)
    if mask.dtype == torch.bool:
        own = own | attends_to_nothing
    else:
        own = torch.where(attends_to_nothing, torch.ones_like(own), own)
    return mask.scatter(-1, index, own)


def _mask_coordinates(builder):
    """Build `(args, kwargs) -> {cache_position, q_offset, kv_offset}` for one mask builder.

    The slots are read from the builder's signature once, at install time, so
    each call is a few dict lookups. transformers 4.57 passes the query
    positions as `cache_position`; 5.x passes `q_offset` (an int, or a tensor
    for static caches) with `q_length`; a transitional 5.x took the positions
    tensor in the `q_length` slot. Unknown signature: no coordinates, and the
    helper falls back to the tail.
    """
    import torch

    try:
        names = list(inspect.signature(builder).parameters)
    except Exception:
        names = []
    slots = {name: i for i, name in enumerate(names)}
    has_q_offset = "q_offset" in slots

    def coordinates(args, kwargs):
        def arg(name):
            i = slots.get(name)
            if i is not None and i < len(args):
                return args[i]
            return kwargs.get(name)

        cache_position = arg("cache_position")
        q_offset = arg("q_offset")
        q_length = arg("q_length")
        # Not getattr(q_length, "dim"): Dynamo graph-breaks on hasattr of a SymInt q_length.
        if cache_position is None and isinstance(q_length, torch.Tensor) and q_length.dim() == 1:
            cache_position = q_length
        if cache_position is None and q_offset is None and has_q_offset:
            q_offset = 0
        kv_offset = arg("kv_offset")
        return {
            "cache_position": cache_position,
            "q_offset": q_offset,
            "kv_offset": 0 if kv_offset is None else kv_offset,
        }

    return coordinates


# Families whose eager attention appends the sink as an extra softmax logit in
# every layer (a finite column). A fully masked row then puts all of its weight
# on the sink and outputs 0 (as flex attention does), finite in every dtype, so
# upstream's all-min row is right for them and opening a key would change the
# loss. None of them support sdpa, so their sdpa mask is only ever built for
# eager. Not here, so they get the single own key like sink-free models:
# - granite_swa / granitemoe_swa scale the output by sigmoid(lse - sink) after a
#   plain softmax: in fp16 an all-min row overflows to -inf, the softmax is NaN
#   and the zero scale cannot recover it (NaN pad rows and NaN grads).
# - mimo_v2_flash has sinks only in its sliding layers; its full layers are
#   sink-free, where the all-min row is NaN in fp16 the same way.
# A family missing here still gets a single own key: causal and finite, only
# not bitwise upstream on pad rows.
_ATTENTION_SINK_MODEL_TYPES = frozenset(
    {
        "gpt_oss",
        "openai_privacy_filter",
        "flint",
        "hy_v4",
        "hy_v4_vl",
        "hy_v4_vl_text",
        "deepseek_v4",
        "deepseek_v41",
        "deepseek_v41_text",
        "inkling2",
        "inkling2_text",
    }
)


def _config_has_attention_sinks(config):
    model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str):
        return False
    model_type = model_type.lower()
    return model_type in _ATTENTION_SINK_MODEL_TYPES or model_type.startswith("inkling")


def _left_padded_probe_mask(torch):
    """A 2-token batch whose first row is one pad then one real token.

    Row 0's query at position 0 is a pad: causal masking allows it only key 0,
    and the padding mask then removes key 0, so nothing is left. That is the
    row this whole fix is about, built as small as it can be.

    Bool, not int: `sdpa_mask` returns whatever dtype it was handed, and the
    real callers hand it a bool. Probing with an int mask gets an int mask back
    and a `dtype == torch.bool` check then answers "not affected" for a reason
    that has nothing to do with the bug.

    CPU explicitly, never the ambient default: under a `torch.set_default_device`
    of "meta" this lands on meta, where `sdpa_mask` builds its index tensors on
    CPU and raises, or returns a meta mask whose truth value cannot be read. The
    first answers "not affected" for the wrong reason; the second aborts the
    import. The probe is two elements, so pinning it to CPU costs nothing.
    """
    return torch.tensor(
        [[False, True], [True, True]],
        dtype = torch.bool,
        device = "cpu",
    )


def _sdpa_mask_leaves_rows_fully_masked():
    """Does THIS build hand SDPA a query row that attends to nothing?

    Answered by building one, not by comparing versions. `allow_torch_fix` was
    the correction and is now documented "Deprecated and has no effect", but it
    was a live parameter in 4.x and the retirement landed mid-5.x, so a version
    window would mislabel builds carrying it early or late. Absent positive
    evidence answer False and leave transformers alone.
    """
    try:
        import torch
        from transformers import masking_utils
    except Exception:
        return False
    sdpa_mask = getattr(masking_utils, "sdpa_mask", None)
    if sdpa_mask is None:
        return False
    # Probe the underlying implementation if the module binding is wrapped (ours, after install).
    sdpa_mask = getattr(sdpa_mask, "__wrapped__", sdpa_mask)
    # Query arg is q_length on 5.x, cache_position on 4.57.6; ask the signature, since a TypeError would falsely answer no bug.
    kwargs = {
        "batch_size": 2,
        "kv_length": 2,
        "attention_mask": _left_padded_probe_mask(torch),
        "allow_is_causal_skip": False,
    }
    try:
        params = inspect.signature(sdpa_mask).parameters
    except Exception:
        return False
    if "q_length" in params:
        kwargs["q_length"] = 2
    elif "cache_position" in params:
        kwargs["cache_position"] = torch.arange(2, device = "cpu")
    else:
        return False
    if "device" in params:
        kwargs["device"] = torch.device("cpu")
    try:
        mask = sdpa_mask(**kwargs)
        if mask is None or mask.is_floating_point():
            return False
        # Inside the guard: reading a meta tensor's truth value raises and would break import.
        return bool((~mask.any(dim = -1)).any())
    except Exception:
        # Signature moved under us. Patching blind would be worse than not.
        return False


def fix_transformers_fully_masked_rows():
    """Stop a left-padded batch returning NaN logits, and empty generations.

    `masking_utils.sdpa_mask` returns a boolean mask with no correction for
    query rows that attend to nothing, and the parameter that used to make that
    correction, `allow_torch_fix`, is now "Deprecated and has no effect. Will be
    removed in version 5.18.0." In 4.57.6 the same function still carried it,
    guarded on `not _is_torch_greater_or_equal_than_2_5`, on the belief that
    torch 2.5 had made it unnecessary.

    It has not. Measured on a B200, torch 2.13.0+cu130, transformers 5.15.1,
    unquantized fp16 `google/gemma-4-E2B-it`, with no unsloth in the process: a
    SINGLE forward pass returns NaN logits on exactly the rows that received a
    left pad token and finite logits on every row that did not -- 16 of 16 rows
    across batch sizes 2, 4 and 8 -- and under `generate` those rows decode to
    the empty string. bfloat16 produces no NaNs. Three repeats per batch size
    are byte-identical, so it is deterministic. Reported as unsloth #9708.

    A fully masked row makes SDPA produce NaN, and the NaN then spreads along
    the row through `0 * NaN` where the next layer mixes values. The correction
    lets such a row attend to its own key only (see
    `_unmask_rows_attending_to_nothing`), not to every key as transformers' old
    `_unmask_unattended` did: in a left-padded training row the last pad
    query's logits predict the first real token whenever that label is kept,
    so a pad query that sees every key reads that token and the later ones, and
    the loss and the gradients of a left-padded batch then depend on future
    tokens.

    Self-neutralising: the correction contributes nothing once a row attends to
    something, so if a future transformers restores the guard this wrapper
    becomes a no-op rather than permanent damage.

    Both bindings are replaced, the `"sdpa"` registry entry and the module
    global `sdpa_mask`, so `eager_mask` (which builds from the global) and a
    custom mask registered as `register("name", sdpa_mask)` get the same rows.
    Eager needs it too: an all-min eager row is uniform attention over every
    key (the same future-token leak), and in fp16 `score + finfo.min`
    overflows to -inf once every score in the row is below about -16, which
    makes the row NaN. The exception is attention sinks (gpt-oss, Inkling, see
    `_ATTENTION_SINK_MODEL_TYPES`): there an all-min row puts all of its weight
    on the sink and outputs 0, as flex does, so those keep upstream's rows.
    """
    if not _sdpa_mask_leaves_rows_fully_masked():
        return
    try:
        from transformers import masking_utils
    except Exception as e:
        logger.info(f"Unsloth: Skipping the fully-masked-row fix ({e})")
        return

    if _sdpa_mask_is_patched(masking_utils):
        return

    original = masking_utils.sdpa_mask
    original = getattr(original, "__wrapped__", original)
    coordinates = _mask_coordinates(original)

    @functools.wraps(original)
    def sdpa_mask(*args, **kwargs):
        mask = original(*args, **kwargs)
        # Sink models (eager only): keep upstream's all-min row, the sink takes its weight.
        if _config_has_attention_sinks(kwargs.get("config")):
            return mask
        return _unmask_rows_attending_to_nothing(mask, **coordinates(args, kwargs))

    # Set explicitly: the probe and tests read __wrapped__.
    sdpa_mask.__wrapped__ = original
    # Mark on the wrapper so a reload that drops it is re-patched.
    setattr(sdpa_mask, _SDPA_MASK_PATCH_FLAG, True)

    try:
        # Both bindings: eager_mask and `register("name", sdpa_mask)` aliases read the module global.
        masking_utils.sdpa_mask = sdpa_mask
        interface = getattr(masking_utils, "ALL_MASK_ATTENTION_FUNCTIONS", None)
        if interface is not None:
            interface.register("sdpa", sdpa_mask)
        setattr(masking_utils, _SDPA_MASK_PATCH_FLAG, True)
        logger.info(
            "Unsloth: Patching transformers `sdpa_mask` so a left-padded row "
            "that attends to nothing cannot return NaN (unsloth #9708)"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching sdpa_mask ({e})")


_PACKED_SEQUENCE_PATCH_FLAG = "_unsloth_patched_is_packed_sequence"


def _mrope_position_ids_read_as_packed(is_packed_sequence):
    """Does `_is_packed_sequence` call Qwen3.5's `(3, 1, L)` mRoPE ids packed (transformers#44910)?"""
    try:
        import torch
        positions = torch.arange(4, device = "cpu").view(1, 1, 4).expand(3, 1, 4)
        return bool(is_packed_sequence(positions, batch_size = 1))
    except Exception:
        return False


def fix_transformers_flash_attention_mrope_packed_sequence():
    """Stop transformers 5.3 turning Qwen3.5's `(3, 1, L)` mRoPE ids into out-of-bounds
    `cu_seqlens = [0, L, 2L, 3L]`: packed ids are flattened 2D `(1, total)`, never more dims.
    """
    try:
        from transformers import modeling_flash_attention_utils as fa_utils
    except Exception:
        return
    current = getattr(fa_utils, "_is_packed_sequence", None)
    if current is None or getattr(current, _PACKED_SEQUENCE_PATCH_FLAG, False):
        return
    original = getattr(current, "__wrapped__", current)
    if not _mrope_position_ids_read_as_packed(original):
        return

    @functools.wraps(original)
    def _is_packed_sequence(position_ids, batch_size):
        if position_ids is not None and position_ids.dim() > 2:
            return False
        return original(position_ids, batch_size)

    _is_packed_sequence.__wrapped__ = original
    setattr(_is_packed_sequence, _PACKED_SEQUENCE_PATCH_FLAG, True)
    fa_utils._is_packed_sequence = _is_packed_sequence
    logger.info(
        "Unsloth: Patching transformers `_is_packed_sequence` so flash attention never "
        "reads mRoPE position ids as packed sequences (transformers#44910)"
    )


_PACKED_ROWS_PATCH_FLAG = "_unsloth_patched_mrope_packed_rows"
_PACKED_ROWS_CHECKED = [None, None, False]


def _packed_row_varlen_kwargs(query, attention_mask, kwargs):
    """cu_seqlens from an Unsloth packed row whose layers got mRoPE ids, else None."""
    if kwargs.get("packed_seq_lengths") is None:
        return None
    import torch

    position_ids = kwargs.get("position_ids")
    if (
        attention_mask is not None
        or kwargs.get("cu_seq_lens_q") is not None
        or not isinstance(position_ids, torch.Tensor)
        or position_ids.dim() <= 2
        or query.dim() != 4
        or query.shape[0] != 1
    ):
        return None
    return _packed_row_boundaries(kwargs, query.device, query.shape[1])


def _packed_row_boundaries_eager(kwargs, device, total):
    """Host-side packed-row boundaries, outside any compiled graph: max_seqlen as a guarded
    constant recompiled once per distinct length."""
    from .utils.packing import cover_padded_cu_seqlens, get_packed_info_from_kwargs

    info = get_packed_info_from_kwargs(kwargs, device)
    if info is None:
        return None
    cu_seqlens = info[1]
    # One host read per batch, not per layer: lengths past the row cannot be honoured.
    checked = _PACKED_ROWS_CHECKED
    if checked[0] is not cu_seqlens or checked[1] != total:
        checked[:] = [cu_seqlens, total, int(cu_seqlens[-1]) <= total]
    if not checked[2]:
        return None
    # A pad_to_multiple_of tail gets its own segment so no document attends to it.
    cu_seqlens, max_seqlen = cover_padded_cu_seqlens(info, total)
    return {
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max_seqlen,
        "max_length_k": max_seqlen,
    }


# _packed_row_boundaries_eager under torch.compiler.disable, built when the patch is installed.
_PACKED_ROW_BOUNDARIES_DISABLED = None


def _packed_row_boundaries(kwargs, device, total):
    import torch

    disabled = _PACKED_ROW_BOUNDARIES_DISABLED
    if disabled is not None and torch.compiler.is_compiling():
        from .utils.packing import _PACKED_INFO_CACHE, _cache_hit

        entry = _PACKED_INFO_CACHE.get(device)
        if (
            entry is not None
            and entry["seq_lengths"] is kwargs.get("packed_seq_lengths")
            and _cache_hit(entry)
            and "row_shape" in entry
        ):
            covered, max_seqlen = entry["row_shape"].shape
            if covered > total:
                return None
            cu_seqlens = entry["result"][1]
            if covered < total:
                cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_full((1,), total)])
                max_seqlen = max(max_seqlen, total - covered)
            return {
                "cu_seq_lens_q": cu_seqlens,
                "cu_seq_lens_k": cu_seqlens,
                "max_length_q": max_seqlen,
                "max_length_k": max_seqlen,
            }
        return disabled(kwargs, device, total)
    return _packed_row_boundaries_eager(kwargs, device, total)


def fix_transformers_flash_attention_mrope_packed_rows():
    """Qwen3.5 / Qwen3.5-MoE on transformers 5.3 give decoder layers 3-row mRoPE ids, which cannot mark
    document starts: take a packed row's boundaries from `packed_seq_lengths` instead."""
    try:
        from transformers.integrations import flash_attention as fa_integration
    except Exception:
        return
    current = getattr(fa_integration, "_flash_attention_forward", None)
    if current is None or getattr(current, _PACKED_ROWS_PATCH_FLAG, False):
        return
    global _PACKED_ROW_BOUNDARIES_DISABLED
    if _PACKED_ROW_BOUNDARIES_DISABLED is None:
        import torch
        _PACKED_ROW_BOUNDARIES_DISABLED = torch.compiler.disable(_packed_row_boundaries_eager)

    @functools.wraps(current)
    def _flash_attention_forward(
        query_states, key_states, value_states, attention_mask, *args, **kwargs
    ):
        varlen = _packed_row_varlen_kwargs(query_states, attention_mask, kwargs)
        if varlen is not None:
            kwargs.update(varlen)
        return current(query_states, key_states, value_states, attention_mask, *args, **kwargs)

    setattr(_flash_attention_forward, _PACKED_ROWS_PATCH_FLAG, True)
    fa_integration._flash_attention_forward = _flash_attention_forward
    logger.info(
        "Unsloth: Patching transformers flash attention so packed rows with mRoPE layer "
        "position ids keep their documents apart"
    )


_CHUNKED_MASK_PATCH_FLAG = "_unsloth_patched_chunked_block_sequence_ids"
_BLOCK_SEQUENCE_IDS = "block_sequence_ids"


def _names_parameter(function, name):
    # Ignores **kwargs on purpose: unsloth_zoo's bare (*args, **kwargs) wrapper would match 5.4.
    try:
        return name in inspect.signature(function).parameters
    except Exception:
        return False


def _accepts_keyword(function, name):
    try:
        parameters = inspect.signature(function).parameters
    except Exception:
        return True  # Unknown signature: leave it alone.
    if name in parameters:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def _masks_pass_block_sequence_ids(masking_utils):
    # Several markers: unsloth_zoo wraps create_masks_for_generate/create_causal_mask sans signature.
    if callable(getattr(masking_utils, "blockwise_overlay", None)):
        return True
    for name in (
        "create_masks_for_generate",
        "_unsloth_original_create_causal_mask",
        "create_causal_mask",
    ):
        function = getattr(masking_utils, name, None)
        if function is not None and _names_parameter(function, _BLOCK_SEQUENCE_IDS):
            return True
    return False


def _chunked_mask_rejects_block_sequence_ids(masking_utils = None):
    if masking_utils is None:
        try:
            from transformers import masking_utils
        except Exception:
            return False
    function = getattr(masking_utils, "create_chunked_causal_mask", None)
    if function is None:
        return False
    if getattr(function, _CHUNKED_MASK_PATCH_FLAG, False):
        function = getattr(function, "__wrapped__", function)
    if _accepts_keyword(function, _BLOCK_SEQUENCE_IDS):
        return False
    return _masks_pass_block_sequence_ids(masking_utils)


def _bounded_blockwise_overlay(block_sequence_ids):
    # Upstream pads ids with -1 to kv_length + kv_offset (unknown here); out-of-range = -1 matches.
    import torch

    length = block_sequence_ids.shape[-1]
    device = block_sequence_ids.device

    def group_of(batch_idx, index):
        index = torch.as_tensor(index, device = device)
        inside = index < length
        return torch.where(
            inside,
            block_sequence_ids[batch_idx, index.clamp(max = length - 1)],
            -1,
        )

    def inner_mask(batch_idx, head_idx, q_idx, kv_idx):
        q_group = group_of(batch_idx, q_idx)
        kv_group = group_of(batch_idx, kv_idx)
        return (q_group == kv_group) & (q_group >= 0)

    return inner_mask


def _swap_function_references(masking_utils, original, replacement):
    # vars(), not getattr: a transformers _LazyModule must never be asked to import anything.
    swap = lambda value: replacement if value is original else value
    mapping = getattr(masking_utils, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", None)
    if isinstance(mapping, dict):
        for key, value in list(mapping.items()):
            if isinstance(value, dict):
                for inner_key, inner_value in list(value.items()):
                    if inner_value is original:
                        value[inner_key] = replacement
            elif isinstance(value, functools.partial) and value.func is original:
                mapping[key] = functools.partial(replacement, *value.args, **value.keywords)
            else:
                mapping[key] = swap(value)
    masking_utils.create_chunked_causal_mask = replacement
    for name, module in list(sys.modules.items()):
        if module is None or module is masking_utils:
            continue
        if not (name.startswith("transformers.") or "unsloth_compiled" in name):
            continue
        try:
            namespace = vars(module)
        except TypeError:
            continue
        if namespace.get("create_chunked_causal_mask") is original:
            namespace["create_chunked_causal_mask"] = replacement


def fix_transformers_chunked_mask_block_sequence_ids():
    """5.17 passes `block_sequence_ids` to chunked masks that reject it (Llama-4 static cache)."""
    try:
        from transformers import masking_utils
    except Exception as e:
        logger.info(f"Unsloth: Skipping the chunked mask fix ({e})")
        return
    try:
        current = getattr(masking_utils, "create_chunked_causal_mask", None)
        if current is None or getattr(current, _CHUNKED_MASK_PATCH_FLAG, False):
            return
        if not _chunked_mask_rejects_block_sequence_ids(masking_utils):
            return
        original = current
        signature = inspect.signature(original)

        @functools.wraps(original)
        def create_chunked_causal_mask(*args, **kwargs):
            block_sequence_ids = kwargs.pop(_BLOCK_SEQUENCE_IDS, None)
            # Never drop a real tensor: that would silently make bidirectional media blocks causal.
            if block_sequence_ids is None:
                return original(*args, **kwargs)
            arguments = signature.bind_partial(*args, **kwargs).arguments
            overlay = _bounded_blockwise_overlay(block_sequence_ids)
            or_mask_function = arguments.get("or_mask_function")
            if or_mask_function is not None:
                overlay = masking_utils.or_masks(or_mask_function, overlay)
            arguments["or_mask_function"] = overlay
            return original(**arguments)

        create_chunked_causal_mask.__wrapped__ = original
        setattr(create_chunked_causal_mask, _CHUNKED_MASK_PATCH_FLAG, True)
        _swap_function_references(masking_utils, original, create_chunked_causal_mask)
        logger.info(
            "Unsloth: Patching transformers `create_chunked_causal_mask` to accept "
            "`block_sequence_ids`, so chunked-attention models can generate with a static cache"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching create_chunked_causal_mask ({e})")


_FLEX_MASK_PATCH_FLAG = "_unsloth_patched_flex_mask_graph_breaks"


def _is_dynamo_compiling():
    import torch
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(is_compiling()) if callable(is_compiling) else False


def _flex_mask_reads_padding_values(masking_utils, flex_attention_mask):
    """True if building from a meta mask fails (values read) while no mask succeeds."""
    import torch

    try:
        if "q_length" not in inspect.signature(flex_attention_mask).parameters:
            return False
    except (TypeError, ValueError):
        return False
    builder = masking_utils.create_block_mask
    masking_utils.create_block_mask = lambda *args, **kwargs: None
    kwargs = dict(batch_size = 1, q_length = 2, kv_length = 2, device = "meta")
    try:
        try:
            flex_attention_mask(attention_mask = None, **kwargs)
        except Exception:
            return False
        try:
            mask = torch.ones((1, 2), dtype = torch.bool, device = "meta")
            flex_attention_mask(attention_mask = mask, **kwargs)
        except Exception:
            return True
        return False
    finally:
        masking_utils.create_block_mask = builder


def _keyword_arguments(signature, args, kwargs):
    """`args` + `kwargs` as keywords alone, or None when they do not bind (or need *args)."""
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return None
    keywords = {}
    for name, value in bound.arguments.items():
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            keywords.update(value)
        elif kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.POSITIONAL_ONLY):
            return None
        else:
            keywords[name] = value
    return keywords


# Largest mask (batch x query x key tokens) built without compiling: it takes milliseconds, compiling the builder
# takes 2 to 5 s for every kind of mask and again at the second length.
_UNCOMPILED_BLOCK_MASK = 4096 * 4096


def _small_block_mask(kwargs):
    sizes = kwargs.get("B") or 1, kwargs.get("Q_LEN"), kwargs.get("KV_LEN")
    return all(type(n) is int for n in sizes) and math.prod(sizes) <= _UNCOMPILED_BLOCK_MASK


def fix_transformers_flex_mask_graph_breaks():
    """While dynamo traces, always apply the padding mask (all-ones gives an equal BlockMask) instead
    of branching on `fast_all`, and drop `_compile`, whose deprecation warnings.warn breaks the graph."""
    try:
        from transformers import masking_utils
    except Exception as e:
        logger.info(f"Unsloth: Skipping the flex mask graph break fix ({e})")
        return
    interface = getattr(masking_utils, "ALL_MASK_ATTENTION_FUNCTIONS", None)
    builder = getattr(masking_utils, "create_block_mask", None)
    if interface is None or builder is None:
        return
    try:
        if not getattr(builder, _FLEX_MASK_PATCH_FLAG, False):

            @functools.wraps(builder)
            def create_block_mask(
                *args,
                _original = builder,
                **kwargs,
            ):
                if _is_dynamo_compiling() or _small_block_mask(kwargs):
                    kwargs.pop("_compile", None)
                return _original(*args, **kwargs)

            setattr(create_block_mask, _FLEX_MASK_PATCH_FLAG, True)
            masking_utils.create_block_mask = create_block_mask

        current = interface["flex_attention"]
        if getattr(current, _FLEX_MASK_PATCH_FLAG, False):
            return
        # Before torch 2.6 the padded branch also pads the mask to the 128 block size.
        # transformers 5.2x dropped the flag, so fall back to the torch version.
        torch_2_6 = getattr(masking_utils, "_is_torch_greater_or_equal_than_2_6", None)
        if torch_2_6 is None:
            import torch
            torch_2_6 = Version(torch.__version__) >= Version("2.6.0")
        if not torch_2_6:
            return
        if not _flex_mask_reads_padding_values(masking_utils, current):
            return
        original = current
        signature = inspect.signature(original)

        @functools.wraps(original)
        def flex_attention_mask(*args, **kwargs):
            if args:
                # A wrapper above may forward by position (unsloth_zoo's binds and passes bound.args).
                keywords = _keyword_arguments(signature, args, kwargs)
                if keywords is None:
                    return original(*args, **kwargs)
                args, kwargs = (), keywords
            attention_mask = kwargs.get("attention_mask")
            if (
                args
                or attention_mask is None
                or "kv_length" not in kwargs
                or not _is_dynamo_compiling()
            ):
                return original(*args, **kwargs)
            padding_mask = masking_utils.prepare_padding_mask(
                attention_mask, kwargs["kv_length"], kwargs.get("kv_offset", 0)
            )
            kwargs["mask_function"] = masking_utils.and_masks(
                kwargs.get("mask_function", masking_utils.causal_mask_function),
                masking_utils.padding_mask_function(padding_mask),
            )
            kwargs["attention_mask"] = None
            return original(**kwargs)

        flex_attention_mask.__wrapped__ = original
        setattr(flex_attention_mask, _FLEX_MASK_PATCH_FLAG, True)
        interface.register("flex_attention", flex_attention_mask)
        if getattr(masking_utils, "flex_attention_mask", None) is original:
            masking_utils.flex_attention_mask = flex_attention_mask
        logger.info(
            "Unsloth: Patching transformers `flex_attention_mask` so a compiled mask "
            "builds without graph breaks"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching flex_attention_mask ({e})")


_COMPOSITE_PREFIX_RENAMING_FLAG = "_unsloth_patched_composite_prefix_renaming"

# Literal, not imported, so an older unsloth_zoo cannot cause an ImportError.
_ZOO_COMPOSITE_PREFIX_RENAMING_FLAG = "_unsloth_zoo_patched_composite_prefix_renaming"

# zoo's MoE wrapper links inner fn via WRAPPER_INNER_ATTR; __wrapped__ alone would miss repairs
_ZOO_WRAPPER_INNER_ATTR = "_unsloth_wrapper_inner"


def _next_in_wrapper_chain(function):
    """The callable `function` wraps, by either link, or None at the end of the chain."""
    return getattr(function, "__wrapped__", None) or getattr(
        function, _ZOO_WRAPPER_INNER_ATTR, None
    )


def _composite_prefix_renaming_repaired():
    """Is the live conversion mapping repaired, by either copy of the fix?

    Ours and unsloth_zoo's are interchangeable here: whichever installed first, the mapping
    is re-scoped and the downgrade advice would contradict it. The whole chain, by either
    link, for the reason `_zoo_composite_prefix_renaming_installed` gives.
    """
    try:
        from transformers import conversion_mapping
    except Exception:
        return False
    function = getattr(conversion_mapping, "get_model_conversion_mapping", None)
    seen = 0
    while function is not None and seen < 8:
        for flag in (_COMPOSITE_PREFIX_RENAMING_FLAG, _ZOO_COMPOSITE_PREFIX_RENAMING_FLAG):
            if getattr(function, flag, False):
                return True
        function = _next_in_wrapper_chain(function)
        seen += 1
    return False


def _own_composite_prefix_renaming_installed(function):
    """Is THIS repair already somewhere in the chain hanging off `function`?

    Through the chain rather than on the top object, because another library may have wrapped
    us since we installed, and a top-only test would then stack a second copy of this repair
    that walks every submodule again for nothing. Same bound as the zoo check.
    """
    seen = 0
    while function is not None and seen < 8:
        if getattr(function, _COMPOSITE_PREFIX_RENAMING_FLAG, False):
            return True
        function = _next_in_wrapper_chain(function)
        seen += 1
    return False


def _zoo_composite_prefix_renaming_installed():
    """Has unsloth_zoo's copy of this repair already wrapped the function?

    The whole chain, following `__wrapped__` OR `_unsloth_wrapper_inner`, because zoo also
    wraps the same function in `temporary_patches/moe_utils_bnb4bit.py` and that wrapper
    publishes only the latter -- see `_ZOO_WRAPPER_INNER_ATTR`. Since zoo installs the repair
    first, the MoE wrapper is normally on top, so a `__wrapped__`-only walk answers False for a
    repair that is live and stacks a second wrapper for nothing. Bounded, so a malformed chain
    cannot spin.
    """
    try:
        from transformers import conversion_mapping
    except Exception:
        return False
    function = getattr(conversion_mapping, "get_model_conversion_mapping", None)
    seen = 0
    while function is not None and seen < 8:
        if getattr(function, _ZOO_COMPOSITE_PREFIX_RENAMING_FLAG, False):
            return True
        function = _next_in_wrapper_chain(function)
        seen += 1
    return False


# A renaming matches all names under a submodule or none; eight samples cover partial maps.
_COMPOSITE_RENAMING_SAMPLE = 8


def _renaming_signature(conversion):
    """Identity of a renaming by VALUE, because the mapping is handed out as deep copies.

    `get_checkpoint_conversion_mapping` returns `deepcopy(...)`, so the object this module
    collects from a submodule is never the object that ended up in the parent's list, and
    `is` can never match them. The patterns are what a renaming is, so compare those. The
    unprocessed ones when they are kept (5.5+), since `__post_init__` rewrites the live ones.
    """
    source = getattr(conversion, "_original_source_patterns", None) or conversion.source_patterns
    target = getattr(conversion, "_original_target_patterns", None) or conversion.target_patterns
    return (type(conversion).__name__, tuple(source), tuple(target))


def _sample_submodule_keys(submodule, prefix):
    """A few of the submodule's real parameter names, spelled as the PARENT spells them."""
    keys = []
    try:
        for name, _ in submodule.named_parameters(recurse = True):
            keys.append(f"{prefix}.{name}")
            if len(keys) >= _COMPOSITE_RENAMING_SAMPLE:
                return keys
        for name, _ in submodule.named_buffers(recurse = True):
            keys.append(f"{prefix}.{name}")
            if len(keys) >= _COMPOSITE_RENAMING_SAMPLE:
                break
    except Exception:
        return []
    return keys


def _renaming_destroys_keys(conversion, sample_keys, model_keys):
    """Does this renaming rewrite the model's OWN parameter names into names it does not have?

    The whole discriminator, and a behaviour rather than a name: a renaming maps CHECKPOINT
    keys onto MODEL keys, so one that fires on a real name and lands off the map drops that
    weight. It separates the two directions of the same entry -- against the standalone text
    model `^model.language_model.` -> `^model.` matches nothing, against the composite it
    matches everything. One real landing answers False; a mapping doing its job wins.
    """
    destroys = False
    for key in sample_keys:
        try:
            renamed, matched = conversion.rename_source_key(key)
        except Exception:
            return False
        if matched is None or renamed == key:
            continue
        if renamed in model_keys:
            return False
        destroys = True
    return destroys


def _prefixed_pattern(pattern, prefix):
    """Push a pattern down into `prefix`, keeping a start anchor anchored."""
    if pattern.startswith("^"):
        return f"^{prefix}.{pattern[1:]}"
    return f"{prefix}.{pattern}"


def _rescoped_renaming(conversion, prefix, sample_keys, model_keys):
    """The same renaming, scoped to the submodule it came from, or None if that cannot be built.

    What upstream's `PrefixChange.with_submodel_prefix` produces, for a transformers without
    it: collected at `model.language_model`, `^model.language_model.` -> `^model.` becomes
    `^model.language_model.model.language_model.` -> `model.language_model.model.`, which can
    only fire on a doubled prefix. 5.6.2 builds the same pair for the same model.

    Anchored patterns only, as upstream: prefixing an unanchored one means neither thing, so
    answer None and let the caller drop an entry already shown to be destructive. Returned
    only after checking the result is inert on this model's real names.
    """
    from transformers.core_model_loading import WeightRenaming

    source = getattr(conversion, "_original_source_patterns", None) or conversion.source_patterns
    target = getattr(conversion, "_original_target_patterns", None) or conversion.target_patterns
    if not all(pattern.startswith("^") for pattern in source):
        return None

    patterns = {
        "source_patterns": [_prefixed_pattern(p, prefix) for p in source],
        "target_patterns": [_prefixed_pattern(p, prefix) for p in target],
    }
    try:
        rescoped = type(conversion)(**patterns)
    except Exception:
        # Subclasses like PrefixChange take other init args; fall back to base WeightRenaming.
        try:
            rescoped = WeightRenaming(**patterns)
        except Exception:
            return None
    for key in sample_keys:
        try:
            renamed, matched = rescoped.rename_source_key(key)
        except Exception:
            return None
        if matched is not None and renamed != key and renamed not in model_keys:
            return None
    return rescoped


def _leaked_submodule_prefix_renamings(model):
    """Which renamings did the recursion merge into `model`'s mapping where they do not belong?

    Walks the submodules the way `get_model_conversion_mapping` walks them -- same order, same
    "first model type wins" rule -- so the entries found here are the entries it collected.
    A renaming that the parent registers for ITSELF is never considered, even if a submodule
    registers the same one: re-scoping something the parent asked for by name would be a
    different change from the one upstream made.

    Returns `(signature -> (prefix, sample_keys), model_keys)`, empty when nothing leaked.
    """
    from transformers.conversion_mapping import extract_weight_conversions_for_model
    from transformers.core_model_loading import WeightRenaming
    from transformers.modeling_utils import PreTrainedModel

    def extract(module, prefix):
        # 5.6 to 5.9 take the submodule's dotted path as a second argument.
        try:
            return extract_weight_conversions_for_model(module, prefix)
        except TypeError:
            return extract_weight_conversions_for_model(module)

    model_keys = set()
    for name, _ in model.named_parameters(remove_duplicate = False):
        model_keys.add(name)
    for name, _ in model.named_buffers(remove_duplicate = False):
        model_keys.add(name)

    own = set()
    seen_model_types = set()
    own_conversions = extract(model, "")
    if own_conversions is not None:
        seen_model_types.add(getattr(model.config, "model_type", None))
        own.update(_renaming_signature(c) for c in own_conversions)

    leaked = {}
    for name, submodule in model.named_modules():
        if submodule is model or not name or not isinstance(submodule, PreTrainedModel):
            continue
        model_type = getattr(getattr(submodule, "config", None), "model_type", None)
        if model_type is None or model_type in seen_model_types:
            continue
        conversions = extract(submodule, name)
        if conversions is None:
            continue
        seen_model_types.add(model_type)
        sample_keys = _sample_submodule_keys(submodule, name)
        if not sample_keys:
            continue
        for conversion in conversions:
            if not isinstance(conversion, WeightRenaming):
                continue
            signature = _renaming_signature(conversion)
            if signature in own or signature in leaked:
                continue
            if _renaming_destroys_keys(conversion, sample_keys, model_keys):
                leaked[signature] = (name, sample_keys)
    return leaked, model_keys


def _rescope_conversions(model, conversions):
    """Replace every leaked renaming in `conversions` with its scoped form, or drop it."""
    from transformers.core_model_loading import WeightRenaming

    leaked, model_keys = _leaked_submodule_prefix_renamings(model)
    if not leaked:
        return conversions

    rescoped_conversions = []
    fixed = 0
    dropped = 0
    for conversion in conversions:
        scoped_by_transformers = isinstance(conversion, WeightRenaming) and (
            getattr(conversion, "scope_prefix", None) is not None
        )
        entry = (
            leaked.get(_renaming_signature(conversion))
            if isinstance(conversion, WeightRenaming) and not scoped_by_transformers
            else None
        )
        if entry is None:
            rescoped_conversions.append(conversion)
            continue
        prefix, sample_keys = entry
        replacement = _rescoped_renaming(conversion, prefix, sample_keys, model_keys)
        if replacement is None:
            dropped += 1
            continue
        rescoped_conversions.append(replacement)
        fixed += 1

    if fixed or dropped:
        logger.info(
            f"Unsloth: re-scoped {fixed} and dropped {dropped} checkpoint renaming(s) that "
            f"transformers merged into {type(model).__name__}'s conversion mapping from a "
            f"submodule, where they rewrite the model's own weight names into names it does "
            f"not have (transformers PR #45567, released in 5.6.0)"
        )
    return rescoped_conversions


def fix_transformers_composite_prefix_renaming():
    """Stop a pre-quantized multimodal checkpoint loading with no quantization metadata.

    transformers 5.4.0 (PR #44300) merges a submodule's conversion mapping into the parent's
    without re-scoping it, so the text model's `^model.language_model.` -> `^model.` fires on
    the composite model's own names, and every bitsandbytes sidecar renames onto a key that
    does not exist and is dropped. 352 of 352 Linear4bit come back with `quant_state is None`
    on `unsloth/qwen3.8-27b-unsloth-bnb-4bit` at 5.4.0 and 5.5.4 (Gemma 3n: 439 of 439), and
    the first forward raises `ValueError: quant_state is required`. The checkpoints are fine.
    Fixed upstream in 5.6.0 by PR #45567; a runtime repair because unsloth-zoo caps
    transformers at 5.5.0 on Apple Silicon, putting those users inside the window.

    Neither gate is a version: the probe above reads the API, and the wrapper only touches a
    renaming that rewrites THIS model's own names into names it does not have.
    """
    if _transformers_rescopes_submodule_prefix_renamings():
        return
    # unsloth_zoo carries the same repair; if it installed first, yield to it.
    if _zoo_composite_prefix_renaming_installed():
        return
    try:
        from transformers import conversion_mapping
    except Exception as e:
        logger.info(f"Unsloth: Skipping the composite renaming fix ({e})")
        return

    original = getattr(conversion_mapping, "get_model_conversion_mapping", None)
    if original is None:
        return
    # Walk the chain: another library may have wrapped us since.
    if _own_composite_prefix_renaming_installed(original):
        return
    # Wrap whatever is live, never original.__wrapped__, or a third-party wrapper is discarded.

    @functools.wraps(original)
    def get_model_conversion_mapping(*args, **kwargs):
        conversions = original(*args, **kwargs)
        try:
            model = kwargs["model"] if "model" in kwargs else (args[0] if args else None)
            if model is None or not conversions:
                return conversions
            return _rescope_conversions(model, conversions)
        except Exception as e:
            # A mapping we could not reason about is still the mapping transformers built.
            logger.info(f"Unsloth: Could not re-scope the conversion mapping ({e})")
            return conversions

    # Set explicitly: the probe and tests read __wrapped__.
    get_model_conversion_mapping.__wrapped__ = original
    setattr(get_model_conversion_mapping, _COMPOSITE_PREFIX_RENAMING_FLAG, True)

    try:
        conversion_mapping.get_model_conversion_mapping = get_model_conversion_mapping
        # `from ... import` binds the object, so rebind every holder (transformers, peft, vllm).
        owning_packages = ("transformers", "peft", "unsloth_zoo", "unsloth", "vllm")
        upstream_module = getattr(conversion_mapping, "__name__", "transformers.conversion_mapping")
        for module_name, module in list(sys.modules.items()):
            if module is None or module is conversion_mapping:
                continue
            root = module_name.partition(".")[0]
            if root not in owning_packages:
                continue
            namespace = getattr(module, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            # Read __dict__, not getattr (lazy modules warn); rebind true aliases, not helpers.
            try:
                bound = namespace.get("get_model_conversion_mapping", None)
                if not callable(bound) or bound is get_model_conversion_mapping:
                    continue
                is_alias = (
                    bound is original
                    or getattr(bound, "__module__", None) == upstream_module
                    or getattr(bound, "_unsloth_moe_patched", False)
                )
                if is_alias:
                    module.get_model_conversion_mapping = get_model_conversion_mapping
            except Exception:
                continue
        logger.info(
            "Unsloth: Patching transformers `get_model_conversion_mapping` so a pre-quantized "
            "multimodal checkpoint keeps its bitsandbytes quant_state (transformers PR #45567)"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching get_model_conversion_mapping ({e})")


_BNB_PREQUANTIZED_SAVE_FLAG = "_unsloth_skips_bnb_deserialize_on_save"


def _bnb_deserialize_ops_without_reverse():
    """The bitsandbytes deserialize ops on this transformers whose `reverse_op` raises."""
    try:
        from transformers.integrations import bitsandbytes as bnb_integration
    except Exception:
        return ()
    broken = []
    for name in ("Bnb4bitDeserialize", "Bnb8bitDeserialize"):
        op_class = getattr(bnb_integration, name, None)
        if not isinstance(op_class, type):
            continue
        try:
            op_class.__new__(op_class).reverse_op
        except NotImplementedError:
            broken.append(op_class)
        except Exception:
            continue
    return tuple(broken)


def _bare_params4bit_names(model):
    """Names of the bitsandbytes 4-bit parameters quantized in place outside a Linear4bit (fused MoE expert
    stacks, zoo moe_utils_bnb4bit), or an empty set when bitsandbytes is unavailable."""
    try:
        from bitsandbytes.nn import Linear4bit, Params4bit
    except Exception:
        return set()
    if (
        not isinstance(Params4bit, type)
        or not isinstance(Linear4bit, type)
        or not callable(getattr(model, "named_modules", None))
    ):
        return set()
    names = set()
    # Every alias (a shared module or parameter): the state dict being saved names each of them.
    for module_name, module in model.named_modules(remove_duplicate = False):
        if isinstance(module, Linear4bit):
            continue
        for name, param in module.named_parameters(recurse = False, remove_duplicate = False):
            if isinstance(param, Params4bit) and getattr(param, "quant_state", None) is not None:
                names.add(f"{module_name}.{name}" if module_name else name)
    return names


def _converter_matches(conversion, names):
    """True when `conversion` is a WeightConverter with operations whose reverse (the one save_pretrained applies)
    matches one of `names`, by transformers' own rules (scope prefix, name boundaries, capture groups)."""
    operations = getattr(conversion, "operations", None)
    targets = getattr(conversion, "target_patterns", None)
    if not operations or not targets or not names:
        return False
    if type(conversion).__name__ != "WeightConverter":
        return False
    try:
        # reverse_transform() would build the reverse ops, which a deserializer cannot: same patterns, forward ops.
        reverse = conversion.copy(
            conversion._original_target_patterns,
            conversion._original_source_patterns,
            operations = list(operations),
        )
        return any(reverse.rename_source_key(name)[1] is not None for name in names)
    except Exception:
        pass
    for pattern in targets:
        try:
            regex = re.compile(pattern)
        except (re.error, TypeError):
            return False
        if any(regex.search(name) for name in names):
            return True
    return False


def _packed_4bit(value):
    """A tensor as a bitsandbytes 4-bit stack stores it: packed [n, 1] bytes."""
    shape = getattr(value, "shape", None)
    return shape is not None and len(shape) == 2 and shape[1] == 1


def _dense_param_names(
    model,
    skip,
    state_dict = None,
):
    """Names saved as dense tensors: the state dict being saved (parameters and persistent buffers), less the 4-bit
    stacks in `skip` and their QuantState entries; a stack in `skip` whose saved tensor is dense counts as dense.
    Without a state dict, the model's parameters not in `skip`."""
    if isinstance(state_dict, dict):
        names = set()
        for name, value in state_dict.items():
            if not isinstance(name, str):
                continue
            if name in skip:
                if not _packed_4bit(value):
                    names.add(name)
            elif not any(name.startswith(f"{s}.") for s in skip):
                names.add(name)
        return names
    if not callable(getattr(model, "named_parameters", None)):
        return set()
    return {n for n, _ in model.named_parameters(remove_duplicate = False) if n not in skip}


def fix_transformers_bnb_prequantized_save():
    """transformers 5.x `save_pretrained` reverses the load's weight converters, and two kinds cannot run in
    reverse on bitsandbytes 4-bit weights:

    - the `Bnb{4,8}bitDeserialize` converter a pre-quantized load attaches has no `reverse_op`
      (NotImplementedError, #638; upstream PR #45743 closed unmerged). Probe-gated on `reverse_op` raising.
    - a model converter that builds a fused expert stack (Inkling 2: NVFP4 dequantize + Interleave of
      `w13_weight` into `gate_up_proj`) would run its inverse on the packed bytes and on the QuantState entries
      beside them once zoo quantized the stack in place, which raises or writes garbage. Such a stack was
      quantized in the model's layout and zoo's pre-quantized expert loaders read it back in that layout, so its
      converter is skipped and the stack is written under the model's own name (the renames still apply).

    Quantized modules already emit the checkpoint layout, so both are skipped on save."""
    broken_ops = _bnb_deserialize_ops_without_reverse()
    try:
        from transformers import core_model_loading, modeling_utils
    except Exception as e:
        logger.info(f"Unsloth: Skipping the bitsandbytes save fix ({e})")
        return
    original = getattr(core_model_loading, "revert_weight_conversion", None)
    if original is None or getattr(original, _BNB_PREQUANTIZED_SAVE_FLAG, False):
        return

    def _is_bnb_deserialize(conversion):
        operations = getattr(conversion, "operations", None)
        return (
            bool(broken_ops)
            and bool(operations)
            and all(isinstance(op, broken_ops) for op in operations)
        )

    def _skipped(
        model,
        conversions,
        state_dict = None,
    ):
        bare = None
        dense = None
        skipped = []
        for conversion in conversions:
            if _is_bnb_deserialize(conversion):
                skipped.append(conversion)
                continue
            if type(conversion).__name__ != "WeightConverter" or not getattr(
                conversion, "operations", None
            ):
                continue
            if bare is None:
                bare = _bare_params4bit_names(model)
                dense = _dense_param_names(model, bare, state_dict) if bare else set()
                # A stack the caller saves dense (a supplied state dict) keeps its converter.
                bare -= dense
            if not bare or not _converter_matches(conversion, bare):
                continue
            # Converters matching a dense param still run; mixed save fails loudly, as before.
            if _converter_matches(conversion, dense):
                continue
            skipped.append(conversion)
        return skipped

    @functools.wraps(original)
    def revert_weight_conversion(model, *args, **kwargs):
        conversions = getattr(model, "_weight_conversions", None)
        if not isinstance(conversions, list):
            return original(model, *args, **kwargs)
        state_dict = kwargs.get("state_dict", args[0] if args else None)
        skipped = _skipped(model, conversions, state_dict)
        if not skipped:
            return original(model, *args, **kwargs)
        # An empty list, never None: None makes transformers rebuild the default mapping.
        model._weight_conversions = [c for c in conversions if not any(c is x for x in skipped)]
        try:
            return original(model, *args, **kwargs)
        finally:
            model._weight_conversions = conversions

    revert_weight_conversion.__wrapped__ = original
    setattr(revert_weight_conversion, _BNB_PREQUANTIZED_SAVE_FLAG, True)
    try:
        core_model_loading.revert_weight_conversion = revert_weight_conversion
        # modeling_utils binds the function at import (`from .core_model_loading import ...`).
        if modeling_utils.__dict__.get("revert_weight_conversion") is original:
            modeling_utils.revert_weight_conversion = revert_weight_conversion
        logger.info(
            "Unsloth: Patching transformers `revert_weight_conversion` so a bitsandbytes 4-bit model "
            "(pre-quantized, or with fused 4-bit expert stacks) can be saved"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching revert_weight_conversion ({e})")


_ROPE_SCALING_PATCH_FLAG = "_unsloth_patched_rope_scaling_setter"


def _rope_scaling_property_owner():
    """The class that DEFINES a writable ``rope_scaling`` property, or ``None``.

    transformers 5 keeps ``rope_scaling`` as an alias for ``rope_parameters``; 4.x has a
    plain attribute, so ``None`` there. The MRO is walked because the base config is
    spelled ``PretrainedConfig`` on 4.x and ``PreTrainedConfig`` on 5.x.
    """
    try:
        from transformers.configuration_utils import PretrainedConfig
    except Exception:
        return None
    for klass in getattr(PretrainedConfig, "__mro__", ()):
        prop = klass.__dict__.get("rope_scaling", None)
        if isinstance(prop, property) and prop.fset is not None:
            return klass
    return None


def _rope_probe_inherits(owner):
    """Does the config class the probe measures still descend from the LIVE owner?

    False only after a reload has replaced the owner underneath a cached config module,
    which is exactly when the probe's verdict describes a class nobody will use again.
    """
    try:
        from transformers import LlamaConfig
    except Exception:
        return False
    return isinstance(owner, type) and issubclass(LlamaConfig, owner)


def _rope_scaling_setter_is_patched(owner = None):
    """Is the LIVE ``rope_scaling`` setter ours, right now?

    Asked of the descriptor, not of a class flag: a reload of
    ``transformers.configuration_utils`` puts the upstream property back while a class
    attribute survives, so a flag would refuse to re-patch a vulnerable build.
    """
    if owner is None:
        owner = _rope_scaling_property_owner()
    if owner is None:
        return False
    prop = owner.__dict__.get("rope_scaling", None)
    if not isinstance(prop, property):
        return False
    return bool(getattr(prop.fset, _ROPE_SCALING_PATCH_FLAG, False))


_ROPE_LABELS_UNSET = object()


def _rope_nesting_labels(config):
    """Where ``rope_parameters`` nests: ``standardize_rope_params`` reads ``_rope_type_labels``,
    falling back to ``layer_types``. Different axes -- DeepseekV4 keys rope by main/compress."""
    labels = getattr(config, "_rope_type_labels", _ROPE_LABELS_UNSET)
    if labels is _ROPE_LABELS_UNSET:
        labels = getattr(config, "layer_types", None)
    return labels


def _rope_parameters_are_per_layer(config, parameters):
    """Nested per-label rope dict or one global one? Asked first: a global key inside a nested
    dict makes transformers read it flat. Its test is ``isdisjoint``, NOT ``issubset`` -- a
    nested dict may name labels this config's ``layer_types`` omits."""
    labels = _rope_nesting_labels(config)
    if not labels or not isinstance(parameters, dict) or not parameters:
        return False
    try:
        return not set(parameters.keys()).isdisjoint(set(labels))
    except Exception:
        return False


def _rope_theta_snapshot(config):
    """The base(s) ``rope_parameters`` holds right now, in the shape it holds them.

    Flat -> one base; nested -> a ``{label: base}`` mapping, valid only one level down.
    """
    parameters = getattr(config, "rope_parameters", None)
    if not isinstance(parameters, dict):
        return None
    if not _rope_parameters_are_per_layer(config, parameters):
        return parameters.get("rope_theta", None)
    snapshot = {}
    for layer_type, entry in parameters.items():
        if isinstance(entry, dict) and entry.get("rope_theta", None) is not None:
            snapshot[layer_type] = entry["rope_theta"]
    return snapshot or None


def _rope_labels_naming_no_base(config, value):
    """Labels of a NESTED incoming ``rope_scaling`` whose entry states no ``rope_theta``.

    Read before the upstream setter runs: from transformers 5.21.0 that setter calls
    ``standardize_rope_params``, which ``setdefault``s the ONE global ``rope_theta`` into
    every nested entry in place, so afterwards a filled-in default looks caller-stated.
    """
    if not isinstance(value, dict) or not _rope_parameters_are_per_layer(config, value):
        return None
    return frozenset(
        label
        for label, entry in value.items()
        if isinstance(entry, dict) and entry.get("rope_theta", None) is None
    )


def _carry_per_layer_rope_theta(
    config,
    parameters,
    carried,
    unnamed = None,
):
    """Put each layer type's base back into a per-layer replacement that lost it.

    A top-level ``rope_theta`` would make the dict read as flat, so the base goes back
    into each nested entry. Copies throughout, never the caller's dicts in place. An
    entry naming its own base is left alone; ``unnamed`` lists the labels the caller gave
    no base, so a global default transformers filled in there is not mistaken for one.
    ``None`` means nothing was written -- no nested snapshot, OR every entry already named
    its base, OR refused; never "fall through as scalar".
    """
    if not isinstance(carried, dict) or not carried:
        return None
    unnamed = unnamed or ()
    replacement = {}
    changed = False
    for layer_type, entry in parameters.items():
        if (
            isinstance(entry, dict)
            and (entry.get("rope_theta", None) is None or layer_type in unnamed)
            and carried.get(layer_type, None) is not None
            and entry.get("rope_theta", None) != carried[layer_type]
        ):
            entry = dict(entry)
            entry["rope_theta"] = carried[layer_type]
            changed = True
        replacement[layer_type] = entry
    if not changed:
        return None
    try:
        config.rope_parameters = replacement
    except Exception:
        return None
    return carried


def _carry_rope_theta_across_assignment(
    config,
    carried,
    unnamed = None,
):
    """Keep the RoPE base frequency across a ``rope_scaling`` replacement.

    Separated from the wrapper so every parameter shape is testable without a live
    transformers.

    Precedence, so nothing a caller said is overwritten: the NEW parameters' base, then
    the config's own, then ``carried`` (the base held before the assignment). That order
    matters because ``unsloth_zoo/empty_model.py`` sets Gemma's local rotary base and
    then replaces the scaling, and carrying the global base over it would be wrong.

    The base is written to ``rope_parameters`` where 5.x keeps it, so the answer does
    not depend on ``standardize_rope_params`` running first and ``validate_rope`` and
    ``save_pretrained`` see a complete dict. A nested per-label dict is left alone: a
    ``{label: base}`` ``carried`` is restored one level down or dropped, never made a scalar.

    The config's ``rope_theta`` attribute (the 4.x slot) is written only when it is the
    only slot that can hold the base, which is the non-dict replacement of #2405, or
    when it already exists and would otherwise go stale. Otherwise a saved config gains
    no key it did not have. Writes nothing when the new parameters name their own base
    and the config states none, so this is a no-op on a build that keeps the base.
    """
    parameters = getattr(config, "rope_parameters", None)
    per_layer = _rope_parameters_are_per_layer(config, parameters)
    if per_layer:
        # Per-layer rope bases are restored from the nested snapshot; the global attribute is used only when none exists.
        restored = _carry_per_layer_rope_theta(config, parameters, carried, unnamed)
        if restored is not None:
            return restored
        if isinstance(carried, dict):
            # Nothing restored = no-op or refused; a scalar fall-through put the MAPPING here.
            return None
    elif isinstance(carried, dict):
        # Per-layer params replaced by a flat dict: carry a base only when all layer types agreed.
        bases = set(carried.values())
        carried = bases.pop() if len(bases) == 1 else None
    is_flat_dict = isinstance(parameters, dict) and not per_layer
    current = parameters.get("rope_theta", None) if is_flat_dict else None
    stated = getattr(config, "rope_theta", None)

    base = current
    if base is None:
        base = stated
    if base is None:
        base = carried
    if base is None:
        return None
    if isinstance(base, dict):
        # Also reachable from a config saved with a mapping in rope_theta: refuse.
        return None

    readable = current is not None
    if is_flat_dict and not readable:
        try:
            # Copy: transformers 5 stores the caller's dict verbatim, so reuse leaks bases across configs.
            replacement = dict(parameters)
            replacement["rope_theta"] = base
            config.rope_parameters = replacement
            parameters = replacement
            readable = True
        except Exception:
            pass
    if stated is not None or not readable:
        try:
            config.rope_theta = base
        except Exception:
            return None
    return base


# transformers 5 warns on every `rope_scaling` write; the probe below writes it on purpose.
_ROPE_SCALING_DEPRECATION_MESSAGE = r"`?rope_scaling`? is deprecated"


def assign_rope_scaling(config, value):
    """``config.rope_scaling = value`` for Unsloth's own writes, without transformers 5's FutureWarning.

    The caller handed Unsloth a ``rope_scaling`` (or Unsloth extended the context itself), so
    a warning about the config attribute's name is not something the user can act on. The
    setter still runs (it standardises ``rope_parameters``); only that one message is
    filtered, only for this assignment. A user's own ``config.rope_scaling = ...`` still warns.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message = _ROPE_SCALING_DEPRECATION_MESSAGE,
            category = FutureWarning,
        )
        config.rope_scaling = value


def _transformers_rope_scaling_assignment_drops_theta():
    """Run the probe below without printing transformers' ``rope_scaling`` FutureWarning.

    The probe has to write the deprecated alias, because the alias setter is what it
    measures, so the warning it raises at ``import unsloth`` says nothing about the
    user's code. Only that one message is filtered, only for the probe's duration.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message = _ROPE_SCALING_DEPRECATION_MESSAGE,
            category = FutureWarning,
        )
        return _probe_rope_scaling_assignment_drops_theta()


def _probe_rope_scaling_assignment_drops_theta():
    """Does replacing ``config.rope_scaling`` on THIS build lose the base frequency?

    Measured, not inferred from a version: the move into ``rope_parameters``, the alias
    property and the strict validation landed in different 5.x releases and have been
    backported. Two configs, because ``ROPE_INIT_FUNCTIONS`` mutates the one it is
    handed. Absent positive evidence answer ``False`` and leave transformers alone.
    """
    try:
        import torch
        from transformers import LlamaConfig
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except Exception:
        return False
    try:
        rope_init_fn = ROPE_INIT_FUNCTIONS["linear"]
    except Exception:
        return False
    scaling = {"rope_type": "linear", "factor": 4.0}

    def build():
        # Base far from 10000.0 so a silent fallback shows up as a difference.
        return LlamaConfig(
            hidden_size = 64,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            head_dim = 32,
            rope_theta = 500000.0,
            max_position_embeddings = 2048,
            rope_scaling = dict(scaling),
        )

    # CPU explicitly: under a meta default device the comparison cannot be read.
    device = torch.device("cpu")
    try:
        reference, _attention_factor = rope_init_fn(build(), device)
        subject = build()
    except Exception:
        return False
    try:
        subject.rope_scaling = dict(scaling)
    except Exception:
        return False
    try:
        replaced, _attention_factor = rope_init_fn(subject, device)
    except Exception:
        # The base came out None and `base ** positions` raised. This is the defect.
        return True
    try:
        return not bool(torch.allclose(replaced.float().cpu(), reference.float().cpu()))
    except Exception:
        return False


_REMOTE_MODEL_API_FLAG = "_unsloth_remote_model_api"


def _tie_weights_accepting_new_keywords(own, accepted):
    @functools.wraps(own)
    def tie_weights(self, *args, **kwargs):
        return own(self, *args, **{k: v for k, v in kwargs.items() if k in accepted})

    setattr(tie_weights, _REMOTE_MODEL_API_FLAG, True)
    return tie_weights


def _patch_remote_model_class(cls, new_keywords):
    if "transformers_modules" not in (getattr(cls, "__module__", "") or ""):
        return
    own = cls.__dict__.get("tie_weights")
    if own is None or getattr(own, _REMOTE_MODEL_API_FLAG, False):
        return
    try:
        params = inspect.signature(own).parameters
    except (TypeError, ValueError):
        return
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return
    if all(k in params for k in new_keywords):
        return
    cls.tie_weights = _tie_weights_accepting_new_keywords(own, set(params))


def _legacy_tied_weights_mapping(model, keys):
    """4.x list -> 5.x {target: source}; only the output embedding is tied (the one tie 4.x made), other keys get no source rather than a wrong one."""
    try:
        embedding = model.get_input_embeddings()
        output = model.get_output_embeddings()
    except Exception:
        return {}
    weight = getattr(embedding, "weight", None)
    output_weight = getattr(output, "weight", None)
    if weight is None or output_weight is None:
        return {}
    names = {}
    for name, param in model.named_parameters(remove_duplicate = False):
        names.setdefault(id(param), name)
    source = names.get(id(weight))
    if source is None:
        return {}
    output_names = {
        name
        for name, param in model.named_parameters(remove_duplicate = False)
        if param is output_weight
    }
    return {key: source for key in keys if key in output_names and key != source}


def fix_transformers5_remote_code_model_api():
    """Transformers 5 shims for 4.x remote code (Kimi-K3): OutputRecorder alias (before remote import),
    tie_weights dropping new keywords, list _tied_weights_keys -> mapping. Only transformers_modules
    classes; no-op on 4.57."""
    try:
        import transformers.utils.generic as generic
    except Exception:
        return
    if not hasattr(generic, "OutputRecorder"):
        try:
            from transformers.utils.output_capturing import OutputRecorder
            generic.OutputRecorder = OutputRecorder
        except Exception:
            pass
    try:
        from transformers import PreTrainedModel
    except Exception:
        return
    if getattr(PreTrainedModel, _REMOTE_MODEL_API_FLAG, False):
        return
    try:
        params = inspect.signature(PreTrainedModel.tie_weights).parameters
    except (TypeError, ValueError):
        params = {}
    new_keywords = tuple(k for k in ("missing_keys", "recompute_mapping") if k in params)
    original_post_init = PreTrainedModel.post_init

    @functools.wraps(original_post_init)
    def post_init(self, *args, **kwargs):
        keys = getattr(self, "_tied_weights_keys", None)
        if (
            new_keywords
            and isinstance(keys, (list, tuple))
            and "transformers_modules" in (type(self).__module__ or "")
        ):
            self._tied_weights_keys = _legacy_tied_weights_mapping(self, keys)
        if new_keywords:
            for klass in type(self).__mro__:
                _patch_remote_model_class(klass, new_keywords)
        return original_post_init(self, *args, **kwargs)

    PreTrainedModel.post_init = post_init
    setattr(PreTrainedModel, _REMOTE_MODEL_API_FLAG, True)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            "Unsloth: Remote modeling code written for transformers 4.x gets the 5.x model API shims."
        )


def _fp8_replace_swaps_named_experts(fn) -> bool:
    try:
        return 'endswith(".experts")' in inspect.getsource(fn)
    except Exception:
        return False


def _wrap_fp8_replace_for_modulelist_experts(original):
    if getattr(original, "_unsloth_modulelist_experts", False):
        return original
    try:
        from transformers.quantizers.quantizers_utils import should_convert_module
        signature = inspect.signature(original)
    except Exception:
        return original

    @functools.wraps(original)
    def replace_with_fp8_linear(model, *args, **kwargs):
        import torch.nn as nn

        try:
            bound = signature.bind(model, *args, **kwargs)
        except TypeError:
            return original(model, *args, **kwargs)
        patterns = bound.arguments.get("modules_to_not_convert", None)
        hidden = [
            (name, module)
            for name, module in model.named_modules()
            if name.endswith(".experts") and isinstance(module, nn.ModuleList)
        ]
        if not hidden:
            return original(model, *args, **kwargs)

        # Rename off `.experts` so children take the FP8Linear branch; keep exclusions under the new name.
        parked_suffix = "_unsloth_modulelist"
        extra_patterns = []
        renames = []
        for name, module in hidden:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            parked = child + parked_suffix
            if parked in parent._modules:
                return original(model, *args, **kwargs)
            for sub_name, _ in module.named_modules():
                if sub_name and not should_convert_module(f"{name}.{sub_name}", patterns):
                    extra_patterns.append(re.escape(f"{parent_name}.{parked}.{sub_name}") + "$")
            renames.append((parent, child, parked))

        def _rename(parent, old, new):
            items = list(parent._modules.items())
            parent._modules.clear()
            for key, value in items:
                parent._modules[new if key == old else key] = value

        for parent, child, parked in renames:
            _rename(parent, child, parked)
        try:
            if extra_patterns:
                bound.arguments["modules_to_not_convert"] = list(patterns or []) + extra_patterns
            return original(*bound.args, **bound.kwargs)
        finally:
            for parent, child, parked in renames:
                _rename(parent, parked, child)

    replace_with_fp8_linear._unsloth_modulelist_experts = True
    return replace_with_fp8_linear


def fix_transformers_fp8_modulelist_experts():
    """transformers 5.x swaps any `*.experts` for FP8Experts, breaking remote-code ModuleList experts (sarvam)."""
    try:
        from transformers.quantizers import quantizer_finegrained_fp8
    except Exception:
        return
    quantizer_cls = getattr(quantizer_finegrained_fp8, "FineGrainedFP8HfQuantizer", None)
    method = getattr(quantizer_cls, "_process_model_before_weight_loading", None)
    if method is None or getattr(method, "_unsloth_modulelist_experts", False):
        return

    @functools.wraps(method)
    def _process_model_before_weight_loading(self, model, *args, **kwargs):
        try:
            import transformers.integrations.finegrained_fp8 as fp8_integration
            current = getattr(fp8_integration, "replace_with_fp8_linear", None)
            if current is not None and _fp8_replace_swaps_named_experts(current):
                fp8_integration.replace_with_fp8_linear = _wrap_fp8_replace_for_modulelist_experts(
                    current
                )
        except Exception:
            pass
        try:
            import transformers.integrations.finegrained_fp8 as fp8_integration
            _cast_fp8_dequantize_to_model_dtype(getattr(fp8_integration, "Fp8Dequantize", None))
        except Exception:
            pass
        try:
            import transformers.integrations.finegrained_fp8 as fp8_integration
            _pad_fp8_dequantize_ragged_blocks(getattr(fp8_integration, "Fp8Dequantize", None))
        except Exception:
            pass
        return method(self, model, *args, **kwargs)

    _process_model_before_weight_loading._unsloth_modulelist_experts = True
    quantizer_cls._process_model_before_weight_loading = _process_model_before_weight_loading


_FP8_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale")


def _safetensors_header_dtypes(path):
    import json
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return {
        k: v.get("dtype") for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)
    }


def _fp8_checkpoint_files(checkpoint_files, config):
    files = [str(f) for f in (checkpoint_files or []) if f]
    if files:
        return files
    # transformers 4.x does not pass checkpoint_files to the quantizer.
    import glob

    name = getattr(config, "_name_or_path", None) or getattr(config, "name_or_path", None)
    if not name:
        return []
    directory = str(name) if os.path.isdir(str(name)) else None
    if directory is None:
        try:
            from huggingface_hub import try_to_load_from_cache
            for filename in ("model.safetensors.index.json", "model.safetensors"):
                hit = try_to_load_from_cache(
                    name, filename, revision = getattr(config, "_commit_hash", None)
                )
                if isinstance(hit, str):
                    directory = os.path.dirname(hit)
                    break
        except Exception:
            return []
    if directory is None:
        return []
    return sorted(glob.glob(os.path.join(directory, "*.safetensors")))


def _fp8_checkpoint_tensor_dtypes(checkpoint_files, config):
    # Shard headers, not the index: Step-3.7-Flash-FP8's index omits weight_scale_inv.
    import json

    files = _fp8_checkpoint_files(checkpoint_files, config)
    dtypes = {}
    for path in files:
        if path.endswith(".safetensors") and os.path.isfile(path):
            try:
                dtypes.update(_safetensors_header_dtypes(path))
            except Exception:
                pass
    if dtypes:
        return dtypes
    for directory in {os.path.dirname(f) for f in files}:
        index = os.path.join(directory, "model.safetensors.index.json")
        if os.path.isfile(index):
            try:
                with open(index, "r", encoding = "utf-8") as f:
                    dtypes.update(dict.fromkeys(json.load(f).get("weight_map", {})))
            except Exception:
                pass
    return dtypes


def _fp8_unscaled_linear_patterns(model, tensor_dtypes):
    import torch.nn as nn

    if not tensor_dtypes:
        return []
    known = {k: v for k, v in tensor_dtypes.items() if v is not None}
    if known:
        if not any(str(v).upper().startswith("F8") for v in known.values()):
            return []
        unscaled = [
            k[: -len(".weight")]
            for k, v in known.items()
            if k.endswith(".weight") and not str(v).upper().startswith("F8")
        ]
    else:
        names = set(tensor_dtypes)
        if not any(n.endswith(_FP8_SCALE_SUFFIXES) for n in names):
            return []
        unscaled = [
            n[: -len(".weight")]
            for n in names
            if n.endswith(".weight")
            and not any(n[: -len(".weight")] + s in names for s in _FP8_SCALE_SUFFIXES)
        ]
    if not unscaled:
        return []
    linears = {n for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        renamings = get_model_conversion_mapping(model) or []
    except Exception:
        renamings = []
    try:
        # transformers 5 matches skip entries as regexes; 4.x as substrings.
        from transformers.quantizers.quantizers_utils import should_convert_module  # noqa: F401
        exact = lambda n: re.escape(n) + "$"
    except Exception:
        exact = lambda n: n
    patterns = []
    for name in unscaled:
        # Rename the key, not the module name: renames need the trailing dot (`^vit_large_projector\.`).
        renamed = name + ".weight"
        for rename in renamings:
            try:
                renamed, _ = rename.rename_source_key(renamed)
            except Exception:
                pass
        renamed = renamed[: -len(".weight")] if renamed.endswith(".weight") else renamed
        for candidate in (renamed, name):
            if candidate in linears:
                pattern = exact(candidate)
                if pattern not in patterns:
                    patterns.append(pattern)
                break
    return patterns


def fix_transformers_fp8_unscaled_checkpoint_linears():
    """Keep Linear layers an FP8 checkpoint stores unscaled in bf16 unconverted; modules_to_not_convert misses renamed ones."""
    try:
        from transformers.quantizers import quantizer_finegrained_fp8
    except Exception:
        return
    quantizer_cls = getattr(quantizer_finegrained_fp8, "FineGrainedFP8HfQuantizer", None)
    method = getattr(quantizer_cls, "_process_model_before_weight_loading", None)
    if method is None or getattr(method, "_unsloth_unscaled_linears", False):
        return

    @functools.wraps(method)
    def _process_model_before_weight_loading(self, model, *args, **kwargs):
        extra = []
        qconfig = getattr(self, "quantization_config", None)
        if getattr(self, "pre_quantized", False) and qconfig is not None:
            try:
                dtypes = _fp8_checkpoint_tensor_dtypes(
                    kwargs.get("checkpoint_files"), getattr(model, "config", None)
                )
                extra = _fp8_unscaled_linear_patterns(model, dtypes)
            except Exception:
                extra = []
        saved = getattr(qconfig, "modules_to_not_convert", None) if extra else None
        original = list(saved or [])
        added = [p for p in extra if p not in original]
        if not added:
            return method(self, model, *args, **kwargs)
        qconfig.modules_to_not_convert = original + added
        try:
            return method(self, model, *args, **kwargs)
        finally:
            # Strip only what was added: the checkpoint may list the same pattern itself.
            current = list(getattr(qconfig, "modules_to_not_convert", None) or [])
            restored = [p for p in current if p not in added]
            qconfig.modules_to_not_convert = restored if restored or saved is not None else None

    _process_model_before_weight_loading._unsloth_unscaled_linears = True
    quantizer_cls._process_model_before_weight_loading = _process_model_before_weight_loading


def _is_transformers_5():
    """By version: importing transformers.core_model_loading also works on 4.x, where a stub for peft stands in."""
    import transformers
    return TrueVersion(transformers.__version__).major >= 5


def _checkpoint_key_renamer(model, state_dict):
    """How transformers renames this model's checkpoint keys while loading."""
    prefix = getattr(model, "base_model_prefix", None)
    if not _is_transformers_5():
        mapping = getattr(model, "_checkpoint_conversion_mapping", None) or {}

        def rename(key):
            for pattern, replacement in mapping.items():
                key, count = re.subn(pattern, replacement, key)
                if count:
                    break
            for name in (key, f"{prefix}.{key}", key.removeprefix(f"{prefix}.")):
                if name in state_dict:
                    return name
            return key

        return rename
    from copy import deepcopy
    from transformers import core_model_loading as loading
    from transformers.conversion_mapping import get_model_conversion_mapping

    # A copy: renaming marks a transform as used, and the used ones are what saving reverses.
    conversions = deepcopy(list(get_model_conversion_mapping(model) or []))
    renamings = [c for c in conversions if isinstance(c, loading.WeightRenaming)]
    converters = [c for c in conversions if isinstance(c, loading.WeightConverter)]
    return lambda key: loading.rename_source_key(key, renamings, converters, prefix, state_dict)[0]


def _bnb_dense_linear_names(model, tensor_names):
    """The nn.Linear layers a bitsandbytes checkpoint stores unquantized, by this model's names."""
    import torch.nn as nn

    names = set(tensor_names)
    packed = {
        name[: name.index(marker)]
        for name in names
        for marker in (".weight.quant_state.bitsandbytes__", ".SCB")
        if marker in name
    }
    dense = [
        name for name in names if name.endswith(".weight") and name[: -len(".weight")] not in packed
    ]
    if not packed or not dense:
        return []
    state_dict = model.state_dict()
    rename = _checkpoint_key_renamer(model, state_dict)
    linears = {name for name, module in model.named_modules() if isinstance(module, nn.Linear)}

    def module_of(key):
        renamed = rename(key)
        return (renamed if renamed in state_dict else key)[: -len(".weight")]

    kept = {module_of(key) for key in dense} & linears
    # Two checkpoint keys can land on one module (tied or merged weights); a packed one decides.
    kept -= {module_of(name + ".weight") for name in packed}
    return sorted(kept)


def fix_transformers_bnb_dense_checkpoint_linears():
    """Keep Linear layers a bitsandbytes checkpoint stores unquantized out of Linear4bit / Linear8bitLt.

    llm_int8_skip_modules can use names from before a transformers rename (`language_model.model.layers.0.mlp` is now
    `model.language_model.layers.0.mlp`) and miss them. Transformers 5 then loads a Linear4bit without quant_state, which
    cannot be merged into 4-bit; 4.x leaves the weight on the meta device and the load fails."""
    try:
        from transformers.quantizers import quantizer_bnb_4bit, quantizer_bnb_8bit
    except Exception:
        return
    # 5.x matches skip entries as regexes, 4.x compares plain names.
    as_pattern = (lambda name: re.escape(name) + "$") if _is_transformers_5() else str

    def keep_dense(quantizer_cls):
        method = getattr(quantizer_cls, "_process_model_before_weight_loading", None)
        # On the class: other patches wrap this method again and drop what is stored on the function.
        if (
            method is None
            or not hasattr(quantizer_cls, "get_modules_to_not_convert")
            or "_unsloth_dense_linears" in vars(quantizer_cls)
        ):
            return

        @functools.wraps(method)
        def _process_model_before_weight_loading(self, model, *args, **kwargs):
            added = []
            if getattr(self, "pre_quantized", False):
                try:
                    tensors = _fp8_checkpoint_tensor_dtypes(
                        kwargs.get("checkpoint_files"), getattr(model, "config", None)
                    )
                    added = [as_pattern(name) for name in _bnb_dense_linear_names(model, tensors)]
                except Exception:
                    added = []
            if not added:
                return method(self, model, *args, **kwargs)
            find = self.get_modules_to_not_convert
            # Not in the config: it is saved with the model, and its list fits the keys saving writes.
            self.get_modules_to_not_convert = lambda *a, **k: [*find(*a, **k), *added]
            try:
                return method(self, model, *args, **kwargs)
            finally:
                vars(self).pop("get_modules_to_not_convert", None)

        quantizer_cls._unsloth_dense_linears = True
        quantizer_cls._process_model_before_weight_loading = _process_model_before_weight_loading

    keep_dense(getattr(quantizer_bnb_4bit, "Bnb4BitHfQuantizer", None))
    keep_dense(getattr(quantizer_bnb_8bit, "Bnb8BitHfQuantizer", None))


_QUANTIZED_COMPANION_SUFFIXES = (
    "_packed",
    "_scale",
    "_shape",
    "_global_scale",
    "_zero_point",
    "_scale_inv",
)


def fix_transformers_quantizer_unquantized_converters():
    """Keep a model converter over a tensor the pre-quantized checkpoint stores unquantized.

    For packed formats the quantizer's rewritten copy only matches ``weight_packed`` / ``weight_scale``, so 16-bit
    tensors were left randomly initialized. Converters match first-wins, so the original is appended after."""
    try:
        from transformers.quantizers.base import HfQuantizer
        from transformers.core_model_loading import WeightConverter
    except Exception:
        return
    classes = [HfQuantizer]
    try:
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
        classes.append(CompressedTensorsHfQuantizer)
    except Exception:
        pass

    def sources_of(converter):
        patterns = getattr(converter, "_original_source_patterns", None) or getattr(
            converter, "source_patterns", ()
        )
        return [pattern.rstrip("$") for pattern in patterns if isinstance(pattern, str)]

    def captures_companions(converter):
        # transformers <= 5.20 searches source patterns unanchored: `.weight` would also take a quantized
        # tensor's `.weight_global_scale` / `.weight_zero_point` / ... and corrupt the restored pipeline.
        rename = getattr(converter, "rename_source_key", None)
        if rename is None:
            return False
        for source in sources_of(converter):
            for suffix in _QUANTIZED_COMPANION_SUFFIXES:
                try:
                    if rename((source + suffix).replace("*", "0"))[1] is not None:
                        return True
                except Exception:
                    return True
        return False

    def restorable(converter):
        if not captures_companions(converter):
            return converter
        return WeightConverter(
            source_patterns = [source + "$" for source in sources_of(converter)],
            target_patterns = list(
                getattr(converter, "_original_target_patterns", None) or converter.target_patterns
            ),
            operations = list(converter.operations),
        )

    for cls in classes:
        method = cls.__dict__.get("update_weight_conversions")
        if method is None or getattr(method, "_unsloth_keeps_unquantized", False):
            continue

        def make(method):
            @functools.wraps(method)
            def update_weight_conversions(self, weight_conversions, *args, **kwargs):
                # transformers 5.21+ passes the model; earlier builds did not.
                updated = method(self, weight_conversions, *args, **kwargs)
                try:
                    updated = list(updated)
                    kept = {id(converter) for converter in updated}
                    loaded = {
                        source
                        for converter in updated
                        if isinstance(converter, WeightConverter)
                        for source in sources_of(converter)
                    }
                    restored = [
                        restorable(converter)
                        for converter in weight_conversions
                        if isinstance(converter, WeightConverter)
                        and id(converter) not in kept
                        and not any(source in loaded for source in sources_of(converter))
                    ]
                except Exception:
                    return updated
                return updated + restored if restored else updated

            update_weight_conversions._unsloth_keeps_unquantized = True
            return update_weight_conversions

        cls.update_weight_conversions = make(method)
    _pass_unquantized_through_compressed_tensors_dequantize()


def _pass_unquantized_through_compressed_tensors_dequantize():
    # transformers 5.23 also feeds the plain `.weight` sources to the dequantize op, whose packed branch keeps only
    # `*weight_packed` keys: the shards vanish and the Concatenate after it fails. Plain sources without a packed or
    # scale companion pass through untouched, as its FP8 branch already does for weights that ship no scale.
    try:
        from transformers.integrations import compressed_tensors as ct_integration
    except Exception:
        return
    op_cls = getattr(ct_integration, "CompressedTensorsDequantize", None)
    convert = getattr(op_cls, "convert", None)
    if convert is None or getattr(convert, "_unsloth_passes_unquantized", False):
        return

    @functools.wraps(convert)
    def convert_keeping_unquantized(self, input_dict, *args, **kwargs):
        if (
            not isinstance(input_dict, dict)
            or "weight" in input_dict
            or "weight_scale" in input_dict
        ):
            return convert(self, input_dict, *args, **kwargs)
        plain, mixed = {}, []
        for key in input_dict:
            if not isinstance(key, str) or not key.endswith(".weight"):
                continue
            stem = key[: -len("weight")]
            if f"{stem}weight_packed" in input_dict:
                # One pattern collected both 16-bit and packed shards: the packed branch would drop the 16-bit ones.
                mixed.append(key)
            elif f"{stem}weight_scale" not in input_dict:
                plain[key] = input_dict[key]
        if mixed:
            raise ValueError(
                "Unsloth: this compressed-tensors checkpoint stores some tensors of one converter pattern "
                f"unquantized and others packed ({', '.join(sorted(mixed))}), which cannot be loaded together. "
                "Quantize all of them or none."
            )
        if not plain:
            return convert(self, input_dict, *args, **kwargs)
        dtype = _converter_target_dtype(args, kwargs)
        if dtype is not None:
            # As the rest of the load: a bf16 checkpoint tensor lands in the parameter's dtype.
            plain = {key: _cast_floating(value, dtype) for key, value in plain.items()}
        rest = {key: value for key, value in input_dict.items() if key not in plain}
        out = dict(convert(self, rest, *args, **kwargs) or {}) if rest else {}
        out.update(plain)
        return out

    convert_keeping_unquantized._unsloth_passes_unquantized = True
    op_cls.convert = convert_keeping_unquantized


def _converter_target_dtype(args, kwargs):
    """dtype of the parameter a conversion op fills (`full_layer_name` on `model`), else None."""
    model = kwargs.get("model")
    name = kwargs.get("full_layer_name")
    if name is None and len(args) > 2:
        name = args[2]
    if model is None or not isinstance(name, str):
        return None
    try:
        return model.get_parameter(name).dtype
    except Exception:
        return None


def _cast_floating(value, dtype):
    import torch

    if isinstance(value, (list, tuple)):
        return type(value)(_cast_floating(v, dtype) for v in value)
    if isinstance(value, torch.Tensor) and value.is_floating_point() and dtype.is_floating_point:
        return value.to(dtype)
    return value


def _cast_fp8_dequantize_to_model_dtype(op_cls):
    # transformers 5.4 dequantizes to the scale's fp32; cast to the replaced parameter's dtype.
    convert = getattr(op_cls, "convert", None)
    if convert is None or getattr(convert, "_unsloth_model_dtype", False):
        return

    def _target_dtype(model, name, layer):
        try:
            return model.get_parameter(name).dtype
        except Exception:
            pass
        # Fused-expert chains key output by source pattern and pass unscaled tensors through uncast.
        if not layer:
            return None
        try:
            target = model.get_parameter(layer).dtype
        except Exception:
            return None
        return target if target.itemsize >= 2 else None

    @functools.wraps(convert)
    def cast_convert(self, input_dict, *args, **kwargs):
        import torch

        out = convert(self, input_dict, *args, **kwargs)
        model = kwargs.get("model")
        if model is None or not isinstance(out, dict):
            return out
        layer = kwargs.get("full_layer_name")
        for name, value in out.items():
            tensors = value if isinstance(value, list) else [value]
            if not tensors or not all(
                isinstance(t, torch.Tensor) and t.is_floating_point() for t in tensors
            ):
                continue
            target = _target_dtype(model, name, layer)
            if target is None or not target.is_floating_point:
                continue
            if any(t.dtype != target for t in tensors):
                tensors = [t if t.dtype == target else t.to(target) for t in tensors]
                out[name] = tensors if isinstance(value, list) else tensors[0]
        return out

    cast_convert._unsloth_model_dtype = True
    op_cls.convert = cast_convert


def _fp8_pad_ragged_block(quantized, scales, block):
    """Zero-pad a block-FP8 weight with a ragged last block to its ceil scale grid, else None."""
    import torch

    try:
        rows, cols = quantized.shape[-2:]
        scale_rows, scale_cols = scales.shape[-2:]
        block_m, block_n = int(block[0]), int(block[1])
    except Exception:
        return None
    # Packed FP4 doubles its columns inside transformers; FP8 may arrive already cast, so exclude only packed.
    packed = (torch.int8, torch.uint8, getattr(torch, "float4_e2m1fn_x2", torch.int8))
    if quantized.dtype in packed or (rows % block_m == 0 and cols % block_n == 0):
        return None
    if -(-rows // block_m) != scale_rows or -(-cols // block_n) != scale_cols:
        return None
    padded = quantized.new_zeros(
        (*quantized.shape[:-2], scale_rows * block_m, scale_cols * block_n)
    )
    padded[..., :rows, :cols] = quantized
    return padded


def _pad_fp8_dequantize_ragged_blocks(op_cls):
    """16-bit loads of block-FP8 weights with a ragged last block (GLM-5.3 kv_a_proj_with_mqa: 576 rows) raise: pad, dequantize, slice."""
    if op_cls is None:
        return

    def _block(self):
        config = getattr(getattr(self, "hf_quantizer", None), "quantization_config", None)
        return getattr(config, "weight_block_size", None)

    original = getattr(op_cls, "_dequantize_one", None)
    if original is not None:
        # rows // scale_rows: raises on a ragged grid, or silently picks the wrong block when it divides (200 / 2).
        if getattr(original, "_unsloth_ragged_blocks", False):
            return

        @functools.wraps(original)
        def _dequantize_one(self, quantized, scales, *args, **kwargs):
            block = _block(self)
            padded = None if block is None else _fp8_pad_ragged_block(quantized, scales, block)
            if padded is None:
                return original(self, quantized, scales, *args, **kwargs)
            rows, cols = quantized.shape[-2:]
            out = original(self, padded, scales, *args, **kwargs)
            return out[..., :rows, :cols].contiguous()

        _dequantize_one._unsloth_ragged_blocks = True
        op_cls._dequantize_one = _dequantize_one
        return

    convert = getattr(op_cls, "convert", None)
    if convert is None or getattr(convert, "_unsloth_ragged_blocks", False):
        return

    @functools.wraps(convert)
    def ragged_convert(self, input_dict, *args, **kwargs):
        try:
            weight = input_dict["weight$"]
            scale = input_dict["weight_scale_inv"]
            quantized = weight[0] if isinstance(weight, list) else weight
            scales = scale[0] if isinstance(scale, list) else scale
            block = _block(self)
            padded = None if block is None else _fp8_pad_ragged_block(quantized, scales, block)
        except Exception:
            padded = None
        if padded is None:
            return convert(self, input_dict, *args, **kwargs)
        rows, cols = quantized.shape[-2:]
        input_dict = dict(input_dict)
        input_dict["weight$"] = [padded] if isinstance(weight, list) else padded
        out = convert(self, input_dict, *args, **kwargs)
        for name, value in out.items():
            tensor = value[0] if isinstance(value, list) and value else value
            if getattr(tensor, "shape", None) is not None and tuple(tensor.shape[-2:]) == tuple(
                padded.shape[-2:]
            ):
                tensor = tensor[..., :rows, :cols].contiguous()
                out[name] = [tensor] if isinstance(value, list) else tensor
        return out

    ragged_convert._unsloth_ragged_blocks = True
    op_cls.convert = ragged_convert


def fix_transformers_is_torch_fx_available():
    """Restore ``is_torch_fx_available`` (removed in 5.0) for 4.x-era remote code."""
    try:
        import transformers.utils as utils
        import transformers.utils.import_utils as import_utils
    except Exception:
        return
    if hasattr(import_utils, "is_torch_fx_available") and hasattr(utils, "is_torch_fx_available"):
        return
    is_torch_available = getattr(import_utils, "is_torch_available", None)
    if is_torch_available is None:
        return

    def is_torch_fx_available():
        return is_torch_available()

    is_torch_fx_available._unsloth_restored = True
    for module in (import_utils, utils):
        if not hasattr(module, "is_torch_fx_available"):
            module.is_torch_fx_available = is_torch_fx_available
    logger.info(
        "Unsloth: Restored transformers `is_torch_fx_available` for remote modeling code written against 4.x."
    )


def fix_torch_jit_script_removed():
    """Restore ``torch.jit.script`` (removed in torch 2.16) as a no-op decorator: transformers < 5.23 and remote modeling
    code apply it at import. Scripting a module still raises."""
    try:
        import torch
    except Exception:
        return
    if hasattr(torch.jit, "script"):
        return

    def script(obj, *args, **kwargs):
        if isinstance(obj, torch.nn.Module):
            raise AttributeError("module 'torch.jit' has no attribute 'script'")
        return obj

    script._unsloth_restored = True
    torch.jit.script = script
    logger.info(
        "Unsloth: Restored `torch.jit.script` as a decorator for modeling code that uses it at import."
    )


_no_own_ignore_keys = object()


def _validate_rope_accepting_ignore_keys(original):
    if original is None or getattr(original, "_unsloth_ignore_keys", False):
        return None
    try:
        parameters = inspect.signature(original).parameters
    except (TypeError, ValueError):
        return None
    if "ignore_keys" in parameters:
        return None
    # 5.0 was (self, ignore_keys = None): a lone positional arg is ignore_keys only if the validator takes none.
    takes_positional = any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in list(parameters.values())[1:]
    )

    @functools.wraps(original)
    def validate_rope(
        self,
        *args,
        ignore_keys = None,
        **kwargs,
    ):
        if len(args) == 1 and not kwargs and not takes_positional:
            if ignore_keys is None:
                ignore_keys = args[0]
            args = ()
        if not ignore_keys:
            return original(self, *args, **kwargs)
        # 5.4 moved ignore_keys onto this attribute; merge them in for this call only.
        own = self.__dict__.get("ignore_keys_at_rope_validation", _no_own_ignore_keys)
        try:
            merged = set(getattr(self, "ignore_keys_at_rope_validation", None) or ()) | set(
                ignore_keys
            )
            self.ignore_keys_at_rope_validation = merged
        except Exception:
            return original(self, *args, **kwargs)
        try:
            return original(self, *args, **kwargs)
        finally:
            if own is _no_own_ignore_keys:
                self.__dict__.pop("ignore_keys_at_rope_validation", None)
            else:
                self.ignore_keys_at_rope_validation = own

    validate_rope._unsloth_ignore_keys = True
    return validate_rope


def _patch_own_validate_rope(cls):
    wrapped = _validate_rope_accepting_ignore_keys(cls.__dict__.get("validate_rope"))
    if wrapped is not None:
        try:
            cls.validate_rope = wrapped
        except Exception:
            pass


def fix_transformers_validate_rope_ignore_keys():
    """Accept 5.0-era ``validate_rope(ignore_keys = ...)``, removed in 5.4 (TypeError on load).
    Configs like Phi3Config define their own validator: patch subclasses, hook later/remote ones."""
    try:
        from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin
    except Exception:
        return
    original = RotaryEmbeddingConfigMixin.__dict__.get("validate_rope")
    try:
        if original is None or "ignore_keys" in inspect.signature(original).parameters:
            return
    except (TypeError, ValueError):
        return
    _patch_own_validate_rope(RotaryEmbeddingConfigMixin)

    try:
        from transformers import PretrainedConfig as _BaseConfig
    except Exception:
        _BaseConfig = None
    if _BaseConfig is not None:
        pending = [_BaseConfig]
        seen = set()
        while pending:
            cls = pending.pop()
            if id(cls) in seen:
                continue
            seen.add(id(cls))
            _patch_own_validate_rope(cls)
            try:
                pending.extend(cls.__subclasses__())
            except Exception:
                pass
        hook = _BaseConfig.__dict__.get("__init_subclass__")
        if not getattr(getattr(hook, "__func__", hook), "_unsloth_ignore_keys_hook", False):
            previous = hook.__func__ if isinstance(hook, classmethod) else None

            def __init_subclass__(cls, **kwargs):
                if previous is not None:
                    previous(cls, **kwargs)
                else:
                    super(_BaseConfig, cls).__init_subclass__(**kwargs)
                _patch_own_validate_rope(cls)

            __init_subclass__._unsloth_ignore_keys_hook = True
            if previous is not None:
                __init_subclass__.__wrapped__ = previous
            _BaseConfig.__init_subclass__ = classmethod(__init_subclass__)
    logger.info(
        "Unsloth: Patched transformers `validate_rope` to accept the 5.0 `ignore_keys` argument."
    )


_PLAIN_ROPE_KEYS = frozenset({"rope_type", "type", "rope_theta", "partial_rotary_factor"})
_ATTRIBUTE_ROPE_KEYS = ("rope_theta", "partial_rotary_factor")
_NO_ROPE_ATTRIBUTE = object()


def fix_transformers_remote_rope_scaling_none():
    """For remote-code configs only, read plain RoPE back as ``rope_scaling = None`` as 4.x did.

    transformers 5 aliases ``rope_scaling`` to ``rope_parameters``, which is never None, so hub code
    guarded by ``if config.rope_scaling is not None`` indexes missing keys (``KeyError: 'factor'``).
    Only configs whose ``__init__`` takes ``rope_scaling`` and not ``rope_parameters``; native and
    5.x-authored configs are untouched; a real scaling dict only loses the base and partial rotary
    factor it duplicates from the config's own attributes."""
    try:
        from transformers.configuration_utils import PretrainedConfig
    except Exception:
        return
    prop = PretrainedConfig.__dict__.get("rope_scaling")
    if not isinstance(prop, property) or prop.fget is None:
        return
    if getattr(prop.fget, "_unsloth_remote_plain_rope_none", False):
        return
    original_get = prop.fget

    legacy = {}

    def _written_for_4x(cls):
        # A 4.x-era config takes rope_scaling in __init__; a 5.x one takes rope_parameters.
        if cls not in legacy:
            try:
                parameters = inspect.signature(cls.__init__).parameters
                legacy[cls] = "rope_scaling" in parameters and "rope_parameters" not in parameters
            except (TypeError, ValueError):
                legacy[cls] = False
        return legacy[cls]

    @functools.wraps(original_get)
    def rope_scaling(self):
        value = original_get(self)
        if not (
            isinstance(value, dict)
            and "transformers_modules" in (type(self).__module__ or "")
            and _written_for_4x(type(self))
        ):
            return value
        if (
            value.get("rope_type", value.get("type", "default")) == "default"
            and set(value) <= _PLAIN_ROPE_KEYS
        ):
            return None
        # Copies in a real scaling dict fail 4.x validators expecting exact keys (InternLM2).
        moved = [
            key
            for key in _ATTRIBUTE_ROPE_KEYS
            if key in value and self.__dict__.get(key, _NO_ROPE_ATTRIBUTE) == value[key]
        ]
        if not moved:
            return value
        return {key: item for key, item in value.items() if key not in moved}

    rope_scaling._unsloth_remote_plain_rope_none = True
    PretrainedConfig.rope_scaling = property(rope_scaling, prop.fset, prop.fdel, prop.__doc__)


def fix_transformers_rope_scaling_drops_theta():
    """Stop a replaced ``rope_scaling`` silently unscaling RoPE (issue #2405).

    transformers 5 moved ``rope_theta`` into ``config.rope_parameters`` and kept
    ``rope_scaling`` as an alias that REPLACES that whole dict, so assigning a
    normalized scaling dict takes the base with it and
    ``_compute_linear_scaling_rope_parameters`` raises ``TypeError: unsupported operand
    type(s) for ** or pow(): 'NoneType' and 'Tensor'``. That assignment is what
    ``models/llama.py``'s ``_compute_config_rope_inv_freq`` retry does, and unsloth
    catches the raise and falls back to UNSCALED RoPE, which is #2405's gibberish past
    the original context.

    Measured here, one venv per transformers minor on torch 2.11.0:
    ``tests/utils/test_rope_scaling_drift.py`` fails on 5.0.0 through 5.3.0 and passes
    on 4.57.6, where ``rope_theta`` is an attribute the assignment cannot touch. From
    5.4.0 a config refuses a non-dict ``rope_parameters``, so the object route is
    unreachable, but any dict assignment still drops the base and ``save_pretrained``
    raises ``KeyError: Missing required keys ... {'rope_theta'}`` instead. The probe
    therefore fires on every 5.x.

    The alias setter is the only site where the outgoing and incoming parameters are
    both visible. Nothing is normalized or rejected on the way in; the wrapper only puts
    the base back where it would otherwise be gone. Assignments to ``rope_parameters``
    itself need no cover: a caller writing that field writes what transformers reads.
    """
    owner = _rope_scaling_property_owner()
    if owner is not None and _rope_scaling_setter_is_patched(owner):
        return
    # Reload leaves the old owner inherited; a blind probe must not veto; no-op when unneeded.
    probe_can_see_owner = owner is None or _rope_probe_inherits(owner)
    if probe_can_see_owner and not _transformers_rope_scaling_assignment_drops_theta():
        return
    if owner is None:
        logger.info("Unsloth: Skipping the rope_scaling base-frequency fix (no alias property)")
        return

    prop = owner.__dict__["rope_scaling"]
    # Unwrap first so a reload is re-patched, not double-wrapped.
    original = getattr(prop.fset, "__wrapped__", prop.fset)

    @functools.wraps(original)
    def rope_scaling(self, value):
        # Guard the reads but not the assignment: swallowing that would change behaviour silently.
        try:
            carried = _rope_theta_snapshot(self)
        except Exception:
            carried = None
        try:
            unnamed = _rope_labels_naming_no_base(self, value)
        except Exception:
            unnamed = None
        result = original(self, value)
        try:
            _carry_rope_theta_across_assignment(self, carried, unnamed)
        except Exception:
            pass
        return result

    # Set explicitly: the unwrap above and tests read __wrapped__.
    rope_scaling.__wrapped__ = original
    # The mark travels ON the setter, so a reload that drops it is re-patched.
    setattr(rope_scaling, _ROPE_SCALING_PATCH_FLAG, True)

    try:
        setattr(owner, "rope_scaling", property(prop.fget, rope_scaling, prop.fdel, prop.__doc__))
        logger.info(
            "Unsloth: Patching transformers `rope_scaling` so replacing it keeps the "
            "RoPE base frequency (unsloth #2405)"
        )
    except Exception as e:
        logger.info(f"Unsloth: Failed patching rope_scaling ({e})")


# Token ids 4.x `PretrainedConfig.__init__` set (None) on every config; 5 dropped them from the base.
_LEGACY_CONFIG_TOKEN_ATTRIBUTES = (
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "sep_token_id",
    "decoder_start_token_id",
)
_REMOTE_CODE_LEGACY_FLAG = "_unsloth_remote_code_legacy_defaults"


def _legacy_config_attributes_missing_from_base():
    """Legacy token attributes the base config lacks, measured on an instance (empty on 4.x)."""
    try:
        from transformers import PretrainedConfig
        base = PretrainedConfig()
    except Exception:
        return ()
    missing = []
    for name in _LEGACY_CONFIG_TOKEN_ATTRIBUTES:
        try:
            getattr(base, name)
        except AttributeError:
            missing.append(name)
        except Exception:
            pass
    return tuple(missing)


def _compute_legacy_default_rope_parameters(
    config = None,
    device = None,
    seq_len = None,
    **kwargs,
):
    """transformers 4.x `_compute_default_rope_parameters` (5 dropped "default")."""
    import torch

    base = getattr(config, "rope_theta", None)
    if base is None:
        parameters = getattr(config, "rope_parameters", None)
        if isinstance(parameters, dict):
            base = parameters.get("rope_theta")
    if base is None:
        base = 10000.0
    partial_rotary_factor = getattr(config, "partial_rotary_factor", None) or 1.0
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, dim, 2, dtype = torch.int64).to(device = device, dtype = torch.float) / dim)
    )
    return inv_freq, 1.0


class _RopeInitFunctionsWithDefault(dict):
    """Live view of `ROPE_INIT_FUNCTIONS` plus "default"; never add it to the real dict, whose spread in `_init_weights` would override every native default."""

    def __init__(self, live):
        super().__init__()
        self._live = live

    def __getitem__(self, key):
        try:
            return self._live[key]
        except KeyError:
            if key == "default":
                return _compute_legacy_default_rope_parameters
            raise

    def get(
        self,
        key,
        default = None,
    ):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return key == "default" or key in self._live

    def __setitem__(self, key, value):
        self._live[key] = value

    def __iter__(self):
        return iter(self._live)

    def __len__(self):
        return len(self._live)

    def keys(self):
        return self._live.keys()

    def items(self):
        return self._live.items()

    def values(self):
        return self._live.values()


# 4.x mask-builder keywords 5 renamed or dropped: (old, new), new None if dropped.
_MASKING_LEGACY_KEYWORDS = (("input_embeds", "inputs_embeds"), ("cache_position", None))


def _masking_legacy_keyword_changes():
    """Changed entries, read off `_preprocess_mask_arguments` since public builders may already be wrapped (unsloth_zoo)."""
    try:
        from transformers import masking_utils
        parameters = inspect.signature(masking_utils._preprocess_mask_arguments).parameters
    except Exception:
        return ()
    return tuple(
        (old, new)
        for old, new in _MASKING_LEGACY_KEYWORDS
        if old not in parameters and (new is None or new in parameters)
    )


def _accept_legacy_mask_keywords(function, changes):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        for old, new in changes:
            if old not in kwargs:
                continue
            value = kwargs.pop(old)
            if new is not None and new not in kwargs:
                kwargs[new] = value
        return function(*args, **kwargs)

    wrapper._unsloth_legacy_mask_keywords = True
    return wrapper


def _patch_remote_code_module(
    module,
    missing_attributes,
    restore_default_rope,
    mask_keyword_changes = (),
):
    """Class attributes so checkpoint values win and config.json is unchanged; no module flag, since transformers re-executes changed remote files in the same module."""
    if module is None:
        return
    namespace = getattr(module, "__dict__", {})
    module_name = getattr(module, "__name__", None)
    if restore_default_rope:
        rope = namespace.get("ROPE_INIT_FUNCTIONS")
        if (
            isinstance(rope, dict)
            and not isinstance(rope, _RopeInitFunctionsWithDefault)
            and "default" not in rope
        ):
            module.ROPE_INIT_FUNCTIONS = _RopeInitFunctionsWithDefault(rope)
    if mask_keyword_changes:
        from transformers import masking_utils
        for name, value in list(namespace.items()):
            if (
                callable(value)
                and name.startswith("create_")
                and not getattr(value, "_unsloth_legacy_mask_keywords", False)
                and (
                    value is getattr(masking_utils, name, None)
                    or getattr(value, "__module__", None) == masking_utils.__name__
                )
            ):
                setattr(module, name, _accept_legacy_mask_keywords(value, mask_keyword_changes))
    config_base = module_base = None
    if missing_attributes:
        from transformers import PretrainedConfig as config_base
    if restore_default_rope:
        from torch.nn import Module as module_base
    for value in list(namespace.values()):
        if not isinstance(value, type) or value.__module__ != module_name:
            continue
        if config_base is not None and issubclass(value, config_base):
            for name in missing_attributes:
                if not any(name in klass.__dict__ for klass in value.__mro__):
                    setattr(value, name, None)
        # 5's `_init_weights` calls the module's `compute_default_rope_parameters`; 4.x classes lack it.
        elif (
            module_base is not None
            and issubclass(value, module_base)
            and "RotaryEmbedding" in value.__name__
            and not hasattr(value, "compute_default_rope_parameters")
        ):
            value.compute_default_rope_parameters = staticmethod(
                _compute_legacy_default_rope_parameters
            )


def _patch_remote_code_package(
    module_name,
    missing_attributes,
    restore_default_rope,
    mask_keyword_changes = (),
):
    if not module_name.startswith("transformers_modules."):
        return
    package = module_name.rpartition(".")[0]
    for name, module in list(sys.modules.items()):
        if name == package or name.startswith(package + "."):
            _patch_remote_code_module(
                module, missing_attributes, restore_default_rope, mask_keyword_changes
            )


def fix_transformers5_remote_code_legacy_defaults():
    """Let 4.x remote code (Trinity-Large `modeling_afmoe.py`) build on 5; hooks `get_class_in_module` so native models are untouched."""
    try:
        import transformers.dynamic_module_utils as dynamic_module_utils
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except Exception as e:
        logger.info(f"Unsloth: Skipping remote-code legacy defaults ({e})")
        return
    missing_attributes = _legacy_config_attributes_missing_from_base()
    restore_default_rope = "default" not in ROPE_INIT_FUNCTIONS
    mask_keyword_changes = _masking_legacy_keyword_changes()
    if not (missing_attributes or restore_default_rope or mask_keyword_changes):
        return
    original = getattr(dynamic_module_utils, "get_class_in_module", None)
    if original is None or getattr(original, _REMOTE_CODE_LEGACY_FLAG, False):
        return

    @functools.wraps(original)
    def get_class_in_module(*args, **kwargs):
        cls = original(*args, **kwargs)
        try:
            _patch_remote_code_package(
                getattr(cls, "__module__", "") or "",
                missing_attributes,
                restore_default_rope,
                mask_keyword_changes,
            )
        except Exception as e:
            logger.info(f"Unsloth: remote-code legacy defaults skipped ({e})")
        return cls

    setattr(get_class_in_module, _REMOTE_CODE_LEGACY_FLAG, True)
    dynamic_module_utils.get_class_in_module = get_class_in_module
    for name, module in list(sys.modules.items()):
        if name.startswith("transformers_modules."):
            try:
                _patch_remote_code_module(
                    module, missing_attributes, restore_default_rope, mask_keyword_changes
                )
            except Exception:
                pass


_CONFIG_ONLY_REMOTE_CODE_FLAG = "_unsloth_config_only_remote_code"
_CONFIG_ONLY_REMOTE_CODE_WARNED = set()


def _remote_config_breaks_native_model(config):
    """True for a config-only remote repo (MiniMax-M3) whose config leaves a native sub-config a bare `PretrainedConfig`."""
    config_class = type(config)
    if not (getattr(config_class, "__module__", "") or "").startswith("transformers_modules"):
        return False
    auto_map = getattr(config, "auto_map", None)
    if not isinstance(auto_map, dict) or "AutoConfig" not in auto_map:
        return False
    if any(str(key).startswith("AutoModel") for key in auto_map):
        return False
    from transformers import PretrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type = getattr(config, "model_type", None)
    if not model_type or model_type not in CONFIG_MAPPING:
        return False
    native_class = CONFIG_MAPPING[model_type]
    if issubclass(config_class, native_class):
        return False
    for key in getattr(native_class, "sub_configs", None) or {}:
        try:
            sub_config = getattr(config, key, None)
        except Exception:
            continue
        if sub_config is not None and type(sub_config) is PretrainedConfig:
            return True
    return False


def fix_transformers_config_only_remote_code():
    """Return the native config when `_remote_config_breaks_native_model`, so every caller (device-map planner too) sees it."""
    try:
        from transformers import AutoConfig
    except Exception as e:
        logger.info(f"Unsloth: Skipping config-only remote code fix ({e})")
        return
    original = AutoConfig.__dict__.get("from_pretrained")
    original_func = getattr(original, "__func__", None)
    if original_func is None or getattr(original_func, _CONFIG_ONLY_REMOTE_CODE_FLAG, False):
        return

    @functools.wraps(original_func)
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        result = original_func(cls, pretrained_model_name_or_path, *args, **kwargs)
        if not kwargs.get("trust_remote_code"):
            return result
        config = result[0] if isinstance(result, tuple) else result
        try:
            breaks = _remote_config_breaks_native_model(config)
        except Exception:
            breaks = False
        if not breaks:
            return result
        try:
            native = original_func(
                cls, pretrained_model_name_or_path, *args, **{**kwargs, "trust_remote_code": False}
            )
        except Exception as e:
            logger.info(f"Unsloth: Native config reload failed, keeping the remote one ({e})")
            return result
        model_type = getattr(config, "model_type", None)
        if model_type not in _CONFIG_ONLY_REMOTE_CODE_WARNED:
            _CONFIG_ONLY_REMOTE_CODE_WARNED.add(model_type)
            native_config = native[0] if isinstance(native, tuple) else native
            print(
                f"Unsloth: `{pretrained_model_name_or_path}` ships only a config class for "
                f"`{model_type}`, and transformers builds its own model for it. Using "
                f"transformers' `{type(native_config).__name__}`, since the repo's config "
                f"leaves sub-configs that model reads unparsed."
            )
        return native

    setattr(from_pretrained, _CONFIG_ONLY_REMOTE_CODE_FLAG, True)
    try:
        AutoConfig.from_pretrained = classmethod(from_pretrained)
    except Exception as e:
        logger.info(f"Unsloth: Failed patching AutoConfig.from_pretrained ({e})")


# ValueError: 'aimv2' is already used by a Transformers config, pick another name.
def fix_vllm_aimv2_issue():
    spec = importlib.util.find_spec("vllm")
    if spec is None:
        return
    # A findable spec with unreadable dist metadata (broken/partial vllm install) must not crash `import unsloth`.
    try:
        vllm_version = importlib_version("vllm")
    except Exception as e:
        logger.info(f"Unsloth: Skipping vLLM aimv2 fix -- vLLM version unreadable ({e})")
        return
    if Version(vllm_version) < Version("0.10.1"):
        vllm_location = spec.origin
        if vllm_location is None:
            vllm_location = spec.submodule_search_locations[0]
        else:
            vllm_location = os.path.split(vllm_location)[0]
        ovis_config = Path(vllm_location) / "transformers_utils" / "configs" / "ovis.py"
        try:
            if ovis_config.exists():
                with open(ovis_config, "r+", encoding = "utf-8") as f:
                    text = f.read()
                    # See https://github.com/vllm-project/vllm-ascend/issues/2046
                    if 'AutoConfig.register("aimv2", AIMv2Config)' in text:
                        text = text.replace(
                            'AutoConfig.register("aimv2", AIMv2Config)',
                            "",
                        )
                        text = text.replace(
                            """backbone_config.pop('model_type')
                backbone_config = AutoConfig.for_model(model_type,
                                                       **backbone_config)""",
                            """if model_type != "aimv2":
                    backbone_config.pop('model_type')
                    backbone_config = AutoConfig.for_model(model_type, **backbone_config)
                else:
                    backbone_config = AIMv2Config(**backbone_config)""",
                        )
                        f.seek(0)
                        f.write(text)
                        f.truncate()
                        logger.info(
                            "Unsloth: Patching vLLM to fix `'aimv2' is already used by a Transformers config, pick another name.`"
                        )
        except Exception as e:
            logger.info(f"Unsloth: Failed patching vLLM with error = {str(e)}")


# vLLM >= 0.22 removed vllm.transformers_utils.tokenizer, which older unsloth_zoo imports;
# a stub finder appended after the real ones fills in only when missing.
_VLLM_LORA_TOKENIZER_MODULE = "vllm.transformers_utils.tokenizer"
_VLLM_TOKENIZER_STUB_SENTINEL = "__unsloth_vllm_tokenizer_stub__"


def _unsloth_return_no_lora_tokenizer(*args, **kwargs):
    # None -> vLLM uses the base tokenizer for LoRA (matches unsloth_zoo).
    return None


class _VllmLoraTokenizerStubLoader(importlib.abc.Loader):
    __slots__ = ("module_name",)

    def __init__(self, module_name):
        self.module_name = module_name

    def create_module(self, spec):
        import types

        module = types.ModuleType(self.module_name)
        module.__file__ = f"<unsloth stub: {self.module_name}>"
        module.__package__ = self.module_name.rpartition(".")[0]
        setattr(module, _VLLM_TOKENIZER_STUB_SENTINEL, True)
        module.get_lora_tokenizer = _unsloth_return_no_lora_tokenizer
        module.get_lora_tokenizer_async = _unsloth_return_no_lora_tokenizer
        return module

    def exec_module(self, module):
        return None


class _VllmLoraTokenizerStubFinder(importlib.abc.MetaPathFinder):
    __slots__ = (_VLLM_TOKENIZER_STUB_SENTINEL,)

    def __init__(self):
        setattr(self, _VLLM_TOKENIZER_STUB_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname != _VLLM_LORA_TOKENIZER_MODULE:
            return None
        return importlib.machinery.ModuleSpec(
            name = fullname,
            loader = _VllmLoraTokenizerStubLoader(fullname),
            is_package = False,
        )


def fix_vllm_lora_tokenizer_module():
    if importlib.util.find_spec("vllm") is None:
        return
    for finder in sys.meta_path:
        if getattr(finder, _VLLM_TOKENIZER_STUB_SENTINEL, False):
            return
    # Appended, not inserted at 0, so a real module on older vLLM always wins.
    sys.meta_path.append(_VllmLoraTokenizerStubFinder())
    logger.info(
        "Unsloth: Installed `vllm.transformers_utils.tokenizer` compatibility "
        "stub for newer vLLM versions"
    )


# TRL >= 1.11 imports vllm.distributed.weight_transfer.nccl_engine at module scope whenever vLLM is importable, but
# vLLM added it in 0.16, so `from trl import GRPOTrainer` fails on vLLM 0.11.2 - 0.15.x. Only TRL's vLLM server
# client (vllm_mode="server") uses it; fast_inference does not. A finder appended after the real ones serves
# placeholders that raise on use, only when the real modules are missing.
_VLLM_WEIGHT_TRANSFER_MODULES = (
    "vllm.distributed.weight_transfer",
    "vllm.distributed.weight_transfer.nccl_engine",
)
_VLLM_WEIGHT_TRANSFER_STUB_SENTINEL = "__unsloth_vllm_weight_transfer_stub__"
_VLLM_WEIGHT_TRANSFER_MESSAGE = (
    "Unsloth: TRL's vLLM server weight transfer needs vLLM >= 0.16, but this vLLM has no "
    "`vllm.distributed.weight_transfer`. Upgrade vLLM, or use fast_inference = True (colocated vLLM)."
)


class _VllmWeightTransferUnavailableMeta(type):
    def __getattr__(cls, name):
        # TRL calls static methods on the class (trainer_init, trainer_send_weights): fail at the call.
        if name.startswith("__"):
            raise AttributeError(name)

        def _unavailable(*args, **kwargs):
            raise ImportError(_VLLM_WEIGHT_TRANSFER_MESSAGE)

        return _unavailable


class _VllmWeightTransferUnavailable(metaclass = _VllmWeightTransferUnavailableMeta):
    def __init__(self, *args, **kwargs):
        raise ImportError(_VLLM_WEIGHT_TRANSFER_MESSAGE)


class _VllmWeightTransferStubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        import types

        module = types.ModuleType(spec.name)
        module.__file__ = f"<unsloth stub: {spec.name}>"
        setattr(module, _VLLM_WEIGHT_TRANSFER_STUB_SENTINEL, True)
        if spec.name == _VLLM_WEIGHT_TRANSFER_MODULES[0]:
            module.__path__ = []
            module.__package__ = spec.name
        else:
            module.__package__ = spec.name.rpartition(".")[0]
            for name in ("NCCLTrainerSendWeightsArgs", "NCCLWeightTransferEngine"):
                setattr(module, name, type(name, (_VllmWeightTransferUnavailable,), {}))
        return module

    def exec_module(self, module):
        return None


class _VllmWeightTransferStubFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        setattr(self, _VLLM_WEIGHT_TRANSFER_STUB_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname not in _VLLM_WEIGHT_TRANSFER_MODULES:
            return None
        return importlib.machinery.ModuleSpec(
            name = fullname,
            loader = _VllmWeightTransferStubLoader(),
            is_package = fullname == _VLLM_WEIGHT_TRANSFER_MODULES[0],
        )


def fix_vllm_weight_transfer_module():
    if importlib.util.find_spec("vllm") is None:
        return
    for finder in sys.meta_path:
        if getattr(finder, _VLLM_WEIGHT_TRANSFER_STUB_SENTINEL, False):
            return
    # Appended, not inserted at 0, so the real module on vLLM >= 0.16 always wins.
    sys.meta_path.append(_VllmWeightTransferStubFinder())


def fix_vllm_guided_decoding_params():
    def _maybe_raise_vllm_transformers_mismatch(error):
        error_text = str(error)
        if "ALLOWED_LAYER_TYPES" in error_text or "transformers.configuration_utils" in error_text:
            try:
                vllm_version = importlib_version("vllm")
            except Exception:
                vllm_version = "unknown"
            raise RuntimeError(
                "Unsloth: vLLM with version "
                f"{vllm_version} does not yet support transformers>=5.0.0. "
                "Please downgrade to transformers==4.57.3 via "
                'pip install --force-reinstall "transformers==4.57.3". '
                f"Original error: {error}"
            ) from error

    if importlib.util.find_spec("vllm") is None:
        return
    # GuidedDecodingParams was renamed to StructuredOutputsParams in vLLM (vllm#22772); trl still wants the old name.
    try:
        import vllm
    except (ImportError, OSError) as e:
        _maybe_raise_vllm_transformers_mismatch(e)
        if disable_broken_vllm(e):
            return
        raise

    try:
        from vllm.sampling_params import GuidedDecodingParams
    except (ImportError, OSError) as e:
        _maybe_raise_vllm_transformers_mismatch(e)
        if disable_broken_vllm(e):
            return
        if not hasattr(vllm, "sampling_params") or not hasattr(
            vllm.sampling_params, "StructuredOutputsParams"
        ):
            raise
        vllm.sampling_params.GuidedDecodingParams = vllm.sampling_params.StructuredOutputsParams


def fix_trl_vllm_ascend():
    if importlib.util.find_spec("trl") is None:
        return
    try:
        import trl.import_utils as tiu
    except Exception:
        return
    _coerce_trl_available_checks(tiu)


def _coerce_trl_available_checks(tiu):
    # TRL caches transformers' (bool, version) tuple, which is always truthy; coerce to bool.
    for attr in list(vars(tiu)):
        if not (attr.startswith("_") and attr.endswith("_available")):
            continue
        cached = getattr(tiu, attr)
        if isinstance(cached, tuple):
            setattr(tiu, attr, bool(cached and cached[0]))
    # TRL 0.27-0.28 call this helper per check; transformers >= 5.3 returns (exists, None) there.
    helper = getattr(tiu, "_is_package_available", None)
    if helper is None or getattr(helper, "_unsloth_bool", False):
        return
    try:
        if not isinstance(helper("_unsloth_absent_package_probe"), tuple):
            return
    except Exception:
        return

    @functools.wraps(helper)
    def _is_package_available(
        pkg_name,
        return_version = False,
        *args,
        **kwargs,
    ):
        result = helper(pkg_name, return_version, *args, **kwargs)
        if not return_version and isinstance(result, tuple):
            return bool(result and result[0])
        return result

    _is_package_available._unsloth_bool = True
    tiu._is_package_available = _is_package_available


def ignore_logger_messages():
    try:
        from huggingface_hub._login import logger as huggingface_hub_logger
        huggingface_hub_logger.addFilter(HideLoggingMessage("`HF_TOKEN`"))
        del huggingface_hub_logger
    except:
        pass


# huggingface_hub routes to Xet if hf_xet metadata exists, even if it cannot import.
# HF_HUB_DISABLE_XET is frozen at import, so this runs in the first block of _gpu_init.py.
_CPU_FAMILY_BY_MACHINE = {
    "amd64": "x86_64",
    "x86_64": "x86_64",
    "x64": "x86_64",
    "arm64": "arm64",
    "aarch64": "arm64",
    "i386": "x86",
    "i686": "x86",
    "x86": "x86",
    "armv7l": "armv7l",
    "ppc64le": "ppc64le",
    "s390x": "s390x",
}
# Windows tags name the cpu outright; every other OS carries it as the tag's last token.
_WINDOWS_PLATFORM_TAG_CPU = {
    "win_amd64": "x86_64",
    "win_arm64": "arm64",
    "win32": "x86",
}
_MULTI_ARCH_PLATFORM_TAG_PREFIXES = ("macosx_", "manylinux", "musllinux", "linux_")
# A family absent here reads as cannot tell, never a mismatch.
_ELF_MACHINE_CPU = {
    0x03: "x86",
    0x15: "ppc64le",
    0x16: "s390x",
    0x28: "armv7l",
    0x3E: "x86_64",
    0xB7: "arm64",
}
_PE_MACHINE_CPU = {0x014C: "x86", 0x01C4: "armv7l", 0x8664: "x86_64", 0xAA64: "arm64"}
# Mirrors huggingface_hub ENV_VARS_TRUE_VALUES (after .upper()).
_HF_HUB_ENV_TRUE_VALUES = ("1", "ON", "TRUE", "YES")
_MACHO_CPU_TYPE_CPU = {7: "x86", 12: "armv7l", 0x01000007: "x86_64", 0x0100000C: "arm64"}


def _host_cpu_family():
    """CPU family of THIS interpreter, or None when it cannot be told.

    sysconfig first: it reports what the interpreter was BUILT for, which is what a wheel tag must
    match. platform.machine() is WRONG on Windows, where CPython asks WMI for the PHYSICAL cpu, so
    an emulated x86-64 process on Windows on ARM answers "ARM64" while being win-amd64. It stays
    only as the fallback for platforms sysconfig cannot name a cpu for, chiefly macOS universal2.
    """
    import platform
    import sysconfig

    try:
        host_platform = sysconfig.get_platform().strip().lower()
    except Exception:
        host_platform = ""
    if host_platform:
        family = _WINDOWS_PLATFORM_TAG_CPU.get(host_platform.replace("-", "_"))
        if family is None:
            # linux-x86_64, macosx-11.0-arm64: cpu is the last token.
            family = _CPU_FAMILY_BY_MACHINE.get(host_platform.rsplit("-", 1)[-1])
        if family is not None:
            return family
    try:
        return _CPU_FAMILY_BY_MACHINE.get(platform.machine().strip().lower())
    except Exception:
        return None


def _cpu_family_from_compiled_object(path):
    """CPU family an ELF / PE / Mach-O file targets, read from its header, or None."""
    import struct

    try:
        with open(path, "rb") as binary:
            head = binary.read(4096)
    except Exception:
        return None
    try:
        if head[:4] == b"\x7fELF":
            endian = "<" if head[5] == 1 else ">"
            return _ELF_MACHINE_CPU.get(struct.unpack_from(endian + "H", head, 18)[0])
        if head[:2] == b"MZ":
            pe_offset = struct.unpack_from("<I", head, 0x3C)[0]
            if head[pe_offset : pe_offset + 4] != b"PE\0\0":
                return None
            return _PE_MACHINE_CPU.get(struct.unpack_from("<H", head, pe_offset + 4)[0])
        magic = struct.unpack_from("<I", head, 0)[0]
        if magic in (0xFEEDFACE, 0xFEEDFACF):  # little endian Mach-O, 32 and 64 bit
            return _MACHO_CPU_TYPE_CPU.get(struct.unpack_from("<i", head, 4)[0] & 0xFFFFFFFF)
        if magic in (0xCEFAEDFE, 0xCFFAEDFE):  # byte swapped
            return _MACHO_CPU_TYPE_CPU.get(struct.unpack_from(">i", head, 4)[0] & 0xFFFFFFFF)
    except Exception:
        return None
    return None  # Mach-O universal binaries carry several cpus: unreadable on purpose.


def _hf_xet_extension_cpu_families(spec):
    """CPU families of hf_xet's compiled extensions, or () when unreadable. The fallback when the
    WHEEL metadata is gone: the .pyd/.so still says what it was built for."""
    families = set()
    for location in list(getattr(spec, "submodule_search_locations", None) or []):
        try:
            names = os.listdir(location)
        except Exception:
            continue
        for name in names:
            if not name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
                continue
            family = _cpu_family_from_compiled_object(os.path.join(location, name))
            if family is None:
                return ()
            families.add(family)
    return tuple(sorted(families))


def _cpu_family_from_platform_tag(platform_tag):
    """CPU family a wheel platform tag targets, or None when it cannot be told: a tag we cannot
    read (`any`, macOS universal2) must never be reported as a mismatch."""
    platform_tag = platform_tag.strip().lower()
    if platform_tag in _WINDOWS_PLATFORM_TAG_CPU:
        return _WINDOWS_PLATFORM_TAG_CPU[platform_tag]
    if not platform_tag.startswith(_MULTI_ARCH_PLATFORM_TAG_PREFIXES):
        return None
    for machine, family in _CPU_FAMILY_BY_MACHINE.items():
        if platform_tag.endswith("_" + machine):
            return family
    return None


def _hf_xet_distribution_is_installed():
    """True when importlib.metadata sees an hf_xet distribution, the only question
    huggingface_hub's is_xet_available() asks before routing a download to Xet."""
    try:
        importlib_version("hf_xet")
    except Exception:
        return False
    return True


def _hf_xet_wheel_platform_tags():
    """Platform components of the installed hf_xet's WHEEL tags, or () when unreadable."""
    try:
        wheel_metadata = importlib_distribution("hf_xet").read_text("WHEEL")
    except Exception:
        return ()
    if not wheel_metadata:
        return ()
    platform_tags = []
    for line in wheel_metadata.splitlines():
        if not line.lower().startswith("tag:"):
            continue
        tag = line.split(":", 1)[1].strip()
        parts = tag.rsplit("-", 1)
        if len(parts) != 2 or not parts[1]:
            continue
        # compressed tag sets join platforms with a dot
        platform_tags.extend(parts[1].split("."))
    return tuple(platform_tags)


def _hf_xet_architecture_mismatch(spec = None):
    """True if hf_xet targets a CPU family this interpreter is not, False if it matches, None when
    either side cannot be read. Metadata and file headers only: nothing is imported here."""
    host_family = _host_cpu_family()
    if host_family is None:
        return None
    wheel_families = set()
    for platform_tag in _hf_xet_wheel_platform_tags():
        family = _cpu_family_from_platform_tag(platform_tag)
        if family is None:
            return None  # one unreadable tag makes the whole verdict unsafe
        wheel_families.add(family)
    if not wheel_families:
        # No readable WHEEL metadata. The extension's own header is the better source anyway.
        wheel_families = set(_hf_xet_extension_cpu_families(spec))
    if not wheel_families:
        return None
    return host_family not in wheel_families


def _hf_xet_extension_is_missing(spec):
    """True only when hf_xet's package directory holds no compiled extension at all."""
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    if not locations:
        return False
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    for location in locations:
        try:
            names = os.listdir(location)
        except Exception:
            return False
        if any(name.endswith(suffixes) for name in names):
            return False
    return True


def _disable_xet_on_already_imported_huggingface_hub():
    """Turn Xet off in an ALREADY imported huggingface_hub, returning the bindings changed.

    The variable alone is not enough: >= 0.34 freezes it into `constants.HF_HUB_DISABLE_XET` at
    import time. Readers go through the module attribute, never a local copy, so rebinding does
    take effect. Every module is scanned, not constants.py alone, so a future
    `from .constants import HF_HUB_DISABLE_XET` is covered; versions without the attribute are
    left alone rather than given one.
    """
    if "huggingface_hub" not in sys.modules:
        # Nothing frozen yet, and importing the Hub just to patch it would cost every user.
        return ()

    patched = []
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        if name != "huggingface_hub" and not name.startswith("huggingface_hub."):
            continue
        try:
            current = getattr(module, "HF_HUB_DISABLE_XET")
        except Exception:
            continue  # no binding here to fix, and we must not invent one
        if current is True:
            continue
        try:
            setattr(module, "HF_HUB_DISABLE_XET", True)
        except Exception:
            continue
        patched.append(name)
    return tuple(patched)


def _hf_xet_module_is_real(module):
    """False for the empty namespace package an incomplete hf_xet directory produces.

    A namespace package imports cleanly and defines nothing, so it satisfies neither
    `import hf_xet` nor huggingface_hub's `from hf_xet import PyXetDownloadInfo, download_files`.
    Its __file__ is None, which every genuinely installed package (extension modules included)
    sets, so that is the whole test.
    """
    return getattr(module, "__file__", None) is not None


def fix_broken_hf_xet_wheel():
    """Route Hugging Face downloads over plain HTTPS when hf_xet is installed but unimportable."""
    explicit = os.environ.get("HF_HUB_DISABLE_XET", "").strip()
    if explicit != "":
        # Explicit user setting wins. A truthy value set after the Hub imported is carried to the
        # frozen constant; falsey values are left so an opt back in still wins.
        if explicit.upper() in _HF_HUB_ENV_TRUE_VALUES:
            _disable_xet_on_already_imported_huggingface_hub()
        return
    cached = sys.modules.get("hf_xet", None)
    if cached is not None:
        # A cached namespace shell is not proof of a working hf_xet.
        if _hf_xet_module_is_real(cached):
            return
        sys.modules.pop("hf_xet", None)
    try:
        if importlib.util.find_spec("huggingface_hub") is None:
            return
        spec = importlib.util.find_spec("hf_xet")
    except Exception:
        return
    if spec is None:
        # Leftover hf_xet dist-info without the package still reports Xet available to the Hub.
        if not _hf_xet_distribution_is_installed():
            return
        suspicion = (
            "its distribution metadata is installed but the package itself is not importable"
        )
    elif _hf_xet_architecture_mismatch(spec) is True:
        suspicion = "it is built for a different CPU architecture than this interpreter"
    elif _hf_xet_extension_is_missing(spec):
        suspicion = "its compiled extension module is missing from the installed package"
    else:
        return

    # Must carry real code: a namespace hf_xet imports fine but defines nothing (__file__ is None).
    try:
        module = importlib.import_module("hf_xet")
        if _hf_xet_module_is_real(module):
            return
        sys.modules.pop("hf_xet", None)
        failure = "ImportError: hf_xet resolves to an empty namespace package, which defines none of the symbols huggingface_hub imports"
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"

    # The env var covers children; the helper fixes this process if the Hub already froze it.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    _disable_xet_on_already_imported_huggingface_hub()
    logger.warning(
        f"Unsloth: `hf_xet` is installed but cannot be imported ({failure}) because {suspicion} "
        f"(wheel platform tag(s): {', '.join(_hf_xet_wheel_platform_tags()) or 'unknown'}). "
        "Set HF_HUB_DISABLE_XET=1, so Hugging Face downloads use plain HTTPS instead: same files, "
        "same cache, only the Xet transport is skipped. Note that without this, transformers "
        "reports 'you need to install the hf_xet package', which is misleading: hf_xet IS "
        "installed, it is simply not loadable by this Python, and reinstalling the same wheel "
        "cannot fix it. To get Xet back, install an hf_xet built for this interpreter, for example "
        "`pip install --force-reinstall --no-cache-dir hf_xet`."
    )


def patch_ipykernel_hf_xet():
    # hf_xet 1.1.10 with ipykernel 7.0.0/7.0.1 raises LookupError on ContextVar 'shell_parent'.
    if importlib.util.find_spec("hf_xet") is None:
        return
    if importlib.util.find_spec("ipykernel") is None:
        return
    if importlib.util.find_spec("huggingface_hub") is None:
        return

    ipykernel_version = Version(importlib_version("ipykernel"))
    if (Version(importlib_version("hf_xet")) == Version("1.1.10")) and (
        (ipykernel_version == Version("7.0.0")) or (ipykernel_version == Version("7.0.1"))
    ):
        print(
            "#### Unsloth: `hf_xet==1.1.10` and `ipykernel==7.0.0` or `ipykernel==7.0.1` breaks progress bars. Using ASCII progress bars.\n"
            "#### Unsloth: To re-enable progress bars, please upgrade to `ipykernel>=7.1.0` or wait for a fix to\n"
            "https://github.com/huggingface/xet-core/issues/526"
        )
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()


def patch_trackio():
    # Customize the Trackio dashboard for experiment tracking; see unslothai/notebooks#110.
    os.environ["TRACKIO_LOGO_LIGHT_URL"] = (
        "https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20logo%20black%20text.png"
    )
    os.environ["TRACKIO_LOGO_DARK_URL"] = (
        "https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20logo%20white%20text.png"
    )
    os.environ["TRACKIO_PLOT_ORDER"] = "train/reward"


def patch_datasets():
    # Datasets 4.4.0 and 4.4.1 weirdly have some weird `_thread.RLock_recursion_count` issues
    if importlib.util.find_spec("datasets") is None:
        return

    datasets_version = Version(importlib_version("datasets"))
    if (datasets_version <= Version("4.5.0")) and (datasets_version >= Version("4.4.0")):
        raise NotImplementedError(
            f"#### Unsloth: Using `datasets = {str(datasets_version)}` will cause recursion errors.\n"
            "Please downgrade datasets to `datasets==4.3.0"
        )


# psutil <= 7.2.2 reads M4 freq tables (kHz) as Hz; keep studio/backend/utils/hardware/hardware.py
# in sync, delete once psutil#2824 ships; Apple clocks put Hz above 1e8, kHz below.
_APPLE_CPU_FREQ_UNIT_THRESHOLD = 100_000_000
_APPLE_MIN_PLAUSIBLE_CPU_MHZ = 500
_APPLE_MAX_PLAUSIBLE_CPU_MHZ = 20000
# Tables peaking below this are GPU/NPU rails; slowest CPU cluster is M1 E-core at 2064 MHz.
_APPLE_CPU_CLUSTER_MIN_PEAK_MHZ = 2000
_APPLE_VOLTAGE_STATES_KEY = re.compile(r"^voltage-states\d+-sram$")
# Fixed for the life of the host, so probe once. The sentinel separates "not probed yet" from "probed, unavailable".
_apple_cpu_freq_range = "unprobed"
# At import, not on first use: two threads reaching a lazy initialiser build a lock each and then exclude nothing.
_apple_cpu_freq_lock = threading.Lock()


def _apple_voltage_state_freqs_mhz(blob):
    """Plausible MHz from one voltage-statesN-sram blob.

    Entries are 8 bytes: little-endian uint32 frequency, then uint32 voltage.
    """
    freqs = []
    for offset in range(0, len(blob) - 7, 8):
        raw = int.from_bytes(blob[offset : offset + 4], "little")
        if raw == 0:
            continue
        mhz = raw / 1e6 if raw > _APPLE_CPU_FREQ_UNIT_THRESHOLD else raw / 1e3
        if _APPLE_MIN_PLAUSIBLE_CPU_MHZ <= mhz <= _APPLE_MAX_PLAUSIBLE_CPU_MHZ:
            freqs.append(mhz)
    return freqs


def _apple_cpu_freq_range_from_ioreg_entries(entries):
    """(min_mhz, max_mhz) across the CPU-cluster tables, or None."""
    lows, peaks = [], []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            if not isinstance(value, (bytes, bytearray)):
                continue
            if not _APPLE_VOLTAGE_STATES_KEY.match(str(key)):
                continue
            freqs = _apple_voltage_state_freqs_mhz(bytes(value))
            # M5 renumbered the indexes, so classify by peak, not by index.
            if freqs and max(freqs) >= _APPLE_CPU_CLUSTER_MIN_PEAK_MHZ:
                lows.append(min(freqs))
                peaks.append(max(freqs))
    if not peaks:
        return None
    return (min(lows), max(peaks))


def _apple_cpu_freq_range_mhz():
    """Read (min, max) CPU MHz from the pmgr IORegistry node, cached."""
    global _apple_cpu_freq_range
    if _apple_cpu_freq_range != "unprobed":
        return _apple_cpu_freq_range

    # Probe under the lock: unlocked, each thread spawns its own ioreg, and a slow failing probe can overwrite a good reading with None.
    with _apple_cpu_freq_lock:
        if _apple_cpu_freq_range != "unprobed":
            return _apple_cpu_freq_range

        freq_range = None
        try:
            import plistlib
            import subprocess

            result = subprocess.run(
                ["ioreg", "-a", "-r", "-c", "AppleARMIODevice", "-d", "1"],
                capture_output = True,
                timeout = 2,
            )
            entries = plistlib.loads(result.stdout) if result.stdout else []
            if isinstance(entries, dict):
                entries = [entries]
            freq_range = _apple_cpu_freq_range_from_ioreg_entries(entries)
        except Exception as exception:
            logger.info("Unsloth: could not read Apple CPU frequencies from ioreg (%s)", exception)

        _apple_cpu_freq_range = freq_range
        return freq_range


def _corrected_apple_cpu_freq(sample):
    """Rescale one psutil scpufreq sample that was read in the wrong unit."""
    current = getattr(sample, "current", None)
    usable = isinstance(current, (int, float)) and current == current and current > 0
    if usable and current >= _APPLE_MIN_PLAUSIBLE_CPU_MHZ:
        return sample  # already plausible: a fixed psutil, or not an affected chip

    freq_range = _apple_cpu_freq_range_mhz()
    if freq_range is not None:
        low, peak = freq_range
        # macOS has no per-instant clock, so psutil reports the peak as `current`.
        return sample._replace(current = peak, min = low, max = peak)
    if not usable:
        return sample
    # No tables: psutil truncates, so this lands on the GHz step, not the peak.
    return sample._replace(
        current = current * 1000,
        min = getattr(sample, "min", 0.0) * 1000,
        max = getattr(sample, "max", 0.0) * 1000,
    )


def patch_psutil_cpu_freq():
    """Fix psutil.cpu_freq() reporting kHz-derived MHz on Apple Silicon M4+."""
    if sys.platform != "darwin":
        return
    import platform as _platform

    if _platform.machine() != "arm64":
        return  # Rosetta / Intel Macs read a different, unaffected code path
    if importlib.util.find_spec("psutil") is None:
        return
    try:
        import psutil
    except Exception:
        return

    original_cpu_freq = getattr(psutil, "cpu_freq", None)
    if original_cpu_freq is None or getattr(original_cpu_freq, "__unsloth_patched__", False):
        return

    def _percpu_requested(args, kwargs):
        return bool(args[0]) if args else bool(kwargs.get("percpu", False))

    def _scpufreq_type():
        # psutil 7.x keeps the namedtuple in _ntuples, older releases in _common.
        for module_name in ("_ntuples", "_common"):
            namedtuple_type = getattr(getattr(psutil, module_name, None), "scpufreq", None)
            if namedtuple_type is not None:
                return namedtuple_type
        return None

    def _from_tables(percpu):
        """The IORegistry reading in psutil's own return shape, or None.

        macOS has no per-core clock, so psutil's percpu answer is a one-element
        list of the same sample; matching that keeps percpu callers whole.
        """
        namedtuple_type = _scpufreq_type()
        if namedtuple_type is None:
            return None
        freq_range = _apple_cpu_freq_range_mhz()
        if freq_range is None:
            return None
        low, peak = freq_range
        sample = namedtuple_type(peak, low, peak)
        return [sample] if percpu else sample

    @functools.wraps(original_cpu_freq)
    def cpu_freq(*args, **kwargs):
        try:
            result = original_cpu_freq(*args, **kwargs)
        except TypeError:
            # This replaces psutil globally, so caller argument errors must propagate.
            raise
        except Exception:
            # psutil raises on M5 because its renumbered tables sit at other indexes; with no tables either, re-raise its error.
            stand_in = _from_tables(_percpu_requested(args, kwargs))
            if stand_in is None:
                raise
            return stand_in
        try:
            # percpu = True returns a list of samples, otherwise a single one.
            if isinstance(result, list):
                # Empty is giampaolo/psutil#2382's "undeterminable".
                if not result:
                    return _from_tables(percpu = True) or result
                return [_corrected_apple_cpu_freq(sample) for sample in result]
            if result is None:
                stand_in = _from_tables(percpu = False)
                return result if stand_in is None else stand_in
            return _corrected_apple_cpu_freq(result)
        except Exception:
            return result  # never let a cosmetic fix break a caller

    cpu_freq.__unsloth_patched__ = True
    psutil.cpu_freq = cpu_freq


def check_fbgemm_gpu_version():
    if importlib.util.find_spec("fbgemm_gpu") is None:
        return
    try:
        fbgemm_gpu_version = importlib_version("fbgemm_gpu_genai")
    except:
        return
    # fbgemm_gpu < 1.4.0 segfaults or bad-allocs; fall back to Triton.
    if Version(fbgemm_gpu_version) < Version("1.4.0"):
        os.environ["UNSLOTH_HAS_FBGEMM"] = "0"
        logger.info(
            f"Unsloth: fbgemm_gpu_genai=={fbgemm_gpu_version} is old and may cause issues. "
            f"Disabling FBGEMM - using Triton kernels instead."
        )
        return

    logger.info(f"Unsloth: fbgemm_gpu_genai=={fbgemm_gpu_version} detected.")


def patch_enable_input_require_grads():
    """Patch PreTrainedModel.enable_input_require_grads to tolerate vision models
    that raise NotImplementedError from get_input_embeddings(), and so that its hook traces
    under torch.compile."""
    import inspect
    import torch
    from transformers import PreTrainedModel

    try:
        original_source = inspect.getsource(PreTrainedModel.enable_input_require_grads)
    except:
        return

    class _RequireGrad(torch.autograd.Function):
        # x + -0.0 is x exactly (signed zeros too); the anchor only makes the output need grad.
        @staticmethod
        def forward(ctx, x, anchor):
            return x + anchor

        @staticmethod
        def backward(ctx, grad):
            return grad, None

    # Created here: torch.compile cannot create a tensor that requires grad inside a graph.
    anchor = torch.tensor(-0.0, requires_grad = True)

    def make_inputs_require_grads(module, input, output):
        # requires_grad_() on an intermediate is a graph break under torch.compile.
        if torch.compiler.is_compiling():
            if not torch.is_grad_enabled():
                return  # a compiled decode step records no grad
            return _RequireGrad.apply(output, anchor)
        output.requires_grad_(True)

    def make_inputs_embeds_require_grads(module, args, kwargs):
        # inputs_embeds skips the embedding hook, so reentrant checkpointing starved the adapters (#2178).
        inputs_embeds = kwargs.get("inputs_embeds")
        if (
            not isinstance(inputs_embeds, torch.Tensor)
            or inputs_embeds.requires_grad
            or not torch.is_grad_enabled()
            or not inputs_embeds.is_floating_point()
        ):
            return None
        if torch.compiler.is_compiling():
            inputs_embeds = _RequireGrad.apply(inputs_embeds, anchor)
        else:
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)
        return args, {**kwargs, "inputs_embeds": inputs_embeds}

    def register_inputs_embeds_hooks(model):
        # Replace, not stack: a repeat enable keeps one hook, and disable can remove it.
        handles = []
        for module in model.modules():
            if not isinstance(module, PreTrainedModel):
                continue
            for key, hook in list(module._forward_pre_hooks.items()):
                if getattr(hook, "__name__", None) == make_inputs_embeds_require_grads.__name__:
                    del module._forward_pre_hooks[key]
                    module._forward_pre_hooks_with_kwargs.pop(key, None)
            handles.append(
                module.register_forward_pre_hook(make_inputs_embeds_require_grads, with_kwargs = True)
            )
        return handles

    # Older transformers hooks a single embedding (huggingface/transformers#41993 added the loop).
    # wraps keeps inspect.getsource on transformers' source for later source checks.
    original = PreTrainedModel.enable_input_require_grads
    if "for module in self.modules()" not in original_source:

        @functools.wraps(original)
        def _patched_single_enable_input_require_grads(self):
            self._require_grads_hook = self.get_input_embeddings().register_forward_hook(
                make_inputs_require_grads
            )
            self._require_grads_hooks = [self._require_grads_hook] + register_inputs_embeds_hooks(
                self
            )

        original_disable = PreTrainedModel.disable_input_require_grads

        # The old disable only removes _require_grads_hook, which would leave the pre-hooks.
        @functools.wraps(original_disable)
        def _patched_single_disable_input_require_grads(self):
            for hook in getattr(self, "_require_grads_hooks", ()):
                hook.remove()
            self._require_grads_hooks = []
            original_disable(self)

        PreTrainedModel.enable_input_require_grads = _patched_single_enable_input_require_grads
        PreTrainedModel.disable_input_require_grads = _patched_single_disable_input_require_grads
        return

    def _sub_model_hook(owner):
        # transformers >= 5 hooks every sub-model; a frozen tower's backward is wasted, downstream still gets grad.
        def make_inputs_require_grads(module, input, output):
            if not torch.compiler.is_compiling():
                trains = any(p.requires_grad for p in owner.parameters())
            else:
                # Traced (Unsloth compiles some towers, e.g. Gemma 3's SigLIP): read the flag the outer model's
                # eager pre-hook keeps (_refresh_tower_trains). Setting it changes the module's attribute dict, so
                # a later unfreeze retraces on every torch; a parameter's requires_grad alone does not (torch
                # 2.10 skips those tensor guards). Without the flag, keep the grad as before.
                trains = getattr(owner, "_unsloth_tower_trains", None)
                trains = True if trains is None else trains
            if trains:
                return outer_hook(module, input, output)

        return make_inputs_require_grads

    def _refresh_tower_trains(owners):
        # Before the outer forward: record whether each hooked tower trains, writing only on a change.
        def refresh(module, args):
            if torch.compiler.is_compiling():
                # The outer call is traced too, where a requires_grad read may be unguarded (torch 2.10): clear the
                # flag, so the traced embedding hook keeps the grad, as before.
                for owner in owners:
                    owner._unsloth_tower_trains = None
                return
            for owner in owners:
                trains = any(p.requires_grad for p in owner.parameters())
                if owner.__dict__.get("_unsloth_tower_trains") is not trains:
                    owner._unsloth_tower_trains = trains

        return refresh

    outer_hook = make_inputs_require_grads

    @functools.wraps(original)
    def _patched_enable_input_require_grads(self):
        hooks = []
        owners = []  # sub-models whose input-grad hook depends on whether they train
        seen_modules = set()
        # Read per call, so setting the env after `import unsloth` still applies.
        keep_frozen_towers = os.environ.get("UNSLOTH_FROZEN_TOWER_INPUT_GRAD", "0") == "1"

        for module in self.modules():
            if not (
                isinstance(module, PreTrainedModel) and hasattr(module, "get_input_embeddings")
            ):
                continue

            getter = module.get_input_embeddings
            try:
                inspect.signature(getter).bind()
            except TypeError:
                # Checked by binding, not calling: a TypeError inside a working getter must propagate.
                continue
            except (ValueError, AttributeError):
                pass  # no introspectable signature; undecidable, so just call it

            try:
                input_embeddings = getter()
            except NotImplementedError:
                # transformers 5 gives every PreTrainedModel a base impl that raises.
                continue

            if input_embeddings is None:
                continue

            embedding_id = id(input_embeddings)
            if embedding_id in seen_modules:
                continue

            seen_modules.add(embedding_id)
            hook = (
                make_inputs_require_grads
                if module is self or keep_frozen_towers
                else _sub_model_hook(module)
            )
            if hook is not make_inputs_require_grads:
                owners.append(module)
            hooks.append(input_embeddings.register_forward_hook(hook))

        if owners:
            hooks.append(self.register_forward_pre_hook(_refresh_tower_trains(owners)))
        self._require_grads_hooks = hooks + register_inputs_embeds_hooks(self)
        if hooks:
            self._require_grads_hook = hooks[0]

    PreTrainedModel.enable_input_require_grads = _patched_enable_input_require_grads

    logger.info("Unsloth: Patched enable_input_require_grads for vision model compatibility")


_VOXTRAL_REALTIME_MODULE = "transformers.models.voxtral_realtime.modeling_voxtral_realtime"


def fix_transformers_voxtral_realtime_inplace_audio_add():
    """VoxtralRealtimeModel.forward does `inputs_embeds += audio_embeds`; with input gradients on that is a
    leaf requiring grad, so step 1 raises (#3013, transformers <= 5.19). Hand it a non-leaf copy. Lazy: only
    once transformers imported the module."""
    cls = getattr(sys.modules.get(_VOXTRAL_REALTIME_MODULE), "VoxtralRealtimeModel", None)
    if cls is None or getattr(cls.forward, "_unsloth_inplace_audio_fix", False):
        return
    try:
        if "inputs_embeds +=" not in inspect.getsource(cls.forward):
            return
    except Exception:
        return
    import torch

    original = cls.forward

    @functools.wraps(original)
    def forward(
        self,
        input_ids = None,
        *args,
        **kwargs,
    ):
        if args or not torch.is_grad_enabled():
            return original(self, input_ids, *args, **kwargs)
        inputs_embeds = kwargs.get("inputs_embeds")
        # input_ids is read only for this lookup, so passing the embeddings instead is equivalent.
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds, input_ids = self.get_input_embeddings()(input_ids), None
        if (
            isinstance(inputs_embeds, torch.Tensor)
            and inputs_embeds.is_leaf
            and inputs_embeds.requires_grad
        ):
            inputs_embeds = inputs_embeds.clone()
        if inputs_embeds is not None:
            kwargs["inputs_embeds"] = inputs_embeds
        return original(self, input_ids, **kwargs)

    forward._unsloth_inplace_audio_fix = True
    cls.forward = forward


def _torch_pickle_load_unsafe():
    """torch < 2.6 can run code from a .bin / .pt even with weights_only=True."""
    try:
        import torch
        return TrueVersion(torch.__version__.split("+")[0]) < TrueVersion("2.6")
    except Exception:
        return False


def refuse_pickle_checkpoint_on_old_torch(path = None):
    """Raise before torch.load reads a pickled checkpoint (adapter_model.bin, pytorch_model.bin)
    on torch < 2.6, where weights_only=True is bypassable. No-op on torch >= 2.6."""
    if not _torch_pickle_load_unsafe():
        return
    name = os.path.basename(str(path)) if path is not None else "a pickled checkpoint"
    raise RuntimeError(
        f"Unsloth: refusing to load `{name}` with torch {__import__('torch').__version__}: torch < 2.6 "
        "can execute code hidden in .bin / .pt files even with weights_only=True. "
        "Upgrade to torch >= 2.6, or use a checkpoint saved as .safetensors "
        "(for LoRA adapters: adapter_model.safetensors)."
    )


def patch_peft_bin_load_old_torch():
    """PEFT's load_peft_weights reads adapter_model.bin via torch_load(weights_only=True) with no
    torch version check, so on torch < 2.6 a Hub LoRA repo could run code.
    Refuse there; safetensors adapters never reach torch_load. No-op on torch >= 2.6. Idempotent."""
    if not _torch_pickle_load_unsafe() or importlib.util.find_spec("peft") is None:
        return
    try:
        import peft.utils.save_and_load as peft_save_and_load
    except Exception:
        return
    torch_load = getattr(peft_save_and_load, "torch_load", None)
    if torch_load is None or getattr(torch_load, "_unsloth_old_torch_guard", False):
        return

    @functools.wraps(torch_load)
    def _guarded_peft_torch_load(f, *args, **kwargs):
        refuse_pickle_checkpoint_on_old_torch(f)
        return torch_load(f, *args, **kwargs)

    _guarded_peft_torch_load._unsloth_old_torch_guard = True
    peft_save_and_load.torch_load = _guarded_peft_torch_load
    # Modules that did `from peft.utils.save_and_load import torch_load` hold their own reference.
    for module in list(sys.modules.values()):
        try:
            if (
                getattr(module, "__name__", "").startswith("peft.")
                and getattr(module, "torch_load", None) is torch_load
            ):
                module.torch_load = _guarded_peft_torch_load
        except Exception:
            pass
    logger.info("Unsloth: refusing PEFT adapter_model.bin loads on torch < 2.6.")


def patch_unsafe_trainer_rng_load():
    """Harden Trainer._load_rng_state against RCE from a malicious
    rng_state.pth on resume. Hardens only the rng torch.load, via a thread-local
    flag, so it forces weights_only=True (defeats TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD)
    and refuses torch < 2.6, while rng-less resumes and unrelated
    torch.load calls are untouched. No-op if transformers is absent or already
    guards the load (>= 5.0.0rc3)."""
    if importlib.util.find_spec("transformers") is None:
        return
    try:
        from transformers.trainer import Trainer
    except Exception:
        return
    load_rng_state = getattr(Trainer, "_load_rng_state", None)
    if load_rng_state is None or getattr(load_rng_state, "_unsloth_safe_rng_load", False):
        return
    try:
        source = inspect.getsource(load_rng_state)
    except Exception:
        return
    if "torch.load" not in source or "check_torch_load_is_safe" in source:
        return

    import threading, torch

    try:
        # Older supported transformers (>= 4.51.3) may not export the helper.
        from transformers.utils.import_utils import check_torch_load_is_safe
    except Exception:

        def check_torch_load_is_safe():
            if TrueVersion(torch.__version__.split("+")[0]) < TrueVersion("2.6"):
                raise RuntimeError(
                    "Unsloth: refusing to load checkpoint RNG state on torch < 2.6 "
                    "(it can run code from the pickle); upgrade to torch >= 2.6."
                )

    # One process-wide torch.load shim, inert unless the calling thread is inside _load_rng_state; a global swap would race other threads.
    if not getattr(torch.load, "_unsloth_rng_guard", False):
        _orig_load = torch.load
        _rng_active = threading.local()

        @functools.wraps(_orig_load)
        def _guarded_torch_load(*args, **kwargs):
            if getattr(_rng_active, "on", False):
                check_torch_load_is_safe()  # raises on torch < 2.6
                kwargs.setdefault("weights_only", True)
            return _orig_load(*args, **kwargs)

        _guarded_torch_load._unsloth_rng_guard = True
        _guarded_torch_load._unsloth_rng_flag = _rng_active
        torch.load = _guarded_torch_load
    _rng_active = torch.load._unsloth_rng_flag

    @functools.wraps(load_rng_state)
    def _unsloth_safe_load_rng_state(self, checkpoint):
        _rng_active.on = True
        try:
            return load_rng_state(self, checkpoint)
        finally:
            _rng_active.on = False

    _unsloth_safe_load_rng_state._unsloth_safe_rng_load = True
    Trainer._load_rng_state = _unsloth_safe_load_rng_state
    logger.info("Unsloth: Hardened Trainer._load_rng_state rng loading.")


def _checkpoint_tensor_index(checkpoint_dir):
    single = os.path.join(checkpoint_dir, "model.safetensors")
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(single):
        from safetensors import safe_open
        with safe_open(single, framework = "pt") as f:
            return {k: single for k in f.keys()}
    if os.path.isfile(index):
        with open(index, "r", encoding = "utf-8") as f:
            weight_map = json.load(f).get("weight_map") or {}
        return {k: os.path.join(checkpoint_dir, v) for k, v in weight_map.items()}
    return None


def _group_of_state_dict_key(key):
    # Conversions never fuse or split across numbered blocks, so each block reverts as one group.
    parts = key.split(".")
    for i, part in enumerate(parts):
        if part.isdigit():
            return ".".join(parts[: i + 1])
    return ""


def _revert_weight_conversion_fn():
    try:
        from transformers import core_model_loading, modeling_utils
    except Exception:
        return None
    return getattr(modeling_utils, "revert_weight_conversion", None) or getattr(
        core_model_loading, "revert_weight_conversion", None
    )


def iter_converted_checkpoint_values(model, missing, saved_keys, read, shapes):
    """Per numbered block, {key: CPU tensor} for `missing` keys that transformers 5 saves converted; found by
    reverting element ids. One block at a time, so callers can release each before the next."""
    import torch

    revert = _revert_weight_conversion_fn()
    if revert is None or not hasattr(model, "config") or not missing or not saved_keys:
        return
    saved_keys = set(saved_keys)
    groups = {}
    for key in missing:
        groups.setdefault(_group_of_state_dict_key(key), []).append(key)

    for group_keys in groups.values():
        sizes = [math.prod(shapes[key]) for key in group_keys]
        id_dtype = torch.int32 if sum(sizes) < 2**31 else torch.int64
        starts, ids, total = [], {}, 0
        for key, n in zip(group_keys, sizes):
            starts.append(total)
            ids[key] = torch.arange(total, total + n, dtype = id_dtype).view(tuple(shapes[key]))
            total += n
        try:
            reverted = revert(model, ids)
        except Exception as e:
            logger.info(f"Unsloth: resume could not map {group_keys[:2]} to the checkpoint ({e})")
            continue
        starts_t = torch.tensor(starts, dtype = id_dtype)
        values, covered = {}, {}
        for saved_key, where in reverted.items():
            if saved_key not in saved_keys or not torch.is_tensor(where):
                continue
            if where.dtype != id_dtype:
                continue
            saved = read(saved_key)
            if tuple(saved.shape) != tuple(where.shape):
                continue
            where = where.reshape(-1)
            saved = saved.reshape(-1)
            if not where.numel():
                continue
            lo, hi = (int(x) for x in torch.aminmax(where))
            if lo < 0 or hi >= total:
                continue
            first = bisect.bisect_right(starts, lo) - 1
            if first == bisect.bisect_right(starts, hi) - 1:
                parts = [(first, slice(None))]
            else:
                owner = torch.searchsorted(starts_t, where, right = True) - 1
                present = torch.bincount(owner, minlength = len(starts)).nonzero()
                parts = [(j, owner == j) for j in present.view(-1).tolist()]
            for j, sel in parts:
                key = group_keys[j]
                local = (where[sel] - starts[j]).long()
                if key not in values:
                    values[key] = torch.empty(sizes[j], dtype = saved.dtype)
                    covered[key] = torch.zeros(sizes[j], dtype = torch.bool)
                values[key][local] = saved[sel].to(values[key].dtype)
                covered[key][local] = True
        yield {
            key: value.view(tuple(shapes[key]))
            for key, value in values.items()
            if bool(covered[key].all())
        }


def converted_checkpoint_values(model, missing, saved_keys, read, shapes):
    out = {}
    for values in iter_converted_checkpoint_values(model, missing, saved_keys, read, shapes):
        out.update(values)
    return out


def restore_converted_checkpoint_weights(model, checkpoint_dir):
    import torch

    if _revert_weight_conversion_fn() is None or not hasattr(model, "config"):
        return []
    files = _checkpoint_tensor_index(checkpoint_dir)
    if not files:
        return []
    targets = dict(model.named_parameters(remove_duplicate = False))
    targets.update(dict(model.named_buffers(remove_duplicate = False)))
    state_keys = list(model.state_dict().keys())
    unexpected = set(files) - set(state_keys)
    missing = [k for k in state_keys if k not in files and k in targets]
    if not unexpected or not missing:
        return []

    from safetensors import safe_open

    handles = {}

    def read(saved_key):
        path = files[saved_key]
        if path not in handles:
            handles[path] = safe_open(path, framework = "pt")
        return handles[path].get_tensor(saved_key)

    restored = []
    try:
        shapes = {key: tuple(targets[key].shape) for key in missing}
        for values in iter_converted_checkpoint_values(model, missing, unexpected, read, shapes):
            with torch.no_grad():
                for key, value in values.items():
                    target = targets[key]
                    target.copy_(value.to(device = target.device, dtype = target.dtype))
                    restored.append(key)
            del values
    finally:
        handles.clear()
    return restored


def patch_trainer_max_steps_none():
    # Trainer.__init__ compares `args.max_steps > 0`; configs built outside Unsloth's constructors can hold None.
    if importlib.util.find_spec("transformers") is None:
        return
    try:
        from transformers.trainer import Trainer
    except Exception:
        return
    original_init = Trainer.__init__
    if getattr(original_init, "_unsloth_max_steps_none", False):
        return

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        training_args = (
            kwargs.get("args") if "args" in kwargs else (args[1] if len(args) > 1 else None)
        )
        if training_args is not None and getattr(training_args, "max_steps", -1) is None:
            training_args.max_steps = -1
        return original_init(self, *args, **kwargs)

    __init__._unsloth_max_steps_none = True
    Trainer.__init__ = __init__


_FILTERED_ROWS_HINT = "If you filter rows by length, compare len(dataset) before and after the filter, and raise the limit."
_STOCK_SAMPLERS = ("torch", "accelerate", "transformers", "trl", "unsloth")


def refuse_empty_train_dataset(dataset):
    try:
        empty = len(dataset) == 0
    except Exception:
        return  # None, a stream, or a dataset that knows no length
    if empty:
        raise ValueError(
            f"Unsloth: train_dataset has no rows, so there is nothing to train on. {_FILTERED_ROWS_HINT}"
        )


@contextlib.contextmanager
def naming_an_empty_dataset(dataset):
    try:
        yield
    except Exception:
        refuse_empty_train_dataset(dataset)
        raise


def name_empty_train_dataset(cls):
    """TRL reads the first row of an empty dataset and stops with a bare StopIteration. Only a failed __init__ is
    renamed: a trainer that brings its own dataloader may hold an empty placeholder."""
    if cls is None:
        return
    original = cls.__init__

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except Exception:
            try:
                bound = inspect.signature(original).bind_partial(self, *args, **kwargs).arguments
            except Exception:
                bound = {}
            refuse_empty_train_dataset(kwargs.get("train_dataset", bound.get("train_dataset")))
            raise

    cls.__init__ = __init__


def _refuse_zero_batches(trainer, loader):
    """GRPO and dataloader_drop_last skip a batch that is not full: with too few rows training ends at step 0.

    Reads the loader the Trainer runs, not its arguments: samplers, split_batches and resume change the batch. A
    custom sampler or a dataset that may still grow is left alone."""
    try:
        from datasets import Dataset

        if len(loader) or not isinstance(loader.dataset, Dataset):
            return
        rows = len(loader.dataset)
        shard = batches = loader.batch_sampler
        while hasattr(batches, "batch_sampler"):
            batches = batches.batch_sampler
        sampler = batches.sampler
        for part in (batches, sampler):
            if type(part).__module__.split(".")[0] not in _STOCK_SAMPLERS:
                return
        generations = getattr(sampler, "mini_repeat_count", None)
        if generations and not len(sampler):
            needed = sampler.batch_size
            why = f"{needed} prompts (a batch of {needed * generations} completions, num_generations = {generations})"
            lower = "per_device_train_batch_size or gradient_accumulation_steps"
        else:
            split = getattr(shard, "split_batches", False)
            processes = getattr(shard, "num_processes", trainer.accelerator.num_processes)
            needed = batches.batch_size * (1 if split else processes)
            why, lower = (
                f"{needed} rows (dataloader_drop_last = True)",
                "per_device_train_batch_size",
            )
        if rows >= needed:
            return
    except Exception:
        return
    refuse_empty_train_dataset(loader.dataset)
    raise ValueError(
        f"Unsloth: train_dataset has only {rows} row{'s' * (rows > 1)}, but one full batch takes {why}. Smaller "
        f"batches are skipped, so training would end after 0 steps. Add rows or lower {lower}. {_FILTERED_ROWS_HINT}"
    )


def patch_trainer_zero_steps():
    try:
        from transformers.trainer import Trainer
    except Exception:
        return
    original = Trainer.train
    if getattr(original, "_unsloth_zero_steps", False):
        return

    @functools.wraps(original)
    def train(self, *args, **kwargs):
        build = self.get_train_dataloader
        previous = self.__dict__.get("get_train_dataloader")

        @functools.wraps(build)
        def checked(*build_args, **build_kwargs):
            try:
                loader = build(*build_args, **build_kwargs)
            except Exception:
                refuse_empty_train_dataset(getattr(self, "train_dataset", None))
                raise
            _refuse_zero_batches(self, loader)
            return loader

        self.get_train_dataloader = checked
        try:
            return original(self, *args, **kwargs)
        finally:
            if self.__dict__.get("get_train_dataloader") is checked:
                if previous is None:
                    del self.get_train_dataloader
                else:
                    self.get_train_dataloader = previous

    train._unsloth_zero_steps = True
    Trainer.train = train


def _fused_head_backbone_attr(model):
    """The decoder attribute TRL's fused LM head should run when `model.base_model` is the causal LM itself, else
    None. Llama4ForCausalLM declares base_model_prefix = "language_model" (the multimodal checkpoints' key prefix)
    but keeps its decoder at `.model`, so `base_model` falls back to the whole model and its CausalLMOutputWithPast
    has no `last_hidden_state`."""
    try:
        from transformers import PreTrainedModel
    except Exception:
        return None
    if not isinstance(model, PreTrainedModel):
        return None
    try:
        if model.base_model is not model:
            return None
    except Exception:
        return None
    prefix = getattr(model, "base_model_prefix", "") or ""
    if prefix and prefix in model._modules:
        return None
    decoder = model._modules.get("model")
    if decoder is None or decoder is model or not isinstance(decoder, PreTrainedModel):
        return None
    return "model"


def _fused_head_backbone_forward(model, fused_forward, backbone, *args, **kwargs):
    # base_model_prefix points at the decoder only for the fused call, so checkpoint key handling keeps the class's.
    if not kwargs.get("fused_lm_head", False):
        return fused_forward(*args, **kwargs)
    own = model.__dict__
    missing = object()
    before = own.get("base_model_prefix", missing)
    own["base_model_prefix"] = backbone
    try:
        return fused_forward(*args, **kwargs)
    finally:
        if before is missing:
            own.pop("base_model_prefix", None)
        else:
            own["base_model_prefix"] = before


def fix_transformers_trainer_removed_attributes():
    """Restore `use_apex` (TRL <=0.23, removed in transformers 5.0), `_nested_gather` (TRL <=0.27, removed in 5.2)."""
    try:
        from transformers import Trainer

        if not hasattr(Trainer, "use_apex"):
            Trainer.use_apex = False
        if hasattr(Trainer, "_nested_gather"):
            return
        from transformers.trainer_pt_utils import nested_gather
    except Exception as e:
        logger.info(f"Unsloth: Skipping the removed Trainer attributes fix ({e})")
        return

    def _nested_gather(
        self,
        tensors,
        name = None,
    ):
        return nested_gather(tensors, self.args.parallel_mode, name)

    Trainer._nested_gather = _nested_gather


def fix_trl_fused_lm_head_backbone():
    # TRL's SFTTrainer computes its loss through add_fused_lm_head, whose fused forward runs `model.base_model`
    # and reads `.last_hidden_state`. Where base_model resolves to the causal LM itself (Llama4ForCausalLM), the
    # first training step fails with "'CausalLMOutputWithPast' object has no attribute 'last_hidden_state'". Point
    # base_model at the decoder for the duration of each fused call only, so checkpoint key handling keeps the
    # class's own prefix.
    tu = sys.modules.get("trl.trainer.utils")
    if tu is None:
        return
    original = getattr(tu, "add_fused_lm_head", None)
    if original is None or getattr(original, "_unsloth_backbone_patched", False):
        return

    @functools.wraps(original)
    def add_fused_lm_head(model, *args, **kwargs):
        previous = model.__dict__.get("forward")
        result = original(model, *args, **kwargs)
        backbone = _fused_head_backbone_attr(model)
        fused_forward = model.__dict__.get("forward")
        if backbone is None or fused_forward is None or fused_forward is previous:
            return result
        # A partial, not a closure: a deepcopy rebinds both the model and fused_forward to the copy.
        forward = functools.update_wrapper(
            functools.partial(_fused_head_backbone_forward, model, fused_forward, backbone),
            fused_forward,
            updated = (),
        )
        # Without fused_lm_head it hands fused_forward's output back untouched (_unsloth_forward_returns_hidden_states).
        forward._unsloth_forward_delegate = (forward, fused_forward)
        model.forward = forward
        return result

    add_fused_lm_head._unsloth_backbone_patched = True
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "trl" or name.startswith("trl.")):
            continue
        if getattr(module, "add_fused_lm_head", None) is original:
            setattr(module, "add_fused_lm_head", add_fused_lm_head)


def _modules_with_baked_eos(model):
    """n-gram embedding modules that copied config.eos_token_id at construction; later config edits can't reach them."""
    found = []
    try:
        modules = model.modules()
    except Exception:
        return found
    for module in modules:
        if module is model:
            continue
        if not (
            hasattr(module, "ngram_embedding") or "ngramembedding" in type(module).__name__.lower()
        ):
            continue
        eos = module.__dict__.get("eos_token_id")
        if isinstance(eos, int) and not isinstance(eos, bool):
            found.append(module)
    return found


def patch_align_special_tokens_baked_eos():
    # Keep the baked config EOS: a saved tokenizer EOS would reload n-grams differently.
    # The generation config keeps the tokenizer's EOS: only config objects are restored here.
    if importlib.util.find_spec("transformers") is None:
        return
    try:
        import transformers.trainer as trainer_module
    except Exception:
        return
    original = getattr(trainer_module, "align_special_tokens", None)
    if original is None or getattr(original, "_unsloth_baked_eos", False):
        return

    @functools.wraps(original)
    def align_special_tokens(model, processing_class, *args, **kwargs):
        baked = _modules_with_baked_eos(model)
        if not baked:
            return original(model, processing_class, *args, **kwargs)
        configs = []
        config = getattr(model, "config", None)
        for candidate in (config, getattr(config, "get_text_config", lambda: None)()):
            if candidate is not None and all(candidate is not seen for seen, _ in configs):
                configs.append((candidate, getattr(candidate, "eos_token_id", None)))
        result = original(model, processing_class, *args, **kwargs)
        kept = {int(module.eos_token_id) for module in baked}
        for candidate, eos in configs:
            if getattr(candidate, "eos_token_id", None) != eos:
                setattr(candidate, "eos_token_id", eos)
                if align_special_tokens._unsloth_warned:
                    continue
                align_special_tokens._unsloth_warned = True
                logger.warning(
                    f"Unsloth: kept config eos_token_id = {eos!r} (the tokenizer's is "
                    f"{getattr(getattr(processing_class, 'tokenizer', processing_class), 'eos_token_id', None)!r}): "
                    f"{type(baked[0]).__name__} uses EOS {sorted(kept)} inside the model, so a saved config with "
                    "another EOS would reload into a different model. The generation config still stops on both."
                )
        return result

    align_special_tokens._unsloth_baked_eos = True
    align_special_tokens._unsloth_warned = False
    trainer_module.align_special_tokens = align_special_tokens


def patch_trainer_torchao_block_size():
    # optim = "adamw_torch_4bit" / "adamw_torch_8bit" with optim_args = "block_size=128": transformers passes the
    # parsed string through, and torchao's `numel % block_size` then fails on the first update.
    if importlib.util.find_spec("transformers") is None:
        return
    try:
        from transformers.trainer import Trainer
    except Exception:
        return
    original = Trainer.__dict__.get("get_optimizer_cls_and_kwargs")
    original = getattr(original, "__func__", original)
    if original is None or getattr(original, "_unsloth_torchao_block_size", False):
        return

    @functools.wraps(original)
    def get_optimizer_cls_and_kwargs(*args, **kwargs):
        optimizer_cls, optimizer_kwargs = original(*args, **kwargs)
        block_size = (
            optimizer_kwargs.get("block_size") if isinstance(optimizer_kwargs, dict) else None
        )
        if isinstance(block_size, str) and str(getattr(optimizer_cls, "__module__", "")).startswith(
            "torchao."
        ):
            try:
                value = int(block_size.strip())
            except ValueError:
                value = 0
            if value <= 0:
                raise ValueError(
                    f"Unsloth: optim_args block_size={block_size!r} must be a positive integer."
                )
            optimizer_kwargs = {**optimizer_kwargs, "block_size": value}
        return optimizer_cls, optimizer_kwargs

    get_optimizer_cls_and_kwargs._unsloth_torchao_block_size = True
    Trainer.get_optimizer_cls_and_kwargs = staticmethod(get_optimizer_cls_and_kwargs)


def patch_trainer_resume_converted_weights():
    if importlib.util.find_spec("transformers") is None:
        return
    try:
        from transformers.trainer import Trainer
    except Exception:
        return
    try:
        from transformers import core_model_loading
    except ImportError:
        core_model_loading = None
    can_convert = hasattr(core_model_loading, "revert_weight_conversion")
    load_from_checkpoint = getattr(Trainer, "_load_from_checkpoint", None)
    load_best_model = getattr(Trainer, "_load_best_model", None)
    if load_from_checkpoint is None or getattr(
        load_from_checkpoint, "_unsloth_converted_resume", False
    ):
        return

    def _plain_model(trainer, model):
        if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
            trainer, "is_fsdp_enabled", False
        ):
            return None
        model = trainer.model if model is None else model
        while hasattr(model, "module") and not hasattr(model, "config"):
            model = model.module
        if hasattr(model, "peft_config") or not hasattr(model, "state_dict"):
            return None
        return model

    def _run(trainer, original, checkpoint_dir, model, call):
        # Keep BF16 LoRA params on resume: PEFT's default upcast replaces them, stranding a caller's optimizer.
        peft = trainer.model if model is None else model
        is_peft = isinstance(peft, getattr(sys.modules.get("peft"), "PeftModel", ()))
        # PEFT saves default at the root and TRL's frozen reference under ref/.
        # Some Trainer versions load only subdirectories when they find one.
        root_policy = (
            is_peft
            and original is load_from_checkpoint
            and isinstance(checkpoint_dir, (str, os.PathLike))
            and "ref" in peft.peft_config
            and peft.active_adapters == ["default"]
            and any(
                os.path.isfile(os.path.join(checkpoint_dir, name))
                for name in ("adapter_model.safetensors", "adapter_model.bin")
            )
        )
        if is_peft and (root_policy or hasattr(peft, "_unsloth_full_finetuning")):
            import torch
            bf16 = {
                key.split(".lora_", 1)[1].split(".")[1]
                for key, p in peft.named_parameters()
                if p.requires_grad
                and p.dtype == torch.bfloat16
                and ".lora_" in key
                and "." in key.split(".lora_", 1)[1]
            }
            if bf16 or root_policy:
                loaded = set()
                original_load = peft.load_adapter
                previous = vars(peft).get("load_adapter")

                def load_adapter(model_id, adapter_name, *args, **kwargs):
                    if adapter_name in bf16:
                        kwargs.setdefault("autocast_adapter_dtype", False)
                    result = original_load(model_id, adapter_name, *args, **kwargs)
                    loaded.add(adapter_name)
                    return result

                peft.load_adapter = load_adapter
                try:
                    result = call()
                    if root_policy and "ref" in loaded and "default" not in loaded:
                        load_adapter(checkpoint_dir, "default", is_trainable = True)
                    return result
                finally:
                    if previous is None:
                        del peft.load_adapter
                    else:
                        peft.load_adapter = previous
        target = _plain_model(trainer, model) if can_convert and checkpoint_dir else None
        restored = []
        if target is not None and os.path.isdir(checkpoint_dir):
            try:
                restored = restore_converted_checkpoint_weights(target, checkpoint_dir)
            except Exception as e:
                logger.warning(
                    f"Unsloth: could not restore converted weights from {checkpoint_dir} ({e})"
                )
                restored = []
        if not restored:
            return call()
        import types as _types

        restored_set = set(restored)
        files = _checkpoint_tensor_index(checkpoint_dir) or {}
        keys = set(target.state_dict().keys())
        consumed = {k for k in files if k not in keys}
        issue = trainer._issue_warnings_after_load

        def _issue_warnings_after_load(self, load_result):
            try:
                load_result = load_result._replace(
                    missing_keys = [k for k in load_result.missing_keys if k not in restored_set],
                    unexpected_keys = [k for k in load_result.unexpected_keys if k not in consumed],
                )
            except Exception:
                pass
            return issue(load_result)

        trainer._issue_warnings_after_load = _types.MethodType(_issue_warnings_after_load, trainer)
        try:
            out = call()
        finally:
            trainer.__dict__.pop("_issue_warnings_after_load", None)
        logger.info(
            f"Unsloth: restored {len(restored)} tensors that {checkpoint_dir} stores in the original "
            "(converted) layout, which transformers' Trainer does not load by name."
        )
        return out

    @functools.wraps(load_from_checkpoint)
    def _load_from_checkpoint(
        self,
        resume_from_checkpoint,
        model = None,
        *args,
        **kwargs,
    ):
        return _run(
            self,
            load_from_checkpoint,
            resume_from_checkpoint,
            model,
            lambda: load_from_checkpoint(self, resume_from_checkpoint, model, *args, **kwargs),
        )

    _load_from_checkpoint._unsloth_converted_resume = True
    Trainer._load_from_checkpoint = _load_from_checkpoint

    if load_best_model is not None and not getattr(
        load_best_model, "_unsloth_converted_resume", False
    ):

        @functools.wraps(load_best_model)
        def _load_best_model(self, *args, **kwargs):
            checkpoint_dir = getattr(getattr(self, "state", None), "best_model_checkpoint", None)
            return _run(
                self,
                load_best_model,
                checkpoint_dir,
                None,
                lambda: load_best_model(self, *args, **kwargs),
            )

        _load_best_model._unsloth_converted_resume = True
        Trainer._load_best_model = _load_best_model


def patch_trainer_resume_without_grad_scaler():
    """Resume a float16 checkpoint (scaler.pt) in a run without a loss scaler, e.g. bfloat16."""
    if importlib.util.find_spec("transformers") is None:
        return
    try:
        from transformers.trainer import Trainer
    except Exception:
        return
    load_scaler = getattr(Trainer, "_load_scaler", None)
    if load_scaler is None or getattr(load_scaler, "_unsloth_without_scaler", False):
        return

    @functools.wraps(load_scaler)
    def _load_scaler(self, checkpoint, *args, **kwargs):
        if getattr(getattr(self, "accelerator", None), "scaler", None) is not None:
            return load_scaler(self, checkpoint, *args, **kwargs)
        if checkpoint is not None and os.path.isfile(os.path.join(checkpoint, "scaler.pt")):
            logger.warning(
                "Unsloth: this checkpoint was trained in float16. This run does not need its loss scale (scaler.pt), "
                "so it is left out. Weights, optimizer, learning rate and data position continue as saved."
            )

    _load_scaler._unsloth_without_scaler = True
    Trainer._load_scaler = _load_scaler


def patch_bitsandbytes_paged_optimizer_resume():
    """Keep paged bitsandbytes optimizer state paged after a checkpoint resume (#2168).
    Optimizer8bit.load_state_dict moves every state1/state2 into plain CUDA memory, so a resumed
    paged_* run holds that state in the CUDA allocator (or OOMs loading it), where a fresh run
    keeps it in paged memory that can spill to CPU. Load it on the host instead and copy each
    tensor into the buffer a fresh run would allocate (get_state_buffer, or AdEMAMix's doubled
    state1); everything else still moves to the parameter's device as before."""
    if "bitsandbytes" not in sys.modules:
        return
    try:
        from bitsandbytes.optim.optimizer import Optimizer8bit
    except Exception:
        return
    load_state_dict = getattr(Optimizer8bit, "load_state_dict", None)
    if (
        load_state_dict is None
        or not hasattr(Optimizer8bit, "get_state_buffer")
        or getattr(load_state_dict, "_unsloth_repage", False)
    ):
        return
    try:
        stages_on_host = "move_to_device" in inspect.signature(load_state_dict).parameters
    except (TypeError, ValueError):
        stages_on_host = False

    import torch

    def _paged_buffer(self, p, value):
        if value.shape == p.shape:
            buffer = self.get_state_buffer(p, dtype = value.dtype)
        elif value.shape == (2, *p.shape) and hasattr(self, "_get_state_double_buffer"):
            buffer = self._get_state_double_buffer(p, dtype = value.dtype)
        else:
            return None
        return buffer if getattr(buffer, "is_paged", False) else None

    @functools.wraps(load_state_dict)
    def _unsloth_load_state_dict(self, state_dict, *args, **kwargs):
        if not getattr(self, "is_paged", False):
            return load_state_dict(self, state_dict, *args, **kwargs)
        move_to_device = kwargs.pop("move_to_device", args[0] if args else True)
        if stages_on_host:
            result = load_state_dict(self, state_dict, False, *args[1:], **kwargs)
        else:
            result = load_state_dict(self, state_dict, *args, **kwargs)
        non_castable = getattr(self, "non_castable_tensor_keys", ("state1", "state2"))
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if not state:
                    continue
                for key, value in state.items():
                    # No is_paged check: torch.save keeps that attribute, so a loaded host copy still claims it.
                    if key not in non_castable or not isinstance(value, torch.Tensor):
                        continue
                    buffer = None
                    if move_to_device and key in ("state1", "state2") and p.device.type != "cpu":
                        buffer = _paged_buffer(self, p, value)
                    if buffer is not None:
                        buffer.copy_(value)
                        state[key] = buffer
                    elif move_to_device and stages_on_host:
                        state[key] = value.to(p.device)
        return result

    _unsloth_load_state_dict._unsloth_repage = True
    Optimizer8bit.load_state_dict = _unsloth_load_state_dict


def patch_bitsandbytes_optimizer_step_sync():
    """Skip Optimizer8bit.step's per-parameter sync_gpu for non-paged optimizers on the default stream.
    Paged state needs it to order prefetch (bnb 41a9c708); non-paged it only stalls the host, output bit-identical.
    UNSLOTH_BNB_OPTIMIZER_SYNC=1 (read at each step, as unsloth_zoo's guard does) keeps every sync."""
    if "bitsandbytes" not in sys.modules:
        return
    try:
        import bitsandbytes.optim.optimizer as bnb_optimizer
    except Exception:
        return
    Optimizer8bit = getattr(bnb_optimizer, "Optimizer8bit", None)
    step = getattr(Optimizer8bit, "step", None)
    sync_gpu = getattr(bnb_optimizer, "sync_gpu", None)
    if step is None or sync_gpu is None or getattr(step, "_unsloth_no_sync", False):
        return
    try:
        if "sync_gpu(p)" not in inspect.getsource(step):
            return
    except (OSError, TypeError):
        return
    import contextvars

    skip = contextvars.ContextVar("unsloth_bnb_skip_sync", default = False)

    @functools.wraps(sync_gpu)
    def _unsloth_sync_gpu(t):
        if skip.get():
            return None
        return sync_gpu(t)

    import torch

    def _on_default_streams(optimizer):
        # bnb kernels run on the legacy default stream; off it the sync is the only ordering.
        devices = {p.device for group in optimizer.param_groups for p in group["params"]}
        return bool(devices) and all(
            d.type == "cuda" and torch.cuda.current_stream(d) == torch.cuda.default_stream(d)
            for d in devices
        )

    @functools.wraps(step)
    def _unsloth_step(self, *args, **kwargs):
        token = skip.set(
            os.environ.get("UNSLOTH_BNB_OPTIMIZER_SYNC", "0") != "1"
            and not getattr(self, "is_paged", False)
            and _on_default_streams(self)
        )
        try:
            return step(self, *args, **kwargs)
        finally:
            skip.reset(token)

    _unsloth_step._unsloth_no_sync = True
    bnb_optimizer.sync_gpu = _unsloth_sync_gpu
    Optimizer8bit.step = _unsloth_step


def _raised_in_triton_host_build(exc):
    """Triton builds each kernel's launcher with the host C compiler in triton/runtime/build.py."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        tb = exc.__traceback__
        while tb is not None:
            path = tb.tb_frame.f_code.co_filename.replace("\\", "/")
            if path.endswith("triton/runtime/build.py"):
                return True
            tb = tb.tb_next
        exc = exc.__cause__ or exc.__context__
    return False


def patch_bitsandbytes_triton_quantize_fallback(device_type = "xpu"):
    """bitsandbytes' XPU quantize ops are Triton's, whose launchers need a host C compiler that a stock
    Windows box lacks (#10844). On that build failure use bitsandbytes' PyTorch kernels instead."""
    if "bitsandbytes" not in sys.modules:
        return
    try:
        import torch
        from bitsandbytes.backends.utils import triton_available

        if not triton_available:
            return
        from bitsandbytes.backends.triton import ops as triton_ops
    except Exception:
        return
    if getattr(triton_ops, "_unsloth_quantize_fallback", None) is not None:
        return
    state = {"error": None}
    # bitsandbytes registers its PyTorch kernels under "default", i.e. this key.
    default_keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)

    def _wrap(name):
        triton_kernel = getattr(triton_ops, name)
        op = getattr(torch.ops.bitsandbytes, name).default

        @functools.wraps(triton_kernel)
        def kernel(*args, **kwargs):
            if state["error"] is None:
                try:
                    return triton_kernel(*args, **kwargs)
                except Exception as exc:
                    if not _raised_in_triton_host_build(exc):
                        raise
                    state["error"] = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0]}"
                    print(
                        "Unsloth: Triton could not build its kernel launcher, as there is no working "
                        f"C/C++ compiler ({state['error']}). bitsandbytes 4bit quantization will use "
                        "its PyTorch kernels instead - only model loading is slower."
                    )
            return op.redispatch(default_keys, *args, **kwargs)

        return kernel

    try:
        kernels = {name: _wrap(name) for name in ("quantize_4bit", "quantize_blockwise")}
        key = torch._C._dispatch_key_for_device(device_type)
        lib = torch.library.Library("bitsandbytes", "FRAGMENT")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, kernel in kernels.items():
                # torch < 2.13 refuses to override a Python-registered kernel unless asked to.
                lib.impl(name, torch._disable_dynamo(kernel), key, allow_override = True)
    except Exception:
        return
    state["lib"] = lib
    triton_ops._unsloth_quantize_fallback = state


_PT2_UNSAFE_LOAD_ENV = "UNSLOTH_ALLOW_UNSAFE_PT2_LOAD"
# torch.export's .pt2 readers: their weights_only=False loads unpickle archive bytes.
_PT2_LOADER_MODULES = frozenset(
    (
        "torch._export.serde.serialize",
        "torch.export.pt2_archive._package",
    )
)


def _pt2_unsafe_load_allowed():
    return os.environ.get(_PT2_UNSAFE_LOAD_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _pt2_unsafe_load_error(what):
    import pickle
    return pickle.UnpicklingError(
        f"Unsloth: refused to {what} inside a torch.export .pt2 archive. Unpickling it can run "
        f"arbitrary code. If you trust this file, set {_PT2_UNSAFE_LOAD_ENV}=1 "
        "and load it again."
    )


def _pt2_loader_caller(frame):
    # A few frames up: other torch.load wrappers (the rng guard, later patches) sit in between.
    hops = 0
    while frame is not None and hops < 8:
        name = frame.f_globals.get("__name__", "")
        if name in _PT2_LOADER_MODULES:
            return name
        frame = frame.f_back
        hops += 1
    return ""


class _Pt2PickleModule(types.ModuleType):
    """Stands in for `pickle` inside torch.export.pt2_archive._package: loads is refused."""

    def __init__(self, real):
        super().__init__(real.__name__)
        self._unsloth_pt2_real_pickle = real

    def __getattr__(self, name):
        return getattr(self._unsloth_pt2_real_pickle, name)

    def loads(self, *args, **kwargs):
        if _pt2_unsafe_load_allowed():
            return self._unsloth_pt2_real_pickle.loads(*args, **kwargs)
        raise _pt2_unsafe_load_error("unpickle an opaque object")


_PT2_PACKAGE_MODULE = "torch.export.pt2_archive._package"
_PT2_FINDER_SENTINEL = "_unsloth_pt2_package_finder"


def _install_pt2_pickle_proxy(package):
    real_pickle = getattr(package, "pickle", None)
    # Marker, not isinstance: a reloaded import_fixes defines a new _Pt2PickleModule class.
    already = hasattr(real_pickle, "_unsloth_pt2_real_pickle")
    if isinstance(real_pickle, types.ModuleType) and not already:
        package.pickle = _Pt2PickleModule(real_pickle)
        return True
    return False


class _Pt2PackageLoader(importlib.abc.Loader):
    __slots__ = ("_loader",)

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        return None if create_module is None else create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _install_pt2_pickle_proxy(module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _Pt2PackageFinder(importlib.abc.MetaPathFinder):
    """Installs the pickle stand-in right after torch.export.pt2_archive._package first runs."""

    def __init__(self):
        setattr(self, _PT2_FINDER_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname != _PT2_PACKAGE_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or getattr(finder, _PT2_FINDER_SENTINEL, False):
                continue
            find_spec = getattr(finder, "find_spec", None)
            try:
                spec = find_spec(fullname, path, target) if find_spec is not None else None
            except Exception:
                spec = None
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Pt2PackageLoader(spec.loader)
                return spec
        return None


def patch_torch_export_pt2_unsafe_load():
    """pytorch/pytorch#176791 never merged: torch.export.load unpickles .pt2
    payloads with weights_only=False. Those loads become weights_only=True and the bare
    pickle.loads for opaque constants is refused; tensors and ordinary exported programs still
    load. UNSLOTH_ALLOW_UNSAFE_PT2_LOAD=1 restores torch's behaviour."""
    try:
        import torch
    except Exception:
        return
    patched = False
    load = torch.load
    if not getattr(load, "_unsloth_pt2_guard", False):

        @functools.wraps(load)
        def _pt2_guarded_torch_load(*args, **kwargs):
            if kwargs.get("weights_only") is not False or _pt2_unsafe_load_allowed():
                return load(*args, **kwargs)
            if _pt2_loader_caller(sys._getframe(1)) not in _PT2_LOADER_MODULES:
                return load(*args, **kwargs)
            kwargs["weights_only"] = True
            try:
                return load(*args, **kwargs)
            except Exception as error:
                raise _pt2_unsafe_load_error("unpickle a non-tensor payload") from error

        _pt2_guarded_torch_load._unsloth_pt2_guard = True
        # Carry the rng guard's markers so patch_unsafe_trainer_rng_load stays idempotent.
        for attribute in ("_unsloth_rng_guard", "_unsloth_rng_flag"):
            if hasattr(load, attribute):
                setattr(_pt2_guarded_torch_load, attribute, getattr(load, attribute))
        torch.load = _pt2_guarded_torch_load
        patched = True

    # Opaque constants bypass torch.load: patch _package now, or lazily so import stays cheap.
    package = sys.modules.get(_PT2_PACKAGE_MODULE)
    if package is not None:
        patched = _install_pt2_pickle_proxy(package) or patched
    elif not any(getattr(finder, _PT2_FINDER_SENTINEL, False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Pt2PackageFinder())
        patched = True
    if patched:
        logger.info("Unsloth: Hardened torch.export .pt2 loading.")


def _is_custom_torch_build(raw_version_str):
    """Check if a raw version string indicates a custom or source build.

    Operates on the raw importlib_version() string (our Version() strips local
    identifiers). Standard releases use +cu124/+rocm6.3/+cpu/+xpu; custom builds
    use +gitXXXX or other suffixes.
    """
    if "+" not in raw_version_str:
        return False
    local = raw_version_str.split("+", 1)[1]
    if not local:
        return False
    return not re.fullmatch(r"cu\d[\d.]*|rocm\d[\d.]*|cpu|xpu", local, re.IGNORECASE)


def _infer_required_torchvision(torch_major, torch_minor):
    """Infer the minimum required torchvision minor version from torch version.

    The torch -> torchvision minor version mapping follows a consistent formula:
      torch 1.x  ->  torchvision 0.(x + 1)   (verified: torch 1.7 through 1.13)
      torch 2.x  ->  torchvision 0.(x + 15)  (verified: torch 2.0 through 2.14)
      torch 2.15+ -> torchvision 0.29 (0.29.2 is one build for torch >= 2.14)

    Returns (tv_major, tv_minor) or None if the major version is unrecognized.
    """
    if torch_major == 1 and torch_minor >= 7:
        return (0, torch_minor + 1)
    if torch_major == 2:
        return (0, min(torch_minor + 15, 29))
    return None


# Unambiguous on their own: only a torchvision/torch mismatch produces these.
_TORCHVISION_ABI_MARKERS = (
    "torchvision::",
    "torchvision.io.video",
    "torchvision.io._video",
)
# Require torchvision or torch libs in the message so unrelated breakage is not misdiagnosed.
_LOADER_FAILURE_MARKERS = ("undefined symbol", "cannot open shared object file")
_TORCH_LIBRARY_MARKERS = ("torchvision", "libtorch", "libc10", "_C.so", "c10::")
# "partially initialized" is required so a typo on a healthy torchvision is not misread;
# the 4th alternative covers "cannot access submodule 'ops' of module 'torchvision'".
_TORCHVISION_ATTRIBUTE_RE = re.compile(
    r"partially initialized module 'torchvision(?:\.[\w.]+)?'"
    r"|cannot access submodule '[\w.]+' of module 'torchvision(?:\.[\w.]+)?'"
)


def _shadowing_torchvision_path():
    """What is standing in for torchvision, if something is, else None.

    A local `torchvision` earlier on sys.path raises the same "partially initialized" words
    while the metadata still describes the installed distribution, so the binary check would
    answer it with "reinstall", which cannot change which sys.path entry is searched first.

    Identity, not shape: a `torchvision/` directory is a package exactly like the real one, so
    only asking whether the resolved file is the one the metadata installed separates them.

    find_spec, not sys.modules: the caller is in the `except` of the import that failed, and
    CPython has already removed the half-built module by then.
    """
    try:
        spec = importlib.util.find_spec("torchvision")
    except Exception:
        # A shadow can break find_spec itself. No answer is not evidence of shadowing.
        return None
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin:
        return None
    try:
        installed = os.fspath(
            importlib_distribution("torchvision").locate_file("torchvision/__init__.py")
        )
    except Exception:
        return None
    if not os.path.exists(installed):
        # Editable install, usually. Cannot tell, so do not send anyone hunting a file.
        return None
    try:
        if os.path.samefile(origin, installed):
            return None
    except OSError:
        if os.path.realpath(origin) == os.path.realpath(installed):
            return None
    return origin


def _is_broken_torchvision_error(error) -> bool:
    checked = set()
    current = error
    while current is not None and id(current) not in checked:
        checked.add(id(current))
        message = str(current)
        if any(marker in message for marker in _TORCHVISION_ABI_MARKERS):
            return True
        if _TORCHVISION_ATTRIBUTE_RE.search(message) and _shadowing_torchvision_path() is None:
            return True
        if any(m in message for m in _LOADER_FAILURE_MARKERS) and any(
            m in message for m in _TORCH_LIBRARY_MARKERS
        ):
            return True
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return False


# Non-default torchvision builds live on download.pytorch.org; a bare PyPI pin breaks them.
_TORCH_BACKEND_INDEX = re.compile(r"cpu|xpu|cu\d+|rocm\d+(?:\.\d+)*", re.IGNORECASE)
# Prefix match: vendor builds (e.g. +rocm7.2.0.lw.git...) carry more than the index name.
_TORCH_BACKEND_FAMILY = re.compile(r"(cpu|xpu|cu\d+|rocm[\d.]*)", re.IGNORECASE)
# conda keeps the backend in the build string, so check conda-meta to tell it from PyPI.
_CONDA_TORCH_PACKAGES = ("pytorch", "pytorch-cpu", "pytorch-gpu", "libtorch")


def _torch_local_tag(torch_version_raw):
    if not torch_version_raw or "+" not in torch_version_raw:
        return ""
    return torch_version_raw.split("+", 1)[1]


def _is_conda_managed(names, version_raw):
    """Did conda install one of `names` at this version, rather than pip?"""
    conda_meta = os.path.join(sys.prefix, "conda-meta")
    # Strip any +tag so a pip install inside a conda prefix still matches on its release numbers.
    version = (version_raw or "").split("+", 1)[0]
    if not version or not os.path.isdir(conda_meta):
        return False
    # Pinned to this exact version, so an unrelated pytorch-lightning-*.json cannot answer for torch.
    prefixes = tuple(f"{name}-{version}-" for name in names)
    try:
        entries = os.listdir(conda_meta)
    except OSError:
        return False
    return any(e.endswith(".json") and e.startswith(prefixes) for e in entries)


def _torch_is_conda_managed(torch_version_raw):
    """Did conda install this torch, rather than pip?"""
    return _is_conda_managed(_CONDA_TORCH_PACKAGES, torch_version_raw)


def _has_no_matching_public_wheel(torch_version_raw):
    try:
        # .is_prerelease, not a substring list: 2.11.0a1 and 2.11.0b2 are prereleases no a0/b0 match would catch.
        if TrueVersion(torch_version_raw).is_prerelease:
            return True
    except Exception:
        return True
    local = _torch_local_tag(torch_version_raw)
    if not local:
        # No tag means PyPI for pip, but conda never writes one either.
        return _torch_is_conda_managed(torch_version_raw)
    return not _TORCH_BACKEND_INDEX.fullmatch(local)


def _torch_wheel_index(torch_version_raw):
    """The ` --index-url ...` fragment that keeps an install on torch's own accelerator family.

    pip's `--index-url` defaults to https://pypi.org/simple, which carries exactly one build
    per release: the default CUDA one. A ROCm or XPU or CPU torch records its family in the
    local version tag (2.9.0+rocm6.4, 2.9.0+xpu, 2.9.0+cpu) and every one of those builds is
    published only under https://download.pytorch.org/whl/<tag>, so an unqualified command
    handed to such a user swaps their working torch for an incompatible default build. An
    absent or non-family tag means PyPI, where the unqualified command is already right.
    """
    local = _torch_local_tag(torch_version_raw)
    if local and _TORCH_BACKEND_INDEX.fullmatch(local):
        return f" --index-url https://download.pytorch.org/whl/{local.lower()}"
    return ""


def _torch_companion_specs():
    """The packages that must move WITH torch, as a `"pkg" ` prefix for the upgrade command.

    `pip install --upgrade` upgrades the packages it is given and nothing else, so naming
    only torch moves torch and leaves the companion that was built against the old one. Every
    torchvision wheel requires an exact `torch==X.Y.Z`, which is why `_torchvision_repair_command`
    above pins the pair; a torch upgrade on its own is how the mismatch it repairs gets created
    in the first place ("operator torchvision::nms does not exist"). Only packages that are
    actually installed are named, so an install without torchvision gets the plain command.
    """
    return "".join(
        f' "{name}"'
        for name in ("torchvision", "torchaudio")
        if _installed_version(name) != "unknown"
    )


def _torch_accelerator_note(torch_version_raw):
    """The sentence that keeps an UPGRADE on the right accelerator, without naming an index.

    A repair reinstalls the release that is already here, so the installed torch's own index
    is guaranteed to carry it and `_torch_wheel_index` can hand over a ready command. An
    upgrade moves to a release that index may never have had: each
    download.pytorch.org/whl/<backend> holds only what was built for that backend, and the
    CUDA families retire (cu124's newest torch is 2.6.0, while torch 2.7 shipped on cu126 and
    cu128), so pinning the installed tag would hand the reported torch 2.6.0+cu124 user a
    command with no candidate at all. Naming the family and the selector is the part that is
    true for every release.
    """
    local = _torch_local_tag(torch_version_raw)
    if not local:
        # pip install --upgrade torch into conda overlays conda's files with PyPI's default backend.
        if _torch_is_conda_managed(torch_version_raw):
            return (
                "    conda installed this torch, so upgrade it the same way "
                "(`conda update pytorch` on the channel it came from). `pip install "
                "--upgrade` would overlay the conda files with a PyPI wheel and can "
                "change the backend with them."
            )
        return ""
    if not _TORCH_BACKEND_INDEX.fullmatch(local):
        vendor = _TORCH_BACKEND_FAMILY.match(local)
        if vendor is None:
            return ""
        # A family tag that is not an index name is a vendor build: reinstall from its source.
        return (
            f"    That takes the default build from PyPI. This torch is a {local} build, "
            f"which no public index carries, so upgrade it from wherever it came from "
            f"(the ROCm builds unsloth's AMD extras install come from repo.radeon.com). "
            f"An unqualified pip upgrade replaces it with the default build."
        )
    family = local.rstrip("0123456789.").lower()
    family = {"cu": "CUDA", "rocm": "ROCm", "xpu": "XPU", "cpu": "CPU"}.get(family, local)
    return (
        f"    That takes the default build from PyPI. This torch is a {local} build, and each "
        f"https://download.pytorch.org/whl/ index carries only the releases built for it, so "
        f"pick the {family} index for the release you are moving to at "
        f"https://pytorch.org/get-started/locally/ and pass it as --index-url."
    )


def _torchvision_repair_advice(required = None, torch_version_raw = None):
    """The one sentence telling the user how to repair a broken torchvision."""
    if _has_no_matching_public_wheel(torch_version_raw):
        return (
            f"Reinstall the torchvision built for torch=={torch_version_raw}, "
            f"from wherever that torch came from."
        )
    return f"Reinstall it with `{_torchvision_repair_command(required, torch_version_raw)}`."


def _torchvision_repair_command(required = None, torch_version_raw = None):
    """The pip command to repair a broken torchvision binary in place.

    Pinned and `--no-deps`, both deliberately. Every torchvision wheel requires
    an exact `torch==X.Y.Z`, so an unpinned `pip install --upgrade
    --force-reinstall torchvision` resolves the newest torchvision and then
    replaces the user's torch to satisfy it -- on a Colab/Kaggle image that is
    the pinned torch every other wheel was built against, vLLM included. The
    pin also fixes the case where the version gate passed on its lower bound
    (torch 2.4 accepts torchvision >= 0.19, so an installed 0.20 reaches here):
    the companion release is what gets reinstalled, not the newest one.
    """
    if required is None:
        spec = "torchvision"
    elif len(required) >= 3:
        # Exact pin: torch 2.7.0 needs 0.22.0, 2.7.1 needs 0.22.1, and --no-deps keeps torch.
        spec = f"torchvision=={required[0]}.{required[1]}.{required[2]}"
    else:
        spec = f"torchvision=={required[0]}.{required[1]}.*"
    index = _torch_wheel_index(torch_version_raw)
    return f'pip install --force-reinstall --no-deps --no-cache-dir{index} "{spec}"'


def _probe_torchvision_binary(
    torch_version_raw,
    torchvision_version_raw,
    required = None,
):
    """Import torchvision, so a broken binary is named here and not six frames
    deep in transformers.

    The table above compares metadata, which cannot see an ABI break: ops
    built against a different torch die in `_meta_registrations`, at
    `register_fake("torchvision::nms")`. Found by running Gemma4_(E2B)_GRPO,
    whose T4 branch installs vllm==0.9.2 beside Colab's torch and mismatches
    both; `disable_broken_vllm` already covers the vLLM half.

    Costs no extra import: transformers imports torchvision from `image_utils`
    the moment anything touches `processing_utils`.
    """
    try:
        import torchvision  # noqa: F401
        import torchvision.ops  # noqa: F401  where the compiled nms lives
    except Exception as error:
        shadow = _shadowing_torchvision_path()
        if shadow is not None and _TORCHVISION_ATTRIBUTE_RE.search(str(error)):
            # Metadata says torchvision is installed and it is, so a reinstall changes nothing; the file is the whole fix.
            raise ImportError(
                f"Unsloth: {shadow} is being imported as `torchvision`, ahead of the "
                f"installed package ({type(error).__name__}: {error}). Rename or move that "
                f"file; reinstalling torchvision will not change which one wins."
            ) from error
        # Anything else is left for whoever actually needs torchvision.
        if not _is_broken_torchvision_error(error):
            return
        raise ImportError(
            f"Unsloth: torchvision=={torchvision_version_raw} claims to match "
            f"torch=={torch_version_raw}, but its compiled operators do not "
            f"load ({type(error).__name__}: {error}). "
            f"{_torchvision_repair_advice(required, torch_version_raw)} "
            f"Set UNSLOTH_SKIP_TORCHVISION_CHECK=1 to skip this check."
        ) from error


def _torch_in_torchvision_declared_range(torch_version_raw):
    """True when the installed torchvision's metadata declares a torch range (not only an exact == pin)
    that contains the installed torch. Exact pins stay with the table / formula below."""
    try:
        from packaging.requirements import Requirement
        requires = importlib_distribution("torchvision").requires or []
        torch_v = TrueVersion(str(torch_version_raw))
    except Exception:
        return False
    for line in requires:
        try:
            requirement = Requirement(line)
        except Exception:
            continue
        if requirement.name.lower() != "torch":
            continue
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        specifiers = list(requirement.specifier)
        if not specifiers or all(s.operator in ("==", "===") for s in specifiers):
            return False
        return requirement.specifier.contains(torch_v, prereleases = True)
    return False


def torchvision_compatibility_check():
    # Allow skipping via environment variable for custom environments
    if os.environ.get("UNSLOTH_SKIP_TORCHVISION_CHECK", "0").lower() in ("1", "true"):
        return

    if importlib.util.find_spec("torch") is None:
        raise ImportError("Unsloth: torch not found. Please install torch first.")
    if importlib.util.find_spec("torchvision") is None:
        return

    try:
        torch_version_raw = importlib_version("torch")
        torchvision_version_raw = importlib_version("torchvision")
    except Exception:
        return

    try:
        torch_v = Version(torch_version_raw)
        tv_v = Version(torchvision_version_raw)
    except Exception:
        return

    # Ground truth, takes precedence over the formula; see pytorch.org/get-started/previous-versions/
    TORCH_TORCHVISION_COMPAT = {
        (2, 9): (0, 24),
        (2, 8): (0, 23),
        (2, 7): (0, 22),
        (2, 6): (0, 21),
        (2, 5): (0, 20),
        (2, 4): (0, 19),
    }

    # torchvision 0.29.1+ declares a torch range, not an exact pin, which the minor formula below would refuse.
    if _torch_in_torchvision_declared_range(torch_version_raw):
        _probe_torchvision_binary(torch_version_raw, torchvision_version_raw, tv_v.release[:3])
        return

    torch_release = torch_v.release
    if len(torch_release) < 2:
        return
    torch_major, torch_minor = torch_release[0], torch_release[1]

    # Known table first, then the formula for forward compatibility
    required = TORCH_TORCHVISION_COMPAT.get((torch_major, torch_minor))

    if required is None:
        required = _infer_required_torchvision(torch_major, torch_minor)

    if required is None:
        return

    # Pin torchvision to torch's patch number too, since they move together (2.7.1/0.22.1); a minor-wide range fails under --no-deps.
    if (torch_major, torch_minor) >= (2, 15):
        required = (*required, 2)
    elif len(torch_release) >= 3:
        required = (required[0], required[1], torch_release[2])

    required_tv_str = f"{required[0]}.{required[1]}.{required[2] if torch_minor >= 15 else 0}"

    if tv_v >= Version(required_tv_str):
        logger.info(
            f"Unsloth: torch=={torch_version_raw} and "
            f"torchvision=={torchvision_version_raw} are compatible."
        )
        _probe_torchvision_binary(torch_version_raw, torchvision_version_raw, required)
        return

    message = (
        f"Unsloth: torch=={torch_version_raw} requires "
        f"torchvision>={required_tv_str}, "
        f"but found torchvision=={torchvision_version_raw}. "
        f'Try updating torchvision via `pip install --upgrade "torchvision>={required_tv_str}"`. '
        f"Please refer to https://pytorch.org/get-started/previous-versions/ "
        f"for more information."
    )

    is_custom = _is_custom_torch_build(torch_version_raw) or _is_custom_torch_build(
        torchvision_version_raw
    )

    # Prerelease and source builds only warn; stable mismatches fail fast.
    _pre_tags = (".dev", "a0", "b0", "rc", "alpha", "beta", "nightly")
    is_prerelease = any(t in torch_version_raw for t in _pre_tags) or any(
        t in torchvision_version_raw for t in _pre_tags
    )

    # Only custom/source and prerelease builds downgrade to a warning; stable mismatches fail fast to avoid runtime operator errors.
    if is_custom or is_prerelease:
        reason = "custom/source build" if is_custom else "pre-release build"
        logger.warning(
            f"{message}\n"
            f"Detected a {reason}. "
            f"Continuing with a warning. "
            f"Set UNSLOTH_SKIP_TORCHVISION_CHECK=1 to silence this."
        )
        return

    raise ImportError(message)


def _unsatisfied_transformers_requirements():
    """Base (no-extras) requirements the environment does not satisfy, as
    [(name, specifier, installed_version), ...]; installed_version is None when the
    package is absent. Read from the installed distribution's own metadata, so it is
    whatever that transformers asks for - git main, 4.57.x or 5.x - rather than a
    table that would rot. Never raises; returns [] on anything unexpected.
    """
    try:
        from importlib.metadata import requires as _dist_requires
        from packaging.requirements import Requirement
    except Exception:
        return []

    try:
        raw_requirements = _dist_requires("transformers")
    except Exception:
        # transformers not installed, or its dist-info is missing / unreadable.
        return []
    if not raw_requirements:
        return []

    unsatisfied = []
    for raw_requirement in raw_requirements:
        try:
            requirement = Requirement(raw_requirement)
        except Exception:
            continue  # Unparseable requirement line - ignore it, never guess.

        # extra = "" drops optional-extra and inapplicable platform requirements.
        if requirement.marker is not None:
            try:
                if not requirement.marker.evaluate({"extra": ""}):
                    continue
            except Exception:
                continue  # Undecidable marker - assume it does not apply.

        try:
            installed = importlib_version(requirement.name)
        except PackageNotFoundError:
            # Absent (e.g. after --no-deps) also triggers transformers' misleading root-import error.
            unsatisfied.append((requirement.name, str(requirement.specifier), None))
            continue
        except Exception:
            continue  # Metadata unreadable - we cannot judge it, so stay quiet.

        if not requirement.specifier:
            continue  # Installed, and no floor it could fall below.

        try:
            # Parse explicitly: SpecifierSet.contains() treats non-PEP440 as not contained.
            installed_version = TrueVersion(installed)
        except Exception:
            continue  # Not a PEP 440 version - we cannot judge it, so stay quiet.

        try:
            # prereleases = True so a legitimate 1.0.0rc1 does not read as a violation.
            if requirement.specifier.contains(installed_version, prereleases = True):
                continue
        except Exception:
            continue  # Bad specifier - stay quiet.

        unsatisfied.append((requirement.name, str(requirement.specifier), installed))

    return unsatisfied


def check_transformers_dependency_versions():
    """Warn when transformers' own declared dependency floors are unmet.

    A notebook needing a bleeding-edge model installs transformers from git with
    `--no-deps` on purpose, so pip cannot re-resolve torch - and so pip never
    enforces what that transformers requires either. The install "succeeds" and the
    failure lands at import, advising `pip install transformers -U`. That remedy is
    wrong here: the user is deliberately on main, so upgrading undoes the install
    they wanted, or loops. The dependency is what needs upgrading. This runs first
    and says so, naming it. Warns rather than raises; see the _gpu_init.py call.
    """
    if os.environ.get("UNSLOTH_SKIP_TRANSFORMERS_DEPENDENCY_CHECK", "0").lower() in (
        "1",
        "true",
    ):
        return
    try:
        # find_spec raises ValueError when transformers in sys.modules has no __spec__.
        if importlib.util.find_spec("transformers") is None:
            return
    except Exception:
        return

    try:
        unsatisfied = _unsatisfied_transformers_requirements()
    except Exception:
        return
    if not unsatisfied:
        return

    try:
        transformers_version = importlib_version("transformers")
    except Exception:
        transformers_version = "unknown"

    lines = [
        f"Unsloth: transformers=={transformers_version} declares dependencies that "
        f"your environment does not satisfy:"
    ]
    upgrades = []
    for name, specifier, installed in unsatisfied:
        found = f"found {name}=={installed}" if installed is not None else "it is not installed"
        lines.append(f"    {name}{specifier} is required, but {found}")
        upgrades.append(f'"{name}{specifier}"')
    lines.append("")
    verb = "Upgrade" if all(i is not None for _, _, i in unsatisfied) else "Install or upgrade"
    lines.append(f"{verb} the dependencies, not transformers:")
    lines.append(f"    pip install --upgrade {' '.join(upgrades)}")
    lines.append("")
    lines.append(
        "transformers may suggest `pip install transformers -U` instead. Ignore that "
        "if you installed transformers from git main on purpose (for example with "
        "`pip install --no-deps git+https://github.com/huggingface/transformers.git` "
        "for a new model) - upgrading transformers would only undo the install you "
        "wanted. Set UNSLOTH_SKIP_TRANSFORMERS_DEPENDENCY_CHECK=1 to silence this."
    )

    logger.warning("\n".join(lines))


# Only names the upgrade in the message; MX dtypes landed in torch 2.7.0.
_TORCH_ATTRIBUTE_FLOORS = {
    "float8_e8m0fnu": "2.7.0",
    "float4_e2m1fn_x2": "2.7.0",
}

# The same AttributeError from user code is a typo, so only these packages get the diagnosis.
_TORCH_ATTRIBUTE_DEPENDENTS = frozenset(
    (
        "accelerate",
        "bitsandbytes",
        "cut_cross_entropy",
        "diffusers",
        "peft",
        "torchao",
        "torchaudio",
        "torchvision",
        "transformers",
        "trl",
        "unsloth_zoo",
        "vllm",
        "xformers",
    )
)


class UnslothTorchTooOldError(AttributeError):
    """The installed torch is older than a library unsloth imports needs.

    An AttributeError subclass on purpose: it replaces one torch itself raised,
    so `hasattr(torch, name)` and `getattr(torch, name, default)` keep behaving
    exactly as they did. Only an unguarded access changes, and only by carrying
    the diagnosis instead of four words.
    """


@functools.lru_cache(maxsize = None)
def _installed_version(package):
    """The installed version of `package`, or "unknown", asked at most once.

    Cached because this sits on a path the interpreter takes for EVERY attribute
    access on torch that normal lookup missed, and a missing attribute is not
    always fatal: `hasattr(torch, name)` and `getattr(torch, name, default)` are
    how these same libraries feature-probe, and both come through here. Measured
    on this workspace, `importlib.metadata.version` costs about 850 microseconds
    per call because it walks sys.path, so an uncached lookup turned a failed
    probe from roughly 0.8 microseconds into roughly 850, a thousandfold, for a
    string that cannot change inside one process. With the cache the wrapper is
    back to the cost of building the message.
    """
    try:
        return importlib_version(package)
    except Exception:
        return "unknown"


def _torch_too_old_message(attribute, package, exception):
    # Use torch.__version__ over the metadata version: it carries the build tag (2.6.0+cu124) users see elsewhere.
    torch_version = getattr(sys.modules.get("torch"), "__version__", None)
    if not torch_version:
        torch_version = _installed_version("torch")
    package_version = _installed_version(package)

    floor = _TORCH_ATTRIBUTE_FLOORS.get(attribute)
    requirement = f'"torch>={floor}"' if floor else '"torch"'

    lines = [
        str(exception),
        "",
        f"Unsloth: {package}=={package_version} uses torch.{attribute}, and the "
        f"installed torch=={torch_version} does not have it, so this environment pairs "
        f"a {package} with a torch that cannot serve it.",
    ]
    if floor is not None:
        lines += [
            f"torch.{attribute} first appears in torch {floor}, so this torch is the "
            f"older half.",
            "",
            f"Upgrade torch, which leaves {package} where it is:",
            f"    pip install --upgrade {requirement}{_torch_companion_specs()}",
        ]
    else:
        # No known floor: the attribute may be newer or removed, so prescribe neither direction.
        lines += [
            "",
            f"torch.{attribute} is not in this release's table of added attributes, so "
            f"it is either newer than this torch or removed by it. Check which release "
            f"of torch has torch.{attribute} at "
            f"https://pytorch.org/docs/stable/torch.html and move whichever half is out "
            f"of step: upgrade torch when the attribute is newer,",
            f"    pip install --upgrade {requirement}{_torch_companion_specs()}",
            f"or install a {package} that matches this torch when the attribute is gone.",
        ]
    accelerator = _torch_accelerator_note(torch_version)
    if accelerator:
        lines.append(accelerator)
    lines += [
        "",
        f"Installing a {package} that matches this torch works too. Pip allowed the "
        f"pair because {package} declares a lower torch floor than its own modules "
        f"actually touch, so there was nothing for the resolver to reject.",
    ]
    return "\n".join(lines)


def patch_torch_missing_attribute_error():
    """Name the torch upgrade when a dependency reaches for a dtype torch lacks.

    The reported failure was a Studio training run whose transformers (5.10) was
    newer than its torch: `import unsloth` died inside unsloth_zoo's temporary
    patches, importing transformers.processing_utils, on a module-scope
    `_UE8M0_SF_DTYPE = torch.float8_e8m0fnu` in
    transformers/integrations/finegrained_fp8.py, as a bare

        AttributeError: module 'torch' has no attribute 'float8_e8m0fnu'

    with no mention of a version and nothing for the user to act on. Both
    pyprojects still permit the pair, and pip cannot be made to reject it:
    transformers declares `torch>=2.2` through `torch>=2.5` depending on the
    release, well below what its own modules touch, so there is no floor for the
    resolver to enforce. A static transformers-to-torch table here would be no
    better, because it would have to be wrong somewhere: torch 2.6.0 with
    transformers 4.57.6 is a supported combination that works.

    So probe the behaviour, at the only place that knows the answer. torch
    answers a missing attribute through a module-level __getattr__, which the
    interpreter calls only after normal lookup has already failed, so wrapping
    that one function costs nothing on every successful attribute access and
    turns the one failing access into a diagnosis. Idempotent, and the original
    stays reachable as `__unsloth_original__`.
    """
    try:
        import torch
    except Exception:
        # A missing or broken torch raises its own clearer error later in _gpu_init.py, so there is nothing to wrap here.
        return False

    original = torch.__dict__.get("__getattr__")
    if original is None:
        # Without a module-level __getattr__, torch raises AttributeError itself and there is nothing to improve.
        return False
    if getattr(original, "__unsloth_patched__", False):
        return True

    # torch's stacklevel=2 would name this wrapper; catch_warnings + replay is process-global, so warn here.
    deprecated_attrs = torch.__dict__.get("_deprecated_attrs", {})

    @functools.wraps(original)
    def __getattr__(name):
        replacement = deprecated_attrs.get(name)
        if replacement is not None:
            warnings.warn(
                f"'{name}' is deprecated, please use "
                f"'{replacement.__module__}.{replacement.__name__}()'",
                UserWarning,
                stacklevel = 2,
            )
            return replacement()
        try:
            return original(name)
        except AttributeError as exception:
            try:
                # Only the direct caller frame; walking up would blame transformers for a callback typo.
                requester = sys._getframe(1).f_globals.get("__name__") or ""
            except Exception:
                # sys._getframe can be refused by audit hooks; re-raising would replace AttributeError.
                requester = ""
            package = requester.split(".", 1)[0]
            if package not in _TORCH_ATTRIBUTE_DEPENDENTS:
                raise
            raise UnslothTorchTooOldError(
                _torch_too_old_message(name, package, exception)
            ) from exception

    __getattr__.__unsloth_patched__ = True
    __getattr__.__unsloth_original__ = original
    torch.__getattr__ = __getattr__
    return True


# Triton's CUDA driver shim needs this macro for '#' formats; CPython 3.13 dropped the need.
_PY_SSIZE_T_CLEAN = "PY_SSIZE_T_CLEAN"

# Match only real define or undef directives for PY_SSIZE_T_CLEAN, anchored to line start so comments and strings are skipped.
_PY_SSIZE_T_CLEAN_DIRECTIVE = re.compile(
    r"^[ \t]*#[ \t]*(define|undef)[ \t]+" + _PY_SSIZE_T_CLEAN + r"\b",
    re.M,
)
_PYTHON_H_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*[<\"][^>\"]*Python\.h[>\"]", re.M)


_C_COMMENT_OR_STRING = re.compile(
    r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'",
    re.S,
)


def _blank_c_spans(source: str, keep_strings: bool = False) -> str:
    """`source` with comment spans blanked, offsets and lines intact, and string literals
    blanked too unless `keep_strings`.

    The compiler removes comments before the preprocessor ever sees a directive, so a
    `#define PY_SSIZE_T_CLEAN` that only appears inside a `/* ... */` is not a definition
    at all, and treating it as one silences the warning on a shim that still dies at the
    first kernel launch. Blanked rather than deleted so every span keeps its length: the
    scan below compares directive positions against the `#include <Python.h>` position,
    and deleting text would move one relative to the other. Newlines are kept for the same
    reason, since both patterns are line-anchored.

    `keep_strings` is for the caller that has to read inside a literal: the PyArg_Parse
    scan decides on the format string itself, so blanking literals would make every shim
    look clean. String spans are still matched either way, since that is what stops a
    `//` or a `/*` inside a literal from blanking the rest of the file.
    """

    def blank(match):
        text = match.group(0)
        if keep_strings and not text.startswith(("/*", "//")):
            return text
        return "".join("\n" if character == "\n" else " " for character in text)

    return _C_COMMENT_OR_STRING.sub(blank, source)


_PYARG_CALL = re.compile(r"PyArg_Parse\w*\(")
_HASH_FORMAT = re.compile(r"\"[^\"]*#")


def _parses_a_hash_format(source: str) -> bool:
    """Does a call the compiler still sees parse a '#' format?

    Two masked copies of the same offsets, because the two halves of the question need
    opposite things. The CALL has to be real code, so it is located in the copy with both
    comments and string literals blanked: a documentation string quoting an example
    `PyArg_ParseTuple(args, "ss#ii", ...)` is not a call, and a commented-out one is not
    either. The FORMAT then has to be readable, so the argument list is read from the copy
    that blanks comments only. Blanking preserves length, so one offset serves both.
    """
    code_only = _blank_c_spans(source)
    with_literals = _blank_c_spans(source, keep_strings = True)
    for call in _PYARG_CALL.finditer(code_only):
        end = with_literals.find(";", call.end())
        if end == -1:
            end = len(with_literals)
        if _HASH_FORMAT.search(with_literals, call.end(), end):
            return True
    return False


def _defines_py_ssize_t_clean_before_python_h(source: str) -> bool:
    """Is the macro in effect where CPython needs it: defined, and still defined, at the
    point Python.h is included.

    The requirement is positional, not textual. CPython documents
    `#define PY_SSIZE_T_CLEAN` immediately before `#include <Python.h>`; a definition
    that lands after the include, one that is undefined again before it, and a bare
    mention in a comment or a string literal all leave the '#' formats unsafe exactly as
    if the macro were absent. The `token in source` test this replaces called all four of
    those fixed, so the warning stayed silent on a shim that still dies at the first
    kernel launch.

    The LAST directive before the include is the one that decides, which is what makes
    the `#define` / `#undef` pair read correctly rather than just the presence of either.
    """
    source = _blank_c_spans(source)
    include = _PYTHON_H_INCLUDE.search(source)
    if include is None:
        return False
    state = False
    for directive in _PY_SSIZE_T_CLEAN_DIRECTIVE.finditer(source):
        if directive.start() >= include.start():
            break
        state = directive.group(1) == "define"
    return state


# Fallback when packages_distributions is unavailable. Renamed torch-index-only providers
# that the `pytorch-triton*` prefix does not cover.
_TORCH_INDEX_TRITON_PROVIDERS = ("triton-xpu", "triton-rocm")

_TRITON_PROVIDERS = (
    "triton",
    "triton-windows",
    "pytorch-triton",
    "pytorch-triton-rocm",
    "pytorch-triton-xpu",
    # Missing these, ROCm/XPU shims read as triton==unknown and repair installs CUDA triton.
    "triton-xpu",
    "triton-rocm",
)


def _canonical_distribution(name):
    """PEP 503 normalised, so `pytorch_triton_xpu` and `pytorch-triton-xpu` are one name."""
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def _torch_required_triton_distributions():
    """The Triton distributions the INSTALLED torch declares it needs, normalised.

    torch pins its Triton by name as well as version (`triton~=3.8.0`,
    `pytorch-triton-xpu==...`), so when a rename leaves the old dist-info in place beside
    the new one this is the only record that says which of the two belongs to this torch.
    Empty when torch declares none, or when its metadata cannot be read at all.
    """
    try:
        from importlib.metadata import requires as _requires
        declared = _requires("torch") or ()
    except Exception:
        return frozenset()
    found = set()
    for requirement in declared:
        name = re.split(r"[\s;\[<>=!~(]", str(requirement).strip(), maxsplit = 1)[0]
        if "triton" in name.lower():
            found.add(_canonical_distribution(name))
    return frozenset(found)


def _distribution_owning_path(names, path):
    """The distribution among `names` whose installed file list contains `path`, or None.

    Providers can coexist: `studio/install_python_stack.py::_ensure_xpu_triton` documents
    generic `triton` beside `pytorch-triton-xpu` on the same paths, and
    `packages_distributions()` then reports both without saying which one last wrote the
    file. Taking the first entry can name the CUDA provider for an XPU install and hand the
    user a command that replaces their working Triton, which is the substitution this whole
    helper exists to avoid. The offending `driver.c` is a concrete path, so ask which
    distribution actually ships it.
    """
    if not path:
        return None
    try:
        from importlib.metadata import distribution as _distribution
        target = Path(path).resolve()
    except Exception:
        return None
    claimants = []
    for name in names:
        try:
            files = _distribution(name).files or ()
        except Exception:
            continue
        for entry in files:
            try:
                if Path(entry.locate()).resolve() == target:
                    claimants.append(name)
                    break
            except Exception:
                continue
    if len(claimants) == 1:
        return claimants[0]
    if not claimants:
        return None
    # Coexisting providers can RECORD the same file; tiebreak 1: what torch requires.
    required = _torch_required_triton_distributions()
    named = [name for name in claimants if _canonical_distribution(name) in required]
    if len(named) == 1:
        return named[0]
    # 2. torch's backend family, so we never install CUDA triton over an accelerator build.
    local = _torch_local_tag(getattr(sys.modules.get("torch"), "__version__", None)).lower()
    for family in ("xpu", "rocm"):
        if family in local:
            matches = [name for name in claimants if family in name.lower()]
            return matches[0] if len(matches) == 1 else None
    # 3. And with no accelerator to preserve, the generic provider.
    generic = [name for name in claimants if name.lower() == "triton"]
    return generic[0] if len(generic) == 1 else None


def _triton_distribution(offending_path = None):
    """Which distribution owns the imported ``triton`` package, and its version.

    The `triton` PyPI distribution is only one of the providers this repository supports.
    Windows installs `triton-windows`, ROCm installs `pytorch-triton-rocm`, Intel XPU
    installs `pytorch-triton-xpu`, and all of them land on the same `triton` import name.
    Asking `importlib.metadata.version("triton")` on any of those raises
    PackageNotFoundError, which is how the version used to be reported as "unknown", and
    telling that user to `pip install --force-reinstall triton` either finds no wheel for
    their platform or overwrites their platform build with a CUDA one.

    `packages_distributions()` maps top-level import name to the distributions providing
    it, which is the only mapping that answers this without guessing from the platform.
    Falls back to the import name so the message still reads sensibly if the metadata is
    missing entirely (an unpacked or vendored tree).
    """
    names = []
    try:
        from importlib.metadata import packages_distributions
        names = list(packages_distributions().get("triton") or [])
    except Exception:
        names = []
    if not names:
        # packages_distributions needs 3.10+; on 3.9 the fallback avoids reporting triton==unknown and advising CUDA triton
        try:
            from importlib_metadata import packages_distributions as _backport
            names = list(_backport().get("triton") or [])
        except Exception:
            names = []
    if not names:
        names = [name for name in _TRITON_PROVIDERS if _installed_version(name) != "unknown"]
    owner = _distribution_owning_path(names, offending_path)
    if owner is not None:
        names = [owner] + [name for name in names if name != owner]
    # Prefer a provider with a version: a stale empty dist-info could otherwise win on order.
    for name in names:
        try:
            return name, importlib_version(name)
        except Exception:
            continue
    try:
        return "triton", importlib_version("triton")
    except Exception:
        return (names[0] if names else "triton"), "unknown"


def _triton_reinstall_command(distribution, triton_version):
    """The pip command that repairs a broken Triton shim without changing which Triton is installed.

    Pinned to the installed version, because torch pins Triton exactly (torch 2.6.0 requires
    `triton==3.2.0`) and pip's `--force-reinstall` is documented only as "Reinstall all packages
    even if they are already up-to-date" -- it still resolves the newest release, so the bare
    command trades a broken-but-matching Triton for a working one torch cannot load. The
    pytorch-triton-* providers are published only on download.pytorch.org, so those also need
    torch's own accelerator index. An "unknown" version (vendored or stripped metadata) has no
    pin to give, and an invented one would resolve to nothing at all, so that case stays bare.
    """
    index = ""
    # torch 2.10 renamed the XPU provider to triton-xpu, published only on download.pytorch.org.
    if distribution.startswith("pytorch-triton") or distribution in _TORCH_INDEX_TRITON_PROVIDERS:
        torch_version_raw = getattr(sys.modules.get("torch"), "__version__", None)
        index = _torch_wheel_index(torch_version_raw)
    if not triton_version or triton_version == "unknown":
        spec = distribution
    else:
        spec = f'"{distribution}=={triton_version}"'
    return f"pip install --force-reinstall --no-cache-dir{index} {spec}"


def _triton_repair_advice(distribution, triton_version):
    """How to repair this Triton, as one line, or two when no index can serve it.

    A pip command only helps when some index publishes the pinned version. The AMD extras
    install `triton==3.6.0+rocm7.2.0.gitba5c1517` from a repo.radeon.com URL under the
    plain `triton` name, and neither PyPI nor download.pytorch.org has that version at
    all, so a pinned command there resolves to nothing. Name the source instead, the same
    way the torchvision advice does for a torch with no public wheel.
    """
    command = _triton_reinstall_command(distribution, triton_version)
    if _is_conda_managed((distribution,), triton_version):
        # pip over a conda-managed triton leaves two package managers owning the same files.
        return (
            f"conda installed this Triton, so repair it the same way "
            f"(`conda install --force-reinstall {distribution}={triton_version}` on the "
            f"channel it came from). A pip reinstall would overlay the conda files with a "
            f"wheel and can change the backend with them."
        )
    local = (triton_version or "").split("+", 1)[1] if "+" in (triton_version or "") else ""
    if local and "--index-url" not in command:
        return (
            f"Reinstall the Triton your torch pins from wherever this one came from: the "
            f"+{local} tag marks a vendor build that no public index publishes (unsloth's "
            f"AMD extras take theirs from repo.radeon.com), so a pinned pip command "
            f"resolves to nothing:\n    {command}"
        )
    return f"Reinstall the Triton your torch pins:\n    {command}"


def _triton_driver_shims_missing_py_ssize_t_clean():
    """Installed triton backend driver shims that cannot parse their own
    arguments on this interpreter, as [(backend, path), ...].

    Static, because the failure is a property of the C source triton compiles at
    run time: `loadBinary` parses with the format "ss#ii" into a Py_ssize_t, and
    CPython below 3.13 raises SystemError for a '#' format unless the extension
    was compiled with PY_SSIZE_T_CLEAN defined before Python.h.
    """
    if sys.version_info >= (3, 13):
        return []
    try:
        spec = importlib.util.find_spec("triton")
    except Exception:
        return []
    if spec is None or not spec.submodule_search_locations:
        return []

    offenders = []
    for location in spec.submodule_search_locations:
        backends = Path(location) / "backends"
        if not backends.is_dir():
            continue
        for driver in sorted(backends.glob("*/driver.c")):
            try:
                source = driver.read_text(encoding = "utf-8", errors = "replace")
            except Exception:
                continue
            if "Python.h" not in source:
                continue
            if _defines_py_ssize_t_clean_before_python_h(source):
                continue
            if not _parses_a_hash_format(source):
                continue
            offenders.append((driver.parent.name, str(driver)))
    return offenders


def check_triton_py_ssize_t_clean():
    """Warn when triton's driver shim will fail at the first kernel launch.

    unsloth #2760: training died at the first Triton kernel with

        SystemError: PY_SSIZE_T_CLEAN macro must be defined for '#' formats

    raised from `driver.active.utils.load_binary`, on Python 3.12. Measured
    against the wheels, every triton on PyPI from 3.0.0 to 3.8.0 defines the
    macro in `backends/<backend>/driver.c`, so raising the `triton>=3.0.0` floor
    in pyproject.toml would not have prevented this and cannot: torch pins triton
    exactly (torch 2.6.0 requires `triton==3.2.0`), so any floor above what the
    oldest supported torch carries makes that torch unresolvable rather than
    safe. The reported failures come from a stale cached shim built by Python
    3.13 (fixed by `fix_triton_module_cache_python_key`); this names the rarer
    rebuilt or repackaged triton whose shim lost the macro, which no dependency
    specifier can describe. Warns rather than raises: nothing has failed yet,
    and a process that launches no Triton kernel never will.
    """
    if os.environ.get("UNSLOTH_SKIP_TRITON_SHIM_CHECK", "0").lower() in ("1", "true"):
        return
    try:
        offenders = _triton_driver_shims_missing_py_ssize_t_clean()
    except Exception:
        return
    if not offenders:
        return

    distribution, triton_version = _triton_distribution(offenders[0][1] if offenders else None)
    python_version = ".".join(str(part) for part in sys.version_info[:3])
    reinstall = _triton_repair_advice(distribution, triton_version)

    logger.warning(
        f"Unsloth: {distribution}=={triton_version} ships a "
        f"{', '.join(backend for backend, _ in offenders)} driver shim that includes "
        f"Python.h without defining {_PY_SSIZE_T_CLEAN}, and Python {python_version} "
        f"requires that macro for the '#' argument formats the shim uses. The first "
        f"Triton kernel launch in this process will fail with\n"
        f"    SystemError: {_PY_SSIZE_T_CLEAN} macro must be defined for '#' formats\n"
        f"Every published Triton build defines it, so this is a rebuilt or repackaged one. "
        f"{reinstall}\n"
        f"Python 3.13 and later do not need the macro, so moving to a newer Python "
        f"also clears it. Affected file(s): "
        f"{', '.join(path for _, path in offenders)}. Set "
        f"UNSLOTH_SKIP_TRITON_SHIM_CHECK=1 to silence this."
    )


def fix_triton_module_cache_python_key():
    """#2760: triton 3.2 / 3.3 cache `cuda_utils.so` and launchers by C source hash alone, so
    Python 3.12 reuses a 3.13 build and the first launch raises `SystemError: PY_SSIZE_T_CLEAN
    macro must be defined for '#' formats`. Tag the source with EXT_SUFFIX, as triton 3.4 keys it.
    """
    try:
        if importlib.util.find_spec("triton") is None:
            return
        from triton.backends import backends
    except Exception:
        return
    tag = f"\n/* unsloth: {sysconfig.get_config_var('EXT_SUFFIX') or sys.implementation.cache_tag} */\n"
    for backend in backends.values():
        # Backend drivers load outside sys.modules: patch the defining module via its globals.
        namespace = getattr(getattr(backend.driver, "__init__", None), "__globals__", None)
        if not isinstance(namespace, dict):
            continue
        original = namespace.get("compile_module_from_src")
        # 3.4+ imports the EXT_SUFFIX-keyed one from triton.runtime.build.
        if not callable(original) or getattr(original, "__unsloth_patched__", False):
            continue
        if getattr(original, "__module__", None) != namespace.get("__name__"):
            continue

        def compile_module_from_src(
            src,
            name,
            *args,
            _original = original,
            **kwargs,
        ):
            return _original(src + tag, name, *args, **kwargs)

        functools.update_wrapper(compile_module_from_src, original)
        compile_module_from_src.__unsloth_patched__ = True
        namespace["compile_module_from_src"] = compile_module_from_src


def _transformers_rescopes_submodule_prefix_renamings():
    """True when this build scopes a nested submodule's conversions to where it lives.

    A submodule's mapping is written against ITS OWN key space, so once
    `get_model_conversion_mapping` merges it into the parent (transformers PR #44300) a
    renaming anchored at the start of the key is meaningless; PR #45567 re-scoped them by
    the submodule's dotted path. Three spellings since, any one of which counts: the
    `model_prefix` argument of 5.6 to 5.9, `PrefixChange.with_submodel_prefix` over the
    same range, `scope_prefix` on every transform from 5.10 on.

    Every unknown answers True: a warning is worth nothing if it fires on builds nobody
    can show are broken.
    """
    try:
        from transformers import conversion_mapping
    except Exception:
        return True
    extract = getattr(conversion_mapping, "extract_weight_conversions_for_model", None)
    if extract is None:
        # No per-submodule extraction, so no recursion to correct: every 5.x before 5.4.0.
        return True
    try:
        from transformers import core_model_loading
    except Exception:
        # Separate import that may fail (it needs torch); the two spellings are extra evidence, so the signature check must stand alone.
        core_model_loading = None
    if core_model_loading is not None:
        transform = getattr(core_model_loading, "WeightTransform", None)
        if transform is not None and hasattr(transform, "scope_prefix"):
            return True
        prefix_change = getattr(core_model_loading, "PrefixChange", None)
        if prefix_change is not None and hasattr(prefix_change, "with_submodel_prefix"):
            return True
    try:
        return "model_prefix" in inspect.signature(extract).parameters
    except Exception:
        return True


def _transformers_drops_prequantized_vlm_quant_state():
    """True when the installed transformers loses bnb-4bit quant_state on composite models.

    The text model's `^model.language_model.` -> `^model.` renaming enters the composite
    model's mapping and runs before the bitsandbytes converter, so `weight` loads as a raw
    packed uint8 while `weight.absmax`, `weight.quant_map`, `weight.nested_absmax`,
    `weight.nested_quant_map` and `weight.quant_state.bitsandbytes__nf4` rename to keys the
    model does not have and are dropped as unexpected. Affected text config types:
    `qwen3_5_text`, `qwen3_5_moe_text`, `gemma3n_text`; flat text-only checkpoints have no
    such prefix, which is why the window went unnoticed.

    Asked of the API and not of a version, because main reported `5.3.0.dev0` at the commit
    that introduced the defect and `5.6.0.dev0` at the one that fixed it, so an interval is
    wrong at both ends on a source install. Among releases it is 5.4.0 and 5.5.0 to 5.5.4.
    """
    return not _transformers_rescopes_submodule_prefix_renamings()


def check_transformers_prequantized_vlm_quant_state():
    """Warn when transformers will silently drop a pre-quantized VLM's quant_state.

    unsloth #9867, #10010, #10017, #10276 all report `mat1 and mat2 shapes cannot be
    multiplied`, which reads like a corrupt checkpoint and sent reporters off regenerating
    good ones. Warns rather than raises: a run touching only text-only or unquantized
    checkpoints is unaffected and must not break.
    """
    if os.environ.get("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", "0").lower() in (
        "1",
        "true",
    ):
        return
    if not _transformers_drops_prequantized_vlm_quant_state():
        return
    try:
        transformers_version = importlib_version("transformers")
    except Exception:
        transformers_version = "unknown"

    # Do not warn when either repair (ours or unsloth_zoo's) is live: the advice would contradict it.
    if _composite_prefix_renaming_repaired():
        return

    logger.warning(
        f"Unsloth: transformers=={transformers_version} drops the bitsandbytes "
        f"quant_state of pre-quantized multimodal checkpoints while loading them, so "
        f"every quantized layer comes back unquantized and the first forward fails "
        f"with\n"
        f"    RuntimeError: mat1 and mat2 shapes cannot be multiplied (... and 1x...)\n"
        f"The checkpoint is fine and must not be regenerated. This build scopes no "
        f"submodule conversion mapping, which is the defect transformers PR #44300 "
        f"introduced and PR #45567 fixed; among releases that is 5.4.0 and 5.5.0 to "
        f"5.5.4. Move to a transformers that carries the fix, "
        f'`pip install --no-deps "transformers>=5.6.0"` while unsloth still caps at '
        f"5.5.0, or fall back to 5.3.0 or 4.57.6. Text-only checkpoints are "
        f"unaffected. Set UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK=1 to silence "
        f"this."
    )


# Fix TRL OpenEnv 0.26 NameError: name 'SamplingParams' is not defined
def fix_openenv_no_vllm():
    spec = importlib.util.find_spec("trl")
    if spec is None:
        return
    trl_location = spec.origin
    if trl_location is None:
        trl_location = spec.submodule_search_locations[0]
    else:
        trl_location = os.path.split(trl_location)[0]
    openenv = Path(trl_location) / "experimental" / "openenv" / "utils.py"
    if not openenv.exists():
        return

    try:
        with open(openenv, "r+", encoding = "utf-8") as f:
            text = f.read()
            bad = (
                "if is_vllm_available():\n"
                "    from vllm import SamplingParams\n"
                "    from vllm.sampling_params import GuidedDecodingParams\n"
            )
            replace_with = bad + (
                "else:\n"
                "    from typing import Any\n"
                "    SamplingParams = Any\n"
                "    GuidedDecodingParams = Any\n"
                "\n"
            )
            if bad + "\n" + "\n" in text and replace_with not in text:
                text = text.replace(bad + "\n" + "\n", replace_with)
                f.seek(0)
                f.write(text)
                f.truncate()
                logger.info("Unsloth: Patching TRL OpenEnv to fix SamplingParams not defined")
    except Exception as e:
        logger.info(f"Unsloth: Failed patching TRL OpenEnv with error = {str(e)}")


# Verbatim block older Unsloth wrote into executorch; it hid a real torchtune, so we repair it.
_LEGACY_EXECUTORCH_TORCHTUNE_SHIM = textwrap.dedent(
    r"""
    import sys
    import types
    import re
    from typing import Any, Optional
    def get_mapped_key(key: str, mapping_dict: dict[str, str]) -> str:
        try:
            # Checks if there is a layer # in the key
            if any(k.isdigit() for k in key.split(".")):
                # Replace layer number with "{}" to create key for lookup
                abstract_key = re.sub(r"(\.\d+)", ".{}", key)
                layer_num = re.search(r"\d+", key).group(0)
                new_key = mapping_dict[abstract_key]
                new_key = new_key.format(layer_num)
            else:
                new_key = mapping_dict[key]
        except KeyError as e:
            raise Exception(
                f'Error converting the state dict. Found unexpected key: "{key}". '
                "Please make sure you're loading a checkpoint with the right format. "
            ) from e

        return new_key

    torchtune = types.ModuleType("torchtune")
    torchtune.__path__ = []
    models = types.ModuleType("torchtune.models")
    models.__path__ = []
    convert_weights = types.ModuleType("torchtune.models.convert_weights")
    convert_weights.get_mapped_key = get_mapped_key
    torchtune.models = models
    models.convert_weights = convert_weights
    sys.modules["torchtune"] = torchtune
    sys.modules["torchtune.models"] = models
    sys.modules["torchtune.models.convert_weights"] = convert_weights
    """
)

_EXECUTORCH_TORCHTUNE_SHIM_MARKER = "# Unsloth: torchtune get_mapped_key shim v2"

# Stub only when torchtune is not installed or imported.
_EXECUTORCH_TORCHTUNE_SHIM = _EXECUTORCH_TORCHTUNE_SHIM_MARKER + textwrap.dedent(
    r"""
    def _unsloth_torchtune_shim():
        import importlib.machinery
        import importlib.util
        import re
        import sys
        import types

        if "torchtune" in sys.modules:
            return
        try:
            if importlib.util.find_spec("torchtune") is not None:
                return
        except (ImportError, ValueError):
            return

        def get_mapped_key(key, mapping_dict):
            try:
                if any(k.isdigit() for k in key.split(".")):
                    abstract_key = re.sub(r"(\.\d+)", ".{}", key)
                    match = re.search(r"\.(\d+)", key)
                    if match is None:
                        raise Exception(
                            f'Error converting the state dict. Could not find layer number in key: "{key}". '
                            "Please make sure you're loading a checkpoint with the right format. "
                        )
                    new_key = mapping_dict[abstract_key].format(match.group(1))
                else:
                    new_key = mapping_dict[key]
            except KeyError as e:
                raise Exception(
                    f'Error converting the state dict. Found unexpected key: "{key}". '
                    "Please make sure you're loading a checkpoint with the right format. "
                ) from e
            return new_key

        def _missing(name):
            raise AttributeError(
                f"torchtune.models.convert_weights.{name} is unavailable: torchtune is not "
                "installed (only a get_mapped_key stub is provided). Install torchtune."
            )

        names = ("torchtune", "torchtune.models", "torchtune.models.convert_weights")
        mods = []
        for i, name in enumerate(names):
            mod = types.ModuleType(name)
            is_pkg = i < 2
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = is_pkg)
            if is_pkg:
                mod.__path__ = []
            mods.append(mod)
        mods[2].get_mapped_key = get_mapped_key
        mods[2].__getattr__ = _missing
        mods[0].models = mods[1]
        mods[1].convert_weights = mods[2]
        for name, mod in zip(names, mods):
            sys.modules.setdefault(name, mod)

    _unsloth_torchtune_shim()
    del _unsloth_torchtune_shim
    """
)


def _executorch_needs_torchtune_get_mapped_key(models_dir):
    # Newer ExecuTorch ships its own get_mapped_key; only old imports need the stub.
    needle = "from torchtune.models.convert_weights import get_mapped_key"
    try:
        for path in Path(models_dir).glob("*/*.py"):
            try:
                if needle in path.read_text(encoding = "utf-8", errors = "ignore"):
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


# Fix Executorch needing torchtune's get_mapped_key when torchtune is absent
def _drop_loaded_legacy_torchtune_stub():
    # Drop the legacy torchtune stub (no file, no hf_to_tune) once a real torchtune is installed.
    stub = sys.modules.get("torchtune")
    if (
        stub is None
        or getattr(stub, "__file__", None) is not None
        or getattr(stub, "__spec__", None) is not None
    ):
        return
    convert_weights = sys.modules.get("torchtune.models.convert_weights")
    if convert_weights is None or not hasattr(convert_weights, "get_mapped_key"):
        return
    if hasattr(convert_weights, "hf_to_tune"):
        return
    names = ("torchtune.models.convert_weights", "torchtune.models", "torchtune")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        # Full import machinery, so editable (meta path finder) installs are seen too.
        found = importlib.util.find_spec("torchtune") is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        sys.modules.update(saved)


def fix_executorch():
    spec = importlib.util.find_spec("executorch")
    if spec is None:
        return
    executorch_location = spec.origin
    if executorch_location is None:
        if not spec.submodule_search_locations:
            return
        executorch_location = list(spec.submodule_search_locations)[0]
    else:
        executorch_location = os.path.split(executorch_location)[0]
    executorch = Path(executorch_location) / "examples" / "models" / "__init__.py"
    if not executorch.exists():
        return

    try:
        with open(executorch, "r", encoding = "utf-8") as f:
            original = f.read()
        text = original
        needs_shim = _executorch_needs_torchtune_get_mapped_key(executorch.parent)
        legacy = _LEGACY_EXECUTORCH_TORCHTUNE_SHIM
        if legacy in text:
            text = text.replace(legacy, _EXECUTORCH_TORCHTUNE_SHIM if needs_shim else "")
        anchor = "from enum import Enum\n\n"
        if needs_shim and _EXECUTORCH_TORCHTUNE_SHIM_MARKER not in text and anchor in text:
            text = text.replace(anchor, anchor + _EXECUTORCH_TORCHTUNE_SHIM, 1)
        if text != original:
            with open(executorch, "w", encoding = "utf-8") as f:
                f.write(text)
            logger.info("Unsloth: Patching Executorch to fix get_mapped_key")
        _drop_loaded_legacy_torchtune_stub()
    except Exception as e:
        logger.info(f"Unsloth: Failed Executorch with error = {str(e)}")


def fix_diffusers_warnings():
    # Silence Flax classes are deprecated and will be removed in Diffusers v1.0.0.
    os.environ["DIFFUSERS_VERBOSITY"] = "error"


def fix_huggingface_hub():
    # huggingface_hub.is_offline_mode got removed, so add it back
    import huggingface_hub
    if not hasattr(huggingface_hub, "is_offline_mode"):
        huggingface_hub.is_offline_mode = lambda: huggingface_hub.constants.HF_HUB_OFFLINE


def fix_triton_compiled_kernel_missing_attrs():
    """
    Triton 3.6.0+ removed direct `num_ctas` and `cluster_dims` attributes from
    CompiledKernel, but torch 2.9.x Inductor still expects them in
    torch/_inductor/runtime/triton_heuristics.py make_launcher() (line ~1757).

    The scope dict eagerly evaluates:
        binary.metadata.num_ctas, *binary.metadata.cluster_dims
    when hasattr(binary, "metadata") is True, but metadata lacks cluster_dims.
    This crashes before reaching the new launch path that doesn't need cta_args.

    Upstream fix: pytorch/pytorch@97bd4db added hasattr guards.
    We monkey-patch CompiledKernel.__init__ to inject the missing attributes
    so the older hasattr(binary, "num_ctas") branch succeeds instead.
    """
    try:
        import torch
    except (ImportError, ModuleNotFoundError):
        return

    try:
        import triton
        import triton.compiler.compiler as triton_compiler
    except (ImportError, ModuleNotFoundError):
        return

    # Only needed for triton >= 3.6.0 with torch < 2.10 (num_ctas only in metadata).
    _ck_cls = triton_compiler.CompiledKernel
    if hasattr(_ck_cls, "num_ctas"):
        return

    _orig_init = _ck_cls.__init__

    def _patched_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        if not hasattr(self, "num_ctas"):
            self.num_ctas = getattr(self.metadata, "num_ctas", 1)
        if not hasattr(self, "cluster_dims") and not hasattr(self, "clusterDims"):
            self.cluster_dims = (1, 1, 1)

    _ck_cls.__init__ = _patched_init
    logger.info(
        "Unsloth: Patched triton CompiledKernel with num_ctas/cluster_dims "
        "for torch.compile compatibility."
    )


def _set_torch_config(config_module, name, value):
    # torch >= 2.12 keeps config assignments per thread; checkpoint recomputes compile on autograd's device thread.
    try:
        from unsloth_zoo.torch_config import set_torch_config
    except Exception:
        setattr(config_module, name, value)
        return
    set_torch_config(config_module, name, value)


def _key_inductor_caches_on_readback_barrier(inductor_config, custom_graph_pass):
    # Warm FX / AOTAutograd caches would return barrier-free kernels: a no-op pass's uuid keys them.
    if custom_graph_pass is None:
        # torch < 2.6 keys no custom pass: skip the FX graph cache rather than reuse racy kernels.
        _set_torch_config(inductor_config, "fx_graph_cache", False)
        return
    marker = "unsloth-inductor-readback-barrier-v1"

    class ReadbackBarrierCacheKey(custom_graph_pass):
        _unsloth_readback_barrier = True

        def __call__(self, graph):
            return None

        def uuid(self):
            return marker

    existing = getattr(inductor_config, "post_grad_custom_post_pass", None)
    if existing is None:
        _set_torch_config(inductor_config, "post_grad_custom_post_pass", ReadbackBarrierCacheKey())
        return
    # A pre-set pass keys the cache by its uuid alone; raw callables / uuid-less passes bypass it.
    if isinstance(existing, (list, tuple)):
        if any(getattr(p, "_unsloth_readback_barrier", False) for p in existing):
            return
        _set_torch_config(
            inductor_config,
            "post_grad_custom_post_pass",
            type(existing)([*existing, ReadbackBarrierCacheKey()]),
        )
        return
    if getattr(existing, "_unsloth_readback_barrier", False):
        return
    if not isinstance(existing, custom_graph_pass) or not existing.uuid():
        return
    base = custom_graph_pass
    try:
        from torch._inductor.custom_graph_pass import CustomInferenceAwareGraphPass
        if isinstance(existing, CustomInferenceAwareGraphPass):
            base = CustomInferenceAwareGraphPass  # called with is_inference=
    except ImportError:
        pass

    class ReadbackBarrierKeyedPass(base):
        _unsloth_readback_barrier = True

        def __init__(self, inner):
            self.inner = inner

        def __call__(self, graph, *args, **kwargs):
            return self.inner(graph, *args, **kwargs)

        def uuid(self):
            # None is the inner pass opting out of the FX cache: keep it, never key a stale graph.
            inner_uuid = self.inner.uuid()
            return None if inner_uuid is None else (marker, inner_uuid)

    _set_torch_config(
        inductor_config, "post_grad_custom_post_pass", ReadbackBarrierKeyedPass(existing)
    )


def fix_inductor_reduction_readback_race():
    """torch < 2.14 Inductor reloads a buffer stored by an earlier loop of the same reduction kernel with no
    barrier, and Triton may give the store and the reload different warps: silently wrong gradients
    (pytorch/pytorch#198562). Backports pytorch/pytorch#190519."""
    try:
        import torch
        from torch._inductor.codegen import triton as triton_codegen
        from torch._inductor import config as inductor_config
        from torch._inductor.virtualized import V
    except Exception:
        return
    kernel = getattr(triton_codegen, "TritonKernel", None)
    deferred_line = getattr(triton_codegen, "DeferredLine", None)
    if kernel is None or deferred_line is None or not hasattr(kernel, "get_load_buffer"):
        return
    if getattr(kernel.load, "_unsloth_readback_barrier", False):
        return
    try:
        if "invalidated_stores" in inspect.getsource(kernel.load):
            return
    except Exception:
        return

    original_load = kernel.load
    original_get_load_buffer = kernel.get_load_buffer

    @functools.wraps(original_load)
    def load(self, name, index, *args, **kwargs):
        previous = self.__dict__.get("_unsloth_readback_name")
        self._unsloth_readback_name = name
        try:
            return original_load(self, name, index, *args, **kwargs)
        finally:
            self._unsloth_readback_name = previous

    @functools.wraps(original_get_load_buffer)
    def get_load_buffer(self, indexing):
        buffer = original_get_load_buffer(self, indexing)
        name = self.__dict__.get("_unsloth_readback_name")
        if name is not None and name in self.cse.invalidated_stores:
            try:
                device = V.graph.get_current_device_or_throw().type
            except Exception:
                device = None
            if device != "cpu":
                buffer.writeline(deferred_line(name, "tl.debug_barrier()"))
                self._unsloth_readback_name = None
        return buffer

    load._unsloth_readback_barrier = True
    kernel.load = load
    kernel.get_load_buffer = get_load_buffer
    try:
        from torch._inductor.custom_graph_pass import CustomGraphPass
    except ImportError:
        CustomGraphPass = None
    _key_inductor_caches_on_readback_barrier(inductor_config, CustomGraphPass)
    logger.info(
        "Unsloth: Patched Inductor to sync before re-reading a buffer stored in a reduction loop."
    )


def fix_inductor_triton_wrapper_eager_vals():
    """torch < 2.13: Inductor asserts equal node counts when tracing a mutating Triton kernel decomposition with
    eager and Inductor values; dynamic shapes can differ (pytorch/pytorch#181735, Gemma2 GEGLU backward). On that
    assertion retrace with Inductor values and attach eager values, as torch >= 2.13 does."""
    try:
        import torch
        from torch._inductor import pattern_matcher as pm
    except Exception:
        return
    match_cls = getattr(pm, "Match", None)
    original = getattr(match_cls, "replace_by_example", None)
    if original is None or getattr(original, "_unsloth_triton_eager_vals", False):
        return
    try:
        source = inspect.getsource(inspect.unwrap(original))
    except Exception:
        return
    # torch >= 2.13 no longer propagates eager values for Triton kernels inside replace_by_example.
    if "graph_with_eager_vals" not in source or "triton_kernel_wrapper_functional" not in source:
        return
    hops = getattr(torch.ops, "higher_order", None)
    functional = getattr(hops, "triton_kernel_wrapper_functional", None)
    mutation = getattr(hops, "triton_kernel_wrapper_mutation", None)
    if functional is None or mutation is None:
        return

    @functools.wraps(original)
    def replace_by_example(self, replacement_fn, args, *rest, **kwargs):
        try:
            return original(self, replacement_fn, args, *rest, **kwargs)
        except AssertionError:
            nodes = getattr(self, "nodes", None) or []
            if len(nodes) != 1 or nodes[0].target is not functional:
                raise
            hop = nodes[0]
            eager = hop.meta.get("eager_input_vals")
            if eager is None:
                raise
        # The failed attempt only traced, so the graph is unchanged.
        graph = hop.graph
        before = set(graph.find_nodes(op = "call_function", target = mutation))
        del hop.meta["eager_input_vals"]
        try:
            out = original(self, replacement_fn, args, *rest, **kwargs)
        except BaseException:
            hop.meta["eager_input_vals"] = eager
            raise
        inserted = [
            n for n in graph.find_nodes(op = "call_function", target = mutation) if n not in before
        ]
        if len(inserted) == 1:
            _, eager_kwargs = eager
            inserted[0].meta["eager_input_vals"] = (
                (),
                {k: v for k, v in eager_kwargs.items() if k != "tensors_to_clone"},
            )
        else:
            logger.warning(
                f"Unsloth: Inductor inserted {len(inserted)} Triton kernel nodes for one decomposition; "
                "their eager-mode strides were not attached."
            )
        STATS_TRITON_EAGER_VALS["fallbacks"] += 1
        return out

    replace_by_example._unsloth_triton_eager_vals = True
    match_cls.replace_by_example = replace_by_example
    logger.info(
        "Unsloth: Patched Inductor's Triton kernel decomposition for dynamic size-1 dims (pytorch#181735)."
    )


STATS_TRITON_EAGER_VALS = {"fallbacks": 0}


def _same_tensor(tensor):
    return tensor


def _detached_tensor(tensor):
    # Saving an op output on its own node forms a cycle gc cannot break; detach avoids leaking.
    return tensor.detach()


def fix_flex_attention_eager_saved_tensor_hooks():
    """Eager flex_attention traces its score_mod backward in create_fw_bw_graph during forward; inside a
    non-reentrant checkpoint (DDP) that trace unpacks through the checkpoint's hooks and restarts the
    recompute mid forward. The traced graph owns no activations, so trace it under our own hooks
    (detaching pack, identity unpack)."""
    try:
        import torch
        flex_hop = importlib.import_module("torch._higher_order_ops.flex_attention")
    except Exception:
        return
    original = getattr(flex_hop, "create_fw_bw_graph", None)
    # Without the getter (torch < 2.7, some 2.7 wheels) the active hooks cannot be read: always use ours.
    top_hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if original is None:
        return
    if getattr(original, "_unsloth_saved_hooks_free", False):
        return

    @functools.wraps(original)
    def create_fw_bw_graph(*args, **kwargs):
        try:
            active = top_hooks is None or top_hooks(False) is not None
        except Exception:
            active = False
        if not active:
            return original(*args, **kwargs)
        hooks = torch.autograd.graph.saved_tensors_hooks(_detached_tensor, _same_tensor)
        try:
            # Raises while saved-tensor hooks are disabled; those calls keep torch's behaviour.
            hooks.__enter__()
        except Exception:
            return original(*args, **kwargs)
        try:
            return original(*args, **kwargs)
        finally:
            hooks.__exit__(None, None, None)

    create_fw_bw_graph._unsloth_saved_hooks_free = True
    create_fw_bw_graph._unsloth_original = original
    flex_hop.create_fw_bw_graph = create_fw_bw_graph


def fix_dynamo_config_thread_visibility():
    """torch 2.12 made torch._dynamo/_inductor config overrides thread-local
    (ContextVars), so `config.recompile_limit = 1024` set on the main thread is
    invisible to the autograd worker threads that run backward. Gradient
    checkpointing recompiles fullgraph gpt-oss kernels there against the default
    limit of 8, raising FailOnRecompileLimitHit at step 0. Mirror direct config
    assignments into the process-global entry default (torch <= 2.11 semantics).
    config.patch(...) and config.load_config(...) also assign via __setattr__ but
    are thread-local by design, so skip mirroring while inside one (tracked per
    thread). No-op below torch 2.12 and on any torch without this internal layout.
    """
    try:
        import torch

        if Version(torch.__version__) < Version("2.12.0"):
            return
        import torch._dynamo.config as _dynamo_config
        from torch.utils._config_module import ConfigModule
        from contextvars import ContextVar
    except Exception:
        return
    try:
        from torch.utils._config_module import _UNSET_SENTINEL as _unset
    except Exception:
        _unset = None

    try:
        probe = getattr(_dynamo_config, "_config", {}).get("recompile_limit", None)
        if probe is None or not isinstance(getattr(probe, "user_override", None), ContextVar):
            # Overrides are not context-local on this torch; nothing to fix.
            return
        original_setattr = ConfigModule.__setattr__
        if getattr(original_setattr, "__unsloth_patched__", False):
            return
    except Exception:
        return

    # functorch too: pp_schedules.split_backward_scope turns donated_buffer off for every thread during a step.
    mirrored_modules = ("torch._dynamo.config", "torch._inductor.config", "torch._functorch.config")

    # Per-thread depth counter keeps config.patch()/load_config() writes off global default.
    import threading

    _scoped_depth = threading.local()

    def _in_scoped_write():
        return getattr(_scoped_depth, "n", 0) > 0

    def _bump(delta):
        _scoped_depth.n = getattr(_scoped_depth, "n", 0) + delta

    original_patch = ConfigModule.patch
    if not getattr(original_patch, "__unsloth_patched__", False):

        @functools.wraps(original_patch)
        def _patched_patch(self, *args, **kwargs):
            ctx = original_patch(self, *args, **kwargs)
            try:
                cls = type(ctx)
                if not getattr(cls, "__unsloth_patch_wrapped__", False):
                    _enter0, _exit0 = cls.__enter__, cls.__exit__

                    def _enter(s, _e = _enter0):
                        _bump(1)
                        try:
                            return _e(s)
                        finally:
                            _bump(-1)

                    def _exit(
                        s,
                        *a,
                        _x = _exit0,
                    ):
                        _bump(1)
                        try:
                            return _x(s, *a)
                        finally:
                            _bump(-1)

                    cls.__enter__, cls.__exit__ = _enter, _exit
                    cls.__unsloth_patch_wrapped__ = True
            except Exception:
                pass
            return ctx

        _patched_patch.__unsloth_patched__ = True
        ConfigModule.patch = _patched_patch

    # load_config restores a saved config by calling setattr per key (thread-local).
    original_load_config = getattr(ConfigModule, "load_config", None)
    if callable(original_load_config) and not getattr(
        original_load_config, "__unsloth_patched__", False
    ):

        @functools.wraps(original_load_config)
        def _patched_load_config(self, *args, **kwargs):
            _bump(1)
            try:
                return original_load_config(self, *args, **kwargs)
            finally:
                _bump(-1)

        _patched_load_config.__unsloth_patched__ = True
        ConfigModule.load_config = _patched_load_config

    # The get_hash() / config view caches are ContextVars too: fresh ones make every thread recompute, else
    # Inductor's FX-graph cache key goes stale (as unsloth_zoo.torch_config._invalidate_caches).
    _cache_vars = (
        ("_hash_dirty_var", True),
        ("_hash_cache_var", None),
        ("_get_dict_dirty_keys_var", None),
        ("_get_dict_cache_var", None),
    )

    def _invalidate_config_caches(module):
        module_dict = module.__dict__
        module_name = module_dict.get("__name__", "torch_config")
        for attr, default in _cache_vars:
            if isinstance(module_dict.get(attr, None), ContextVar):
                original_setattr(module, attr, ContextVar(f"{module_name}.{attr}", default = default))

    # Patch objects torch builds while importing predate the wrapper above: recognise them by caller. On torch 2.16
    # their exit writes the "unset" marker, which as a default reads as True (nested_graph_breaks, wrong gradients).
    _config_file = getattr(getattr(original_setattr, "__code__", None), "co_filename", None)
    _scoped_callers = ("__enter__", "__exit__", "load_config")

    def _from_scoped_caller(frame):
        # An alias re-enters through _patched_setattr, so that frame does not end the walk.
        while frame is not None and (
            frame.f_code.co_filename == _config_file or frame.f_code is _patched_setattr_code
        ):
            if frame.f_code.co_name in _scoped_callers:
                return True
            frame = frame.f_back
        return False

    @functools.wraps(original_setattr)
    def _patched_setattr(self, name, value):
        original_setattr(self, name, value)
        if _in_scoped_write() or (_unset is not None and value is _unset):
            return  # transient patch / load_config write: keep it thread-local
        if _from_scoped_caller(sys._getframe(1)):
            return
        # Aliases (cache_size_limit -> recompile_limit) re-enter with the real name.
        if self.__dict__.get("__name__", None) in mirrored_modules:
            try:
                entry = self.__dict__["_config"].get(name, None)
                if entry is not None and entry.alias is None:
                    entry.default = value
                    # A process-wide value (set_torch_config, TORCHINDUCTOR_* env) shadows default: replace it too.
                    if _unset is not None and entry.env_value_default is not _unset:
                        entry.env_value_default = value
                    _invalidate_config_caches(self)
            except Exception:
                pass

    _patched_setattr_code = _patched_setattr.__code__
    _patched_setattr.__unsloth_patched__ = True
    ConfigModule.__setattr__ = _patched_setattr

    # No replay of existing overrides: it could bake an active config.patch into the default.
    logger.info(
        "Unsloth: Patched torch config modules so dynamo/inductor settings "
        "(e.g. recompile_limit) apply across threads on torch >= 2.12."
    )


def patch_trunc_normal_precision_issue():
    """
    Patch torch.nn.init.trunc_normal_ for low precision tensors to run init in fp32.

    torch.nn.init.trunc_normal_ can saturate at truncation bounds in fp16/bf16 on
    some versions/backends. This was observed in TorchTitan investigations where
    low-precision truncation produced boundary-heavy initialization behavior:
    https://github.com/pytorch/torchtitan/pull/2342

    To avoid that failure mode, initialize into a temporary fp32 tensor, then copy
    back to the original dtype.
    """
    try:
        import torch
    except (ImportError, ModuleNotFoundError):
        return

    if getattr(torch.nn.init, "_unsloth_trunc_normal_patched", False):
        return

    original_trunc_normal = torch.nn.init.trunc_normal_
    if getattr(original_trunc_normal, "__unsloth_trunc_normal_patched__", False):
        torch.nn.init._unsloth_trunc_normal_patched = True
        return

    low_precision_dtypes = {torch.float16, torch.bfloat16}

    def _call_original(target, mean, std, a, b, generator):
        if generator is None:
            return original_trunc_normal(target, mean = mean, std = std, a = a, b = b)
        try:
            return original_trunc_normal(target, mean = mean, std = std, a = a, b = b, generator = generator)
        except TypeError as exc:
            # Older torch versions may not accept a generator keyword argument.
            msg = str(exc).lower()
            if "unexpected keyword argument" in msg and "generator" in msg:
                return original_trunc_normal(target, mean = mean, std = std, a = a, b = b)
            raise

    try:
        from torch.distributed._tensor import DTensor
    except Exception:
        DTensor = None

    @torch.no_grad()
    def _patched_trunc_normal_(
        tensor,
        mean: float = 0.0,
        std: float = 1.0,
        a: float = -2.0,
        b: float = 2.0,
        generator = None,
    ):
        if DTensor is not None and isinstance(tensor, DTensor):
            local_tensor = getattr(tensor, "_local_tensor", None)
            if local_tensor is None:
                return _call_original(tensor, mean, std, a, b, generator)
            if local_tensor.dtype in low_precision_dtypes:
                local_fp32 = local_tensor.float()
                _call_original(local_fp32, mean, std, a, b, generator)
                local_tensor.copy_(local_fp32.to(dtype = local_tensor.dtype))
                return tensor
            return _call_original(tensor, mean, std, a, b, generator)

        if tensor.dtype in low_precision_dtypes:
            tensor_fp32 = tensor.float()
            _call_original(tensor_fp32, mean, std, a, b, generator)
            tensor.copy_(tensor_fp32.to(dtype = tensor.dtype))
            return tensor

        return _call_original(tensor, mean, std, a, b, generator)

    _patched_trunc_normal_.__unsloth_trunc_normal_patched__ = True
    _patched_trunc_normal_._unsloth_original = original_trunc_normal
    torch.nn.init._unsloth_trunc_normal_original = original_trunc_normal
    torch.nn.init.trunc_normal_ = _patched_trunc_normal_
    torch.nn.init._unsloth_trunc_normal_patched = True
    logger.info("Unsloth: Patched torch.nn.init.trunc_normal_ for fp16/bf16 stability.")


def check_vllm_torch_sm100_compatibility():
    """
    Check for incompatible vLLM + torch < 2.9.0 + SM100 (Blackwell) combination.

    vLLM's distributed module (device_communicators) crashes with std::bad_alloc
    when imported on SM100 GPUs (B200/B100) with torch < 2.9.0. This is due to
    C++ code in vLLM's NCCL/distributed layer being incompatible with older
    torch versions on the newer Blackwell architecture.

    This check runs early (before vLLM import) to provide a helpful error message
    instead of a cryptic std::bad_alloc crash.
    """
    if importlib.util.find_spec("vllm") is None:
        return

    try:
        torch_version = Version(importlib_version("torch"))
        if torch_version >= Version("2.9.0"):
            return  # torch >= 2.9.0 is compatible
    except Exception:
        return  # Can't determine torch version, skip check

    try:
        import torch

        if not torch.cuda.is_available():
            return

        has_sm100 = False
        sm100_gpu_name = None
        for i in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(i)
            if major == 10:
                has_sm100 = True
                sm100_gpu_name = torch.cuda.get_device_name(i)
                break

        if not has_sm100:
            return
    except Exception:
        return

    try:
        vllm_version = importlib_version("vllm")
    except Exception:
        vllm_version = "unknown"

    raise RuntimeError(
        f"Unsloth: Incompatible configuration detected.\n\n"
        f"  GPU: {sm100_gpu_name} (SM100 / Blackwell architecture)\n"
        f"  torch version: {torch_version}\n"
        f"  vLLM version: {vllm_version}\n\n"
        f"vLLM's distributed module crashes with std::bad_alloc on SM100 GPUs "
        f"(B200/B100/Blackwell) when using torch < 2.9.0.\n\n"
        f"To fix this, please upgrade torch:\n"
        f"  pip install --upgrade torch>=2.9.0\n\n"
        f"Alternatively, if you don't need vLLM:\n"
        f"  pip uninstall vllm"
    )


def fix_vllm_pdl_blackwell():
    """
    Fix vLLM PDL (Programmatic Dependent Launch) bug on Blackwell GPUs (SM100).

    The issue: vLLM's LoRA Triton kernels use tl.extra.cuda.gdc_wait() for PDL
    optimization on SM90+ GPUs. This fails on SM100 (B200/B100) during CUDA graph
    capture because Triton's pipeliner can't handle gdc_wait in complex kernels.

    See: https://github.com/vllm-project/vllm/issues/30872
    """
    if importlib.util.find_spec("vllm") is None:
        return

    try:
        import torch

        if not torch.cuda.is_available():
            return

        has_sm100 = False
        sm100_gpu_name = None
        for i in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(i)
            if major == 10:
                has_sm100 = True
                sm100_gpu_name = torch.cuda.get_device_name(i)
                break

        if not has_sm100:
            return
    except Exception:
        return

    def _spec_exists(name):
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, OSError, ModuleNotFoundError, ValueError):
            return False

    has_utils = _spec_exists("vllm.lora.ops.triton_ops.utils")
    has_expand_op = _spec_exists("vllm.lora.ops.triton_ops.lora_expand_op")
    has_shrink_op = _spec_exists("vllm.lora.ops.triton_ops.lora_shrink_op")

    if not has_utils and not has_expand_op and not has_shrink_op:
        # Old vLLM version without PDL support: nothing to patch.
        return

    VLLM_PDL_FIX_VERSION = "0.15.0"
    try:
        vllm_version = Version(importlib_version("vllm"))
        if vllm_version >= Version(VLLM_PDL_FIX_VERSION):
            logger.info(
                f"Unsloth: SM100 ({sm100_gpu_name}) detected but vLLM {vllm_version} "
                f"should include PDL fix - skipping workaround"
            )
            return
    except Exception as e:
        logger.debug(f"Unsloth: vLLM version check failed ({e}), applying PDL workaround.")

    os.environ["TRITON_DISABLE_PDL"] = "1"

    def fake_supports_pdl(*args, **kwargs):
        return False

    patched = []
    patched_names = set()

    def _record_patch(name):
        if name not in patched_names:
            patched.append(name)
            patched_names.add(name)

    # Patch the source module (utils.py) where supports_pdl is defined, and clear its @lru_cache to avoid stale results.
    try:
        utils_module = importlib.import_module("vllm.lora.ops.triton_ops.utils")
        if hasattr(utils_module, "supports_pdl"):
            original_fn = utils_module.supports_pdl
            if hasattr(original_fn, "cache_clear"):
                original_fn.cache_clear()
            utils_module.supports_pdl = fake_supports_pdl
            _record_patch("utils")
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass

    # Also patch consumer modules that imported supports_pdl before this ran.
    consumer_modules = {
        "lora_expand_op": "vllm.lora.ops.triton_ops.lora_expand_op",
        "lora_shrink_op": "vllm.lora.ops.triton_ops.lora_shrink_op",
        "fused_moe_lora_op": "vllm.lora.ops.triton_ops.fused_moe_lora_op",
    }
    for name, path in consumer_modules.items():
        try:
            module = importlib.import_module(path)
            if hasattr(module, "supports_pdl"):
                module.supports_pdl = fake_supports_pdl
                _record_patch(name)
        except (ImportError, ModuleNotFoundError, AttributeError):
            pass

    # Patch any additional already-loaded triton ops consumers that expose supports_pdl.
    for module_name, module in tuple(sys.modules.items()):
        if not module_name.startswith("vllm.lora.ops.triton_ops."):
            continue
        if module is None or not hasattr(module, "supports_pdl"):
            continue
        module.supports_pdl = fake_supports_pdl
        _record_patch(module_name.rsplit(".", 1)[-1])

    if patched:
        logger.info(
            f"Unsloth: Applied PDL fix for SM100 ({sm100_gpu_name}) - patched: {', '.join(patched)}"
        )
    else:
        # Just set the env var: vLLM might be an older version without supports_pdl.
        logger.info(f"Unsloth: Set TRITON_DISABLE_PDL=1 for SM100 ({sm100_gpu_name})")


_SDPA_CUDNN_D256_FLAG = "_unsloth_avoids_cudnn_d256_masked_backward"
_SDPA_CUDNN_D256_WARNED = False


# SM90 is guarded only below cuDNN 9.24: 9.24 and 9.26 matched fp32 on the masked shapes tried; older is unmeasured.
_SDPA_CUDNN_D256_MAJORS = (10,)
_SDPA_CUDNN_D256_SM90_MIN_CUDNN = 92400


def _sdpa_cudnn_d256_guarded(major, cudnn_version):
    if major in _SDPA_CUDNN_D256_MAJORS:
        return True
    if major == 9:
        return cudnn_version is None or int(cudnn_version) < _SDPA_CUDNN_D256_SM90_MIN_CUDNN
    return False


def _sdpa_cudnn_d256_sm100_devices():
    try:
        import torch

        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return frozenset()
        cudnn_version = torch.backends.cudnn.version()
        return frozenset(
            i
            for i in range(torch.cuda.device_count())
            if _sdpa_cudnn_d256_guarded(torch.cuda.get_device_capability(i)[0], cudnn_version)
        )
    except Exception:
        return frozenset()


def _sdpa_needs_cudnn_d256_detour(sm100_devices, query, key, attn_mask):
    import torch

    if attn_mask is None or not torch.is_grad_enabled():
        return False
    if not isinstance(query, torch.Tensor) or not query.is_cuda:
        return False
    dtype = query.dtype
    # CUDA autocast casts fp32 SDPA inputs (e.g. DoRA-promoted Q/K/V) to half before dispatch.
    if dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if query.shape[-1] != 256:
        return False
    if not (query.requires_grad or (isinstance(key, torch.Tensor) and key.requires_grad)):
        return False
    return query.device.index in sm100_devices


def fix_cudnn_sdpa_d256_masked_backward():
    """Run masked head_dim-256 SDPA training without cuDNN attention on SM100.

    torch 2.14 (cuDNN 9.24) first dispatches such calls to cuDNN, whose backward returns NaN dQ
    (bf16 / fp16) on SM100. UNSLOTH_ALLOW_CUDNN_SDPA_D256=1 opts out.
    """
    if os.environ.get("UNSLOTH_ALLOW_CUDNN_SDPA_D256", "0") == "1":
        return
    sm100_devices = _sdpa_cudnn_d256_sm100_devices()
    if not sm100_devices:
        return
    try:
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception as e:
        logger.info(f"Unsloth: Skipping the cuDNN SDPA head_dim 256 fix ({e})")
        return
    if getattr(F.scaled_dot_product_attention, _SDPA_CUDNN_D256_FLAG, False):
        return

    original = F.scaled_dot_product_attention
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    @functools.wraps(original)
    def scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask = None,
        *args,
        **kwargs,
    ):
        global _SDPA_CUDNN_D256_WARNED
        if _sdpa_needs_cudnn_d256_detour(sm100_devices, query, key, attn_mask):
            if not torch.compiler.is_compiling():
                if not _SDPA_CUDNN_D256_WARNED:
                    _SDPA_CUDNN_D256_WARNED = True
                    logger.warning(
                        "Unsloth: head_dim 256 attention with a mask is training on an SM100 GPU (or SM90 on cuDNN < 9.24); "
                        "running it without cuDNN attention, whose backward returns NaN gradients "
                        "there (set UNSLOTH_ALLOW_CUDNN_SDPA_D256=1 to keep cuDNN)."
                    )
            with sdpa_kernel(backends):
                return original(query, key, value, attn_mask, *args, **kwargs)
        return original(query, key, value, attn_mask, *args, **kwargs)

    scaled_dot_product_attention.__wrapped__ = original
    setattr(scaled_dot_product_attention, _SDPA_CUDNN_D256_FLAG, True)
    F.scaled_dot_product_attention = scaled_dot_product_attention
    logger.info(
        "Unsloth: SM100 GPU (or SM90 on cuDNN < 9.24) found; masked head_dim 256 SDPA training will avoid cuDNN attention "
        f"(devices {sorted(sm100_devices)})"
    )


_SDPA_GRAD_LAYOUT_FLAG = "_unsloth_gives_sdpa_backward_the_output_layout"
_SDPA_GRAD_LAYOUT_FUNCTION = []
# Eager outputs whose backward is cuDNN's; flash / efficient / math outputs stay untouched.
_SDPA_GRAD_LAYOUT_NODES = frozenset(("ScaledDotProductCudnnAttentionBackward0",))


def _cudnn_sdpa_backward_cache_ignores_grad_layout(torch_version, cudnn_version):
    """torch 2.6 - 2.13 key the cuDNN backward plan without grad_output strides (fixed in
    pytorch/pytorch#191576); cuDNN < 9.5.1 always copies grad_output to the output layout."""
    try:
        torch_version = TrueVersion(TrueVersion(str(torch_version)).base_version)
    except Exception:
        return False
    if not (TrueVersion("2.6") <= torch_version < TrueVersion("2.14")):
        return False
    return cudnn_version is not None and int(cudnn_version) >= 90501


def _sdpa_grad_to_layout(stride, grad):
    if grad.stride() == stride:
        return grad
    return grad.new_empty_strided(grad.size(), stride).copy_(grad)


def _sdpa_grad_layout_function():
    if _SDPA_GRAD_LAYOUT_FUNCTION:
        return _SDPA_GRAD_LAYOUT_FUNCTION[0]
    import torch

    try:
        import torch._dynamo.config as dynamo_config

        # torch 2.6 Dynamo bans grad.stride() in a traced backward: a graph break per SDPA call.
        stride_banned = "stride" in dynamo_config._autograd_backward_strict_mode_banned_ops
    except Exception:
        stride_banned = False

    class _GradInOutputLayout(torch.autograd.Function):
        # setup_context + generate_vmap_rule: torch.func.grad / vmap / jacrev keep working.
        generate_vmap_rule = True

        @staticmethod
        def forward(out):
            # Not a view: view outputs reject in-place consumers; Inductor drops the clone.
            return out.clone()

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.out_stride = inputs[0].stride()

        @staticmethod
        def backward(ctx, grad):
            if stride_banned and torch.compiler.is_compiling():
                return grad.new_empty_strided(grad.size(), ctx.out_stride).copy_(grad)
            return _sdpa_grad_to_layout(ctx.out_stride, grad)

    _SDPA_GRAD_LAYOUT_FUNCTION.append(_GradInOutputLayout)
    return _GradInOutputLayout


def fix_cudnn_sdpa_backward_grad_layout():
    """Force SDPA grad_output into the output's layout, which the plan key does cover, so two
    same-shape backwards with different grad layouts cannot share a stale plan (wrong grads)."""
    if os.environ.get("UNSLOTH_SKIP_CUDNN_SDPA_GRAD_LAYOUT_FIX", "0") == "1":
        return
    try:
        import torch
        import torch.nn.functional as F

        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return
        if not _cudnn_sdpa_backward_cache_ignores_grad_layout(
            torch.__version__, torch.backends.cudnn.version()
        ):
            return
        grad_in_output_layout = _sdpa_grad_layout_function()
    except Exception as e:
        logger.info(f"Unsloth: Skipping the cuDNN SDPA backward layout fix ({e})")
        return
    if getattr(F.scaled_dot_product_attention, _SDPA_GRAD_LAYOUT_FLAG, False):
        return

    original = F.scaled_dot_product_attention

    @functools.wraps(original)
    def scaled_dot_product_attention(*args, **kwargs):
        out = original(*args, **kwargs)
        # Plain tensors only: a DTensor gradient cannot be copied into a plain empty_strided buffer.
        if type(out) is torch.Tensor and out.requires_grad and out.is_cuda and not out.is_nested:
            if torch.compiler.is_compiling():
                # Dynamo graph-breaks on a hook on an intermediate; the Function traces inline.
                return grad_in_output_layout.apply(out)
            if type(out.grad_fn).__name__ in _SDPA_GRAD_LAYOUT_NODES:
                # A Function output is a view that in-place ops reject, so use a hook instead.
                out.register_hook(functools.partial(_sdpa_grad_to_layout, out.stride()))
        return out

    scaled_dot_product_attention.__wrapped__ = original
    setattr(scaled_dot_product_attention, _SDPA_GRAD_LAYOUT_FLAG, True)
    F.scaled_dot_product_attention = scaled_dot_product_attention
    logger.info(
        f"Unsloth: torch {torch.__version__} reuses cuDNN SDPA backward plans across gradient "
        "layouts; SDPA gradients are given the output's layout"
    )


_SDPA_CUDNN_KNOWN_BAD_FLAG = "_unsloth_avoids_cudnn_sdpa_known_bad_shapes"
_SDPA_CUDNN_KNOWN_BAD_WARNED = set()
# Backend flags are process-wide: refcount wrapped calls in flight so overlapping calls never see cuDNN back on early.
_SDPA_CUDNN_HELD = [0]
_SDPA_CUDNN_LOCK = threading.Lock()
_SDPA_CUDNN_DECODE = "decode"
_SDPA_CUDNN_DQ_NAN = "dq_nan"


def _torch_release(torch_version):
    try:
        return TrueVersion(TrueVersion(str(torch_version)).base_version)
    except Exception:
        return None


def _cudnn_sdpa_decode_corrupts(torch_version, cudnn_version, capability):
    """pytorch#193893: cuDNN 9.19 - 9.25.0 (not 9.24.1) one-row decode on SM 10.x / 11.x is wrong.
    torch 2.14 refuses it (pytorch#194963); <= 2.13 cu128+ wheels ship 9.19 / 9.20."""
    release = _torch_release(torch_version)
    if release is None or release >= TrueVersion("2.14") or cudnn_version is None:
        return False
    cudnn_version = int(cudnn_version)
    if cudnn_version < 91900 or cudnn_version > 92500 or 92400 < cudnn_version < 92500:
        return False
    return int(capability[0]) in (10, 11)


def _cudnn_sdpa_dq_nan(torch_version, cudnn_version, capability):
    """pytorch#196678: cuDNN < 9.26 on SM90 gives NaN dQ for non-causal s_kv % 128 == 64.
    torch 2.15 refuses it (pytorch#196861)."""
    release = _torch_release(torch_version)
    if release is None or release >= TrueVersion("2.15") or cudnn_version is None:
        return False
    return int(cudnn_version) < 92600 and tuple(int(x) for x in capability[:2]) == (9, 0)


def _sdpa_cudnn_known_bad_devices():
    try:
        import torch

        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return frozenset(), frozenset()
        cudnn_version = torch.backends.cudnn.version()
        capabilities = [
            torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())
        ]
    except Exception:
        return frozenset(), frozenset()
    decode = frozenset(
        i
        for i, cap in enumerate(capabilities)
        if _cudnn_sdpa_decode_corrupts(torch.__version__, cudnn_version, cap)
    )
    dq_nan = frozenset(
        i
        for i, cap in enumerate(capabilities)
        if _cudnn_sdpa_dq_nan(torch.__version__, cudnn_version, cap)
    )
    return decode, dq_nan


def _sdpa_cudnn_dq_nan_length(key):
    # Compiling: _sdpa_cudnn_off tests the value, so a dynamic length adds no guard.
    import torch
    return torch.compiler.is_compiling() or key.shape[-2] % 128 == 64


def _sdpa_cudnn_known_bad(decode_devices, dq_devices, query, key, is_causal):
    """The known cuDNN bug this call would hit, mirroring torch's later guards; None if none."""
    import torch

    if not getattr(query, "is_cuda", False) or getattr(query, "is_nested", False):
        return None
    index = query.device.index
    if index not in decode_devices and index not in dq_devices:
        return None
    dtype = query.dtype
    # Autocast casts fp32 SDPA inputs to half before dispatch.
    if dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    if dtype not in (torch.float16, torch.bfloat16) or query.dim() < 2:
        return None
    if index in decode_devices and query.shape[-2] == 1:
        return _SDPA_CUDNN_DECODE
    if (
        index in dq_devices
        and not is_causal
        and query.requires_grad
        and torch.is_grad_enabled()
        and getattr(key, "dim", lambda: 0)() >= 2
        and _sdpa_cudnn_dq_nan_length(key)
    ):
        return _SDPA_CUDNN_DQ_NAN
    return None


class _SdpaCudnnPolicy(types.ModuleType):
    """Dynamo folds SDPA backend flags without a guard, but guards a module attribute by value:
    reading the policy here makes a compiled graph recompile when the policy flips its backend."""

    @property
    def cudnn_off(self):
        import torch
        cuda = torch.backends.cuda
        # A held switch counts as on, so another thread's matching call also takes it.
        return (cuda.cudnn_sdp_enabled() or _SDPA_CUDNN_HELD[0] > 0) and (
            cuda.flash_sdp_enabled() or cuda.mem_efficient_sdp_enabled() or cuda.math_sdp_enabled()
        )


_SDPA_CUDNN_POLICY = _SdpaCudnnPolicy("unsloth_sdpa_cudnn_policy")


def _sdpa_cudnn_off(key_length = None):
    """Turn cuDNN SDPA off unless it is the only backend; a symbolic key_length counts as a hit.
    The count rises before the flag drops, so an unlocked policy read never sees cuDNN off."""
    import torch

    if not (key_length is None or isinstance(key_length, torch.SymInt) or key_length % 128 == 64):
        return False
    with _SDPA_CUDNN_LOCK:
        if _SDPA_CUDNN_HELD[0] == 0 and not _SDPA_CUDNN_POLICY.cudnn_off:
            return False
        _SDPA_CUDNN_HELD[0] += 1
        if _SDPA_CUDNN_HELD[0] == 1:
            torch._C._set_sdp_use_cudnn(False)
    return True


def _sdpa_cudnn_restore(switch):
    import torch
    if not switch:
        return
    with _SDPA_CUDNN_LOCK:
        if _SDPA_CUDNN_HELD[0] == 1:
            torch._C._set_sdp_use_cudnn(True)
        _SDPA_CUDNN_HELD[0] -= 1


_SDPA_CUDNN_ORIGINALS = {}  # str token -> wrapped SDPA (a graph constant, unlike a function)
_SDPA_CUDNN_MESSAGES = {
    _SDPA_CUDNN_DECODE: "single-token decode on this Blackwell GPU (cuDNN 9.19 - 9.25.0 "
    "returns wrong attention there, pytorch#193893)",
    _SDPA_CUDNN_DQ_NAN: "training with a key length of 64 mod 128 on this H100 / H200 (cuDNN "
    "< 9.26 returns NaN query gradients there, pytorch#196678)",
}


def _sdpa_without_cudnn(token, bug, key_length, query, key, value, *args, **kwargs):
    """allow_in_graph: one eager-graph node whose finally runs even if SDPA raises; AOTAutograd
    traces through it, so the traced SDPA avoids cuDNN."""
    import torch

    switch = _sdpa_cudnn_off(key_length)
    try:
        if switch and not torch.compiler.is_compiling() and bug not in _SDPA_CUDNN_KNOWN_BAD_WARNED:
            _SDPA_CUDNN_KNOWN_BAD_WARNED.add(bug)
            logger.warning(
                f"Unsloth: running SDPA without cuDNN attention for {_SDPA_CUDNN_MESSAGES[bug]}. "
                "Upgrade to torch 2.15 / cuDNN 9.26, or set UNSLOTH_ALLOW_BUGGY_CUDNN_SDPA=1."
            )
        return _SDPA_CUDNN_ORIGINALS[token](query, key, value, *args, **kwargs)
    finally:
        _sdpa_cudnn_restore(switch)


def fix_cudnn_sdpa_known_bad_shapes():
    """Keep SDPA off cuDNN for the calls torch 2.14 / 2.15 later refuse (pytorch#193893, #196678),
    only when a visible device is affected and another backend is enabled.
    UNSLOTH_ALLOW_BUGGY_CUDNN_SDPA=1 opts out."""
    if os.environ.get("UNSLOTH_ALLOW_BUGGY_CUDNN_SDPA", "0") == "1":
        return
    decode_devices, dq_devices = _sdpa_cudnn_known_bad_devices()
    if not decode_devices and not dq_devices:
        return
    try:
        import torch
        import torch._dynamo
        import torch.nn.functional as F
    except Exception as e:
        logger.info(f"Unsloth: Skipping the cuDNN SDPA known-bad-shape fix ({e})")
        return
    if getattr(F.scaled_dot_product_attention, _SDPA_CUDNN_KNOWN_BAD_FLAG, False):
        return

    # Switch, SDPA and restore stay one graph call: a trailing restore node would be skipped on a raise.
    torch._dynamo.allow_in_graph(_sdpa_without_cudnn)
    original = F.scaled_dot_product_attention
    token = f"sdpa_{len(_SDPA_CUDNN_ORIGINALS)}"  # a str: Dynamo may make an int symbolic
    _SDPA_CUDNN_ORIGINALS[token] = original

    @functools.wraps(original)
    def scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask = None,
        dropout_p = 0.0,
        is_causal = False,
        *args,
        **kwargs,
    ):
        bug = _sdpa_cudnn_known_bad(decode_devices, dq_devices, query, key, is_causal)
        # Compiled, this policy read is a guard.
        if bug is not None and _SDPA_CUDNN_POLICY.cudnn_off:
            key_length = key.shape[-2] if bug == _SDPA_CUDNN_DQ_NAN else None
            return _sdpa_without_cudnn(
                token, bug, key_length, query, key, value, attn_mask, dropout_p, is_causal,
                *args, **kwargs,
            )  # fmt: skip
        return original(query, key, value, attn_mask, dropout_p, is_causal, *args, **kwargs)

    scaled_dot_product_attention.__wrapped__ = original
    setattr(scaled_dot_product_attention, _SDPA_CUDNN_KNOWN_BAD_FLAG, True)
    F.scaled_dot_product_attention = scaled_dot_product_attention
    logger.info(
        "Unsloth: cuDNN SDPA known-bad shapes avoided "
        f"(decode devices {sorted(decode_devices)}, NaN dQ devices {sorted(dq_devices)})"
    )


_ROCM_CONCRETE_GFX_ARCH = re.compile(r"^gfx[0-9][0-9a-f]{2,4}$")
_ROCM_KERNEL_PACK_NAME = re.compile(r"^torch_(.+)\.kpack$", re.IGNORECASE)


def _rocm_torch_kernel_arches(torch):
    """Arches this torch has kernels for: get_arch_list() narrowed to shipped .kpack packs; None if unknown."""
    try:
        tokens = {str(a).split(":")[0].strip().lower() for a in (torch.cuda.get_arch_list() or ())}
        tokens.discard("")
        if not tokens or any(not _ROCM_CONCRETE_GFX_ARCH.match(t) for t in tokens):
            return None
        pack_dir = Path(torch.__file__).parent / ".kpack"
        if pack_dir.is_dir():
            packs = set()
            for entry in pack_dir.iterdir():
                match = _ROCM_KERNEL_PACK_NAME.match(entry.name)
                if match:
                    packs.add(match.group(1).lower())
            if packs and all(_ROCM_CONCRETE_GFX_ARCH.match(p) for p in packs):
                tokens &= packs
        return tokens
    except Exception:
        return None


def _rocm_device_lacks_torch_kernels(torch, device, arch):
    arch = str(arch or "").split(":")[0].strip().lower()
    covered = _rocm_torch_kernel_arches(torch)
    if not arch or covered is None or arch in covered:
        return False
    usable = []
    try:
        for i in range(torch.cuda.device_count()):
            other = str(getattr(torch.cuda.get_device_properties(i), "gcnArchName", ""))
            other = other.split(":")[0].strip().lower()
            if other in covered:
                usable.append(f"{i} ({other})")
    except Exception:
        pass
    hint = " Reinstall Unsloth for this GPU."
    if usable:
        # Torch ordinals index into an existing mask, so name the id HIP itself was given.
        ordinal = int(usable[0].split()[0])
        mask = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = [x.strip() for x in mask.split(",")] if mask else None
        hip_id = str(ordinal) if ids is None else (ids[ordinal] if ordinal < len(ids) else None)
        hint = (
            f" Set HIP_VISIBLE_DEVICES to {hip_id} before starting Python to use "
            f"GPU {usable[0]} instead."
            if hip_id
            else f" Make GPU {usable[0]} the only visible device before starting Python."
        )
    logger.warning(
        f"Unsloth: GPU {device.index} ({arch}) cannot run this PyTorch build, which has kernels for "
        f"{', '.join(sorted(covered))} only, so anything run on it will crash.{hint}"
    )
    return True


def _rocm_windows_broken_sdpa_backends():
    """Fused SDPA backends ("flash", "mem_efficient") failing on this process's Windows ROCm GPU.

    torch 2.11.0+rocm7.14.1 on gfx1151 fails every fused call (hipErrorInvalidValue), raised only
    by the next checked launch, so each probe ends in one and is compared against math.
    """
    if sys.platform != "win32":
        return []
    try:
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # Some AMD wheels tag only __version__, so torch.version.hip alone misses them.
        is_rocm = bool(getattr(torch.version, "hip", None)) or _is_rocm_torch_build()
        if not is_rocm or not torch.cuda.is_available():
            return []
    except Exception:
        return []

    def attend(device, backend):
        g = torch.Generator(device = device).manual_seed(0)
        q, k, v = (
            torch.randn(1, 2, 16, 64, device = device, dtype = dtype, generator = g) for _ in range(3)
        )
        q.requires_grad_(True)
        with sdpa_kernel([backend]):
            out = F.scaled_dot_product_attention(q, k, v, is_causal = True)
            out = out.float()  # checked launch: a failed attention launch raises here
            out.sum().backward()
        dq = q.grad.float()
        dq.sum().item()
        return torch.cat([out.detach().flatten(), dq.flatten()])

    # Only this process's device: probing every visible GPU would open a HIP context on each.
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        from .device_type import arch_lacks_bf16
        arch = torch.cuda.get_device_properties(device).gcnArchName
    except Exception:
        arch_lacks_bf16, arch = (lambda _: True), None
    # Probing a device the wheel has no kernels for kills the process instead of raising.
    if _rocm_device_lacks_torch_kernels(torch, device, arch):
        return []
    # gfx10 claims bf16 it lacks (device_type.arch_lacks_bf16); fp16 is safe everywhere.
    dtype = torch.float16 if arch_lacks_bf16(arch) else torch.bfloat16
    broken = []
    # An import under inference_mode would leave nothing to backpropagate through.
    with torch.inference_mode(False), torch.enable_grad():
        try:
            reference = attend(device, SDPBackend.MATH)
        except Exception:
            return []  # math fails too: nothing to learn about the fused kernels
        for name, backend in (
            ("flash", SDPBackend.FLASH_ATTENTION),
            ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
        ):
            try:
                ok = torch.allclose(attend(device, backend), reference, atol = 2e-2, rtol = 2e-2)
            except Exception as e:
                ok = "No available kernel" in str(e)
            if not ok:
                broken.append(name)
    return broken


def fix_rocm_windows_fused_sdpa():
    """Turn off fused SDPA backends that fail on this Windows ROCm GPU, so attention uses math.

    Probe-gated, so it is a no-op once the kernels work. UNSLOTH_ALLOW_ROCM_FUSED_SDPA=1 opts out.
    """
    if os.environ.get("UNSLOTH_ALLOW_ROCM_FUSED_SDPA", "0") == "1":
        return
    broken = _rocm_windows_broken_sdpa_backends()
    if not broken:
        return
    try:
        import torch
        if "flash" in broken:
            torch.backends.cuda.enable_flash_sdp(False)
        if "mem_efficient" in broken:
            torch.backends.cuda.enable_mem_efficient_sdp(False)
    except Exception as e:
        logger.info(f"Unsloth: Skipping the Windows ROCm SDPA fix ({e})")
        return
    names = " or ".join("flash" if b == "flash" else "memory-efficient" for b in broken)
    fallback = "the math kernel" if len(broken) == 2 else "the remaining kernels"
    logger.warning(
        f"Unsloth: this Windows ROCm torch cannot run {names} attention; using {fallback} "
        "instead (set UNSLOTH_ALLOW_ROCM_FUSED_SDPA=1 to keep them)."
    )


# Shared with Studio's studio/backend/core/_rocm_wide_head_sdpa.py: whichever installs first wins. The value keeps the
# name from when only Windows was guarded, so a Core and a Studio of different age still see each other's guard.
_ROCM_WIDE_HEAD_FLAG = "_unsloth_windows_rocm_wide_head_guard"
ROCM_WIDEST_FUSED_HEAD_DIM = 256
# Device types the guard pins; ROCm GPUs are "cuda" in torch. Tests add "cpu" to compile on CPU.
_ROCM_WIDE_HEAD_DEVICE_TYPES = ("cuda",)


def _is_windows_rocm_torch():
    """Windows host whose torch is a ROCm build (torch.version.hip, or only a +rocm version tag)."""
    return sys.platform == "win32" and _torch_is_rocm()


def _torch_is_rocm():
    try:
        import torch
    except Exception:
        return False
    return _is_rocm_torch(torch)


def raise_open_file_limit(want = 65536):
    """ROCm torch keeps every compiled kernel's file open, so long runs pass the usual soft limit of 1024."""
    if (
        sys.platform != "linux"
        or os.environ.get("UNSLOTH_RAISE_FILE_LIMIT", "1") == "0"
        or not _torch_is_rocm()
    ):
        return
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, OSError, ValueError):
        pass


def _sdpa_has_flag(fn, flag):
    """``flag`` on ``fn`` or anything it wraps (later SDPA wrappers keep ``__wrapped__``)."""
    for _ in range(32):
        if fn is None:
            return False
        if getattr(fn, flag, False):
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


def _sdpa_head_too_wide(query, value):
    """Shape and device reads only: a compiled graph specializes on them, no graph break."""
    import torch
    return (
        isinstance(query, torch.Tensor)
        and query.device.type in _ROCM_WIDE_HEAD_DEVICE_TYPES
        and max(
            query.shape[-1], value.shape[-1] if isinstance(value, torch.Tensor) else 0
        ) > ROCM_WIDEST_FUSED_HEAD_DIM
    )  # fmt: skip


_ROCM_WIDE_HEAD_ORIGINALS = {}  # str token -> wrapped SDPA (a graph constant, unlike a function)


# Backend flags are process-wide: the first wide-head call in flight saves them and pins math, the last restores them,
# so an overlapping call (another thread) never sees the fused kernels back early nor saves the math-only state.
_ROCM_WIDE_HEAD_HELD = [0, None]  # calls in flight, the backends saved by the first
_ROCM_WIDE_HEAD_LOCK = threading.Lock()


def _rocm_math_on():
    from torch.nn.attention import SDPBackend, _cur_sdpa_kernel_backends, _sdpa_kernel
    with _ROCM_WIDE_HEAD_LOCK:
        if _ROCM_WIDE_HEAD_HELD[0] == 0:
            _ROCM_WIDE_HEAD_HELD[1] = _cur_sdpa_kernel_backends()
        # Re-pinned on every entry: another thread's sdpa_kernel may have changed the flags since the first.
        _sdpa_kernel([SDPBackend.MATH])
        _ROCM_WIDE_HEAD_HELD[0] += 1


def _rocm_math_off():
    from torch.nn.attention import _sdpa_kernel
    with _ROCM_WIDE_HEAD_LOCK:
        _ROCM_WIDE_HEAD_HELD[0] -= 1
        if _ROCM_WIDE_HEAD_HELD[0] == 0:
            _sdpa_kernel(_ROCM_WIDE_HEAD_HELD[1])
            _ROCM_WIDE_HEAD_HELD[1] = None


def _linux_may_have_gfx11(nodes = "/sys/class/kfd/kfd/topology/nodes"):
    """From sysfs and the environment, so importing opens no GPU context. False only if no card here can be gfx11."""
    for name, value in os.environ.items():
        if name.startswith("HSA_OVERRIDE_GFX_VERSION") and value.strip().startswith("11."):
            return True
    if os.path.exists("/dev/dxg"):
        return True  # WSL has no KFD topology
    try:
        for node in os.listdir(nodes):
            with open(os.path.join(nodes, node, "properties"), encoding = "utf-8") as f:
                version = re.search(r"\bgfx_target_version\s+(\d+)\b", f.read())
            if version and int(version.group(1)) // 10000 == 11:
                return True
        return False
    except (OSError, UnicodeDecodeError):  # no topology, or a node the container hides
        return os.path.exists("/dev/kfd")


_ROCM_WIDE_HEAD_VERDICT = {}  # cuda index -> its fused kernels take a wide head and get it wrong


def _torch_refuses_wide_heads(device):
    """Whether this torch turns head dim 512 down by itself: a dispatch query, no kernel runs. None: cannot tell now."""
    import torch

    cuda = torch.backends.cuda

    def both_on():
        return cuda.flash_sdp_enabled() and cuda.mem_efficient_sdp_enabled()

    with _ROCM_WIDE_HEAD_LOCK:
        if _ROCM_WIDE_HEAD_HELD[0] or not both_on():
            return None
        q = torch.empty(1, 1, 16, 512, device = device, dtype = torch.float16)
        params = cuda.SDPAParams(q, q, q, None, 0.0, False, False)
        if cuda.can_use_flash_attention(params, False) or cuda.can_use_efficient_attention(
            params, False
        ):
            return False
        return True if both_on() else None


def _rocm_wide_heads_untrusted(device):
    """Windows ROCm: always. Linux: on a gfx11 card, unless this torch refuses such heads itself (the call then stays
    exactly as it was). By architecture, not by a probe, which can pass by luck. Unknown: True."""
    if sys.platform == "win32" or device.type != "cuda":
        return True
    verdict = _ROCM_WIDE_HEAD_VERDICT.get(device.index)
    if verdict is not None:
        return verdict
    try:
        import torch

        props = torch.cuda.get_device_properties(device)
        arch = ""
        for attr in ("gcnArchName", "gcn_arch_name", "arch_name", "gfx_arch_name"):
            arch = arch or str(getattr(props, attr, "") or "").strip().lower()
        refuses = _torch_refuses_wide_heads(device) if arch.startswith("gfx11") else None
        if not arch or (arch.startswith("gfx11") and refuses is None):
            return True
    except Exception:
        return True
    verdict = arch.startswith("gfx11") and not refuses
    _ROCM_WIDE_HEAD_VERDICT[device.index] = verdict
    if verdict:
        logger.warning(
            f"Unsloth: PyTorch {torch.__version__} computes attention heads wider than "
            f"{ROCM_WIDEST_FUSED_HEAD_DIM} wrongly on {arch.split(':')[0]}, so they run on the exact math kernel, "
            "which is slower and needs more memory on long inputs."
        )
    return verdict


def _sdpa_math_only(token, query, key, value, *args, **kwargs):
    """allow_in_graph so the restore uses run-time backends; inlined it would restore trace-time ones.
    The card is judged in here too, so a compiled graph neither breaks nor guards on it."""
    if not _rocm_wide_heads_untrusted(query.device):
        return _ROCM_WIDE_HEAD_ORIGINALS[token](query, key, value, *args, **kwargs)
    _rocm_math_on()
    try:
        return _ROCM_WIDE_HEAD_ORIGINALS[token](query, key, value, *args, **kwargs)
    finally:
        _rocm_math_off()


def rocm_wide_head_sdpa(sdpa):
    """``sdpa`` with heads wider than 256 pinned to math where the fused kernels get them wrong
    (_rocm_wide_heads_untrusted); already guarded -> ``sdpa`` itself."""
    if _sdpa_has_flag(sdpa, _ROCM_WIDE_HEAD_FLAG):
        return sdpa
    import torch
    import torch._dynamo
    from torch.overrides import handle_torch_function, has_torch_function

    torch._dynamo.allow_in_graph(_sdpa_math_only)
    token = f"sdpa_{len(_ROCM_WIDE_HEAD_ORIGINALS)}"  # a str: Dynamo may make an int symbolic
    _ROCM_WIDE_HEAD_ORIGINALS[token] = sdpa

    @functools.wraps(sdpa)
    def scaled_dot_product_attention(query, key, value, *args, **kwargs):
        # Modes see F.sdpa, so F matchers match; subclasses use torch builtin (nested jagged).
        if (
            not torch.compiler.is_compiling()
            and torch._C._is_torch_function_mode_enabled()
            and has_torch_function((query, key, value))
        ):
            return handle_torch_function(
                scaled_dot_product_attention,
                (query, key, value),
                query,
                key,
                value,
                *args,
                **kwargs,
            )
        if _sdpa_head_too_wide(query, value):
            return _sdpa_math_only(token, query, key, value, *args, **kwargs)
        return sdpa(query, key, value, *args, **kwargs)

    scaled_dot_product_attention.__wrapped__ = sdpa
    setattr(scaled_dot_product_attention, _ROCM_WIDE_HEAD_FLAG, True)
    return scaled_dot_product_attention


def fix_rocm_wide_head_sdpa():
    """ROCm on Windows, or on Linux with a gfx11 card: run SDPA with a head wider than 256 on the math backend.

    AMD's kernels for head dim 512 are wrong on gfx11 (pytorch#189849). On Linux they write nothing, so the
    result is whatever memory held (or a HIP error on some wheels): 2.11+rocm7.14 / 10.0, 2.13+rocm7.2 / 10.0
    and 2.14.1+rocm7.2 take such heads; 2.11+rocm7.13, 2.12+rocm7.2 and wheels with pytorch#194280 refuse
    them. Not probe-gated: stale memory can hold the right answer, and on Windows it depends on the shape.
    UNSLOTH_ALLOW_ROCM_WIDE_HEAD_FUSED_SDPA=1 opts out. True if installed.
    """
    if os.environ.get("UNSLOTH_ALLOW_ROCM_WIDE_HEAD_FUSED_SDPA", "0") == "1":
        return False
    windows = _is_windows_rocm_torch()
    if not windows and not (
        sys.platform.startswith("linux") and _torch_is_rocm() and _linux_may_have_gfx11()
    ):
        return False
    try:
        import torch.nn.functional as F
        current = F.scaled_dot_product_attention
        guarded = rocm_wide_head_sdpa(current)
    except Exception as e:
        logger.info(f"Unsloth: Skipping the ROCm wide-head SDPA fix ({e})")
        return False
    if guarded is current:
        return True
    F.scaled_dot_product_attention = guarded
    if windows:  # Linux says so once a gfx11 card and this torch turn out to need it
        logger.info(
            "Unsloth: Windows ROCm: attention heads wider than "
            f"{ROCM_WIDEST_FUSED_HEAD_DIM} run on the SDPA math backend"
        )
    return True


def patch_openspiel_env_async():
    """Apply nest_asyncio for OpenEnv EnvClient async compatibility.

    OpenEnv's EnvClient uses async methods (reset/step). In Jupyter notebooks
    these work via top-level await, but converted scripts need
    asyncio.get_event_loop().run_until_complete() wrappers. Applying nest_asyncio
    ensures nested event loop calls work in all contexts without replacing the
    original async methods (which would break scripts that already have their own
    sync wrappers).
    """
    try:
        import inspect
        from openenv.core.env_client import EnvClient

        if not inspect.iscoroutinefunction(EnvClient.reset):
            return  # Already sync, nothing to do

        try:
            import nest_asyncio
            nest_asyncio.apply()
            logger.info("Unsloth: Applied nest_asyncio for OpenEnv EnvClient async compatibility")
        except ImportError:
            logger.info(
                "Unsloth: nest_asyncio not installed, OpenEnv async methods may need manual wrapping"
            )
    except (ImportError, AttributeError):
        pass  # openenv not installed


def patch_torchcodec_audio_decoder():
    """Call unsloth_zoo's AudioDecoder patch."""
    if _torchcodec_would_only_be_refused():
        return
    try:
        from unsloth_zoo.dataset_utils import patch_torchcodec_audio_decoder as _patch
        _patch()
    except Exception:
        # torchcodec 0.12+ built for another torch raises OSError loading its native library;
        # disable_torchcodec_if_broken runs next and swaps in the fallback decoder.
        pass


# torchcodec ships no Requires-Dist on torch, so this table is the only check; it lists lockstep releases only
_TORCH_TORCHCODEC_MINORS: dict[str, set[str]] = {
    "2.11": {"0.11"},
    "2.10": {"0.10"},
    "2.9": {"0.8", "0.9"},
    "2.8": {"0.6", "0.7"},
    "2.7": {"0.3", "0.4", "0.5"},
    "2.6": {"0.2"},
    "2.5": {"0.1"},
}


# torch.minor -> the pyproject extra that pins the matching torchcodec line.
_TORCH_TORCHCODEC_EXTRAS: dict[str, str] = {
    "2.11": "audio-torch211",
    "2.10": "audio-torch210",
}

# torchcodec 0.12+ is ABI-stable against torch >= 2.11, so that half of the matrix is open-ended
_TORCHCODEC_ABI_STABLE_TORCH = (2, 11)
_TORCHCODEC_ABI_STABLE_CODEC = (0, 12)


def _torchcodec_exclusive_upper(pin: str) -> str:
    """Next torchcodec minor as an exclusive pip upper bound (0.10 -> <0.11.0)."""
    major, minor = pin.split(".", 1)
    return f"<{major}.{int(minor) + 1}.0"


def _shell_env_ref(name: str) -> str:
    """How to reference an environment variable in the shell this host pastes into.

    PowerShell is Studio's supported Windows shell and does not expand `$NAME`; it needs
    `$env:NAME`, so the POSIX spelling silently produced an empty `--index-url`.
    """
    if sys.platform.startswith("win"):
        return f"$env:{name}"
    return f'"${name}"'


# The cpu build works beside any torch and needs no NVIDIA library; Studio installs it too.
_TORCHCODEC_INDEX_TAGS = {f"cu{n}": "cpu" for n in range(110, 200)}


def _is_linux_arm64() -> bool:
    return sys.platform.startswith("linux") and platform.machine().lower() in ("aarch64", "arm64")


def _torch_index_url_for_remedy(
    local_tag: str, codec: "tuple[int, ...]" = _TORCHCODEC_ABI_STABLE_CODEC
) -> str:
    """

    An explicitly configured index wins, exactly as it does in
    install_python_stack._torchcodec_index_url: on an authenticated, corporate or
    air-gapped host, telling the user to install from download.pytorch.org either fails
    outright or bypasses the artifact source the install was configured with, and the
    mirror is where the matching build actually is.
    """
    if os.environ.get("UNSLOTH_TORCH_INDEX_URL", "").strip():
        # The variable, not its value: mirror URLs may carry credentials and this lands in logs.
        return _shell_env_ref("UNSLOTH_TORCH_INDEX_URL")
    leaf = os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY", "").strip().strip("/") or local_tag
    # The cpu index has Linux ARM64 builds from 0.13 only; older lines exist on the CUDA indexes.
    if codec >= _TORCHCODEC_ABI_STABLE_CODEC or not _is_linux_arm64():
        leaf = _TORCHCODEC_INDEX_TAGS.get(leaf, leaf)
    if os.environ.get("UNSLOTH_PYTORCH_MIRROR", "").strip():
        # UNSLOTH_PYTORCH_MIRROR replaces the base of every install_python_stack index, so naming the public site fails on an air-gapped host.
        return f"{_shell_env_ref('UNSLOTH_PYTORCH_MIRROR')}/{leaf}"
    return f"https://download.pytorch.org/whl/{leaf}"


def _torchcodec_version_mismatch_hint() -> str | None:
    """Return a user-facing hint when installed torchcodec mismatches torch."""
    try:
        import importlib.metadata as importlib_metadata
        import torch
        from packaging.version import Version

        torchcodec_version = importlib_metadata.version("torchcodec")
    except Exception:
        return None

    def _release(version: str) -> tuple:
        parts = Version(version.split("+", 1)[0]).release
        return tuple(parts[:2]) + (0,) * (2 - len(parts[:2]))

    def _at_least(version: str, floor: tuple) -> bool:
        # Full Version, not .release: 2.11.0rc1 sorts below 2.11 and is outside the ABI contract.
        return Version(version.split("+", 1)[0]) >= Version(".".join(str(p) for p in floor))

    try:
        torch_release = _release(torch.__version__)
        codec_release = _release(torchcodec_version)
        torch_at_abi = _at_least(torch.__version__, _TORCHCODEC_ABI_STABLE_TORCH)
        codec_at_abi = _at_least(torchcodec_version, _TORCHCODEC_ABI_STABLE_CODEC)
    except Exception:
        # Non-PEP440 version strings must never break `import unsloth`.
        return None
    if torch_at_abi and codec_at_abi:
        return None  # ABI-stable pairing, not locked to one torch minor
    torch_minor = ".".join(str(p) for p in torch_release)
    codec_minor = ".".join(str(p) for p in codec_release)

    def _index_flag(recommended: "tuple[int, ...]") -> str:
        """`--index-url ...` when torch carries an accelerator tag, else ""."""
        if recommended < (0, 3):
            return ""
        local = str(getattr(torch, "__version__", "")).partition("+")[2].strip().lower()
        if local == "cpu" or re.fullmatch(r"cu\d+", local or ""):
            return f"--index-url {_torch_index_url_for_remedy(local, recommended)} "
        return ""

    allowed = _TORCH_TORCHCODEC_MINORS.get(torch_minor)
    if torch_at_abi and _is_linux_arm64() and codec_minor not in (allowed or ()):
        allowed = None
    if allowed is None:
        # No lockstep row for this torch: silent below the ABI floor, and at or above it the codec must be pre-0.12.
        if not torch_at_abi:
            return None
        abi_pin = ".".join(str(p) for p in _TORCHCODEC_ABI_STABLE_CODEC)
        install_hint = (
            f"`pip install {_index_flag(_TORCHCODEC_ABI_STABLE_CODEC)}'torchcodec>={abi_pin}.0'`"
        )
    elif codec_minor in allowed:
        return None
    else:
        pin = sorted(allowed)[-1]
        upper = _torchcodec_exclusive_upper(pin)
        install_hint = f"`pip install {_index_flag(tuple(int(x) for x in pin.split('.')))}'torchcodec>={pin},{upper}'`"
        extra = _TORCH_TORCHCODEC_EXTRAS.get(torch_minor)
        # An extra cannot carry an index pin, and --index-url would resolve unsloth from it too.
        if extra is not None and not _index_flag(tuple(int(x) for x in pin.split("."))):
            install_hint += f" or `pip install 'unsloth[{extra}]'`"
    return (
        f"torchcodec {torchcodec_version} is incompatible with torch {torch.__version__}; "
        f"install a matching build with {install_hint}."
    )


def _installed_torchcodec_version() -> "str | None":
    """The installed codec's version WITHOUT importing it, or None when nothing is installed.

    This is only ever asked once the codec has FAILED to load, and an unloadable wheel usually
    raises while `torchcodec/__init__` imports its decoders. Python drops a module whose
    initialisation raised, so importing it again just repeats the exception and the accelerator
    mismatch went undiagnosed in exactly the case this exists to name. The metadata is written
    by the installer and needs no native library.
    """
    try:
        from importlib.metadata import version
        return str(version("torchcodec"))
    except Exception:
        pass
    try:
        import torchcodec  # a layout the metadata cannot describe, e.g. a source checkout
        return str(getattr(torchcodec, "__version__", "") or "")
    except Exception:
        return None


def _torchcodec_provenance_hint() -> "str | None":
    """A remedy for a codec whose ACCELERATOR build does not match torch's, or None.

    torchcodec ships one wheel per accelerator, so a cu128 venv holding PyPI's default 0.11
    has the right VERSION and still cannot dlopen -- docker/Dockerfile pins cu128 by hand
    for exactly this. The version hint above returns None there, since the minors agree, so
    without this the codec is disabled with nothing said about how to repair it.

    Only called once the codec has actually failed to load, so a working pairing this cannot
    explain never produces a warning.
    """
    try:
        import torch
    except Exception:
        return None
    codec_version = _installed_torchcodec_version()
    if codec_version is None:
        return None
    torch_local = str(getattr(torch, "__version__", "")).partition("+")[2].strip().lower()
    codec_local = codec_version.partition("+")[2].strip().lower()
    if codec_local in (torch_local, _TORCHCODEC_INDEX_TAGS.get(torch_local, torch_local)):
        return None  # same provenance, so the failure is something this cannot name
    if not codec_local and re.fullmatch(r"0\.(\d|10)(\..*)?", codec_version):
        return (
            None  # a cpu build: they carry a tag from 0.11 on, and no older untagged build has CUDA
        )
    if not (torch_local == "cpu" or re.fullmatch(r"cu\d+", torch_local or "")):
        return None  # rocm and xpu publish no torchcodec under this name
    codec_from = codec_local or "the default index"
    # Pin the version window: a bare torchcodec on an accelerator index gets a wrong-version build
    try:
        from packaging.version import Version
        parts = Version(str(torch.__version__).split("+", 1)[0]).release
        torch_release = tuple(parts[:2]) + (0,) * (2 - len(parts[:2]))
    except Exception:
        torch_release = ()
    allowed = _TORCH_TORCHCODEC_MINORS.get(".".join(str(p) for p in torch_release))
    line = _TORCHCODEC_ABI_STABLE_CODEC
    if allowed and not (torch_release >= _TORCHCODEC_ABI_STABLE_TORCH and _is_linux_arm64()):
        pin = sorted(allowed)[-1]
        line = tuple(int(x) for x in pin.split("."))
        want = f"'torchcodec>={pin},{_torchcodec_exclusive_upper(pin)}'"
    elif torch_release and torch_release >= _TORCHCODEC_ABI_STABLE_TORCH:
        abi = ".".join(str(p) for p in _TORCHCODEC_ABI_STABLE_CODEC)
        want = f"'torchcodec>={abi}.0'"
    else:
        want = "torchcodec"
    index = _torch_index_url_for_remedy(torch_local, line)
    # Different indexes only make a mismatch possible; a missing libavutil is equally likely.
    return (
        f"torchcodec {codec_version or '?'} came from {codec_from} while "
        f"torch {getattr(torch, '__version__', '?')} is a {torch_local} build, so the codec "
        f"may be built for a different accelerator; audio is disabled. Try "
        f"`pip install --force-reinstall --no-deps --index-url {index} {want}`. "
        f"If that does not help, the failure is likely FFmpeg rather than the wheel: "
        f"torchcodec needs libavutil / libavcodec from FFmpeg 4 through 8."
    )


def _ffmpeg_on_loader_path():
    """Every library torchcodec links (per the shipped libtorchcodec_core*.so NEEDED entries) resolvable by the dynamic loader. Distros package them separately, so a host missing only libswscale cannot load the codec; calling that present sends the user at a torch ABI bug."""
    import ctypes.util
    import glob
    import os

    dirs = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    # A prefix on LD_LIBRARY_PATH may ship only versioned files (libavcodec.so.61), which the loader resolves but find_library never sees: it reads the ld cache and linker names.
    libdirs = [
        d
        for v in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        for d in os.environ.get(v, "").split(os.pathsep)
        if d
    ]
    for name in ("avutil", "avcodec", "avformat", "avdevice", "avfilter", "swscale", "swresample"):
        if ctypes.util.find_library(name):
            continue
        # find_library does not glob, so walk PATH for Windows names like avutil-59.dll. Windows only: WSL puts the Windows PATH on the Linux one, and those DLLs cannot load here.
        if os.name == "nt" and any(glob.glob(os.path.join(d, name + "-*.dll")) for d in dirs):
            continue
        if os.name != "nt" and any(
            glob.glob(os.path.join(d, "lib" + name + ".so*"))
            or glob.glob(os.path.join(d, "lib" + name + ".*dylib"))
            for d in libdirs
        ):
            continue
        return False
    return True


def _torchcodec_load_failure(exc):
    """Why an installed torchcodec did not import: "ffmpeg" (its FFmpeg libraries are not on the loader path), "native" (they are, so the cause is elsewhere) or "broken" (a failure that does not involve libtorchcodec at all)."""
    import traceback

    # One libtorchcodec message covers a missing FFmpeg, a torch mismatch and other runtime deps, so the text cannot pick between them. Ask the system: FFmpeg missing from the loader path is the one cause establishable here.
    if "libtorchcodec" not in "".join(
        traceback.format_exception(type(exc), exc, exc.__traceback__)
    ):
        return "broken"
    if not _ffmpeg_on_loader_path():
        return "ffmpeg"
    return "refused" if "WinError 4551" in str(exc) else "native"


def _smart_app_control_is_on():
    """Keep identical to studio/backend/utils/code_integrity.py."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        key = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as policy:
            return winreg.QueryValueEx(policy, "VerifiedAndReputablePolicyState")[0] == 1
    except (ImportError, OSError):
        return False


def _torchcodec_would_only_be_refused():
    """Torchcodec would only be refused, with a Windows notification.
    Keep identical to studio/backend/utils/datasets/audio_decode.py."""
    if sys.platform != "win32" or "torchcodec" in sys.modules:
        return False
    return _smart_app_control_is_on() and not _ffmpeg_on_loader_path()


_TORCHCODEC_FALLBACK_NOTES = {
    "ffmpeg": "cannot load its FFmpeg libraries; install an FFmpeg full-shared build only if you need torchcodec itself",
    "native": "cannot load its native libraries although FFmpeg is on the loader path; likely an FFmpeg major it does not support (it takes 4 to 8), a missing CUDA NPP runtime (nvidia-npp), or a build that does not match this torch",
    "refused": "was refused by Windows (Smart App Control or another Application Control policy)",
    "broken": "fails to import for a reason other than its FFmpeg libraries; reinstall torchcodec against this torch build",
}


def disable_torchcodec_if_broken():
    """Make broken torchcodec behave as if uninstalled (#5446).

    transformers and datasets both detect torchcodec via find_spec, which
    returns True even when the native libs cannot dlopen. We flip their
    flags and seat a sys.modules sentinel so downstream imports fall through
    their existing except ImportError handlers cleanly.
    """
    mismatch_hint = _torchcodec_version_mismatch_hint()

    def _warn_mismatch():
        if mismatch_hint is None:
            return
        try:
            import warnings
            warnings.warn(mismatch_hint, stacklevel = 3)
        except Exception:
            # Warnings promoted to errors must not abort the disable fallback below.
            pass

    try:
        import importlib.util

        if importlib.util.find_spec("torchcodec") is None:
            _warn_mismatch()
            patch_datasets_audio_decoding_without_torchcodec()
            return  # absent or already disabled

        if _torchcodec_would_only_be_refused():
            raise RuntimeError("libtorchcodec needs the FFmpeg libraries")

        # A broken wheel can raise anything; the package is present, so every shape is broken.
        from torchcodec.decoders import AudioDecoder

        # 0.16 and later import without FFmpeg and raise only on the first decode.
        core = sys.modules.get("torchcodec._internally_replaced_utils")
        getattr(core, "load_core_libraries", lambda: None)()
    except Exception as load_error:
        remedy_hint = mismatch_hint
        if remedy_hint is None:
            # Versions agree: only an accelerator mismatch is nameable; index pin repairs it.
            try:
                remedy_hint = _torchcodec_provenance_hint()
            except Exception:
                pass  # a diagnostic must never abort the disable fallback below
        # transformers: flip the flag (<5) and/or rebind the lru_cache'd func (>=5).
        try:
            import transformers.utils.import_utils as tf_import_utils

            try:
                tf_import_utils._torchcodec_available = False
            except AttributeError:
                pass

            is_avail = getattr(tf_import_utils, "is_torchcodec_available", None)
            if is_avail is not None:
                try:
                    is_avail.cache_clear()
                except AttributeError:
                    pass
                tf_import_utils.is_torchcodec_available = lambda: False
        except ImportError:
            pass

        # datasets >= 4.0: own flag gating audio/video/features/formatters.
        try:
            import datasets.config as datasets_config
            if hasattr(datasets_config, "TORCHCODEC_AVAILABLE"):
                datasets_config.TORCHCODEC_AVAILABLE = False
        except ImportError:
            pass

        # Seat the absence sentinel so import raises ModuleNotFoundError and find_spec returns None.
        for _stale in [
            n
            for n in list(sys.modules)
            if n == "torchcodec"
            or n.startswith("torchcodec.")
            or n == "datasets.features._torchcodec"
        ]:
            sys.modules.pop(_stale, None)
        sys.modules["torchcodec"] = None
        decodes = patch_datasets_audio_decoding_without_torchcodec()
        try:
            import warnings

            note = _TORCHCODEC_FALLBACK_NOTES[_torchcodec_load_failure(load_error)]
            tail = (
                "audio datasets decode through soundfile and PyAV instead (wav/flac/mp3/ogg, m4a/aac/webm)"
                if decodes
                else "audio datasets will not decode until soundfile and PyAV are installed (pip install soundfile av)"
            )
            # One warning per broken codec; the version remedy rides along.
            remedy = f" {remedy_hint}" if remedy_hint is not None else ""
            warnings.warn(
                f"Unsloth: torchcodec is installed but {note}; {tail}.{remedy}", stacklevel = 2
            )
        except Exception:
            pass  # a report must never abort the disable fallback above
    else:
        _warn_mismatch()


_AUDIO_HEAD_BYTES = 1 << 20  # FFmpeg grows its probe buffer past a few KB
_AUDIO_PLAYLIST_MARKS = (b"#EXTM3U", b"ffconcat")


def _audio_head(source):
    import io

    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source[:_AUDIO_HEAD_BYTES])
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as handle:
                return handle.read(_AUDIO_HEAD_BYTES)
        except OSError:
            return b""
    if isinstance(source, io.IOBase) and source.seekable():
        at = source.tell()
        try:
            return source.read(_AUDIO_HEAD_BYTES) or b""
        finally:
            source.seek(at)
    return b""


def _audio_refuse_playlist(source):
    # FFmpeg would open the files a playlist names. Keep identical to studio/backend/utils/media_playlist.py.
    raw = _audio_head(source)
    # FFmpeg skips leading ID3v2 tags before it probes the format.
    while raw[:3] == b"ID3" and len(raw) >= 10:
        size = 10 + (
            (raw[6] & 0x7F) << 21 | (raw[7] & 0x7F) << 14 | (raw[8] & 0x7F) << 7 | (raw[9] & 0x7F)
        )
        raw = raw[size + (10 if raw[5] & 0x10 else 0) :]
    head = raw.lstrip(b"\xef\xbb\xbf \t\r\n")
    text = raw.split(b"\x00", 1)[0].lower()
    dash = b"<mpd" in text and (b"dash:profile" in text or b"3gpp:pss:profile:dash1" in text)
    if head.startswith(_AUDIO_PLAYLIST_MARKS) or dash:
        raise ValueError("Playlists are not accepted as media uploads.")


def _audio_av_open(av, source):
    """Open ``source`` for reading with undecodable metadata ignored. PyAV 19 removed ``metadata_errors`` from ``av.open``, so passing it there raises TypeError before anything is read; retry without it."""
    # `file` stays allowed for a path, so a playlist that names local files is refused here.
    _audio_refuse_playlist(source)
    local = isinstance(source, (str, os.PathLike))
    options = {"protocol_whitelist": "file" if local else "none"}
    try:
        return av.open(source, mode = "r", metadata_errors = "ignore", container_options = options)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        # format = None spelled out to distinguish this from Path.open for the encoding lint.
        return av.open(source, mode = "r", format = None, container_options = options)


class _AudioResampler:
    """Copy of Studio's utils/audio_resampler.py: frees PyAV 18.1.1's graph cycle on drop. Keep in sync."""

    def __init__(self, av, **options):
        self._resampler = av.AudioResampler(**options)

    def resample(self, frame):
        return self._resampler.resample(frame)

    def __del__(self):
        for graph in gc.get_referents(self.__dict__.pop("_resampler", None)):
            if type(graph).__name__ == "Graph":
                for records in gc.get_referents(graph):
                    if isinstance(records, (dict, list)):
                        records.clear()


def _audio_decode_with_av(source, stream_index = None):
    """Mono float32 at the native rate through PyAV's bundled FFmpeg: every container torchcodec would have read (m4a, aac, webm, wma, amr) without a system FFmpeg. Kept identical to studio/backend/utils/datasets/audio_decode.py; a test holds the two together."""
    import av
    import numpy as np

    chunks = []
    rate = 0
    resampler = None
    with _audio_av_open(av, source) as container:
        if not container.streams.audio:
            raise ValueError("audio container has no audio stream")
        # datasets.Audio(stream_index=...) is the container's absolute stream index, as torchcodec reads it; None is the best audio stream.
        try:
            if stream_index is None:
                # av_find_best_stream, which torchcodec uses: the default-disposition track wins over the first. PyAV < 13 has no wrapper, so take the first audio track there.
                best = getattr(container.streams, "best", None)
                stream = best("audio") if best is not None else container.streams.audio[0]
            else:
                stream = container.streams[stream_index]
        except IndexError:
            raise ValueError(
                f"stream {stream_index} is not in the container, which has {len(container.streams)} streams"
            ) from None
        if stream.type != "audio":
            raise ValueError(f"stream {stream_index} is not an audio stream")
        for frame in container.decode(stream):
            if resampler is None:
                rate = int(frame.sample_rate or 0)
                if rate <= 0:
                    raise ValueError("decoded audio has an invalid sample rate")
                resampler = _AudioResampler(av, format = "flt", layout = "mono", rate = rate)
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        if resampler is not None:
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("audio container decoded to no samples")
    return np.concatenate(chunks).astype(np.float32, copy = False), rate


def _audio_read_mono(source, stream_index = None):
    """soundfile first (wav, flac, mp3, ogg), PyAV for the rest. `source` is a path, a bytes buffer or an open file."""
    import numpy as np
    import soundfile as sf

    if stream_index not in (None, 0):
        # libsndfile only knows single-stream files, so an explicit other stream is PyAV's alone.
        return _audio_decode_with_av(source, stream_index)
    try:
        array, rate = sf.read(source, dtype = "float32", always_2d = False)
    except Exception as sf_error:  # noqa: BLE001  libsndfile raises its own hierarchy
        try:
            import av  # noqa: F401
        except ImportError:
            raise sf_error
        if hasattr(source, "seek"):
            source.seek(0)
        try:
            return _audio_decode_with_av(source, stream_index)
        except Exception as av_error:  # noqa: BLE001
            raise RuntimeError(
                f"audio could not be decoded by soundfile ({sf_error}) or PyAV ({av_error})"
            ) from av_error
    if array.ndim > 1:
        # soundfile returns (frames, channels); torchcodec returns (channels, frames).
        array = np.mean(array, axis = -1)
    return array, rate


@functools.lru_cache(maxsize = 8)
def _audio_resample_filter(rate, target):
    """torchaudio's sinc_interp_kaiser filter (BSD-2-Clause, https://github.com/pytorch/audio)
    with the settings nearest to soxr's of those tried. Windows on ARM has no torchaudio."""
    import torch

    reach, cutoff = 128, min(rate, target) * 0.97
    width = math.ceil(reach * rate / cutoff)
    if target * (2 * width + rate) > 20_000_000:  # 44099 Hz would need gigabytes
        return None, 0
    at = torch.arange(-width, width + rate, dtype = torch.float64)[None] / rate
    at = at - torch.arange(target, dtype = torch.float64)[:, None] / target
    at = (at * cutoff).clamp(-reach, reach)
    beta = torch.tensor(14.769656459379492, dtype = torch.float64)
    window = torch.i0(beta * torch.sqrt(1 - (at / reach) ** 2)) / torch.i0(beta)
    return (torch.sinc(at) * window * (cutoff / rate)).float()[:, None], width


def _audio_resample(array, rate, target):
    """As librosa.resample calls soxr; needs no Numba, SciPy or scikit-learn.
    Kept identical to studio/backend/utils/datasets/audio_decode.py; a test holds the two together."""
    import numpy as np

    if not np.isfinite(array).all():
        raise ValueError("the audio has samples that are not finite numbers")
    if not len(array):
        return array
    length = int(np.ceil(len(array) * (float(target) / rate)))
    out = None
    if not _smart_app_control_is_on():
        try:
            import soxr
            out = soxr.resample(array, rate, target, quality = "soxr_hq")
        except Exception:  # noqa: BLE001  a soxr built for another NumPy fails at import
            pass
    # Only on Windows: elsewhere torch can hang in a forked `map(num_proc = ...)` worker.
    if out is None and sys.platform == "win32":
        try:
            import torch

            shared = math.gcd(rate, target)
            step = rate // shared
            taps, width = _audio_resample_filter(step, target // shared)
            if taps is not None:
                wave = torch.from_numpy(np.array(array, dtype = np.float32))[None, None]
                wave = torch.nn.functional.pad(wave, (width, width + step))
                out = torch.nn.functional.conv1d(wave, taps, stride = step)[0].T.reshape(-1).numpy()
        except (ImportError, OSError):
            pass
    if out is None:
        import av

        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(array, dtype = np.float32)[np.newaxis, :],
            format = "flt",
            layout = "mono",
        )
        frame.sample_rate = rate
        resampler = _AudioResampler(av, format = "flt", layout = "mono", rate = target)
        chunks = [chunk.to_ndarray().reshape(-1) for chunk in resampler.resample(frame)]
        chunks += [chunk.to_ndarray().reshape(-1) for chunk in resampler.resample(None)]
        out = np.concatenate(chunks) if chunks else array[:0]
    out = np.pad(out[:length], (0, max(0, length - len(out))))
    return np.asarray(out, dtype = array.dtype)


def patch_datasets_audio_decoding_without_torchcodec():
    """Keep `datasets` Audio columns decodable when torchcodec is unusable (#8642).

    `datasets` >= 4 decodes audio only through torchcodec, which needs an FFmpeg full-shared
    install to dlopen its native libraries; with `TORCHCODEC_AVAILABLE` cleared above every
    audio row raises "please install torchcodec" for a package that is installed. This seats
    a decoder on `datasets.features.audio.Audio` that reads through soundfile, then PyAV's
    bundled FFmpeg, and resamples to the cast rate, returning the pre-4.0 dict contract
    `{"path", "array", "sampling_rate"}`. Studio installs the same decoder from its own copy
    (utils/datasets/audio_decode.py) because its API process never imports unsloth.
    No-op on `datasets` < 4, on a working torchcodec, and without soundfile. Idempotent.
    """
    try:
        from datasets import config
        from datasets.features.audio import Audio
    except ImportError:
        return False
    if not hasattr(config, "TORCHCODEC_AVAILABLE") or config.TORCHCODEC_AVAILABLE:
        return False
    if getattr(Audio, "_unsloth_audio_fallback", False):
        return True
    try:
        import soundfile  # noqa: F401
    except Exception:  # noqa: BLE001  libsndfile absent raises OSError, not ImportError
        return False
    original_encode = Audio.encode_example

    def _token_for_url(path, token_per_repo_id):
        if not token_per_repo_id:
            return None
        try:
            from datasets.utils.py_utils import string_to_dict

            source_url = path.split("::")[-1]
            pattern = (
                config.HUB_DATASETS_URL
                if source_url.startswith(config.HF_ENDPOINT)
                else config.HUB_DATASETS_HFFS_URL
            )
            fields = string_to_dict(source_url, pattern)
        except Exception:  # noqa: BLE001
            fields = None
        if fields is None:
            values = list(token_per_repo_id.values())
            return values[0] if len(values) == 1 else None
        return token_per_repo_id.get(fields["repo_id"])

    def decode_example(
        self,
        value,
        token_per_repo_id = None,
    ):
        import io

        from datasets.download.download_config import DownloadConfig
        from datasets.utils.file_utils import is_local_path, xopen

        if not self.decode:
            raise RuntimeError(
                "Decoding is disabled for this feature. Please use Audio(decode=True) instead."
            )
        path, raw = value["path"], value["bytes"]
        if path is None and raw is None:
            raise ValueError(
                f"An audio sample should have one of 'path' or 'bytes' but both are None in {value}."
            )
        if raw is not None:
            source = io.BytesIO(raw)
        elif is_local_path(path):
            source = path
        else:
            source = xopen(
                path,
                "rb",
                download_config = DownloadConfig(token = _token_for_url(path, token_per_repo_id)),
            )
        array, sampling_rate = _audio_read_mono(source, getattr(self, "stream_index", None))
        target = self.sampling_rate
        if target and sampling_rate != target:
            array = _audio_resample(array, sampling_rate, target)
            sampling_rate = target
        return {"path": path, "array": array, "sampling_rate": sampling_rate}

    def encode_example(self, value):
        import io
        from pathlib import Path

        import soundfile as sf

        if isinstance(value, str):
            return {"bytes": None, "path": value}
        if isinstance(value, Path):
            return {"bytes": None, "path": str(value.absolute())}
        if isinstance(value, (bytes, bytearray)):
            return {"bytes": bytes(value), "path": None}
        if isinstance(value, dict) and value.get("array") is not None:
            import numpy as np

            array = np.asarray(value["array"])
            if array.dtype == object:
                array = np.asarray(
                    array.tolist(), dtype = "float32"
                )  # a nested list back from Arrow arrives as an object array
            if array.ndim == 2 and array.shape[0] < array.shape[1]:
                array = (
                    array.T
                )  # torchcodec hands out (channels, samples); libsndfile writes (frames, channels)
            buf = io.BytesIO()
            sf.write(buf, array, value["sampling_rate"], format = "WAV")
            return {"bytes": buf.getvalue(), "path": value.get("path")}
        if isinstance(value, dict) and ("bytes" in value or "path" in value):
            return {"bytes": value.get("bytes"), "path": value.get("path")}
        return original_encode(self, value)

    Audio.decode_example = decode_example
    Audio.encode_example = encode_example
    Audio._unsloth_audio_fallback = True
    return True


def _torchaudio_build_matches_torch():
    try:
        torch_version = getattr(sys.modules.get("torch"), "__version__", None) or importlib_version(
            "torch"
        )
        torch_version = str(torch_version)
        audio_version = importlib_version("torchaudio")
        if torch_version == audio_version:
            return True
        torch_v, audio_v = TrueVersion(torch_version), TrueVersion(audio_version)
        # torchaudio stopped at 2.11 and from there builds on torch's stable ABI (torch>=2.11).
        return (
            torch_v.local is not None
            and torch_v.local == audio_v.local
            and audio_v.release[:2] >= (2, 11)
            and torch_v.release >= audio_v.release
            and not torch_v.is_prerelease
        )
    except Exception:
        return False


def _transformers_imports_torchaudio_at_import():
    """transformers 5.14 to 5.24 import torchaudio at audio_utils module level, which `import unsloth_zoo` reaches."""
    try:
        import ast

        transformers = sys.modules.get("transformers")
        if transformers is not None:
            roots = list(transformers.__path__)
        else:
            spec = importlib.util.find_spec("transformers")
            if spec is None:
                return False
            roots = list(spec.submodule_search_locations or ())
        tree = ast.parse(Path(roots[0], "audio_utils.py").read_text(encoding = "utf-8"))
    except Exception:
        return True
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] == "torchaudio" for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "torchaudio":
            return True
        pending.extend(ast.iter_child_nodes(node))
    return False


def disable_unloadable_mslk():
    """Make an unloadable installed mslk behave as if uninstalled."""
    if "mslk" in sys.modules:
        return False
    try:
        if importlib.util.find_spec("mslk") is None:
            return False
    except Exception:
        return False
    try:
        import mslk  # noqa: F401
        return False
    except Exception as exc:
        error = exc
    for _stale in [n for n in list(sys.modules) if n == "mslk" or n.startswith("mslk.")]:
        sys.modules.pop(_stale, None)
    sys.modules["mslk"] = None
    try:
        warnings.warn(
            "Unsloth: mslk is installed but its library does not load with this torch, so it is "
            "disabled for this process (torchao and xFormers treat it as missing). "
            "`unsloth install-kernels xformers` installs a matching mslk, or `pip uninstall mslk` "
            "removes it where none is published for this torch. "
            f"Original error: {str(error)[:300]}",
            stacklevel = 2,
        )
    except Exception:
        pass
    return True


def disable_torchaudio_if_cuda_mismatched():
    """Make a CUDA-mismatched torchaudio behave as if uninstalled.

    Patching out `_check_cuda_version` would leave its unusable CUDA ops importable.

    A matched pair is skipped unless transformers imports torchaudio anyway; Windows Smart App Control blocks loading libtorchaudio with a dialog (unslothai/unsloth#22805).
    """
    try:
        import importlib.util

        if importlib.util.find_spec("torchaudio") is None:
            return
        if _torchaudio_build_matches_torch() and not _transformers_imports_torchaudio_at_import():
            return
        import torchaudio  # noqa: F401
    except ImportError:
        return
    except (RuntimeError, OSError) as exc:
        if "different CUDA versions" not in str(exc) and "torchaudio" not in str(exc).lower():
            # Some other failure: swallowing it would hide a real one behind a message about CUDA versions.
            raise
        try:
            import warnings
            warnings.warn(
                f"Unsloth: torchaudio cannot initialise against this torch and has been "
                f"disabled for this process, so anything that needs it will report it as "
                f"missing rather than crash at import. Install the matching wheel to "
                f"restore it. Original error: {exc}",
                stacklevel = 2,
            )
        except Exception:
            # Warning filters promoted to errors must not abort the repair.
            pass

        try:
            import transformers.utils.import_utils as tf_import_utils
            try:
                tf_import_utils._torchaudio_available = False
            except AttributeError:
                pass
            # On 5.x is_speech_available is separately lru_cached, so clear both or speech stays True.
            for _name in ("is_torchaudio_available", "is_speech_available"):
                is_avail = getattr(tf_import_utils, _name, None)
                if is_avail is None:
                    continue
                try:
                    is_avail.cache_clear()
                except AttributeError:
                    pass
                setattr(tf_import_utils, _name, lambda: False)
        except ImportError:
            pass

        try:
            import datasets.config as datasets_config
            if hasattr(datasets_config, "TORCHAUDIO_AVAILABLE"):
                datasets_config.TORCHAUDIO_AVAILABLE = False
        except ImportError:
            pass

        for _stale in [
            n for n in list(sys.modules) if n == "torchaudio" or n.startswith("torchaudio.")
        ]:
            sys.modules.pop(_stale, None)
        sys.modules["torchaudio"] = None


def _torch_distributed_unavailable():
    """True when torch has no `torch._C._distributed_c10d` (AMD's Windows ROCm wheels, torch 2.11)."""
    try:
        import torch.distributed as dist
        return not dist.is_available()
    except Exception:
        return False


def _is_missing_torch_distributed(exc):
    name = getattr(exc, "name", None) or ""
    return name.startswith("torch._C._distributed") or "torch._C._distributed" in str(exc)


def fix_accelerate_dtensor_check_without_torch_distributed():
    """Backport huggingface/accelerate#4250: accelerate 1.15.0's `prepare_model` calls `model_has_dtensor`,
    which imports `torch.distributed.tensor` and kills every Trainer on a torch without a distributed
    backend (huggingface/accelerate#4249). No DTensor can exist there, so the answer is False.
    """
    if not _torch_distributed_unavailable():
        return False
    if importlib.util.find_spec("accelerate") is None:
        return False
    try:
        import accelerate.utils.other as acc_other
    except Exception:
        return False
    original = getattr(acc_other, "model_has_dtensor", None)
    if original is None:
        return False
    if getattr(original, "__unsloth_patched__", False):
        return True

    @functools.wraps(original)
    def model_has_dtensor(model):
        try:
            return original(model)
        except ImportError as exc:
            if _is_missing_torch_distributed(exc):
                return False
            raise

    model_has_dtensor.__unsloth_patched__ = True
    acc_other.model_has_dtensor = model_has_dtensor
    # Both re-export the function by name at import time.
    for module_name in ("accelerate.utils", "accelerate.accelerator"):
        module = sys.modules.get(module_name)
        if getattr(module, "model_has_dtensor", None) is original:
            module.model_has_dtensor = model_has_dtensor
    return True


def disable_broken_wandb():
    """Disable wandb if it's installed but cannot actually import.

    wandb can fail to import when there's a protobuf version mismatch
    (e.g., wandb < 0.19.11 with protobuf >= 6.0). This causes cascading
    import failures through trl -> transformers/accelerate -> wandb that
    crash unsloth's import chain.

    There are two separate is_wandb_available() functions used by trl:
      - transformers.integrations.integration_utils.is_wandb_available
        (used by most trl trainers)
      - accelerate.utils.imports.is_wandb_available
        (used by trl/trainer/callbacks.py)

    Both must be patched to fully prevent broken wandb imports.
    """
    if importlib.util.find_spec("wandb") is None:
        return  # wandb not installed, nothing to do

    try:
        import wandb
    except Exception:
        # wandb is installed but broken: patch every checker to skip it.
        logger.info(
            "Unsloth: wandb is installed but broken (likely a protobuf version mismatch). "
            "Disabling wandb to prevent import errors. To fix, run: pip install --upgrade wandb"
        )
        _wandb_false = lambda: False
        try:
            import transformers.integrations.integration_utils as tf_integration
            tf_integration.is_wandb_available = _wandb_false
        except (ImportError, AttributeError):
            pass
        # Patch accelerate.utils.imports and the accelerate.utils re-export; `from accelerate.utils import is_wandb_available` reads the latter.
        try:
            import accelerate.utils.imports as acc_imports
            acc_imports.is_wandb_available = _wandb_false
        except (ImportError, AttributeError):
            pass
        try:
            import accelerate.utils as acc_utils
            acc_utils.is_wandb_available = _wandb_false
        except (ImportError, AttributeError):
            pass
        os.environ["WANDB_DISABLED"] = "true"


# peft 0.19.x imports transformers.conversion_mapping/core_model_loading, absent on <5;
# stub them only when broken.

# Stamped on stub modules so a second call is a strict no-op.
# ---------------------------------------------------------------------------

_UNSLOTH_STUB_SENTINEL = "__unsloth_stub__"
_PEFT_TENSOR_PARALLEL_FALLBACK_SYMBOLS = (
    "ALL_PARALLEL_STYLES",
    "ColwiseParallel",
    "EmbeddingParallel",
    "RowwiseParallel",
)


def _extract_peft_tensor_parallel_imported_symbols():
    """Return names PEFT imports from ``transformers.integrations.tensor_parallel``.

    Parsed from ``peft.utils.save_and_load._maybe_shard_state_dict_for_tp`` to
    avoid a stale hard-coded symbol list.
    """
    try:
        import peft.utils.save_and_load as _save_and_load
    except Exception:
        return ()
    try:
        sharding_fn = _save_and_load._maybe_shard_state_dict_for_tp
    except AttributeError:
        return ()

    try:
        source = inspect.getsource(sharding_fn)
    except Exception as exc:
        logger.debug("Failed to inspect PEFT tensor-parallel imports: %r", exc)
        return _PEFT_TENSOR_PARALLEL_FALLBACK_SYMBOLS

    import_pattern = re.compile(
        r"from\s+transformers\.integrations\.tensor_parallel\s+import\s*\((.*?)\)",
        re.S,
    )
    import_pattern_single = re.compile(
        r"from\s+transformers\.integrations\.tensor_parallel\s+import\s+([A-Za-z_][A-Za-z0-9_\s,]*)",
        re.S,
    )
    matches = import_pattern.findall(source)
    if not matches:
        matches = import_pattern_single.findall(source)

    symbols = []
    seen = set()
    for match in matches:
        pieces = re.split(r"[,\n]", match)
        for piece in pieces:
            candidate = piece.strip()
            if not candidate:
                continue
            if candidate.endswith(")"):
                candidate = candidate[:-1].strip()
            if not candidate.isidentifier():
                continue
            if candidate in seen:
                continue
            symbols.append(candidate)
            seen.add(candidate)
    return tuple(symbols) or _PEFT_TENSOR_PARALLEL_FALLBACK_SYMBOLS


def _raise_on_peft_tensor_parallel_symbol_use(symbol_name):
    raise NotImplementedError(
        f"Unsloth: cannot use unsupported "
        f"`transformers.integrations.tensor_parallel.{symbol_name}` on this "
        f"transformers installation. Please upgrade transformers before "
        f"using PEFT tensor-parallel adapter sharding features."
    )


def fix_peft_transformers_tensor_parallel_import_compat():
    """Add placeholders to ``transformers.integrations.tensor_parallel`` for symbols
    PEFT expects but this transformers build omits, keeping existing objects.

    Returns ``True`` when patched, ``False`` when no patch is needed, ``None``
    when transformers / PEFT context is absent.
    """
    try:
        tensor_parallel_spec = importlib.util.find_spec("transformers.integrations.tensor_parallel")
    except ModuleNotFoundError:
        return None
    if tensor_parallel_spec is None:
        return None

    required_symbols = _extract_peft_tensor_parallel_imported_symbols()
    if not required_symbols:
        return None

    try:
        tp_mod = importlib.import_module("transformers.integrations.tensor_parallel")
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "transformers",
            "transformers.integrations",
            "transformers.integrations.tensor_parallel",
        }:
            raise
        return None
    missing = [symbol for symbol in required_symbols if not hasattr(tp_mod, symbol)]
    if not missing:
        return False

    def _install_symbol_placeholder(symbol_name):
        if symbol_name == "ALL_PARALLEL_STYLES":

            class _UnslothTensorParallelStyles(dict):
                def __getitem__(self, key):
                    _raise_on_peft_tensor_parallel_symbol_use(symbol_name)

                def get(self, *args, **kwargs):
                    _raise_on_peft_tensor_parallel_symbol_use(symbol_name)

                def __contains__(self, key):
                    _raise_on_peft_tensor_parallel_symbol_use(symbol_name)

                def __iter__(self):
                    _raise_on_peft_tensor_parallel_symbol_use(symbol_name)

                def __len__(self):
                    _raise_on_peft_tensor_parallel_symbol_use(symbol_name)

            value = _UnslothTensorParallelStyles()
        else:

            class _UnslothTensorParallelPlaceholder:
                def __init__(self, *args, **kwargs):
                    _raise_on_peft_tensor_parallel_symbol_use(symbol_name)

            value = _UnslothTensorParallelPlaceholder
            value.__name__ = f"UnslothTensorParallelPlaceholder{symbol_name}"

        setattr(value, _UNSLOTH_STUB_SENTINEL, True)
        setattr(tp_mod, symbol_name, value)

    for symbol in missing:
        _install_symbol_placeholder(symbol)

    return True


def _peft_stub_module_importable(name):
    """True iff ``import {name}`` would succeed without side effects."""
    if name in sys.modules and sys.modules[name] is not None:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _make_peft_stub_module(fullname):
    import types as _types

    mod = _types.ModuleType(fullname)
    mod.__file__ = f"<unsloth stub: {fullname}>"
    mod.__package__ = fullname.rpartition(".")[0]
    setattr(mod, _UNSLOTH_STUB_SENTINEL, True)
    return mod


def _build_transformers_conversion_mapping_stub():
    """Build (not install) peft's 3 symbols, so the same objects can also
    backfill a REAL module missing only some of them."""
    mod = _make_peft_stub_module("transformers.conversion_mapping")

    # peft does .copy() plus keyed assignment at module top; a real dict suffices.
    mod._MODEL_TO_CONVERSION_PATTERN = {}

    def get_checkpoint_conversion_mapping(model_type, *args, **kwargs):
        # None is peft's "no conversion registered"; both callsites early-return on it.
        return None

    def get_model_conversion_mapping(model, *args, **kwargs):
        return None

    mod.get_checkpoint_conversion_mapping = get_checkpoint_conversion_mapping
    mod.get_model_conversion_mapping = get_model_conversion_mapping
    return mod


def _install_transformers_conversion_mapping_stub():
    """Stub the 3 symbols peft 0.19.x imports from this module at top level."""
    name = "transformers.conversion_mapping"
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, _UNSLOTH_STUB_SENTINEL, False):
        return existing

    mod = _build_transformers_conversion_mapping_stub()
    sys.modules[name] = mod
    # Attach to parent so attribute-style access matches a real submodule.
    parent = sys.modules.get("transformers")
    if parent is not None and not hasattr(parent, "conversion_mapping"):
        try:
            parent.conversion_mapping = mod
        except Exception:
            # Frozen parent: the sys.modules entry is enough for `from ... import`.
            pass
    return mod


def _build_transformers_core_model_loading_stub():
    """Build (not install) peft's 8 symbols, so the same objects can also
    backfill a REAL module missing only some of them.

    ``Concatenate`` and ``ConversionOps`` MUST be real classes (peft subclasses
    them at module top); the rest only appear in runtime calls gated behind
    ``is_transformers_ge_v5``."""
    mod = _make_peft_stub_module("transformers.core_model_loading")

    class ConversionOps:
        def convert(self, *args, **kwargs):  # pragma: no cover - inert stub
            raise NotImplementedError(
                "unsloth stub: transformers.core_model_loading.ConversionOps "
                "is a no-op on transformers <5. Upgrade transformers to v5+ "
                "to use peft.utils.transformers_weight_conversion at runtime."
            )

        @property
        def reverse_op(self):  # pragma: no cover - inert stub
            raise NotImplementedError

    class Concatenate(ConversionOps):
        def __init__(
            self,
            dim = 0,
            *args,
            **kwargs,
        ):
            self.dim = dim

    class MergeModulelist(ConversionOps):
        def __init__(self, *args, **kwargs):
            pass

    class Transpose(ConversionOps):
        def __init__(
            self,
            dim0 = 0,
            dim1 = 1,
            *args,
            **kwargs,
        ):
            self.dim0 = dim0
            self.dim1 = dim1

    class WeightConverter:
        def __init__(self, *args, **kwargs):
            # Accept any signature; upstream class evolves.
            self.args = args
            self.kwargs = kwargs

    class WeightRenaming:
        def __init__(
            self,
            source_patterns = None,
            target_patterns = None,
            *args,
            **kwargs,
        ):
            self.source_patterns = source_patterns
            self.target_patterns = target_patterns

    def dot_natural_key(key):
        return key

    def rename_source_key(original_key, renamings, converters):
        return original_key, None

    mod.ConversionOps = ConversionOps
    mod.Concatenate = Concatenate
    mod.MergeModulelist = MergeModulelist
    mod.Transpose = Transpose
    mod.WeightConverter = WeightConverter
    mod.WeightRenaming = WeightRenaming
    mod.dot_natural_key = dot_natural_key
    mod.rename_source_key = rename_source_key
    return mod


def _install_transformers_core_model_loading_stub():
    """Install the core_model_loading stub, unless a real module is present."""
    name = "transformers.core_model_loading"
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, _UNSLOTH_STUB_SENTINEL, False):
        return existing

    mod = _build_transformers_core_model_loading_stub()
    sys.modules[name] = mod
    parent = sys.modules.get("transformers")
    if parent is not None and not hasattr(parent, "core_model_loading"):
        try:
            parent.core_model_loading = mod
        except Exception:
            pass
    return mod


# Names peft's transformers_weight_conversion imports at module top; a real module missing any breaks it like an absent one.
_PEFT_REQUIRED_SYMBOLS = {
    "transformers.conversion_mapping": (
        "_MODEL_TO_CONVERSION_PATTERN",
        "get_checkpoint_conversion_mapping",
        "get_model_conversion_mapping",
    ),
    "transformers.core_model_loading": (
        "Concatenate",
        "ConversionOps",
        "MergeModulelist",
        "Transpose",
        "WeightConverter",
        "WeightRenaming",
        "dot_natural_key",
        "rename_source_key",
    ),
}
_PEFT_STUB_BUILDERS = {
    "transformers.conversion_mapping": _build_transformers_conversion_mapping_stub,
    "transformers.core_model_loading": _build_transformers_core_model_loading_stub,
}


def _backfill_missing_peft_symbols(name):
    """Add to a REAL transformers submodule only the peft symbols it lacks.

    transformers 5.0.0.dev0 ships ``conversion_mapping`` without
    ``_MODEL_TO_CONVERSION_PATTERN``, so peft's top-level import raises
    ImportError even though the module imports fine; stubbing it wholesale would
    replace working transformers code. The donors are inert, which is right
    where the symbol never existed but wrong for a transformers 5 that HAS
    conversions and merely renamed one, hence the warning.

    Strictly additive and idempotent. Returns the names added."""
    try:
        mod = importlib.import_module(name)
    except Exception:
        return ()
    if getattr(mod, _UNSLOTH_STUB_SENTINEL, False):
        return ()  # our own stub already provides the full set
    missing = [s for s in _PEFT_REQUIRED_SYMBOLS[name] if not hasattr(mod, s)]
    if not missing:
        return ()
    donor = _PEFT_STUB_BUILDERS[name]()
    added = []
    for symbol in missing:
        try:
            setattr(mod, symbol, getattr(donor, symbol))
            added.append(symbol)
        except Exception:
            pass  # frozen or slotted module object
    if added:
        _warn_peft_symbols_backfilled(name, added)
    return tuple(added)


# An empty pattern is peft's own starting point; the rest stand in for real upstream behaviour, so those are worth warning about.
_PEFT_INERT_BACKFILL_IS_FINE = frozenset(("_MODEL_TO_CONVERSION_PATTERN",))


def _warn_peft_symbols_backfilled(name, added):
    """Say when an inert stand-in went into a module that is otherwise real."""
    substantive = [s for s in added if s not in _PEFT_INERT_BACKFILL_IS_FINE]
    if not substantive:
        return
    warnings.warn(
        f"Unsloth: {name} is missing {', '.join(substantive)}, so peft could "
        f"not be imported. Added inert stand-ins to get the import through; "
        f"weight conversions that rely on them will be skipped. Upgrading "
        f"transformers is the real fix.",
        RuntimeWarning,
        stacklevel = 2,
    )


def fix_peft_transformers_weight_conversion_import():
    """Make ``from peft.utils import transformers_weight_conversion`` import
    cleanly on (peft 0.19.x, transformers 4.x) by stubbing the two missing
    transformers-v5 submodules. See header block above for details.

    Must run BEFORE ``patch_peft_weight_converter_compatibility`` -- that
    function's bare ``except (ImportError, AttributeError): return`` would
    otherwise silently no-op.

    No-op if peft / transformers missing, or if the peft module already
    imports cleanly. Idempotent and strictly additive (never overwrites a
    real ``transformers.conversion_mapping`` / ``core_model_loading``).

    Returns True if patched, False if no action needed, None if peft absent."""
    if importlib.util.find_spec("peft") is None:
        return None

    # Already importable: either we patched, or transformers is v5+.
    try:
        importlib.import_module("peft.utils.transformers_weight_conversion")
        return False
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", "") or ""
        if missing not in (
            "transformers.conversion_mapping",
            "transformers.core_model_loading",
        ):
            return False
    except ImportError as exc:
        # Older Python ImportError has no .name; string-match instead.
        msg = str(exc)
        if (
            "transformers.conversion_mapping" not in msg
            and "transformers.core_model_loading" not in msg
        ):
            return False

    # Need transformers loaded to attach stubs to its package.
    transformers_root = sys.modules.get("transformers")
    if transformers_root is None:
        try:
            transformers_root = importlib.import_module("transformers")
        except Exception:
            return False

    # Stub only the genuinely missing submodules; never clobber real ones.
    patched_any = False
    if not _peft_stub_module_importable("transformers.conversion_mapping"):
        _install_transformers_conversion_mapping_stub()
        patched_any = True

    if not _peft_stub_module_importable("transformers.core_model_loading"):
        _install_transformers_core_model_loading_stub()
        patched_any = True

    # transformers 5.x kept both modules but dropped names peft imports; backfill them.
    patched_any = _backfill_missing_conversion_symbols() or patched_any

    # An importable submodule can still lack single symbols; backfill just those instead of replacing the module wholesale.
    backfilled = {}
    for _submodule in _PEFT_REQUIRED_SYMBOLS:
        added = _backfill_missing_peft_symbols(_submodule)
        if added:
            backfilled[_submodule] = added
            patched_any = True
    if backfilled:
        logger.info(
            "Unsloth: backfilled peft symbols missing from transformers: "
            + "; ".join(f"{m}: {', '.join(s)}" for m, s in backfilled.items())
        )

    if not patched_any:
        # Real submodules present and complete; the failure was for another reason.
        return False

    # Force a fresh import now that stubs are in place, dropping any cached None entry first so importlib retries.
    pkg = "peft.utils.transformers_weight_conversion"
    if pkg in sys.modules and sys.modules[pkg] is None:
        del sys.modules[pkg]
    try:
        importlib.import_module(pkg)
    except Exception:
        # Other upstream drift; stubs stay installed so a later retry succeeds.
        return True

    logger.info(
        "Unsloth: stubbed transformers.conversion_mapping / "
        "transformers.core_model_loading so peft.utils."
        "transformers_weight_conversion imports cleanly on "
        "transformers <5."
    )
    return True


# Names peft.utils.transformers_weight_conversion imports at module top; kept beside the stubs
_PEFT_CONVERSION_SYMBOLS = {
    "transformers.conversion_mapping": (
        "_MODEL_TO_CONVERSION_PATTERN",
        "get_checkpoint_conversion_mapping",
        "get_model_conversion_mapping",
    ),
    "transformers.core_model_loading": (
        "Concatenate",
        "ConversionOps",
        "MergeModulelist",
        "Transpose",
        "WeightConverter",
        "WeightRenaming",
        "dot_natural_key",
        "rename_source_key",
    ),
}

# Symbols peft calls; on a real transformers an inert stub would answer wrongly, so raise.
_PEFT_CONVERSION_RUNTIME_SYMBOLS = frozenset(
    (
        "transformers.core_model_loading.dot_natural_key",
        "transformers.core_model_loading.rename_source_key",
        "transformers.core_model_loading.WeightRenaming",
        "transformers.core_model_loading.WeightConverter",
        # peft uses isinstance on these, so an inert stub silently skips conversion.
        "transformers.core_model_loading.Concatenate",
        "transformers.core_model_loading.MergeModulelist",
        "transformers.core_model_loading.Transpose",
        "transformers.conversion_mapping.get_checkpoint_conversion_mapping",
        "transformers.conversion_mapping.get_model_conversion_mapping",
    )
)


def _unsupported_conversion_symbol(qualified, donor_value = None):
    """A stand-in that satisfies the import and refuses to answer wrongly.

    Shaped like whatever it replaces: peft runs `isinstance(entry, X)` on the
    class-valued names, so those stay classes -- never instantiable, which
    makes the isinstance answer False, and False is right when the class does
    not exist.
    """
    short = qualified.rsplit(".", 1)[-1]
    message = (
        f"Unsloth: this transformers does not provide {qualified}, which "
        "peft.utils.transformers_weight_conversion calls to convert LoRA "
        "weights. Unsloth supplied a placeholder so the import succeeds; "
        "answering for it would silently mis-convert the adapter. Pin a "
        "transformers that still exports it, or a peft that does not need it."
    )
    if isinstance(donor_value, type):
        # isinstance must raise, not answer False, or peft drops the operations silently.
        class _RefusingMeta(type):
            def __instancecheck__(cls, instance):
                raise RuntimeError(message)

        def _refuse_init(self, *args, **kwargs):
            raise RuntimeError(message)

        return _RefusingMeta(
            short,
            (object,),
            {
                "__init__": _refuse_init,
                "__doc__": message,
            },
        )

    def _refuse(*args, **kwargs):
        raise RuntimeError(message)

    _refuse.__name__ = _refuse.__qualname__ = short
    _refuse.__doc__ = message
    return _refuse


# Snapshot of the conversion map for when it is gone; many fused MoE types lack 'moe' in name.
_PEFT_MOE_CONVERSION_PATTERNS = {
    # Base patterns map to themselves; mixtral lacks 'moe'. qwen3_5_moe is separate on 5.3.0.
    "mixtral": "mixtral",
    "qwen2_moe": "qwen2_moe",
    "qwen3_5_moe": "qwen2_moe",
    "minimax": "mixtral",
    "minimax_m2": "mixtral",
    "afmoe": "qwen2_moe",
    "beam": "qwen2_moe",
    "cohere2_moe": "qwen2_moe",
    "deepseek_v2": "qwen2_moe",
    "deepseek_v3": "qwen2_moe",
    "deepseek_v32": "qwen2_moe",
    "dots1": "qwen2_moe",
    "ernie4_5_moe": "qwen2_moe",
    "exaone_moe": "qwen2_moe",
    "flex_olmo": "qwen2_moe",
    "glm4_moe": "qwen2_moe",
    "glm4_moe_lite": "qwen2_moe",
    "glm4v_moe": "qwen2_moe",
    "glm_moe_dsa": "qwen2_moe",
    "hunyuan_v1_moe": "qwen2_moe",
    "longcat_flash": "qwen2_moe",
    # Registered by unsloth/models/longcat_lsa.py, so the snapshot must agree with the live map.
    "longcat_flash_lsa": "qwen2_moe",
    "mellum": "qwen2_moe",
    "olmoe": "qwen2_moe",
    "qwen3_moe": "qwen2_moe",
    "qwen3_next": "qwen2_moe",
    "qwen3_omni_moe": "qwen2_moe",
    "qwen3_omni_moe_thinker": "qwen2_moe",
    "qwen3_omni_moe_text": "qwen2_moe",
    "solar_open": "qwen2_moe",
    # transformers (main, November 2026) aliases Sarvam's MLA MoE to the qwen2_moe conversion.
    "sarvam_mla": "qwen2_moe",
    # Keyed by class name, case kept: transformers aliases UnlimitedOcrTextModel to qwen2_moe.
    "UnlimitedOcrTextModel": "qwen2_moe",
    # Same shape: transformers (main, November 2026) aliases the dots3-note text model's class.
    "Dots3NoteTextModel": "qwen2_moe",
}

# MoE-named types whose conversion family is NOT one of the two fused ones, so peft's
# _convert_peft_config_moe finds no mapping entry and returns without a rewrite. The substring
# hint below raised for these on the name alone. Checked before the hint, never instead of
# the snapshot above.
_PEFT_MOE_NAMED_NOT_FUSED = frozenset(
    (
        "granitemoehybrid",
        "granitemoeshared",
        "qwen3_5_moe_text",
        # transformers (main, December 2026) maps it to qwen4_exp_text, built from qwen3_5_moe_text.
        "qwen4_moe_text",
        # Keyed by class name: Qwen3-Omni MoE thinkers alias a dense thinker that peft skips.
        "Qwen3OmniMoeThinkerForConditionalGeneration",
        "Qwen3OmniMoeThinkerModel",
    )
)

# MoE types missing from the map: peft get returns None so raising breaks loads; missing from one version only stays fused
_PEFT_MOE_NAMED_NOT_CONVERTED = frozenset(
    (
        "ernie4_5_vl_moe",
        "glm4v_moe_text",
        "glm4v_moe_vision",
        "granitemoe",
        "jetmoe",
        "lfm2_moe",
        "phimoe",
        "qwen3_vl_moe",
        "qwen3_vl_moe_text",
    )
)

# Matches needed to accept a renamed map; three rules out coincidence.
_CONVERSION_MAP_MATCHES = 3


def _recover_conversion_pattern_map(real):
    """Find the model-type map under whatever name this transformers uses.

    peft copies this dict and looks model families up in it, so an empty one
    is not a harmless placeholder: `_convert_peft_config_moe` misses the
    lookup and leaves legacy LoRA targets unconverted, with no error. The most
    likely reason for the name to disappear is a rename, so go by shape --
    a non-empty module-level `dict[str, str]` -- rather than by name.

    Shape alone is not enough to install one, though. A module that renames the
    map is just as likely to carry some other `dict[str, str]` (an alias table,
    a doc map), and the largest of those is not the conversion map. So a
    candidate also has to agree with the known model-type -> pattern pairs
    above, and the best agreement wins rather than the biggest dict. Nothing
    convincing means nothing recovered: the caller then installs the map that
    raises on a MoE lookup, which is the safe answer, not the wrong one.
    """
    best = None
    best_matches = 0
    for attribute in vars(real).values():
        if not isinstance(attribute, dict) or not attribute:
            continue
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in attribute.items()):
            continue
        matches = sum(1 for k, v in _PEFT_MOE_CONVERSION_PATTERNS.items() if attribute.get(k) == v)
        if matches < _CONVERSION_MAP_MATCHES:
            continue
        if matches > best_matches or (matches == best_matches and len(attribute) > len(best)):
            best, best_matches = attribute, matches
    return best


_MISSING = object()


class _UnavailableConversionPatternMap(dict):
    """A conversion map that answers only for entries someone put in it, and raises otherwise.

    Stands in when transformers has REMOVED the model-type map rather than renamed it, so
    there is nothing to recover. Importing peft's converter still works, which is the point
    of the backfill, but a lookup we cannot answer honestly raises where it happens instead
    of returning None and letting the adapter load mis-converted.

    ``copy`` returns another one of these because peft copies the map at import
    (`_MODEL_TO_CONVERSION_PATTERN = _MODEL_TO_CONVERSION_PATTERN.copy()`) and a plain dict
    copy would be silent again. Writes still work, so peft's own `["mixtral"] = "mixtral"`
    lands and answers normally.
    """

    _MESSAGE = (
        "Unsloth: this transformers exports no model-type conversion map, so peft cannot "
        "convert legacy LoRA targets for fused MoE checkpoints. Re-save the adapter with a "
        "transformers that still ships transformers.conversion_mapping, or load it with a "
        "peft that does not need the conversion."
    )

    # Only fused-MoE lookups are unsafe to answer with None; raising for all breaks normal loads.
    _MOE_HINTS = ("moe", "mixtral")

    def _is_moe(self, key):
        name = str(key).lower()
        # Both spellings: model types are lowercase, the class-name aliases are not.
        if key in _PEFT_MOE_CONVERSION_PATTERNS or name in _PEFT_MOE_CONVERSION_PATTERNS:
            return True
        if key in _PEFT_MOE_NAMED_NOT_FUSED or name in _PEFT_MOE_NAMED_NOT_FUSED:
            return False
        if name in _PEFT_MOE_NAMED_NOT_CONVERTED:
            return False
        return any(hint in name for hint in self._MOE_HINTS)

    def _answer(self, key, default):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        if self._is_moe(key):
            raise RuntimeError(self._MESSAGE)
        return default

    def copy(self):
        new = type(self)()
        dict.update(new, self)
        return new

    def get(
        self,
        key,
        default = None,
    ):
        return self._answer(key, default)

    def __getitem__(self, key):
        answer = self._answer(key, _MISSING)
        if answer is _MISSING:
            raise KeyError(key)
        return answer


def _backfill_conversion_symbols_once(builders, added):
    """One pass over the modules. Returns True if any was left unimportable.

    Split out so the caller can run it again: a module that could not be
    imported this time may import fine once a module later in the pass has been
    backfilled.
    """
    skipped = False
    for name, symbols in _PEFT_CONVERSION_SYMBOLS.items():
        real = sys.modules.get(name)
        if real is None:
            try:
                real = importlib.import_module(name)
            except Exception:
                skipped = True
                continue
        if getattr(real, _UNSLOTH_STUB_SENTINEL, False):
            continue  # ours already, and complete
        missing = [s for s in symbols if not hasattr(real, s)]
        if not missing:
            continue
        # Build the stub off to the side rather than installing it, so the real module keeps its identity and its other exports.
        donor = builders[name]()
        for symbol in missing:
            qualified = f"{name}.{symbol}"
            if symbol == "_MODEL_TO_CONVERSION_PATTERN":
                # The stub's empty dict silently drops every alias peft looks up; recover the real one.
                recovered = _recover_conversion_pattern_map(real)
                if recovered is None:
                    logger.warning(
                        "Unsloth: this transformers exports no model-type "
                        "conversion map, so peft cannot convert legacy LoRA "
                        "targets for fused MoE checkpoints. Adapters for other "
                        "architectures are unaffected."
                    )
                # Empty dict fails silently: peft's .get(model_type, None) returns None, so MoE adapters load with legacy targets unconverted.
                setattr(
                    real,
                    symbol,
                    dict(recovered) if recovered else _UnavailableConversionPatternMap(),
                )
                added.append(qualified)
                continue
            if qualified in _PEFT_CONVERSION_RUNTIME_SYMBOLS:
                # peft calls this one: the stubs only make the import work on transformers <5; on a real transformers a stub would answer wrongly.
                setattr(
                    real,
                    symbol,
                    _unsupported_conversion_symbol(qualified, getattr(donor, symbol, None)),
                )
                added.append(qualified)
                continue
            if hasattr(donor, symbol):
                setattr(real, symbol, getattr(donor, symbol))
                added.append(qualified)
    return skipped


def _backfill_missing_conversion_symbols():
    """Add only the names a real module is missing, taken from our own stub.

    Never replaces a module and never overwrites a name transformers defines,
    so this is a no-op on every release that still exports them.
    """
    # _build_ not _install_: installing also attaches the stub to the transformers package.
    builders = {
        "transformers.conversion_mapping": _build_transformers_conversion_mapping_stub,
        "transformers.core_model_loading": _build_transformers_core_model_loading_stub,
    }
    added = []
    # Repeat: conversion_mapping imports from core_model_loading, so one pass may not suffice.
    for _attempt in range(len(_PEFT_CONVERSION_SYMBOLS) + 1):
        before = len(added)
        skipped = _backfill_conversion_symbols_once(builders, added)
        if not skipped or len(added) == before:
            break
    if added:
        logger.info(
            "Unsloth: backfilled %s so peft.utils."
            "transformers_weight_conversion imports on this transformers.",
            ", ".join(added),
        )
    return bool(added)


def patch_peft_float8_adapter_upcast():
    """PEFT < 0.19 builds adapters in an FP8 base weight's dtype; upcast them to float32 as PEFT >= 0.19 does."""
    try:
        import torch
        import peft.tuners.tuners_utils as tu
    except Exception:
        return
    original = getattr(tu, "cast_adapter_dtype", None)
    if original is None or getattr(original, "_unsloth_float8_upcast", False):
        return
    try:
        from peft.utils.constants import UPCAST_DTYPES  # noqa: F401  (PEFT >= 0.19 already upcasts float8)
        return
    except ImportError:
        pass
    float8 = tuple(
        getattr(torch, n)
        for n in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
        if hasattr(torch, n)
    )

    @functools.wraps(original)
    def cast_adapter_dtype(
        model,
        adapter_name,
        autocast_adapter_dtype = True,
    ):
        original(model, adapter_name = adapter_name, autocast_adapter_dtype = autocast_adapter_dtype)
        if not autocast_adapter_dtype:
            return
        for module in model.modules():
            if not isinstance(module, tu.BaseTunerLayer):
                continue
            for name in module.adapter_layer_names:
                layer = getattr(module, name, None)
                if not isinstance(layer, torch.nn.Module) or adapter_name not in layer:
                    continue
                item = layer[adapter_name]
                params = item.parameters() if isinstance(item, torch.nn.Module) else (item,)
                for p in params:
                    if p.dtype in float8:
                        p.data = p.data.to(torch.float32)

    cast_adapter_dtype._unsloth_float8_upcast = True
    tu.cast_adapter_dtype = cast_adapter_dtype


def _include_lora_only_bias(selected, state_dict):
    for key in tuple(selected):
        if key.endswith(".lora_A.weight"):
            bias = key.removesuffix("lora_A.weight") + "base_layer.bias"
            if bias in state_dict:
                selected.setdefault(bias, state_dict[bias])


def peft_lora_only_bias_selector(original):
    """Also keep bias = "lora_only" biases; PEFT < 0.21 selects proj.bias, not the trained base_layer.bias."""
    try:
        from peft.tuners.tuners_utils import BaseTuner
        from peft.utils import save_and_load
    except ImportError:
        return original
    if hasattr(BaseTuner, "_get_learnable_bias_state_dict") or getattr(
        original, "_unsloth_lora_only_bias", False
    ):
        return original

    @functools.wraps(original)
    def get_peft_model_state_dict(
        model,
        state_dict = None,
        adapter_name = "default",
        unwrap_compiled = False,
        *args,
        **kwargs,
    ):
        root = getattr(model, "_orig_mod", model) if unwrap_compiled else model
        config = getattr(root, "peft_config", {}).get(adapter_name)
        repair = getattr(config, "bias", None) == "lora_only"
        # HF TP gathers inside PEFT, but the input may still hold local shards: skip the repair.
        get_tp_info = getattr(save_and_load, "_get_tp_info", None)
        if repair and get_tp_info is not None and get_tp_info(root) is not None:
            repair = False
        if repair and state_dict is None:
            state_dict = root.state_dict()
        selected = original(model, state_dict, adapter_name, unwrap_compiled, *args, **kwargs)
        if repair:
            _include_lora_only_bias(selected, state_dict)
        return selected

    get_peft_model_state_dict._unsloth_lora_only_bias = True
    return get_peft_model_state_dict


def patch_peft_lora_only_bias():
    try:
        import peft
        from peft.utils import save_and_load
    except ImportError:
        return
    original = save_and_load.get_peft_model_state_dict
    patched = peft_lora_only_bias_selector(original)
    if patched is original:
        return
    for module in (save_and_load, peft.utils, peft.peft_model, peft):
        if getattr(module, "get_peft_model_state_dict", None) is original:
            module.get_peft_model_state_dict = patched


def patch_peft_shared_active_adapter():
    """Compiled layers guard on peft's shared active-adapter str; TRL DPO's ref switch broke Gemma 4 E2B recompute."""
    try:
        import peft.tuners.tuners_utils as tu
    except Exception:
        return
    layer_cls = getattr(tu, "BaseTunerLayer", None)
    original = getattr(layer_cls, "set_adapter", None)
    if original is None or getattr(original, "_unsloth_shared_active_adapter", False):
        return

    @functools.wraps(original)
    def set_adapter(self, adapter_names, *args, **kwargs):
        out = original(self, adapter_names, *args, **kwargs)
        active = self.__dict__.get("_active_adapter")
        if type(active) is list and len(active) == 1 and type(active[0]) is str:
            self._active_adapter = sys.intern(active[0])
        return out

    set_adapter._unsloth_shared_active_adapter = True
    layer_cls.set_adapter = set_adapter


def patch_peft_weight_converter_compatibility():
    """Allow PEFT converter rebuilds on legacy converter constructors."""
    try:
        from peft.utils import transformers_weight_conversion as twc
    except (ImportError, AttributeError):
        return

    _patch_peft_moe_target_conversion(twc)

    if getattr(twc, "_unsloth_weight_converter_compat_patch", False):
        return

    import threading

    original_build = twc.build_peft_weight_mapping
    patch_lock = threading.RLock()

    def _patch_weight_converter_ctors(weight_conversions, patched):
        seen_classes = set()

        for conversion in weight_conversions:
            conversion_cls = conversion.__class__
            if conversion_cls in seen_classes:
                continue
            seen_classes.add(conversion_cls)

            original_init = conversion_cls.__init__
            params = inspect.signature(original_init).parameters
            supports_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            supports_distributed = "distributed_operation" in params
            supports_quantization = "quantization_operation" in params
            if supports_kwargs or (supports_distributed and supports_quantization):
                continue

            def _compat_init(
                self,
                *args,
                __original_init = original_init,
                __supports_distributed = supports_distributed,
                __supports_quantization = supports_quantization,
                **kwargs,
            ):
                unsupported = {}
                if not __supports_distributed and "distributed_operation" in kwargs:
                    unsupported["distributed_operation"] = kwargs.pop("distributed_operation")
                if not __supports_quantization and "quantization_operation" in kwargs:
                    unsupported["quantization_operation"] = kwargs.pop("quantization_operation")
                result = __original_init(self, *args, **kwargs)
                for name, value in unsupported.items():
                    if hasattr(self, name):
                        setattr(self, name, value)
                return result

            conversion_cls.__init__ = _compat_init
            patched.append((conversion_cls, original_init))

    @functools.wraps(original_build)
    def _build_peft_weight_mapping_compat(
        weight_conversions,
        adapter_name,
        peft_config = None,
    ):
        if not weight_conversions:
            return original_build(weight_conversions, adapter_name, peft_config)

        patched_classes = []
        with patch_lock:
            try:
                _patch_weight_converter_ctors(weight_conversions, patched_classes)
                return original_build(weight_conversions, adapter_name, peft_config)
            finally:
                for conversion_cls, original_init in patched_classes:
                    conversion_cls.__init__ = original_init

    twc.build_peft_weight_mapping = _build_peft_weight_mapping_compat
    twc._unsloth_weight_converter_compat_patch = True


def _patch_peft_moe_target_conversion(twc):
    """Keep PEFT 0.19 MoE conversion from rewriting explicit Unsloth targets."""
    if getattr(twc, "_unsloth_moe_target_conversion_patch", False):
        return

    original_convert_moe = getattr(twc, "_convert_peft_config_moe", None)
    if original_convert_moe is None:
        return

    @functools.wraps(original_convert_moe)
    def _convert_peft_config_moe_unsloth(peft_config, model_type: str) -> None:
        if getattr(peft_config, "target_parameters", None):
            return

        target_modules = getattr(peft_config, "target_modules", None)
        if isinstance(target_modules, str):
            # peft 0.19 turns the string into a set of characters and then fails to find any target.
            if "." in target_modules or not hasattr(twc, "_resolve_string_target_modules"):
                return
            return original_convert_moe(peft_config, model_type)

        if not target_modules:
            return original_convert_moe(peft_config, model_type)

        explicit_targets = {
            target for target in target_modules if isinstance(target, str) and "." in target
        }
        if not explicit_targets:
            return original_convert_moe(peft_config, model_type)

        bare_targets = set(target_modules) - explicit_targets
        if not bare_targets:
            return

        peft_config.target_modules = bare_targets
        original_convert_moe(peft_config, model_type)
        peft_config.target_modules = set(peft_config.target_modules or ()) | explicit_targets

    twc._convert_peft_config_moe = _convert_peft_config_moe_unsloth
    # transformers <= 5.5 mapped qwen2_moe onto itself, later releases dropped it and peft adds only
    # "mixtral", so a qwen2_moe v4 adapter loaded with its experts silently unconverted.
    pattern_map = getattr(twc, "_MODEL_TO_CONVERSION_PATTERN", None)
    if isinstance(pattern_map, dict):
        for base_model_type in getattr(twc, "_MOE_TARGET_MODULE_MAPPING", {}):
            if not dict.__contains__(pattern_map, base_model_type):
                pattern_map[base_model_type] = base_model_type
    _patch_peft_moe_keep_linear_targets(twc)
    twc._unsloth_moe_target_conversion_patch = True


def _is_lora_linear_target(module):
    from torch import nn

    # Quantized linears PEFT wraps that are not nn.Linear: GPTQ / AWQ / HQQ / Megatron shapes, EETQ / AQLM names.
    if isinstance(module, nn.Linear):
        return True
    if isinstance(module, (nn.Embedding, nn.modules.conv._ConvNd)):
        return False
    if "Linear" in type(module).__name__:
        return True
    return any(
        hasattr(module, a) and hasattr(module, b)
        for a, b in (
            ("in_features", "out_features"),
            ("infeatures", "outfeatures"),
            ("input_size", "output_size"),
        )
    )


def _moe_linear_targets_to_restore(twc, model, before, peft_config):
    """Converted-away targets that name linear layers (shared experts, first_k_dense layers), which PEFT
    otherwise leaves without LoRA and whose v4 adapter weights it drops."""
    after = peft_config.target_modules
    if after is None or isinstance(after, str):
        return set()
    after = set(after)
    modules = list(model.named_modules())

    if isinstance(before, str):
        if not hasattr(twc, "_resolve_string_target_modules"):
            return set()
        old_names = set()
        for mapping in getattr(twc, "_MOE_TARGET_MODULE_MAPPING", {}).values():
            old_names.update(mapping)
        output = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        candidates = set()
        for name, module in modules:
            leaf = name.rpartition(".")[-1]
            if leaf not in old_names or leaf in after or not _is_lora_linear_target(module):
                continue
            if module is output:
                continue
            if before.lower() == "all-linear":
                candidates.add(leaf)  # peft resolves all-linear to leaf names too
            elif re.fullmatch(before, name):
                candidates.add(name)  # a regex may select one layer: keep exactly what it matched
    else:
        candidates = set(before) - after

    target_parameters = set(peft_config.target_parameters or ())
    restore = set()
    for target in candidates:
        matched = [
            (name, module)
            for name, module in modules
            if name == target or name.endswith("." + target)
        ]
        # Not the router or experts, and never a Linear whose weight is now a parameter target.
        linear = [
            name
            for name, module in matched
            if _is_lora_linear_target(module)
            and not any(
                f"{name}.weight" == parameter or f"{name}.weight".endswith("." + parameter)
                for parameter in target_parameters
            )
        ]
        if not linear:
            continue
        if len(linear) == len(matched):
            restore.add(target)
        else:
            restore.update(linear)  # a non-Linear namesake must not take the Linears down with it
    return restore


def _scope_moe_regex_parameters(
    pattern,
    targets,
    names,
    aliases,
    *,
    path_prefix = "",
    inferred = False,
):
    """A resolved suffix applies to every layer. Keep it only when the regex selected them all."""
    match = re.compile(pattern).fullmatch
    scoped = []
    for target in targets:
        if target not in aliases:
            scoped.append(target)
            continue
        paths = [name for name in names if name == target or name.endswith("." + target)]
        selected = []
        for name in paths:
            prefix = path_prefix + name[: -len(target)]
            if match(path_prefix + name) or any(match(prefix + old) for old in aliases[target]):
                selected.append(name)
        # Family-generated regexes may imply experts without naming their parameters.
        if len(selected) == len(paths) or (inferred and not selected):
            scoped.append(target)
        else:
            scoped.extend(selected)
    return scoped


def _narrow_regex_leaf_targets(model, before, peft_config):
    """PEFT >= 0.22 converts a regex target_modules to the bare leaf names it resolves to, so a regex scoped
    to one layer's projections puts LoRA on every layer's namesakes. A leaf that names only Linears, some of
    which the regex did not match, goes back to exactly the modules the regex matched."""
    after = peft_config.target_modules
    if not isinstance(before, str) or before.lower() == "all-linear":
        return
    if after is None or isinstance(after, str):
        return
    modules = list(model.named_modules())
    matched = {name for name, _ in modules if re.fullmatch(before, name)}
    narrowed = set()
    for target in after:
        if not isinstance(target, str) or "." in target:
            narrowed.add(target)
            continue
        hits = [(name, module) for name, module in modules if name.rpartition(".")[-1] == target]
        if not hits or not all(_is_lora_linear_target(module) for _, module in hits):
            narrowed.add(target)  # a parameter / non-Linear namesake: PEFT's own scoping applies
            continue
        names = {name for name, _ in hits}
        if names <= matched:
            narrowed.add(target)
        else:
            narrowed.update(names & matched)
    if narrowed:
        peft_config.target_modules = narrowed


def _patch_peft_moe_keep_linear_targets(twc, *, preserve_parameter_targets = False):
    original_convert = getattr(twc, "convert_peft_config_for_transformers", None)
    if original_convert is None or getattr(
        original_convert, "_unsloth_keeps_linear_targets", False
    ):
        return

    @functools.wraps(original_convert)
    def convert_peft_config_for_transformers(peft_config, model, *args, **kwargs):
        # Resolved target_parameters already name the fused stacks; converting again widens them.
        if preserve_parameter_targets and getattr(peft_config, "target_parameters", None):
            return
        before = getattr(peft_config, "target_modules", None)
        before = before if isinstance(before, str) or before is None else list(before)
        scope_parameters = (
            isinstance(before, str)
            and before.lower() != "all-linear"
            and not getattr(peft_config, "target_parameters", None)
        )
        if scope_parameters:
            patterns = {
                key: dict(getattr(peft_config, key, None) or {})
                for key in ("rank_pattern", "alpha_pattern")
            }
        # PEFT also maps a qualified live Linear's suffix to the routed stack; keep those out of the conversion.
        pinned = set()
        if (
            preserve_parameter_targets
            and before
            and not isinstance(before, str)
            and hasattr(model, "named_modules")
        ):
            dotted = {t for t in before if isinstance(t, str) and "." in t}
            if dotted:
                for name, module in model.named_modules():
                    if not _is_lora_linear_target(module):
                        continue
                    suffix = name
                    while "." in suffix:
                        if suffix in dotted:
                            pinned.add(suffix)
                        suffix = suffix.partition(".")[2]
                if pinned:
                    if pinned == set(before):
                        return
                    peft_config.target_modules = set(before) - pinned
        try:
            result = original_convert(peft_config, model, *args, **kwargs)
        except BaseException:
            if pinned:
                peft_config.target_modules = before
            raise
        if pinned:
            peft_config.target_modules = set(peft_config.target_modules or ()) | pinned
        if before is None or not hasattr(model, "named_modules"):
            return result
        parameters = getattr(peft_config, "target_parameters", None)
        if scope_parameters and parameters:
            kind = getattr(getattr(model, "config", None), "model_type", None)
            family = getattr(twc, "_MODEL_TO_CONVERSION_PATTERN", {}).get(kind)
            aliases = {}
            for old, new in getattr(twc, "_MOE_TARGET_MODULE_MAPPING", {}).get(family, {}).items():
                aliases.setdefault(new, []).append(old)
            if aliases:
                scoped = _scope_moe_regex_parameters(
                    before, parameters, [name for name, _ in model.named_parameters()], aliases
                )
                peft_config.target_parameters = set(scoped)
                # Shared-only regex can drop a routed stack: undo PEFT's fused rank/alpha for it, keep user patterns.
                for target in parameters:
                    if len(aliases.get(target, ())) < 2 or any(
                        name == target or name.endswith("." + target) for name in scoped
                    ):
                        continue
                    key = rf".*\.{re.escape(target)}"
                    for field, previous in patterns.items():
                        current = getattr(peft_config, field, None)
                        if current and key in current:
                            if key in previous:
                                current[key] = previous[key]
                            else:
                                current.pop(key)
        try:
            _narrow_regex_leaf_targets(model, before, peft_config)
        except Exception as exc:
            logger.warning("Unsloth: could not keep a regex LoRA target to its matches: %s", exc)
        try:
            restore = _moe_linear_targets_to_restore(twc, model, before, peft_config)
        except Exception as exc:
            logger.warning("Unsloth: could not restore MoE Linear LoRA targets: %s", exc)
            return result
        if restore:
            peft_config.target_modules = set(peft_config.target_modules) | restore
        return result

    convert_peft_config_for_transformers._unsloth_keeps_linear_targets = True
    twc.convert_peft_config_for_transformers = convert_peft_config_for_transformers


CAUSAL_CONV1D_BROKEN = False
_CAUSAL_CONV1D_PREFIX = "causal_conv1d"
_CAUSAL_CONV1D_BLOCKER_SENTINEL = "_unsloth_causal_conv1d_blocker"
VLLM_BROKEN = False
VLLM_DISABLED_REASON = None  # the warning logged when vLLM was disabled, for fast_inference errors
_VLLM_PREFIX = "vllm"
_VLLM_BLOCKER_SENTINEL = "_unsloth_vllm_blocker"
_ROCM_ENV_HINT_KEYS = (
    "ROCM_PATH",
    "ROCM_HOME",
    "HIP_PATH",
    "HSA_PATH",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)
_ROCM_PATH_HINTS = (
    Path("/opt/rocm"),
    Path("/dev/kfd"),
    Path("/sys/module/amdgpu"),
)
_AMDGPU_ASIC_ID_TABLE_PATH_ENV = "AMDGPU_ASIC_ID_TABLE_PATH"
_AMDGPU_ASIC_ID_CANDIDATE_PATHS = (
    Path("/usr/share/libdrm/amdgpu.ids"),
    Path("/usr/local/share/libdrm/amdgpu.ids"),
    Path("/opt/rocm/share/libdrm/amdgpu.ids"),
    Path("/opt/amdgpu/share/libdrm/amdgpu.ids"),
)


def _log_rocm_detection(message):
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(message)


@functools.lru_cache(1)
def _is_rocm_torch_build() -> bool:
    # Some custom ROCm builds lack a +rocm local version, so fall back to runtime hints.
    try:
        torch_version_raw = str(importlib_version("torch")).lower()
        if "rocm" in torch_version_raw:
            _log_rocm_detection("Unsloth: ROCm detection matched torch version tag (+rocm).")
            return True
    except Exception:
        pass

    for key in _ROCM_ENV_HINT_KEYS:
        value = os.environ.get(key, "")
        if isinstance(value, str) and value.strip():
            _log_rocm_detection(f"Unsloth: ROCm detection matched environment key `{key}`.")
            return True

    for path in _ROCM_PATH_HINTS:
        try:
            if path.exists():
                _log_rocm_detection(f"Unsloth: ROCm detection matched filesystem hint `{path}`.")
                return True
        except Exception:
            continue

    _log_rocm_detection("Unsloth: ROCm detection did not match any known hints.")
    return False


def _iter_amdgpu_asic_id_table_candidates():
    try:
        torch_spec = importlib.util.find_spec("torch")
    except Exception:
        torch_spec = None

    roots = []
    if torch_spec is not None:
        if torch_spec.origin:
            roots.append(Path(torch_spec.origin).resolve().parent)
        if torch_spec.submodule_search_locations:
            for location in torch_spec.submodule_search_locations:
                roots.append(Path(location).resolve())

    seen = set()
    for root in roots:
        for candidate in (
            root / "share" / "libdrm" / "amdgpu.ids",
            root.parent / "share" / "libdrm" / "amdgpu.ids",
            root.parent.parent / "share" / "libdrm" / "amdgpu.ids",
        ):
            candidate_str = str(candidate)
            if candidate_str in seen:
                continue
            seen.add(candidate_str)
            yield candidate

    for candidate in _AMDGPU_ASIC_ID_CANDIDATE_PATHS:
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        yield candidate


def configure_amdgpu_asic_id_table_path():
    configured = os.environ.get(_AMDGPU_ASIC_ID_TABLE_PATH_ENV, "").strip()
    if configured:
        configured_path = Path(configured)
        try:
            if configured_path.is_file():
                return str(configured_path)
        except Exception:
            pass

    if not _is_rocm_torch_build():
        return None

    for candidate in _iter_amdgpu_asic_id_table_candidates():
        try:
            if candidate.is_file():
                os.environ[_AMDGPU_ASIC_ID_TABLE_PATH_ENV] = str(candidate)
                if UNSLOTH_ENABLE_LOGGING:
                    logger.info(f"Unsloth: Set {_AMDGPU_ASIC_ID_TABLE_PATH_ENV}={candidate}")
                return str(candidate)
        except Exception:
            continue

    return None


# bitsandbytes Windows ROCm fix: rocminfo / hipInfo.exe are not on PATH, so ROCM_GPU_ARCH is "unknown" and warp size defaults to 64 (wrong on RDNA).
# Upstream fix unmerged (bitsandbytes#1969): a MetaPathFinder swaps both helpers right after bitsandbytes.cuda_specs executes. Must run before `import unsloth_zoo`.

# ---------------------------------------------------------------------------

_BNB_CUDA_SPECS_MODULE = "bitsandbytes.cuda_specs"
_BNB_ROCM_FIX_FINDER_SENTINEL = "_unsloth_bnb_rocm_fix_finder"
_BNB_ROCM_FIX_FUNCTION_FLAG = "__unsloth_bnb_rocm_fix__"


def _torch_rocm_device_props():
    """Device-0 props on a ROCm torch build with a visible GPU, else None.
    Never raises; bnb's own import initializes the device context anyway."""
    try:
        import torch

        if not getattr(getattr(torch, "version", None), "hip", None):
            return None
        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(0)
    except Exception:
        return None


def _iter_hipinfo_paths():
    """Yield existing hipInfo.exe paths: PATH, then HIP SDK / AMD installer locations.
    The interpreter's scripts dir is skipped: AMD torch wheels put an unsigned uv launcher
    there that Smart App Control blocks."""
    import shutil
    import sysconfig

    skip_dirs = set()
    try:
        for d in (sysconfig.get_path("scripts"), os.path.dirname(sys.executable or "")):
            if d:
                skip_dirs.add(os.path.normcase(os.path.normpath(d)))
    except Exception:
        pass
    candidates = []
    try:
        # The first PATH hit outside the skipped dirs, not just which()'s first hit.
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            entry = entry.strip().strip('"')
            if entry and os.path.normcase(os.path.normpath(entry)) not in skip_dirs:
                resolved = shutil.which("hipinfo.exe", path = entry)
                if resolved:
                    candidates.append(resolved)
                    break
    except Exception:
        pass
    for env_key in ("HIP_PATH", "ROCM_PATH"):
        root = os.environ.get(env_key, "").strip()
        if root:
            candidates.append(os.path.join(root, "bin", "hipInfo.exe"))
    rocm_root = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "AMD", "ROCm")
    try:
        if os.path.isdir(rocm_root):
            for version_dir in sorted(os.listdir(rocm_root), reverse = True):
                candidates.append(os.path.join(rocm_root, version_dir, "bin", "hipInfo.exe"))
    except Exception:
        pass

    seen = set()
    for candidate in candidates:
        try:
            key = os.path.normcase(os.path.normpath(candidate))
            if key in seen:
                continue
            seen.add(key)
            if os.path.isfile(candidate):
                yield candidate
        except Exception:
            continue


def _run_hipinfo(hipinfo_path):
    """Run hipInfo.exe and return its stdout, or "" on any failure."""
    import subprocess
    try:
        result = subprocess.run(
            [hipinfo_path],
            capture_output = True,
            text = True,
            timeout = 15,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.stdout or ""
    except Exception as e:
        _log_rocm_detection(f"Unsloth: `{hipinfo_path}` failed: {e}")
        return ""


def _unsloth_get_rocm_gpu_arch():
    """Replaces bnb's get_rocm_gpu_arch: torch device props first (no
    subprocess), then hipInfo.exe by absolute path, then a quiet "unknown"."""
    try:
        import torch
        if not getattr(getattr(torch, "version", None), "hip", None):
            return "unknown"
    except Exception:
        return "unknown"
    props = _torch_rocm_device_props()
    if props is not None:
        try:
            # gcnArchName may carry feature flags, e.g. "gfx90a:sramecc+:xnack-".
            arch = str(props.gcnArchName).split(":")[0].strip()
            if arch.startswith("gfx"):
                return arch
        except Exception:
            pass
    for hipinfo_path in _iter_hipinfo_paths():
        match = re.search(r"gcnArchName:\s+gfx([a-zA-Z\d]+)", _run_hipinfo(hipinfo_path))
        if match:
            return "gfx" + match.group(1)
    _log_rocm_detection(
        "Unsloth: Could not detect the ROCm GPU architecture - bitsandbytes will see `unknown`."
    )
    return "unknown"


def _unsloth_get_rocm_warpsize():
    """Replaces bnb 0.49.x get_rocm_warpsize: upstream defaults to 64 when
    rocminfo is missing, wrong on RDNA (wave 32)."""
    try:
        import torch
        if not getattr(getattr(torch, "version", None), "hip", None):
            return 32  # upstream behavior: NVIDIA warp size is always 32
    except Exception:
        return 64  # upstream behavior: default to 64 on failure
    props = _torch_rocm_device_props()
    if props is not None:
        # torch 2.11 ROCm exposes warp_size; some builds used warpSize.
        for attribute_name in ("warp_size", "warpSize"):
            warp_size = getattr(props, attribute_name, None)
            if isinstance(warp_size, int) and warp_size in (32, 64):
                return warp_size
    for hipinfo_path in _iter_hipinfo_paths():
        match = re.search(r"^\s*warpSize:\s+(\d+)", _run_hipinfo(hipinfo_path), re.MULTILINE)
        if match and int(match.group(1)) in (32, 64):
            return int(match.group(1))
    _log_rocm_detection(
        "Unsloth: Could not detect the ROCm warp size - defaulting to 64 "
        "(bitsandbytes' own default)."
    )
    return 64


setattr(_unsloth_get_rocm_gpu_arch, _BNB_ROCM_FIX_FUNCTION_FLAG, True)
setattr(_unsloth_get_rocm_warpsize, _BNB_ROCM_FIX_FUNCTION_FLAG, True)


def _bnb_rocm_helper_is_broken(function):
    """True only for upstream's subprocess-only detectors; co_names works
    where getsource fails. Versions consulting torch props are untouched."""
    if function is None or not callable(function):
        return False
    if getattr(function, _BNB_ROCM_FIX_FUNCTION_FLAG, False):
        return False  # Already ours.
    try:
        function = inspect.unwrap(function)
    except Exception:
        pass
    code = getattr(function, "__code__", None)
    co_names = getattr(code, "co_names", ()) if code is not None else ()
    if not co_names:
        return False  # C function or opaque wrapper -- do not touch.
    if "get_device_properties" in co_names or "gcnArchName" in co_names:
        return False  # Fixed upstream -- no-op.
    return "subprocess" in co_names


def _patch_bnb_cuda_specs_module(module):
    """Swap broken ROCm detection helpers on an executed cuda_specs module.
    Returns True when the module ends up patched (now or previously)."""
    patched = False
    for attribute_name, replacement in (
        ("get_rocm_gpu_arch", _unsloth_get_rocm_gpu_arch),
        ("get_rocm_warpsize", _unsloth_get_rocm_warpsize),
    ):
        original = getattr(module, attribute_name, None)
        if getattr(original, _BNB_ROCM_FIX_FUNCTION_FLAG, False):
            patched = True  # Already ours.
            continue
        if not _bnb_rocm_helper_is_broken(original):
            continue
        setattr(module, attribute_name, replacement)
        patched = True
        logger.info(
            f"Unsloth: Patched bitsandbytes.cuda_specs.{attribute_name} - "
            f"avoids PATH-dependent subprocess GPU detection on Windows ROCm."
        )
    return patched


class _BnbCudaSpecsPatchLoader(importlib.abc.Loader):
    __slots__ = ("_loader",)

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        if create_module is None:
            return None
        return create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        # Patch after the module body runs but before cextension calls it; the finder stays so reload re-patches
        try:
            _patch_bnb_cuda_specs_module(module)
        except Exception as e:
            _log_rocm_detection(f"Unsloth: bitsandbytes ROCm detection patch failed: {e}")

    def __getattr__(self, name):
        # Delegate get_source / get_filename etc. so introspection works.
        return getattr(self._loader, name)


class _BnbCudaSpecsPatchFinder(importlib.abc.MetaPathFinder):
    __slots__ = (_BNB_ROCM_FIX_FINDER_SENTINEL,)

    def __init__(self):
        setattr(self, _BNB_ROCM_FIX_FINDER_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname != _BNB_CUDA_SPECS_MODULE:
            return None
        # Delegate to the other meta-path finders (editable installs, frozen apps), skipping this one, then wrap the loader used.
        spec = None
        for finder in sys.meta_path:
            if finder is self or getattr(finder, _BNB_ROCM_FIX_FINDER_SENTINEL, False):
                continue
            finder_find_spec = getattr(finder, "find_spec", None)
            if finder_find_spec is None:
                continue
            try:
                spec = finder_find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        if not hasattr(spec.loader, "exec_module"):
            return None  # Legacy loader -- let the stock machinery handle it.
        spec.loader = _BnbCudaSpecsPatchLoader(spec.loader)
        return spec


def _repair_imported_bitsandbytes_rocm_constants():
    """bnb imported before unsloth: noise already fired, but fix detectors
    and cached constants, incl. by-value ROCM_WARP_SIZE_64 copies."""
    cuda_specs = sys.modules.get(_BNB_CUDA_SPECS_MODULE)
    if cuda_specs is None:
        return
    if not _patch_bnb_cuda_specs_module(cuda_specs):
        return

    try:
        arch = cuda_specs.get_rocm_gpu_arch()
    except Exception:
        arch = "unknown"
    warp_size_64 = None
    get_rocm_warpsize = getattr(cuda_specs, "get_rocm_warpsize", None)
    if callable(get_rocm_warpsize):
        try:
            warp_size_64 = get_rocm_warpsize() == 64
        except Exception:
            warp_size_64 = None

    for module_name, module in list(sys.modules.items()):
        if module is None or module is cuda_specs:
            continue
        if module_name != "bitsandbytes" and not module_name.startswith("bitsandbytes."):
            continue
        try:
            if arch != "unknown" and getattr(module, "ROCM_GPU_ARCH", None) == "unknown":
                module.ROCM_GPU_ARCH = arch
            if warp_size_64 is not None and isinstance(
                getattr(module, "ROCM_WARP_SIZE_64", None), bool
            ):
                module.ROCM_WARP_SIZE_64 = warp_size_64
        except Exception:
            continue
    logger.info("Unsloth: Repaired bitsandbytes ROCm arch / warp-size constants in place.")


def fix_bitsandbytes_rocm_arch_detection():
    """Fix bnb's import-time ROCm arch / warp-size detection on Windows
    (see header above). No-op on non-Windows, non-ROCm, missing or
    upstream-fixed bnb. Idempotent. Opt out: UNSLOTH_DISABLE_BNB_ROCM_FIX=1."""
    if os.environ.get("UNSLOTH_DISABLE_BNB_ROCM_FIX", "0") == "1":
        return
    if sys.platform != "win32":
        return
    if not _is_rocm_torch_build():
        return

    # Already imported: prevention impossible, repair in place instead.
    if _BNB_CUDA_SPECS_MODULE in sys.modules:
        try:
            _repair_imported_bitsandbytes_rocm_constants()
        except Exception:
            pass
        return

    try:
        if importlib.util.find_spec("bitsandbytes") is None:
            return
    except Exception:
        return

    for finder in sys.meta_path:
        if getattr(finder, _BNB_ROCM_FIX_FINDER_SENTINEL, False):
            return  # Already installed -- idempotent.
    sys.meta_path.insert(0, _BnbCudaSpecsPatchFinder())
    _log_rocm_detection("Unsloth: Installed the bitsandbytes ROCm arch detection patch hook.")


def _is_causal_conv1d_name(module_name: str) -> bool:
    return module_name == _CAUSAL_CONV1D_PREFIX or module_name.startswith(
        _CAUSAL_CONV1D_PREFIX + "."
    )


def _is_vllm_name(module_name: str) -> bool:
    return module_name == _VLLM_PREFIX or module_name.startswith(_VLLM_PREFIX + ".")


def _resolve_module_name(module_name, package):
    if not isinstance(module_name, str):
        return module_name
    if module_name.startswith("."):
        try:
            return importlib.util.resolve_name(module_name, package)
        except Exception:
            return module_name
    return module_name


def _is_broken_causal_conv1d_error(error) -> bool:
    checked = set()
    current = error
    while current is not None and id(current) not in checked:
        checked.add(id(current))
        message = str(current).lower()
        if (
            ("causal_conv1d_cuda" in message and "undefined symbol" in message)
            or ("_zn3c103hip28c10_hip_check_implementation" in message)
            or ("causal_conv1d" in message and "undefined symbol" in message)
        ):
            return True
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return False


# Our Linux x86_64 cp313 CUDA 13 builds for torch 2.13/2.14, which no upstream wheel matches.
_PREBUILT_KERNEL_RELEASE_URL = (
    "https://github.com/unslothai/unsloth/releases/download/prebuilt-wheels-cu13"
)
_FLASH_ATTN_TORCH213_SOURCE = "flash-attn @ git+https://github.com/Dao-AILab/flash-attention@edb5c76ee329b18ed95d1f7ea9aa522a1331ab7d"
_PREBUILT_KERNEL_VERSIONS = {
    "flash_attn": "2.8.4",
    "causal_conv1d": "1.7.0",
    "mamba_ssm": "2.3.2.post1",
}


def _glibc_at_least(major: int, minor: int) -> bool:
    # The builds run on ubuntu-22.04, and the linux_x86_64 tag lets pip install them on older glibc.
    try:
        name, version = platform.libc_ver()
        return name == "glibc" and tuple(int(x) for x in version.split(".")[:2]) >= (major, minor)
    except Exception:
        return False


def stale_kernel_hint(package: str, error) -> str:
    """How to rebuild ``package`` when ``error`` says its extension was built for another torch, else ""."""
    checked = set()
    current = error
    while current is not None and id(current) not in checked:
        checked.add(id(current))
        # Only an unresolved c10/at/torch symbol means a torch ABI break that a rebuild fixes.
        if re.search(r"undefined symbol: (?:_ZN\w*?(?:3c10|2at|5torch)|aoti_torch_)", str(current)):
            break
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    else:
        return ""
    try:
        import torch

        torch_version = str(torch.__version__)
        cuda = str(torch.version.cuda or "")
        cxx11 = bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True))
    except Exception:
        return ""
    public = torch_version.split("+")[0]
    # Only a stable release matches the wheel; a nightly or rc of the same minor has its own ABI.
    stable = re.fullmatch(r"(\d+)\.(\d+)\.\d+", public)
    minor = ".".join(stable.groups()) if stable else ""
    # Keep in step with wheel_utils' reused torch minors.
    minor = {"2.15": "2.14", "2.16": "2.14"}.get(minor, minor)
    loose = re.match(r"(\d+)\.(\d+)", public)
    torch_minor = tuple(int(x) for x in loose.groups()) if loose else (0, 0)
    head = f"Unsloth: {package} was built for a different torch than {torch_version}, so its fast kernels are off."
    if (
        package in _PREBUILT_KERNEL_VERSIONS
        and sys.platform.startswith("linux")
        and platform.machine().lower() in ("x86_64", "amd64")
        and sys.version_info[:2] == (3, 13)
        and not sysconfig.get_config_var("Py_GIL_DISABLED")
        and _glibc_at_least(2, 35)
        and minor in ("2.13", "2.14")
        and cuda.startswith("13.")
        and cxx11
    ):
        wheel = (
            f"{package}-{_PREBUILT_KERNEL_VERSIONS[package]}+cu13torch{minor}cxx11abiTRUE"
            "-cp313-cp313-linux_x86_64.whl"
        )
        return f"{head} To restore them:\n  pip install --no-deps --force-reinstall {_PREBUILT_KERNEL_RELEASE_URL}/{wheel}"
    dist = package.replace("_", "-")
    if package == "flash_attn" and torch_minor >= (2, 13):
        # The last flash-attn release predates the c++20 switch torch 2.13 headers need.
        return (
            f"{head} To restore them, rebuild it against this torch:\n"
            f'  pip install --no-deps --no-build-isolation --no-cache-dir --force-reinstall "{_FLASH_ATTN_TORCH213_SOURCE}"'
        )
    return (
        f"{head} To restore them, rebuild it against this torch:\n"
        f"  pip install --no-deps --no-build-isolation --no-cache-dir --force-reinstall --no-binary {dist} {dist}"
    )


def _is_broken_vllm_error(error) -> bool:
    checked = set()
    current = error
    while current is not None and id(current) not in checked:
        checked.add(id(current))
        message = str(current).lower()
        if (
            ("vllm/_c" in message or "vllm._c" in message)
            and (
                "undefined symbol" in message
                or "cannot open shared object file" in message
                or ".so:" in message
            )
        ) or ("vllm" in message and "undefined symbol" in message):
            return True
        # Forced extension loads raise the bare loader error without the vllm._C wrapper.
        if "cannot open shared object file" in message:
            return True
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return False


def _is_vllm_needs_transformers_v5_error(error) -> bool:
    # vLLM >= 0.24 raises ImportError at import under transformers < 5 (vllm/transformers_utils/config.py).
    checked = set()
    current = error
    while current is not None and id(current) not in checked:
        checked.add(id(current))
        message = str(current).lower()
        if "support for transformers v4" in message and "removed in vllm" in message:
            return True
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return False


_VLLM_RELEASES_URL = "https://github.com/vllm-project/vllm/releases"
_VLLM_INSTALL_DOCS_URL = "https://docs.vllm.ai/en/latest/getting_started/installation/gpu/"

# Plain numeric release only (e.g. 0.23.0): rc, dev and post versions have no GitHub release asset, so never name a wheel.
_VLLM_RELEASE_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)*$")

# Normalises platform.machine() onto the arch spelling used in wheel names.
_VLLM_WHEEL_ARCHES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
    "aarch64": "aarch64",
    "arm64": "aarch64",
}


def _both_arches(manylinux_tag):
    return {"x86_64": manylinux_tag, "aarch64": manylinux_tag}


# Cannot derive wheel names (tags vary); transcribed from real assets; extend on new releases.
_VLLM_WHEEL_ASSETS = (
    (
        "0.11.0",
        "0.11.0",
        {12: ("", {"x86_64": "manylinux1", "aarch64": "manylinux2014"})},
    ),
    (
        "0.11.1",
        "0.11.2",
        {
            12: ("", {"x86_64": "manylinux1", "aarch64": "manylinux2014"}),
            13: ("cu130", {"x86_64": "manylinux1"}),
        },
    ),
    (
        "0.12.0",
        "0.12.0",
        {
            12: ("", _both_arches("manylinux_2_31")),
            13: ("cu130", {"x86_64": "manylinux_2_31"}),
        },
    ),
    (
        "0.13.0",
        "0.19.1",
        {
            12: ("", _both_arches("manylinux_2_31")),
            13: ("cu130", _both_arches("manylinux_2_35")),
        },
    ),
    (
        "0.20.0",
        "0.20.2",
        {
            12: ("cu129", _both_arches("manylinux_2_31")),
            13: ("", _both_arches("manylinux_2_35")),
        },
    ),
    (
        "0.21.0",
        "0.21.0",
        {
            12: ("cu129", _both_arches("manylinux_2_34")),
            13: ("", _both_arches("manylinux_2_24")),
        },
    ),
    (
        "0.22.0",
        "0.26.0",
        {
            12: ("cu129", _both_arches("manylinux_2_28")),
            13: ("", _both_arches("manylinux_2_28")),
        },
    ),
)

# From this release on the default wheel is the CUDA 13 build and CUDA 12 carries +cu129, so the variant is nameable without a manylinux tag.
_VLLM_CUDA13_DEFAULT_SINCE = "0.20.0"


def _get_vllm_wheel_url(vllm_version, cuda_major, cpu_arch):
    """URL of the published vLLM wheel for this release/CUDA/arch, else None."""
    if not _VLLM_RELEASE_VERSION_RE.match(vllm_version or ""):
        return None
    arch = _VLLM_WHEEL_ARCHES.get(str(cpu_arch).lower())
    if arch is None:
        return None
    try:
        wanted = TrueVersion(vllm_version)
    except Exception:
        return None
    for low, high, by_cuda in _VLLM_WHEEL_ASSETS:
        if not TrueVersion(low) <= wanted <= TrueVersion(high):
            continue
        local_tag, manylinux_by_arch = by_cuda.get(cuda_major, (None, {}))
        manylinux = manylinux_by_arch.get(arch)
        if manylinux is None:
            return None
        local = f"+{local_tag}" if local_tag else ""
        return (
            f"{_VLLM_RELEASES_URL}/download/v{vllm_version}/"
            f"vllm-{vllm_version}{local}-cp38-abi3-{manylinux}_{arch}.whl"
        )
    return None


def _get_vllm_wheel_variant_hint(vllm_version, cuda_major):
    """Which wheel of a release to pick, when we cannot name the exact file."""
    if not _VLLM_RELEASE_VERSION_RE.match(vllm_version or ""):
        return None
    try:
        if TrueVersion(vllm_version) < TrueVersion(_VLLM_CUDA13_DEFAULT_SINCE):
            return None
    except Exception:
        return None
    if cuda_major >= 13:
        return "the default wheel (the one with no `+cuXXX` suffix)"
    if cuda_major == 12:
        return "the `+cu129` wheel"
    return None


def _get_vllm_cuda_mismatch_message(error):
    """If the error is a CUDA version mismatch, return a helpful install message."""
    checked = set()
    current = error
    wanted_cuda = None
    while current is not None and id(current) not in checked:
        checked.add(id(current))
        message = str(current)
        # Extract the CUDA version vllm was built for, e.g. "libcudart.so.12"
        match = re.search(r"libcudart\.so\.(\d+)", message)
        if match:
            wanted_cuda = int(match.group(1))
            break
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    if wanted_cuda is None:
        return None

    system_cuda_display = None  # Human-readable, e.g. "13.0"
    system_cuda_major = None
    try:
        import torch
        cuda_version = torch.version.cuda
        if cuda_version:
            system_cuda_display = cuda_version
            system_cuda_major = int(str(cuda_version).split(".")[0])
    except Exception:
        pass

    if system_cuda_major is None or system_cuda_major == wanted_cuda:
        return None  # Not a mismatch or can't determine

    try:
        vllm_version = importlib_version("vllm").split("+")[0]
    except Exception:
        vllm_version = None

    system = ""
    cpu_arch = "x86_64"
    try:
        import platform
        system = platform.system()
        cpu_arch = platform.machine()
    except Exception:
        pass

    header = (
        f"Unsloth: vLLM was built for CUDA {wanted_cuda} but this system has "
        f"CUDA {system_cuda_display}. "
    )

    # vLLM only publishes CUDA wheels for Linux (Windows users go through WSL).
    if system and system != "Linux":
        return (
            f"{header}Please reinstall a vLLM build for CUDA {system_cuda_major}; "
            f"vLLM publishes CUDA wheels for Linux only, so see\n\n  "
            f"{_VLLM_INSTALL_DOCS_URL}"
        )

    wheel_url = _get_vllm_wheel_url(vllm_version, system_cuda_major, cpu_arch)
    if wheel_url is not None:
        return (
            f"{header}Please reinstall vLLM with the correct CUDA version:\n\n  "
            f"uv pip install {wheel_url}"
        )

    # Unknown / unmapped release: never invent a filename, point at the real assets.
    hint = _get_vllm_wheel_variant_hint(vllm_version, system_cuda_major)
    hint = f"Download {hint} for your platform" if hint else "Pick the wheel for your platform"
    release_page = (
        f"{_VLLM_RELEASES_URL}/tag/v{vllm_version}"
        if _VLLM_RELEASE_VERSION_RE.match(vllm_version or "")
        else _VLLM_RELEASES_URL
    )
    return (
        f"{header}Please reinstall a vLLM build for CUDA {system_cuda_major}. "
        f"{hint} from\n\n  {release_page}"
    )


class _CausalConv1dImportBlockerLoader(importlib.abc.Loader):
    __slots__ = ("module_name",)

    def __init__(self, module_name):
        self.module_name = module_name

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise ModuleNotFoundError(f"No module named '{self.module_name}'")


class _CausalConv1dImportBlockerFinder(importlib.abc.MetaPathFinder):
    __slots__ = (_CAUSAL_CONV1D_BLOCKER_SENTINEL,)

    def __init__(self):
        setattr(self, _CAUSAL_CONV1D_BLOCKER_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if not CAUSAL_CONV1D_BROKEN or not _is_causal_conv1d_name(fullname):
            return None
        return importlib.machinery.ModuleSpec(
            name = fullname,
            loader = _CausalConv1dImportBlockerLoader(fullname),
            is_package = fullname == _CAUSAL_CONV1D_PREFIX,
        )


class _VllmImportBlockerLoader(importlib.abc.Loader):
    __slots__ = ("module_name",)

    def __init__(self, module_name):
        self.module_name = module_name

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise ModuleNotFoundError(f"No module named '{self.module_name}'")


class _VllmImportBlockerFinder(importlib.abc.MetaPathFinder):
    __slots__ = (_VLLM_BLOCKER_SENTINEL,)

    def __init__(self):
        setattr(self, _VLLM_BLOCKER_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if not VLLM_BROKEN or not _is_vllm_name(fullname):
            return None
        return importlib.machinery.ModuleSpec(
            name = fullname,
            loader = _VllmImportBlockerLoader(fullname),
            is_package = fullname == _VLLM_PREFIX,
        )


def _patch_find_spec_for_causal_conv1d():
    current_find_spec = importlib.util.find_spec
    if getattr(current_find_spec, "_unsloth_causal_conv1d_find_spec_patch", False):
        return

    def _blocked_find_spec(name, package = None):
        resolved_name = _resolve_module_name(name, package)
        if CAUSAL_CONV1D_BROKEN and isinstance(resolved_name, str):
            if _is_causal_conv1d_name(resolved_name):
                return None
        return current_find_spec(name, package)

    _blocked_find_spec._unsloth_causal_conv1d_find_spec_patch = True
    _blocked_find_spec._unsloth_original_find_spec = current_find_spec
    importlib.util.find_spec = _blocked_find_spec


def _patch_find_spec_for_vllm():
    current_find_spec = importlib.util.find_spec
    if getattr(current_find_spec, "_unsloth_vllm_find_spec_patch", False):
        return

    def _blocked_find_spec(name, package = None):
        resolved_name = _resolve_module_name(name, package)
        if VLLM_BROKEN and isinstance(resolved_name, str):
            if _is_vllm_name(resolved_name):
                return None
        return current_find_spec(name, package)

    _blocked_find_spec._unsloth_vllm_find_spec_patch = True
    _blocked_find_spec._unsloth_original_find_spec = current_find_spec
    importlib.util.find_spec = _blocked_find_spec


def _install_causal_conv1d_blocker():
    _patch_find_spec_for_causal_conv1d()
    for finder in sys.meta_path:
        if getattr(finder, _CAUSAL_CONV1D_BLOCKER_SENTINEL, False):
            return
    sys.meta_path.insert(0, _CausalConv1dImportBlockerFinder())


def _install_vllm_blocker():
    _patch_find_spec_for_vllm()
    for finder in sys.meta_path:
        if getattr(finder, _VLLM_BLOCKER_SENTINEL, False):
            return
    sys.meta_path.insert(0, _VllmImportBlockerFinder())


def _clear_causal_conv1d_modules():
    for module_name in list(sys.modules):
        if _is_causal_conv1d_name(module_name):
            sys.modules.pop(module_name, None)


def _clear_vllm_modules():
    for module_name in list(sys.modules):
        if _is_vllm_name(module_name):
            sys.modules.pop(module_name, None)


# A CUDA-major ABI break hits all of vLLM's compiled extensions, so probing the eagerly loaded _C reliably trips it.
_VLLM_COMPILED_EXTENSIONS = (
    "vllm._C",
    "vllm._C_stable_libtorch",
    "vllm._moe_C",
    "vllm._rocm_C",
)


# Importing vllm.platforms.cuda turns cuDNN SDPA off process-wide (a torch 2.5.0 workaround, diffusers#9704,
# fixed in 2.5.1). Unsloth's import probes vLLM, so restore the caller's value after import and re-apply
# vLLM's only on Unsloth loads. Known-bad cuDNN cases are avoided per call (fix_cudnn_sdpa_known_bad_shapes).
_CUDNN_SDPA_BEFORE_IMPORT = [None]
_CUDNN_SDPA_OFF_FOR_LOADS = [False]


def _cudnn_sdpa_enabled():
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        return bool(torch.backends.cuda.cudnn_sdp_enabled())
    except Exception:
        return None


def snapshot_cudnn_sdpa_before_import():
    """torch not imported yet means torch's default (on)."""
    if _CUDNN_SDPA_BEFORE_IMPORT[0] is None:
        enabled = _cudnn_sdpa_enabled()
        _CUDNN_SDPA_BEFORE_IMPORT[0] = True if enabled is None else enabled


def restore_cudnn_sdpa_after_import():
    if _CUDNN_SDPA_BEFORE_IMPORT[0] is not True or _cudnn_sdpa_enabled() is not False:
        return
    try:
        import torch
        torch.backends.cuda.enable_cudnn_sdp(True)
    except Exception as e:
        logger.info(f"Unsloth: could not restore cuDNN SDPA after import ({e})")
        return
    _CUDNN_SDPA_OFF_FOR_LOADS[0] = True


def apply_cudnn_sdpa_for_unsloth_load():
    if not _CUDNN_SDPA_OFF_FOR_LOADS[0] or _cudnn_sdpa_enabled() is not True:
        return
    try:
        import torch
        torch.backends.cuda.enable_cudnn_sdp(False)
    except Exception:
        pass


def disable_broken_vllm(error = None):
    """Disable vLLM dynamically when its shared library is ABI-broken or it refuses this transformers."""
    global VLLM_BROKEN, VLLM_DISABLED_REASON
    if VLLM_BROKEN:
        _install_vllm_blocker()
        return True

    failure = error
    if failure is None:
        try:
            if importlib.util.find_spec("vllm") is None:
                return False
        except Exception:
            return False

        try:
            import vllm  # noqa: F401

            # Lazy vLLM lets import vllm succeed with a broken .so; force-load each, and a missing one is skipped below
            for _ext in _VLLM_COMPILED_EXTENSIONS:
                try:
                    importlib.import_module(_ext)
                except ModuleNotFoundError:
                    pass
            return False
        except Exception as import_error:
            failure = import_error

    needs_transformers_v5 = _is_vllm_needs_transformers_v5_error(failure)
    if not needs_transformers_v5 and not _is_broken_vllm_error(failure):
        return False

    VLLM_BROKEN = True
    _clear_vllm_modules()
    _install_vllm_blocker()
    cuda_msg = None if needs_transformers_v5 else _get_vllm_cuda_mismatch_message(failure)
    if needs_transformers_v5:
        try:
            vllm_version = importlib_version("vllm")
        except Exception:
            vllm_version = "unknown"
        VLLM_DISABLED_REASON = (
            f"Unsloth: vLLM {vllm_version} needs transformers >= 5.0, so vLLM is disabled and "
            "fast_inference is unavailable; everything else still works.\n"
            'To use fast_inference, upgrade transformers or install "vllm<0.24".'
        )
    elif cuda_msg:
        VLLM_DISABLED_REASON = cuda_msg
    else:
        VLLM_DISABLED_REASON = (
            "Unsloth: Detected broken vLLM binary extension; "
            "disabling vLLM imports and continuing import.\n"
            "Please reinstall via `uv pip install unsloth vllm torchvision torchaudio "
            "--torch-backend=auto`."
        )
    logger.warning(VLLM_DISABLED_REASON)
    return True


def _disable_transformers_causal_conv1d():
    try:
        import transformers.utils.import_utils as tf_import_utils
    except Exception:
        return

    if hasattr(tf_import_utils, "is_causal_conv1d_available"):
        tf_import_utils.is_causal_conv1d_available = lambda: False

    for attr_name in (
        "_causal_conv1d_available",
        "_is_causal_conv1d_available",
    ):
        if hasattr(tf_import_utils, attr_name):
            setattr(tf_import_utils, attr_name, False)


def disable_broken_causal_conv1d():
    """Disable causal_conv1d dynamically when its shared library is ABI-broken.

    This mirrors Unsloth's FlashAttention fallback behavior: if importing causal_conv1d
    fails with a known binary symbol error, we disable it at startup so model imports do
    not hard-fail.
    """
    global CAUSAL_CONV1D_BROKEN
    if CAUSAL_CONV1D_BROKEN:
        _install_causal_conv1d_blocker()
        _disable_transformers_causal_conv1d()
        return

    try:
        if importlib.util.find_spec("causal_conv1d") is None:
            return
    except Exception:
        return

    try:
        import causal_conv1d  # noqa: F401
        return
    except Exception as error:
        if not _is_broken_causal_conv1d_error(error):
            return
        hint = stale_kernel_hint("causal_conv1d", error)

    CAUSAL_CONV1D_BROKEN = True
    _clear_causal_conv1d_modules()
    _install_causal_conv1d_blocker()
    _disable_transformers_causal_conv1d()
    print(
        "Unsloth: Detected broken causal_conv1d binary; "
        "disabling causal_conv1d fast path and continuing import."
    )
    if hint:
        print(hint)


_BNB_ROCM_DLL_RE = re.compile(r"libbitsandbytes_rocm(\d+)\.dll", re.IGNORECASE)


def _is_hip_torch_build():
    """True only when torch itself is a HIP/ROCm build. Env hints (HIP_PATH
    etc.) do not count: CUDA bitsandbytes raises at import when the ROCm
    override is set. Wheel tag first (no torch import); torch.version.hip
    fallback for source builds."""
    try:
        if "rocm" in str(importlib_version("torch")).lower():
            return True
    except Exception:
        pass
    try:
        import torch
        return bool(getattr(torch.version, "hip", None))
    except Exception:
        return False


def _detect_installed_bnb_rocm_version():
    """Highest installed ``libbitsandbytes_rocm<NN>.dll`` suffix ("72", "713")
    or ``None``. Listing order is unordered, so take the numeric max."""
    try:
        spec = importlib.util.find_spec("bitsandbytes")
    except Exception:
        return None
    if spec is None or not spec.submodule_search_locations:
        return None

    suffixes = []
    for pkg_dir in spec.submodule_search_locations:
        try:
            entries = os.listdir(pkg_dir)
        except Exception:
            continue
        for entry in entries:
            match = _BNB_ROCM_DLL_RE.fullmatch(entry)
            if match is not None:
                suffixes.append(match.group(1))
    if not suffixes:
        return None
    return max(suffixes, key = lambda value: int(value))


def maybe_set_windows_rocm_bnb_version():
    """Pin ``BNB_ROCM_VERSION`` from the installed wheel on Windows + ROCm torch.

    AMD's Windows wheel ships one ``libbitsandbytes_rocm<NN>.dll`` whose
    suffix can disagree with ``torch.version.hip`` (HIP 7.13 vs rocm72.dll),
    breaking the native 4-bit/8-bit paths. Pin the installed suffix before
    bitsandbytes is first imported.

    No-op unless ALL of: Windows, a real HIP torch build (env hints like
    HIP_PATH do not count), a ROCm DLL installed, and no explicit user value.
    Linux is untouched. Values seeded by Unsloth's venv sitecustomize.py
    (marked ``UNSLOTH_BNB_ROCM_VERSION_SOURCE=sitecustomize``) are
    redetectable defaults, not overrides; ``UNSLOTH_SKIP_BNB_ROCM_VERSION=1``
    opts out and drops a seeded default. Returns the value set, else None.
    """
    if sys.platform != "win32":
        return None
    if os.environ.get("UNSLOTH_SKIP_BNB_ROCM_VERSION") == "1":
        # Real opt-out: drop our seeded default (marker present); explicit user values carry no marker and are kept.
        if os.environ.get("UNSLOTH_BNB_ROCM_VERSION_SOURCE") == "sitecustomize":
            os.environ.pop("BNB_ROCM_VERSION", None)
            os.environ.pop("UNSLOTH_BNB_ROCM_VERSION_SOURCE", None)
        return None
    if "BNB_ROCM_VERSION" in os.environ and (
        os.environ.get("UNSLOTH_BNB_ROCM_VERSION_SOURCE") != "sitecustomize"
    ):
        return None
    if not _is_hip_torch_build():
        return None
    version = _detect_installed_bnb_rocm_version()
    if version is None:
        return None
    os.environ["BNB_ROCM_VERSION"] = version
    os.environ["UNSLOTH_BNB_ROCM_VERSION_SOURCE"] = "detected"
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            f"Unsloth: set BNB_ROCM_VERSION={version} "
            "(detected from the installed bitsandbytes ROCm wheel on Windows)."
        )
    return version


def patch_accelerate_recursively_apply():
    """
    Make Accelerate's recursive utilities tolerate Unsloth's EmptyLogits
    sentinel. recursively_apply returns the sentinel unchanged instead of
    raising TypeError, and find_device skips it while still finding real
    tensors, falling back to PartialState().device only for sentinel-only
    payloads. Both wrappers are idempotent and are propagated to every
    already imported accelerate namespace.
    """
    try:
        import accelerate.utils.operations as acc_ops
    except Exception:
        return

    original_recursively_apply = getattr(acc_ops, "recursively_apply", None)
    if original_recursively_apply is not None and not getattr(
        original_recursively_apply, "__unsloth_patched__", False
    ):

        @functools.wraps(original_recursively_apply)
        def _patched_recursively_apply(func, data, *args, **kwargs):
            if type(data).__name__ == "EmptyLogits":
                cls = type(data)
                if cls.__eq__ is object.__eq__:
                    # Debug mode compares gathered metadata across ranks with ==.
                    cls.__eq__ = lambda self, other: type(other).__name__ == "EmptyLogits"
                return data
            return original_recursively_apply(func, data, *args, **kwargs)

        _patched_recursively_apply.__unsloth_patched__ = True

        for mod_name, mod in tuple(sys.modules.items()):
            if mod_name.startswith("accelerate") and mod is not None:
                if getattr(mod, "recursively_apply", None) is original_recursively_apply:
                    try:
                        setattr(mod, "recursively_apply", _patched_recursively_apply)
                    except Exception:
                        pass

    original_find_device = getattr(acc_ops, "find_device", None)
    if original_find_device is not None and not getattr(
        original_find_device, "__unsloth_patched__", False
    ):
        from collections.abc import Mapping

        @functools.wraps(original_find_device)
        def _patched_find_device(data):
            import torch

            found_sentinel = False

            def _search(obj):
                nonlocal found_sentinel
                if type(obj).__name__ == "EmptyLogits":
                    found_sentinel = True
                elif isinstance(obj, Mapping):
                    for value in obj.values():
                        device = _search(value)
                        if device is not None:
                            return device
                elif isinstance(obj, (tuple, list)):
                    for value in obj:
                        device = _search(value)
                        if device is not None:
                            return device
                elif isinstance(obj, torch.Tensor):
                    return obj.device
                return None

            device = _search(data)
            if device is None and found_sentinel:
                # Debug mode calls find_device(...).type on gather/broadcast inputs.
                try:
                    from accelerate.state import PartialState
                    return PartialState().device
                except Exception:
                    pass
            return device

        _patched_find_device.__unsloth_patched__ = True

        for mod_name, mod in tuple(sys.modules.items()):
            if mod_name.startswith("accelerate") and mod is not None:
                if getattr(mod, "find_device", None) is original_find_device:
                    try:
                        setattr(mod, "find_device", _patched_find_device)
                    except Exception:
                        pass


# Match only the stale-version complaint; other torchao ImportErrors mean genuinely broken.
_TORCHAO_STALE_VERSION_ERROR = re.compile(
    r"incompatible version of torchao"
    r"|torchao.{0,120}?only versions?\s+(?:above|below|>=|<=)"
    r"|(?:requires|needs|expected)\s+torchao\s*[><=!]",
    re.IGNORECASE | re.DOTALL,
)


def fix_peft_stale_torchao_import_error():
    """Stop an old torchao from aborting LoRA creation that never uses it.

    ``peft.import_utils.is_torchao_available`` returns False when torchao is
    absent but raises when it is installed and older than peft's minimum, and
    ``dispatch_torchao`` calls it for every LoRA layer, so one stale optional
    dependency ends ``get_peft_model``. "Installed but unusable" is closer to
    "not installed" than to "fatal", so answer False and warn once.

    Returns True when patched, False when no patch is needed, None when peft
    is absent.
    """
    try:
        import peft.import_utils as peft_import_utils
    except Exception:
        return None

    original = getattr(peft_import_utils, "is_torchao_available", None)
    if original is None:
        return None
    if getattr(original, "__unsloth_patched__", False):
        return False

    warned = [False]

    @functools.wraps(original)
    def is_torchao_available(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except ImportError as exc:
            message = str(exc)
            if _TORCHAO_STALE_VERSION_ERROR.search(message) is None:
                raise
            if not warned[0]:
                warned[0] = True
                logger.warning(
                    f"Unsloth: Ignoring an unusable torchao so LoRA can still "
                    f"be built ({message}). Run "
                    f"`pip install --upgrade torchao` if you need torchao "
                    f"quantization."
                )
            return False

    is_torchao_available.__unsloth_patched__ = True
    # functools.wraps does not copy lru_cache's cache_clear/cache_info; forward them.
    for name in ("cache_clear", "cache_info"):
        method = getattr(original, name, None)
        if method is not None:
            setattr(is_torchao_available, name, method)

    patched = False
    try:
        peft_import_utils.is_torchao_available = is_torchao_available
        patched = True
    except Exception:
        return False

    # Importers bind the original by name, e.g. peft.tuners.lora.torchao; patch them too.
    for mod_name, mod in tuple(sys.modules.items()):
        if not mod_name.startswith("peft") or mod is None:
            continue
        if getattr(mod, "is_torchao_available", None) is original:
            try:
                setattr(mod, "is_torchao_available", is_torchao_available)
            except Exception:
                pass
    return patched


# Messages a torchao removal produces (class, old module, torchao.dtypes package); a broken torchao still raises
_PEFT_TORCHAO_MISSING_TENSOR_SUBCLASS = re.compile(
    r"linear_?activation_?quantized_?tensor|affine_?quantized_?tensor"
    r"|no module named '?torchao\.dtypes'?(?![.\w])",
    re.IGNORECASE | re.DOTALL,
)


# The two imports `dispatch_torchao` performs, in upstream's order.
_PEFT_TORCHAO_TENSOR_SUBCLASSES = (
    ("torchao.dtypes", "AffineQuantizedTensor"),
    ("torchao.quantization", "LinearActivationQuantizedTensor"),
)


def _peft_torchao_tensor_subclasses():
    """``(classes, missing)`` for the two subclasses `dispatch_torchao` checks: a tuple usable as
    the second argument of ``isinstance``, plus the names that are gone. Only a failure naming one
    of those two counts as gone; anything else is a broken install and is re-raised."""
    classes = []
    missing = []
    for module_name, class_name in _PEFT_TORCHAO_TENSOR_SUBCLASSES:
        try:
            classes.append(getattr(importlib.import_module(module_name), class_name))
        except (ImportError, AttributeError) as exc:
            if _PEFT_TORCHAO_MISSING_TENSOR_SUBCLASS.search(str(exc)) is None:
                raise
            missing.append(class_name)
    return tuple(classes), tuple(missing)


def _guard_peft_torchao_dispatcher(original):
    """Wrap one `dispatch_torchao` so a removed tensor subclass costs only that class.

    The wrapper calls through, so a torchao shipping both classes behaves exactly as upstream.
    Only on a failure naming one of the two does it redo upstream's work against the classes that
    remain, so an AffineQuantizedTensor weight still gets a TorchaoLoraLinear.
    """
    warned = [False]
    # Use the defining module's globals so the degraded path sees the same objects, including the is_torchao_available patch.
    namespace = getattr(original, "__globals__", None)
    if not isinstance(namespace, dict):
        namespace = {}

    def _upstream(name, module_name):
        value = namespace.get(name, None)
        if value is not None:
            return value
        return getattr(importlib.import_module(module_name), name, None)

    def _redo_dispatch(classes, args, kwargs):
        """Upstream's body, with `classes` standing in for the two-class isinstance tuple.

        Arguments are read by POSITION because peft 0.19 renamed the third parameter from
        `lora_config` to `config`, and forwarded as `target, adapter_name, **kwargs`, which is
        exactly how peft <= 0.18 builds TorchaoLoraLinear.
        """
        try:
            signature = inspect.signature(original)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
        except (TypeError, ValueError):
            return None
        positional = [
            name
            for name, parameter in signature.parameters.items()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        layer_kwargs = {}
        for name, parameter in signature.parameters.items():
            if parameter.kind is parameter.VAR_KEYWORD:
                layer_kwargs = dict(arguments.get(name, None) or {})
        if len(positional) < 2:
            return None
        target = arguments.get(positional[0], None)
        adapter_name = arguments.get(positional[1], None)
        if target is None or adapter_name is None:
            return None

        base_tuner_layer = _upstream("BaseTunerLayer", "peft.tuners.tuners_utils")
        if base_tuner_layer is not None and isinstance(target, base_tuner_layer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target
        if not hasattr(target_base_layer, "weight"):
            return None
        is_torchao_available = _upstream("is_torchao_available", "peft.import_utils")
        if is_torchao_available is not None and not is_torchao_available():
            return None
        if not classes or not isinstance(target_base_layer.weight, classes):
            return None  # upstream's answer for an unrecognised weight: the loop moves on
        torchao_lora_linear = _upstream("TorchaoLoraLinear", "peft.tuners.lora.torchao")
        if torchao_lora_linear is None:
            return None
        return torchao_lora_linear(target, adapter_name, **layer_kwargs)

    @functools.wraps(original)
    def dispatch_torchao(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except ImportError as exc:
            message = str(exc)
            if _PEFT_TORCHAO_MISSING_TENSOR_SUBCLASS.search(message) is None:
                raise
            classes, missing = _peft_torchao_tensor_subclasses()
            if not missing:
                # Both classes exist, so the failure came from elsewhere; redoing dispatch would swallow it.
                raise
        if not warned[0]:
            warned[0] = True
            kept = ", ".join(cls.__name__ for cls in classes) or "none of them"
            logger.warning(
                f"Unsloth: This torchao no longer ships "
                f"{' and '.join(missing) or 'a tensor subclass'}, which peft's "
                f"torchao LoRA dispatcher imports to run one isinstance check "
                f"({message}), so that dispatcher raised for every LoRA layer. "
                f"Unsloth now runs the same check against the subclasses this "
                f"torchao does ship ({kept}), so weights of those types still get "
                f"peft's torchao LoRA layer and everything else gets an ordinary "
                f"one. Only weights of the removed subclass cannot be matched; "
                f"install `torchao<0.18` if you need those."
            )
        return _redo_dispatch(classes, args, kwargs)

    dispatch_torchao.__unsloth_patched__ = True
    return dispatch_torchao


def fix_peft_torchao_missing_tensor_subclass():
    """Stop a removed torchao class from aborting LoRA creation that never uses torchao.

    peft's dispatch table runs every dispatcher in order and keeps the first non-None, so one that
    RAISES ends `get_peft_model` for models it does not even apply to. `dispatch_torchao` imports
    AffineQuantizedTensor and LinearActivationQuantizedTensor at call time purely for one
    isinstance check, and torchao 0.18 deleted the second outright. QLoRA never sees it, because
    dispatch_bnb_4bit matches first; plain LoRA falls through and dies.

    AffineQuantizedTensor is still there, so declining outright would quietly give real
    torchao-quantized weights an ordinary LoRA layer. The wrapper redoes the isinstance check
    against whichever classes this torchao ships instead, and costs nothing when both are present.

    True when patched, False when no patch is needed, None when peft is absent.
    """
    try:
        import peft  # noqa: F401
    except Exception:
        return None
    try:
        # Usually already imported and free here, since the torchao imports that break live inside functions, not the module body.
        import peft.tuners.lora.torchao  # noqa: F401
    except Exception:
        pass

    # dispatch_torchao is copied into peft.tuners.lora.model, so patch that caller too.
    wrapped = []
    patched = False
    for mod_name, mod in tuple(sys.modules.items()):
        if not mod_name.startswith("peft") or mod is None:
            continue
        original = getattr(mod, "dispatch_torchao", None)
        if original is None or not callable(original):
            continue
        if getattr(original, "__unsloth_patched__", False):
            continue
        replacement = None
        for seen, wrapper in wrapped:
            if seen is original:
                replacement = wrapper
                break
        if replacement is None:
            try:
                replacement = _guard_peft_torchao_dispatcher(original)
            except Exception:
                continue
            wrapped.append((original, replacement))
        try:
            setattr(mod, "dispatch_torchao", replacement)
            patched = True
        except Exception:
            pass
    return patched


def torchao_install_hint(upgrade = False):
    """The command that installs torchao. PyTorch's own index has no current torchao for Windows, so there it must
    come from PyPI."""
    command = "pip install --upgrade torchao" if upgrade else "pip install torchao"
    hint = f"`{command}` (with uv: `uv {command}`), then restart Python."
    if sys.platform == "win32":
        hint += (
            " On Windows torchao must come from PyPI: leave out `--torch-backend` and `--index-url`, since "
            "PyTorch's own index has no current torchao for Windows."
        )
    return hint


def require_torchao(feature):
    """Raise an ImportError that names the install command unless a real torchao imports. A stand-in (Windows
    ROCm without torchao) answers every import, so it counts as missing."""
    error = None
    missing = f"which is not installed. Install it with {torchao_install_hint()}"
    try:
        import torchao
    except Exception as exc:
        error = exc
        try:
            version = importlib_version("torchao")
        except Exception:
            version = None
        if version is None:
            problem = missing
        elif TORCHAO_DISABLED_FOR_OLD_TORCH:
            problem = (
                f"but torchao {version} does not support this torch. The message printed while importing "
                "unsloth names the versions that work together."
            )
        else:
            problem = (
                f"but torchao {version} does not import here ({type(exc).__name__}: {exc}). "
                f"Reinstall it with {torchao_install_hint(upgrade = True)}"
            )
    else:
        if not (
            hasattr(torchao, "_unsloth_stub")
            or isinstance(getattr(torchao, "quantize_", None), type)
        ):
            return
        problem = missing
    raise ImportError(f"Unsloth: {feature} needs torchao, {problem}", name = "torchao") from error


def fix_transformers_torchao_checkpoint_message():
    """transformers imports torchao while it reads a torchao checkpoint's config, so without torchao every loader
    stopped at a bare "No module named 'torchao'". True when patched."""
    try:
        from transformers import TorchAoConfig
        original = TorchAoConfig.from_dict.__func__
    except Exception:
        return False
    if getattr(original, "__unsloth_patched__", False):
        return False

    @functools.wraps(original)
    def from_dict(cls, *args, **kwargs):
        require_torchao("loading a checkpoint that was saved with torchao")
        return original(cls, *args, **kwargs)

    from_dict.__unsloth_patched__ = True
    TorchAoConfig.from_dict = classmethod(from_dict)
    return True


def fix_transformers_torchao_buffer_init():
    """Fill the non-persistent buffers of a module whose weight is loaded as, or quantized to, a torchao tensor.

    transformers 5 marks the whole module as initialized once its torchao weight is set, so its _init_weights never
    runs and a buffer the checkpoint does not hold keeps the uninitialized memory it was allocated with. Gemma's
    scaled embedding then multiplies by garbage instead of sqrt(hidden_size): an int8-int4 QAT export loaded without
    an error and gave wrong outputs. Clearing the module's mark is enough: the weight keeps its own.

    True when patched, False when no patch is needed (transformers 4).
    """
    try:
        import transformers.integrations.torchao as integration
    except Exception:
        return False
    import functools

    def wrap(original):
        @functools.wraps(original)
        def convert(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            model, name = kwargs.get("model"), kwargs.get("full_layer_name")
            if model is not None and name is not None:
                module = model.get_submodule(name.rpartition(".")[0])
                if getattr(module, "_is_hf_initialized", False) and module._buffers:
                    module._is_hf_initialized = False
            return result

        convert.__unsloth_patched__ = True
        return convert

    patched = False
    for name in ("TorchAoDeserialize", "TorchAoQuantize"):
        operation = getattr(integration, name, None)
        original = getattr(operation, "convert", None)
        if original is None or getattr(original, "__unsloth_patched__", False):
            continue
        operation.convert = wrap(original)
        patched = True
    return patched


# Names torchao 0.18.0 imports from torch.nn.functional; symbols torch provides are skipped.
_TORCHAO_TORCH_SYMBOLS = (
    "ScalingType",
    "SwizzleType",
    "scaled_grouped_mm",
    "scaled_dot_product_attention",
)


def _make_torch_symbol_placeholder(name, detail):
    """A stand-in that imports cleanly and refuses to be used.

    Pretending to be a real enum would be worse than the crash it replaces: it
    could hand a float8 path a meaningless value. torchao 0.17 left these names
    undefined on older torch anyway, so anything wanting them already raised.
    """
    message = (
        f"Unsloth: `torch.nn.functional.{name}` does not exist in this torch. "
        f"{detail} Unsloth supplied a placeholder so that importing torchao "
        f"(and therefore unsloth) still works, but this symbol cannot be used. "
        f"Install `torchao<0.18` to use float8/MX features on this torch, or "
        f"upgrade torch."
    )

    class _Meta(type):
        def __getattr__(cls, item):
            raise RuntimeError(message)

        def __call__(cls, *args, **kwargs):
            raise RuntimeError(message)

        def __repr__(cls):
            return f"<unsloth placeholder for torch.nn.functional.{name}>"

    placeholder = _Meta(name, (), {"__doc__": message})
    # So we can recognise our own object later and never double-patch.
    type.__setattr__(placeholder, "__unsloth_placeholder__", True)
    return placeholder


# torchao 0.18 registers on aten._grouped_mm (torch >= 2.8) at import, so the schema must exist.
_ATEN_GROUPED_MM_SCHEMA = (
    "_grouped_mm(Tensor self, Tensor mat2, Tensor? offs=None, "
    "Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor"
)

# Module level: a Library deregisters its definitions once garbage collected.
_aten_grouped_mm_library = None


def _torch_op_is_missing(namespace, name):
    """Is `torch.ops.<namespace>.<name>` absent on this torch?

    Only a plain AttributeError counts: anything else means we could not tell,
    and when unsure we must not register into the aten namespace.
    """
    try:
        import torch
        ns = getattr(torch.ops, namespace)
    except Exception:
        return False
    try:
        getattr(ns, name)
    except AttributeError:
        return True
    except Exception:
        return False
    return False


def _ensure_aten_grouped_mm(detail):
    """Define an unusable `aten::_grouped_mm` so torchao's decorator resolves.

    No real implementation on purpose: torchao only wants somewhere to hang a
    float8 handler this torch never dispatches to, so the schema is the whole
    requirement, and a silently wrong grouped matmul would be worse than the
    crash it replaces. Calling it raises and says why.
    """
    global _aten_grouped_mm_library
    if _aten_grouped_mm_library is not None:
        return False
    if not _torch_op_is_missing("aten", "_grouped_mm"):
        return False

    message = (
        f"Unsloth: `torch.ops.aten._grouped_mm` does not exist in this torch. "
        f"{detail} Unsloth registered a placeholder schema so that importing "
        f"torchao (and therefore unsloth) still works, but the operator cannot "
        f"be used. Upgrade to torch >= 2.8 for grouped matmul, or install "
        f"`torchao<0.18`."
    )

    def _refuse(
        self,
        mat2,
        offs = None,
        bias = None,
        out_dtype = None,
    ):
        raise RuntimeError(message)

    try:
        import torch

        # FRAGMENT adds to a namespace someone else owns; DEF would try to claim "aten" outright and be rejected.
        library = torch.library.Library("aten", "FRAGMENT")
        library.define(_ATEN_GROUPED_MM_SCHEMA)
        library.impl("_grouped_mm", _refuse, "CompositeExplicitAutograd")
    except Exception:
        # A torch that will not let us register keeps its own error.
        return False

    _aten_grouped_mm_library = library
    return True


def fix_torchao_torch_symbol_skew():
    """Let `import unsloth` survive a torchao built for a newer torch.

    torchao 0.17 guarded the import behind `torch_version_at_least("2.10.0")`;
    0.18.0 left it unguarded at module level, so torch below 2.10 raises
    "cannot import name 'ScalingType' from 'torch.nn.functional'" while
    importing transformers, naming neither torchao nor torch.

    Narrow by design: only fires when torchao is installed, its version has
    the bug, and torch really lacks the symbol. Nothing is masked otherwise.
    """
    if importlib.util.find_spec("torchao") is None:
        return False
    try:
        torchao_version = importlib_version("torchao")
    except Exception:
        return False
    try:
        # 0.17 and earlier guard their own import.
        if Version(torchao_version) < Version("0.18.0"):
            return False
    except Exception:
        return False

    try:
        import torch
        import torch.nn.functional as F
        torch_version = str(torch.__version__)
    except Exception:
        return False

    detail = (
        f"torchao {torchao_version} imports it unconditionally, but "
        f"torch {torch_version} does not provide it (it arrived in "
        f"torch 2.10)."
    )

    patched = []
    for name in _TORCHAO_TORCH_SYMBOLS:
        if hasattr(F, name):
            continue  # real torch symbol, or already placed by us
        try:
            setattr(F, name, _make_torch_symbol_placeholder(name, detail))
            patched.append(name)
        except Exception:
            pass
    if patched:
        logger.info(
            "Unsloth: torchao %s needs torch.nn.functional.%s, which torch %s "
            "does not have. Adding an unusable placeholder so the import "
            "succeeds; install torchao<0.18 to use float8/MX features.",
            torchao_version,
            "/".join(patched),
            torch_version,
        )

    # The aten-op check is separate from the symbol loop: torch can have every symbol and miss the operator, or the reverse.
    op_detail = (
        f"torchao {torchao_version} registers a handler for it at "
        f"import time, but torch {torch_version} does not provide it "
        f"(it arrived in torch 2.8)."
    )
    if _ensure_aten_grouped_mm(op_detail):
        patched.append("aten::_grouped_mm")
        logger.info(
            "Unsloth: torchao %s registers a handler for torch.ops.aten."
            "_grouped_mm, which torch %s does not have. Registering an "
            "unusable placeholder schema so the import succeeds.",
            torchao_version,
            torch_version,
        )
    return bool(patched)


def fix_torchao_pytree_register_constant():
    """Let `import unsloth` survive torchao 0.17+ on torch 2.6.

    torchao 0.17+ calls `torch.utils._pytree.register_constant` on its config enums at import
    time (0.16 only in its MX prototype), and that function arrived in torch 2.7, so on
    torch 2.6 importing transformers (which imports torchao) raises AttributeError. A
    pass-through is the exact torch 2.6 behaviour: there are no pytree constants, so the
    enums stay plain leaves for dynamo, and nothing is computed differently.
    """
    if importlib.util.find_spec("torchao") is None:
        return False
    try:
        torchao_version = importlib_version("torchao")
        if Version(torchao_version) < Version("0.17.0"):
            return False
        import torch
        import torch.utils._pytree as pytree
    except Exception:
        return False
    if hasattr(pytree, "register_constant"):
        return False

    def register_constant(cls):
        return None

    register_constant.__unsloth_placeholder__ = True
    try:
        pytree.register_constant = register_constant
    except Exception:
        return False
    logger.info(
        "Unsloth: torchao %s needs torch.utils._pytree.register_constant, which torch %s "
        "does not have (it arrived in torch 2.7). Adding a pass-through so the import succeeds.",
        torchao_version,
        torch.__version__,
    )
    return True


# Newest torchao release whose Python API supports each torch minor (pytorch/ao#2919); newer torch has no ceiling.
_TORCHAO_NEWEST_FOR_TORCH = {
    (2, 4): (0, 12),
    (2, 5): (0, 12),
    (2, 6): (0, 13),
    (2, 7): (0, 15),
    (2, 8): (0, 16),
}

# What importing transformers / peft pulls from torchao at module scope (transformers 5 quantizer_torchao, peft lora).
_TORCHAO_IMPORT_TIME_MODULES = (
    "torchao",
    "torchao.quantization",
    "torchao.prototype.safetensors.safetensors_support",
)

# "<torchao>|<torch>" metadata versions; the subprocess sitecustomize hides torchao only on an exact match.
_TORCHAO_DISABLED_ENV = "UNSLOTH_TORCHAO_DISABLED_FOR"

TORCHAO_DISABLED_FOR_OLD_TORCH = False


def _release_pair(version_string):
    match = re.match(r"\s*(\d+)\.(\d+)", str(version_string))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _is_torchao_torch_skew_error(error):
    """Only torch's own missing-name wording; any other torchao failure stays visible."""
    message = str(error)
    if isinstance(error, AttributeError):
        return message.startswith("module 'torch") and "has no attribute" in message
    if isinstance(error, ImportError):
        return "cannot import name" in message and "from 'torch" in message
    return False


def _hide_torchao_from_dependents():
    """Make torchao read as not installed, as `disable_torchaudio_if_cuda_mismatched` does."""
    for name in [n for n in list(sys.modules) if n == "torchao" or n.startswith("torchao.")]:
        sys.modules.pop(name, None)
    # find_spec returns None and `import torchao` raises ModuleNotFoundError: every guard takes its no-torchao branch.
    sys.modules["torchao"] = None
    # Libraries imported before unsloth cached the answer.
    for module_name, flag_names in (
        ("transformers.utils.import_utils", ("_torchao_available",)),
        ("transformers.utils", ()),
        ("peft.import_utils", ()),
        ("diffusers.utils.import_utils", ("_torchao_available",)),
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for flag_name in flag_names:
            if hasattr(module, flag_name):
                try:
                    setattr(module, flag_name, False)
                except Exception:
                    pass
        check = getattr(module, "is_torchao_available", None)
        if check is None:
            continue
        try:
            check.cache_clear()
        except AttributeError:
            pass
        try:
            setattr(module, "is_torchao_available", lambda *args, **kwargs: False)
        except Exception:
            pass


def disable_torchao_if_torch_too_old():
    """Treat a torchao built for a newer torch as not installed instead of failing `import unsloth`.

    unsloth_zoo's uncapped `torchao>=0.13.0` resolves 0.18 on torch 2.6, whose import reads
    `torch.float4_e2m1fn_x2` (torch 2.7+). Disables only on a real missing torch name.
    """
    global TORCHAO_DISABLED_FOR_OLD_TORCH
    if TORCHAO_DISABLED_FOR_OLD_TORCH:
        _hide_torchao_from_dependents()
        return True
    try:
        if "torchao" in sys.modules or importlib.util.find_spec("torchao") is None:
            return False
        torchao_version = importlib_version("torchao")
        torchao_release = _release_pair(torchao_version)
        import torch

        torch_version = str(torch.__version__)
        newest = _TORCHAO_NEWEST_FOR_TORCH.get(_release_pair(torch_version))
    except Exception:
        return False
    if newest is None or torchao_release is None or torchao_release <= newest:
        return False
    reason = None
    for module_name in _TORCHAO_IMPORT_TIME_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as error:
            if _is_torchao_torch_skew_error(error):
                reason = str(error).split("\n", 1)[0]
                break
            if isinstance(error, ModuleNotFoundError) and str(
                getattr(error, "name", "")
            ).startswith("torchao"):
                # An older torchao without this submodule: nothing imports it there.
                continue
            return False
    if reason is None:
        return False
    TORCHAO_DISABLED_FOR_OLD_TORCH = True
    _hide_torchao_from_dependents()
    try:
        os.environ[_TORCHAO_DISABLED_ENV] = (
            f"{importlib_version('torchao')}|{importlib_version('torch')}"
        )
    except Exception:
        pass
    # unsloth_zoo needs torchao>=0.13, so below that only a newer torch is installable.
    remedy = (
        f'    pip install "torchao<{newest[0]}.{newest[1] + 1}"\nor a newer torch.'
        if newest >= (0, 13)
        else '    pip install --upgrade "torch>=2.6"'
    )
    print(
        f"Unsloth: torchao=={torchao_version} does not support torch=={torch_version} "
        f"({reason}), so torchao is disabled for this process and everything that does "
        f"not use it keeps working. QAT, torchao float8 and torchao-quantized checkpoints "
        f"need a torchao that matches this torch:\n{remedy}"
    )
    return True


# vLLM's subprocess imports torchao itself and never sees parent monkey-patches; only sitecustomize
# (via PYTHONPATH) reaches unlaunched processes; a .pth would mean writing into a site dir.

_SUBPROCESS_FIX_DIRNAME = "unsloth_subprocess_import_fix"


def _subprocess_fix_directory():
    """A private directory for the generated sitecustomize.

    Everything on PYTHONPATH runs in every subprocess and /tmp is shared on
    Linux, so a fixed name there would let whoever created it first run code as
    everyone else. Scope it per user and refuse a path this user does not own.

    Ownership alone is not enough: ``exist_ok = True`` does not apply ``mode``
    to an existing directory, so one left group- or world-writable stays that
    way and anyone who can write into it can replace the ``sitecustomize.py``.
    Take the write bits away, and refuse the directory if they will not go.
    """
    import stat
    import tempfile

    name = _SUBPROCESS_FIX_DIRNAME
    try:
        name += "-%d" % os.getuid()
    except AttributeError:
        name += "-" + (os.environ.get("USERNAME") or "user")
    directory = os.path.join(tempfile.gettempdir(), name)
    os.makedirs(directory, mode = 0o700, exist_ok = True)
    if hasattr(os, "getuid"):
        info = os.lstat(directory)
        if stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError(
                "refusing a subprocess fix directory owned by another user: " + directory
            )
        # Re-read after chmod: some network/FUSE mounts ignore mode bits silently.
        if stat.S_IMODE(info.st_mode) & 0o022:
            try:
                os.chmod(directory, 0o700)
            except Exception:
                pass
            info = os.lstat(directory)
            if stat.S_IMODE(info.st_mode) & 0o022:
                raise RuntimeError(
                    "refusing a group- or world-writable subprocess fix "
                    "directory (mode %04o): %s" % (stat.S_IMODE(info.st_mode), directory)
                )
    return directory


def _subprocess_sitecustomize_source():
    """The sitecustomize we hand to child processes.

    It chains rather than shadows: `sitecustomize` is a single global name that
    other things legitimately install, so replacing it would disable them in
    every subprocess. Ours runs the next one on sys.path first, then the fix.
    """
    return '''"""Written by unsloth. Makes `import torchao` survive a torch that
predates the symbols torchao 0.18 imports unconditionally, or hides a torchao
the parent disabled, in processes unsloth did not launch (notably vLLM's
model-architecture inspector)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _same_path(a, b):
    """Two spellings of one file or directory, symlinks included."""
    try:
        if os.path.samefile(a, b):
            return True
    except Exception:
        pass
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _chain_to_the_real_sitecustomize():
    """Do not shadow somebody else's sitecustomize."""
    import importlib.util
    from importlib.machinery import PathFinder
    for entry in sys.path:
        # Ask the import system rather than probing for a filename, so the
        # package (`sitecustomize/__init__.py`) and .pyc forms chain too.
        try:
            # Canonical comparison, not a string one: a symlink alias of our
            # own directory also on sys.path would otherwise look like a
            # different location, and the two spellings would chain to each
            # other until the stack ran out.
            if not entry or _same_path(entry, _HERE):
                continue
            spec = PathFinder.find_spec("sitecustomize", [entry])
        except Exception:
            continue
        if spec is None or spec.loader is None:
            continue
        # Second guard for the same hazard, in case the alias is the file
        # rather than the directory: never chain to this very hook.
        try:
            origin = getattr(spec, "origin", None)
            if origin and (_same_path(origin, __file__)
                           or _same_path(os.path.dirname(origin), _HERE)):
                continue
        except Exception:
            continue
        try:
            mod = importlib.util.module_from_spec(spec)
            # A package needs its own name in sys.modules for `from . import`
            # to resolve, and it needs it AFTER initialization too: a callback
            # it registers (atexit, a hook) does its relative imports later,
            # and would find our non-package module under `sitecustomize` and
            # fail. So leave the real one there on success -- which is also
            # what `import sitecustomize` returns when we are not installed --
            # and only put the previous entry back if it failed to load.
            previous = sys.modules.get("sitecustomize")
            sys.modules["sitecustomize"] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                if previous is None:
                    sys.modules.pop("sitecustomize", None)
                else:
                    sys.modules["sitecustomize"] = previous
                raise
            break
        except Exception:
            # A broken sitecustomize elsewhere must not stop us, and must not
            # take down every subprocess either.
            break


def _apply():
    import importlib.metadata as md
    try:
        version = md.version("torchao")
    except Exception:
        return
    try:
        major, minor = (int("".join(c for c in p if c.isdigit()) or 0)
                        for p in str(version).split(".")[:2])
        if (major, minor) < (0, 18):
            return
    except Exception:
        return
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return
    detail = ("torchao %s imports it unconditionally, but torch %s does not "
              "provide it (it arrived in torch 2.10)." % (version, torch.__version__))
    for name in ("ScalingType", "SwizzleType", "scaled_grouped_mm",
                 "scaled_dot_product_attention"):
        if hasattr(F, name):
            continue
        message = ("Unsloth: `torch.nn.functional.%s` does not exist in this "
                   "torch. %s Unsloth supplied a placeholder so that importing "
                   "torchao still works, but this symbol cannot be used. "
                   "Install `torchao<0.18`, or upgrade torch." % (name, detail))

        def _make(msg):
            class _Meta(type):
                def __getattr__(cls, item):
                    raise RuntimeError(msg)

                def __call__(cls, *args, **kwargs):
                    raise RuntimeError(msg)
            return _Meta

        try:
            placeholder = _make(message)(name, (), {"__doc__": message})
            type.__setattr__(placeholder, "__unsloth_placeholder__", True)
            setattr(F, name, placeholder)
        except Exception:
            pass

    # torchao also hangs a handler off aten._grouped_mm at import time, and
    # that operator only exists from torch 2.8. Same skew, different lookup:
    # supplying the torch.nn.functional names above does not help it.
    try:
        torch.ops.aten._grouped_mm
    except AttributeError:
        op_message = (
            "Unsloth: `torch.ops.aten._grouped_mm` does not exist in this "
            "torch. torchao %s registers a handler for it at import time, but "
            "torch %s does not provide it (it arrived in torch 2.8). Unsloth "
            "registered a placeholder schema so the import succeeds; the "
            "operator itself cannot be used."
            % (version, torch.__version__))

        def _refuse(self, mat2, offs=None, bias=None, out_dtype=None):
            raise RuntimeError(op_message)

        try:
            # Held on the module so the Library is not collected -- that
            # would deregister the schema again.
            global _ATEN_LIBRARY
            _ATEN_LIBRARY = torch.library.Library("aten", "FRAGMENT")
            _ATEN_LIBRARY.define(
                "_grouped_mm(Tensor self, Tensor mat2, Tensor? offs=None, "
                "Tensor? bias=None, ScalarType? out_dtype=None) -> Tensor")
            _ATEN_LIBRARY.impl("_grouped_mm", _refuse,
                               "CompositeExplicitAutograd")
        except Exception:
            pass
    except Exception:
        pass


_ATEN_LIBRARY = None


class _TorchaoImportHook:
    """Runs the fix when a child actually imports torchao, and not before.

    This module is on PYTHONPATH, so it starts every Python descendant, most
    of which never touch torchao. Calling `_apply()` here would import torch
    in all of them, adding seconds of startup and torch's memory to unrelated
    utilities and workers. A meta_path finder costs a string compare instead,
    and still runs before torchao's module body, which is the only ordering
    the fix needs.
    """

    def find_spec(self, fullname, path = None, target = None):
        if fullname != "torchao":
            return None
        try:
            sys.meta_path.remove(self)  # once, and before _apply imports torch
        except ValueError:
            pass
        try:
            _apply()
        except Exception:
            pass
        return None  # let the normal finders import torchao


# Chaining gives our name away to the real sitecustomize, so keep our own
# module object alive here: the finder below outlives this file's execution.
_SELF = sys.modules.get(__name__)
_chain_to_the_real_sitecustomize()
# The parent disabled a torchao too new for its torch; hide it here only for the same torchao and torch.
try:
    _expected = os.environ.get("UNSLOTH_TORCHAO_DISABLED_FOR")
    if _expected:
        import importlib.metadata as _md
        if _expected == "%s|%s" % (_md.version("torchao"), _md.version("torch")):
            sys.modules["torchao"] = None
except Exception:
    pass
try:
    sys.meta_path.insert(0, _TorchaoImportHook())
except Exception:
    # Never let this abort interpreter startup: it would break every
    # subprocess, which is far worse than the import error it fixes.
    pass
'''


def _write_hook_atomically(target, source):
    """Put `source` at `target` without ever writing through a symlink.

    A predictable temporary name (`sitecustomize.py.<pid>.tmp`) can be
    pre-created as a symlink while the directory is still group- or
    world-writable: tightening it afterwards does not revoke what is already
    inside. The write would land on a file the other user owns, and os.replace
    renames the link itself into place, so `sitecustomize.py` stays theirs to
    rewrite. A random name opened O_EXCL|O_NOFOLLOW cannot be pre-empted and
    refuses a symlink instead of following it.
    """
    import binascii

    directory = os.path.dirname(target)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    payload = source.encode("utf-8")
    for _ in range(16):
        tmp = os.path.join(
            directory,
            ".sitecustomize.py.%s.tmp" % binascii.hexlify(os.urandom(8)).decode(),
        )
        try:
            handle = os.open(tmp, flags, 0o600)  # nobody else may rewrite it
        except FileExistsError:
            continue
        try:
            try:
                os.fchmod(handle, 0o600)  # a loose umask must not widen it
            except Exception:
                pass
            with os.fdopen(handle, "wb") as stream:
                stream.write(payload)
            os.replace(tmp, target)  # atomic
        except BaseException:
            # A random name is never reused, so a failed attempt is litter rather than something the next run overwrites.
            try:
                os.unlink(tmp)
            except Exception:
                pass
            raise
        return
    raise RuntimeError("could not create a private temporary file in " + directory)


def _existing_hook_is_trustworthy(target):
    """Can the file already at `target` only have been written by us?

    Tightening the directory does not revoke access to what is already inside
    it: a file planted while it was group- or world-writable stays foreign
    owned, or is a symlink into somewhere still writable. This file runs in
    every Python descendant, so anything but a private regular file of ours is
    replaced outright, even when its contents match, which is exactly what an
    attacker would arrange to skip the write below.
    """
    import stat

    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return True  # nothing there yet; the write creates it
    except Exception:
        return False
    if not stat.S_ISREG(info.st_mode):  # symlink, directory, fifo, device
        return False
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        return False
    # Writable by anyone else means its contents prove nothing.
    return not stat.S_IMODE(info.st_mode) & 0o022


def _torch_really_has(F, name):
    """Does torch itself provide `name`, or is it a placeholder we installed?

    `_gpu_init` runs `fix_torchao_torch_symbol_skew()` just before the function
    below, so a plain `hasattr` would read as healthy in exactly the
    environments the child fix exists for.
    """
    symbol = getattr(F, name, None)
    if symbol is None:
        return False
    return not getattr(symbol, "__unsloth_placeholder__", False)


def _child_torchao_symbol_fix_needed():
    if importlib.util.find_spec("torchao") is None:
        return False
    try:
        if Version(importlib_version("torchao")) < Version("0.18.0"):
            return False
        import torch.nn.functional as F

        # Our own in-process patches do not count as torch having the symbols.
        return not (
            all(_torch_really_has(F, n) for n in _TORCHAO_TORCH_SYMBOLS)
            and _aten_grouped_mm_library is None
            and not _torch_op_is_missing("aten", "_grouped_mm")
        )
    except Exception:
        return False


def propagate_torchao_fix_to_subprocesses():
    """Make the torchao fix apply to child processes too.

    A no-op unless the symbol fix is needed (torchao 0.18+ on a torch missing its
    symbols) or `disable_torchao_if_torch_too_old` disabled torchao here. Nothing is
    written and PYTHONPATH is untouched on a healthy pair.

    The generated file inlines the symbol fix rather than importing unsloth: a
    sitecustomize runs at the start of every subprocess on the machine, so an
    `import unsloth` there would pay the full import cost each time and could
    recurse through this function. Anything else found to be needed should be
    inlined here too. The other two torchao fixes need no child: both guard
    work in this process (LoRA construction, `import torchtune` via xcodec2),
    and the vLLM inspector this hook exists for imports neither.

    Returns the directory added to PYTHONPATH, or None.
    """
    if not TORCHAO_DISABLED_FOR_OLD_TORCH and not _child_torchao_symbol_fix_needed():
        return None

    try:
        directory = _subprocess_fix_directory()
        target = os.path.join(directory, "sitecustomize.py")
        source = _subprocess_sitecustomize_source()
        # Rewrite only when contents differ; matching contents count as evidence only if the file is ours
        if _existing_hook_is_trustworthy(target):
            try:
                existing = open(target, "r", encoding = "utf-8").read()
            except Exception:
                existing = None
        else:
            existing = None
        if existing != source:
            _write_hook_atomically(target, source)
    except Exception as exception:
        logger.warning(
            "Unsloth: could not stage the torchao subprocess fix (%s). vLLM "
            "may fail to inspect model architectures.",
            exception,
        )
        return None

    # os.pathsep, not ":": Windows uses ";".
    current = os.environ.get("PYTHONPATH", "")
    # An empty component means cwd, but a set-but-empty PYTHONPATH must not add one.
    parts = current.split(os.pathsep) if current else []
    if directory not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([directory] + parts)
        logger.info(
            "Unsloth: torchao %s does not match this torch. Added a "
            "sitecustomize to PYTHONPATH so subprocesses (vLLM's model "
            "inspector) get the same torchao fix.",
            importlib_version("torchao"),
        )
    return directory


# torchao 0.18.0 moved nf4tensor but torchtune imports the old path; appended alias finder.
_TORCHAO_NF4_OLD = "torchao.dtypes.nf4tensor"
_TORCHAO_NF4_NEW = "torchao.quantization.quantize_.workflows.nf4.nf4_tensor"
_TORCHAO_NF4_SENTINEL = "__unsloth_torchao_nf4_alias__"


class _TorchaoNF4AliasLoader(importlib.abc.Loader):
    __slots__ = ("module_name", "real_spec")

    def __init__(self, module_name):
        self.module_name = module_name
        self.real_spec = None

    def create_module(self, spec):
        # Return the relocated module itself, not a hand-copied stub, so torchtune sees whatever torchao ships and cannot rot.
        module = importlib.import_module(_TORCHAO_NF4_NEW)
        # module_from_spec overwrites the shared __spec__ with the old name, so reload runs a no-op exec_module instead of the file
        self.real_spec = getattr(module, "__spec__", None)
        return module

    def exec_module(self, module):
        # Already imported, so nothing to execute. Put back the __spec__ module_from_spec just clobbered.
        if self.real_spec is not None:
            try:
                module.__spec__ = self.real_spec
            except Exception:
                pass
        return None


class _TorchaoNF4AliasFinder(importlib.abc.MetaPathFinder):
    __slots__ = (_TORCHAO_NF4_SENTINEL,)

    def __init__(self):
        setattr(self, _TORCHAO_NF4_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname != _TORCHAO_NF4_OLD:
            return None
        try:
            if importlib.util.find_spec(_TORCHAO_NF4_NEW) is None:
                return None  # neither layout: let the real ImportError happen
        except Exception:
            return None
        return importlib.machinery.ModuleSpec(
            name = fullname,
            loader = _TorchaoNF4AliasLoader(fullname),
            is_package = False,
        )


def fix_torchao_nf4tensor_move():
    if importlib.util.find_spec("torchao") is None:
        return
    for finder in sys.meta_path:
        if getattr(finder, _TORCHAO_NF4_SENTINEL, False):
            return
    # Appended, not inserted at 0, so a real module on older torchao wins.
    sys.meta_path.append(_TorchaoNF4AliasFinder())


_TORCHAO_INTMM_MODULES = (
    "torchao.kernel.intmm",  # every release up to and including 0.18.0
    "torchao.quantization.quantize_.workflows.int8.kernels",  # main after pytorch/ao#4718
)
_TORCHAO_INTMM_MODULE = _TORCHAO_INTMM_MODULES[0]  # kept for callers that named the old home
_TORCHAO_INTMM_SENTINEL = "__unsloth_torchao_intmm_patch__"
_TORCHAO_INT_MM_ENV = "UNSLOTH_TORCHAO_INT_MM_FIX"
# "0": copy a transposed int8 weight row-major before cuBLASLt, as torchao does (see _make_safe_int_mm)
_TORCHAO_INT_MM_TRANSPOSED_ENV = "UNSLOTH_TORCHAO_INT_MM_TRANSPOSED"

# The copy below hard-codes torchao's cuBLAS guards and fp32 fallback: ALL must be in the installed source.
_TORCHAO_SAFE_INT_MM_MARKERS = (
    "input.__repr__()",
    "dynamo_is_compiling()",
    "out_dtype(torch.ops.aten.mm.default",
    "j_is_nonzero_multiple_of_8",
    "k_is_nonzero_multiple_of_8",
    "mat2.is_contiguous()",
)


def _is_fake_tensor(x):
    """Covers exactly the set the substring repr probe did: ``is_fake`` unwraps FunctionalTensor too."""
    try:
        from torch._subclasses.fake_tensor import is_fake
        return bool(is_fake(x))
    except Exception:
        pass
    try:
        from torch._subclasses.fake_tensor import FakeTensor
        return isinstance(x, FakeTensor)
    except Exception:
        return False


def _is_rocm_torch(torch) -> bool:
    # AMD SDK / Radeon wheels leave torch.version.hip unset and carry the ROCm tag in __version__.
    return bool(
        getattr(getattr(torch, "version", None), "hip", None)
        or "rocm" in str(getattr(torch, "__version__", "") or "").lower()
    )


def _int_mm_tn_parity(out_dtype, device) -> bool:
    import torch

    gen = torch.Generator().manual_seed(0)
    cases = (
        (37, 256, 136, False, 0),
        (128, 512, 64, False, 0),
        (64, 256, 72, True, 0),
        (96, 4096, 136, False, 8),
    )
    for m, k, n, a_col, offset in cases:
        a = torch.randint(-128, 128, (m, k), dtype = torch.int8, generator = gen, device = "cpu")
        w = torch.randint(-128, 128, (n + offset, k), dtype = torch.int8, generator = gen, device = "cpu")
        if offset:
            a[0].fill_(127)
            a[0, 0] = 126
            w[offset].fill_(127)  # one odd output past 2 ** 24 (66064257): an fp32 GEMM rounds it
        ref = a.to(torch.int64) @ w[offset:].to(torch.int64).t()
        a_dev = a.t().contiguous().to(device).t() if a_col else a.to(device)
        got = out_dtype(torch.ops.aten.mm.default, torch.int32, a_dev, w.to(device)[offset:].t())
        if not torch.equal(got.cpu().to(torch.int64), ref):
            return False
    return True


def _make_safe_int_mm(mod, original):
    import torch

    out_dtype = mod.out_dtype
    dynamo_is_compiling = mod.dynamo_is_compiling
    keep_transposed = os.environ.get(_TORCHAO_INT_MM_TRANSPOSED_ENV, "1").strip() != "0"
    # ROCm takes the TN layout only on RDNA3/3.5/4, where Studio's native int8 GEMMs already run TN
    rocm = _is_rocm_torch(torch)
    rocm_tn: dict = {}
    rocm_tn_bad: set = set()
    rdna_archs = (
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1200",
        "gfx1201",
    )
    import threading

    rocm_lock = threading.Lock()

    def is_oom(exc) -> bool:
        text = str(exc)
        return (
            isinstance(exc, torch.cuda.OutOfMemoryError)
            or "out of memory" in text
            or "ALLOC_FAILED" in text
        )

    def rocm_tn_ok(device) -> bool:
        try:
            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    return False
        except Exception:
            return False
        key = (device.type, device.index)
        ok = rocm_tn.get(key)
        if ok is not None:
            return ok
        if getattr(torch._C, "_len_torch_dispatch_stack", lambda: 0)():
            return False  # a tracing / dispatch mode would fail the check: copy now, check on an eager call
        with rocm_lock:
            ok = rocm_tn.get(key)
            if ok is not None:
                return ok
            try:
                props = torch.cuda.get_device_properties(device)
                arch = ""
                for attr in ("gcnArchName", "gcn_arch_name", "arch_name", "gfx_arch_name"):
                    arch = str(getattr(props, attr, "") or "").split(":")[0].strip().lower()
                    if arch:
                        break
                ok = arch in rdna_archs and bool(_int_mm_tn_parity(out_dtype, device))
            except Exception as exc:
                if is_oom(exc):
                    return False  # OOM says nothing about the layout: check again later
                ok = False
            rocm_tn[key] = ok
        return ok

    @functools.wraps(original)
    def safe_int_mm(input: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
        if dynamo_is_compiling() or _is_fake_tensor(input):
            if input.device.type == "cpu":
                # Matmul in int32 is slow on CPU and not supported well by Inductor cpp backend
                return out_dtype(
                    torch.ops.aten.mm.default, torch.int32, input.float(), mat2.float()
                )
            return out_dtype(torch.ops.aten.mm.default, torch.int32, input, mat2)

        assert (
            mat2.device == input.device
        ), f"need both tensors to be on the same device but got {mat2.device} and {input.device}"
        device_cpu = "cpu" in [mat2.device.type, input.device.type]
        j_is_nonzero_multiple_of_8 = (input.shape[1] % 8 == 0) and (input.shape[1] > 0)
        k_is_nonzero_multiple_of_8 = (mat2.shape[1] % 8 == 0) and (mat2.shape[1] > 0)
        bad_dimensions_for_cublas = not (j_is_nonzero_multiple_of_8 and k_is_nonzero_multiple_of_8)

        if device_cpu or bad_dimensions_for_cublas:
            # back to the operand's card: a bare device type is the current card
            return torch.matmul(input.cpu().to(torch.int32), mat2.cpu().to(torch.int32)).to(
                input.device
            )

        if (not input.is_contiguous()) and (input.shape[0] % 8 != 0):
            input = input.contiguous()
        # Keep qdata.t() (cuBLASLt TN); row-major copies overread on sm89 when M % 64 != 0.
        if not mat2.is_contiguous() and not (
            keep_transposed
            and mat2.t().is_contiguous()
            and (
                not rocm
                or (
                    input.shape[0] > 16
                    and (mat2.device, tuple(mat2.shape), tuple(input.shape), input.stride())
                    not in rocm_tn_bad
                    and rocm_tn_ok(mat2.device)
                )
            )
        ):
            mat2 = mat2.contiguous()  # silently gives incorrect result without this
        try:
            return out_dtype(torch.ops.aten.mm.default, torch.int32, input, mat2)
        except Exception as exc:
            if rocm and is_oom(exc):
                raise  # an OOM is not a layout answer; the fp32 fallback needs 4x the memory
            if rocm and not mat2.is_contiguous() and input.shape[0] > 16:
                # no TN solution here: the exact row-major retry (the fp32 fallback below is not exact)
                rocm_tn_bad.add(
                    (mat2.device, tuple(mat2.shape), tuple(input.shape), input.stride())
                )
                row_major = mat2 = mat2.contiguous()
                try:
                    return out_dtype(torch.ops.aten.mm.default, torch.int32, input, row_major)
                except Exception as retry_exc:
                    if is_oom(retry_exc):
                        raise
            # H100 float8: "addmm_cuda" not implemented for 'Float8_e4m3fn'
            return torch.matmul(input.to(torch.float32), mat2.to(torch.float32)).to(torch.int32)

    safe_int_mm.__unsloth_patched__ = True
    safe_int_mm.__unsloth_original__ = original
    return safe_int_mm


def _patch_torchao_intmm_module(mod):
    """Rebind ``safe_int_mm`` on either torchao home; True when this call installed it."""
    original = getattr(mod, "safe_int_mm", None)
    if original is None or not callable(original):
        return False
    if getattr(original, "__unsloth_patched__", False):
        return False
    # Off the module, never imported here, so this fails closed rather than borrowing our own operators.
    if not hasattr(mod, "out_dtype") or not hasattr(mod, "dynamo_is_compiling"):
        return False
    try:
        source = inspect.getsource(original)
    except Exception:
        return False
    missing = [marker for marker in _TORCHAO_SAFE_INT_MM_MARKERS if marker not in source]
    if missing:
        if "input.__repr__()" not in missing:
            logger.warning(
                "Unsloth: torchao's safe_int_mm still probes input.__repr__() but its body "
                "changed (%s missing), so the capture-safe replacement was not installed. "
                "Eager int8 keeps syncing the device on every linear.",
                ", ".join(missing),
            )
        return False
    patched = _make_safe_int_mm(mod, original)
    try:
        mod.safe_int_mm = patched
    except Exception:
        return False
    # `torchao.kernel` and `torchao.quantization` re-export the function OBJECT, so they need a sweep.
    for name, other in tuple(sys.modules.items()):
        if other is None or not (name == "torchao" or name.startswith("torchao.")):
            continue
        if getattr(other, "safe_int_mm", None) is original:
            try:
                setattr(other, "safe_int_mm", patched)
            except Exception:
                pass
    return True


class _TorchaoIntmmLoader(importlib.abc.Loader):
    """The real loader, plus the patch once the module body finishes. Failures here leave torchao unpatched."""

    __slots__ = ("_loader",)

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        if create is None:
            return None
        return create(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            _patch_torchao_intmm_module(module)
        except Exception:
            pass

    def __getattr__(self, attribute):
        return getattr(self._loader, attribute)


class _TorchaoIntmmPatchFinder(importlib.abc.MetaPathFinder):
    """Inserted at the FRONT of sys.meta_path: the module really exists, so PathFinder would answer first."""

    __slots__ = (_TORCHAO_INTMM_SENTINEL, "_finding")

    def __init__(self):
        setattr(self, _TORCHAO_INTMM_SENTINEL, True)
        self._finding = False  # find_spec below walks sys.meta_path again

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname not in _TORCHAO_INTMM_MODULES or self._finding:
            return None
        self._finding = True
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            return None
        finally:
            self._finding = False
        if spec is None or spec.loader is None:
            return None
        if not hasattr(spec.loader, "exec_module"):
            return None  # a loader from before PEP 451; leave the import entirely alone
        try:
            spec.loader = _TorchaoIntmmLoader(spec.loader)
        except Exception:
            return None
        return spec


def fix_torchao_safe_int_mm_repr_probe():
    """Stop torchao's int8 GEMM from syncing the device to ask whether it is being traced.

    ``safe_int_mm`` branches on ``"FakeTensor" in input.__repr__()``; a real CUDA tensor's repr calls
    ``.item()``, so eager int8 syncs per linear and ``torch.cuda.graph`` capture fails outright. The
    gate is structural, not version-based, and the meta path finder covers a torchao imported after
    this call, which the int8 prequant path needs since it never calls ``quantize_``.
    ``UNSLOTH_TORCHAO_INT_MM_FIX=0`` keeps upstream's behaviour. True when patched or the finder was
    installed, False when there is nothing to do, None when torchao is absent or the fix is off."""
    if os.environ.get(_TORCHAO_INT_MM_ENV, "1").strip() == "0":
        return None
    try:
        if importlib.util.find_spec("torchao") is None:
            return None
    except Exception:
        return None
    patched_now = False
    for name in _TORCHAO_INTMM_MODULES:
        module = sys.modules.get(name)
        if module is None:
            continue
        try:
            patched_now = _patch_torchao_intmm_module(module) or patched_now
        except Exception:
            pass
    if all(name in sys.modules for name in _TORCHAO_INTMM_MODULES):
        return patched_now  # nothing left for a finder to catch
    for finder in sys.meta_path:
        if getattr(finder, _TORCHAO_INTMM_SENTINEL, False):
            return patched_now
    sys.meta_path.insert(0, _TorchaoIntmmPatchFinder())
    return True


# dill pickles outside site-packages/sys prefixes by value; breaks datasets fingerprinting
_DILL_FIX_SENTINEL = "_unsloth_dill_by_reference_fix"
_DILL_FIX_ENV = "UNSLOTH_DISABLE_DILL_FIX"

# Never widened: python -m gives __main__ a real __spec__ that would pass the rule below.
_DILL_NEVER_BY_REFERENCE = frozenset(("__main__", "__mp_main__"))


def _dill_path_pickles_by_value(origin):
    """dill's rule, applied to a path, WITHOUT importing dill.

    Only a gate: a false positive here costs one `import dill`, because the
    real `_is_builtin_module` is consulted again before anything is patched.
    """
    if not origin:
        return False
    try:
        real = os.path.realpath(origin)
    except Exception:
        return False
    # Literal path only, as dill does; resolving symlinks would misjudge.
    if "site-packages" in origin:
        return False
    for name in ("base_prefix", "base_exec_prefix", "exec_prefix", "prefix", "real_prefix"):
        prefix = getattr(sys, name, None)
        if not prefix:
            continue
        try:
            if origin.startswith(prefix) or real.startswith(os.path.realpath(prefix)):
                return False
        except Exception:
            continue
    return True


def _dill_environment_is_affected():
    """True only when a package on the `datasets` fingerprint path lives
    somewhere dill would pickle by value. An ordinary install answers False and
    the patch below is never installed at all."""
    for name in ("datasets", "pyarrow"):
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            continue
        if spec is None:
            continue
        if _dill_path_pickles_by_value(getattr(spec, "origin", None)):
            return True
    return False


def _dill_install_root(origin):
    """The directory a package was installed INTO, from one module's origin.

    `/opt/layer/python/pyarrow/__init__.py` and `/opt/layer/python/dill.py`
    both give `/opt/layer/python`, which is the `--target` directory or the
    PYTHONPATH entry -- the site-packages equivalent for this install.
    """
    if not origin:
        return None
    try:
        real = os.path.realpath(origin)
    except Exception:
        return None
    parent = os.path.dirname(real)
    # Any __init__ form, so bytecode-only deployments (.pyc) still find sibling metadata.
    if os.path.splitext(os.path.basename(real))[0] == "__init__":
        parent = os.path.dirname(parent)
    return parent or None


def _dill_distribution_paths(root):
    """The FILES some installed distribution put into `root`, as real paths.

    Only files a distribution RECORDED, never a directory: a directory cannot
    say which of its contents were installed, so claiming one would put a
    co-located `google/myconfig.py` on the dependency side of a `google`
    distribution. A top-level MODULE name is unambiguous (one file); a package
    name is not, and is skipped.

    Being under the directory is NOT the question. `pip install --target .` and
    a Lambda bundle put dependencies into the application's own directory, so
    treating the whole tree as dependency-owned would move `myproj.config` to
    by-reference too. Its mutable state would stop participating in a
    `recurse=True` fingerprint and `datasets` would serve a stale cached result
    -- silently, which is worse than the crash this patch exists to prevent.

    Recorded PATHS rather than top-level names, because a name cannot answer
    the question under a shared namespace, and because paths keep the modules a
    leading underscore would discard (`_soundfile`, `_multiprocess`) without
    guessing which underscore is metadata.
    """
    files = set()
    try:
        entries = os.listdir(root)
        root_real = os.path.realpath(root)
    except Exception:
        return files
    prefix = root_real.rstrip(os.sep) + os.sep

    def add(base, rel):
        rel = rel.strip().replace("\\", "/")
        if not rel:
            return
        try:
            full = os.path.realpath(os.path.join(base, *rel.split("/")))
        except Exception:
            return
        # installed-files.txt entries start with `..`, so check containment after resolving.
        if not full.startswith(prefix):
            return
        head = full[len(prefix) :].split(os.sep, 1)[0]
        if head == "__pycache__" or head.endswith((".dist-info", ".egg-info", ".data")):
            return
        files.add(full)

    for entry in entries:
        if not entry.endswith((".dist-info", ".egg-info")):
            continue
        meta = os.path.join(root, entry)
        listed = False
        # RECORD is the one file a wheel install always leaves behind; installed-files.txt is its egg-info equivalent.
        for record, base in (("RECORD", root), ("installed-files.txt", meta)):
            path = os.path.join(meta, record)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, encoding = "utf-8", errors = "replace") as f:
                    for line in f:
                        add(base, line.split(",", 1)[0])
                listed = True
            except Exception:
                pass
            break
        if listed:
            continue
        # No file list, so top_level.txt names count only when they resolve to one file; declining keeps the loud PicklingError
        top_level = os.path.join(meta, "top_level.txt")
        try:
            with open(top_level, encoding = "utf-8") as f:
                for line in f:
                    name = line.strip()
                    if not name or name.startswith("#"):
                        continue
                    name = name.replace("/", ".").split(".")[0]
                    if os.path.isfile(os.path.join(root, name + ".py")):
                        add(root, name + ".py")
        except Exception:
            continue
    return files


def _dill_module_is_importable_by_name(module, files = ()):
    """Whether pickling `module` BY REFERENCE is valid AND in scope.

    Valid exactly when an unpickler gets the same object back from
    `import <name>`, which an ordinary site-packages install already does for
    every one of these modules.

    In scope only when the module's own FILE is one an installed distribution
    recorded. `files` holds absolute resolved paths, so several off-prefix
    roots collect into one set without vouching for each other: two Lambda
    layers may each carry a `config.py`, and the paths differ. Only misplaced
    LIBRARIES move back to their ordinary-install behaviour.

    Narrow in three further ways: the module must be the live `sys.modules`
    entry under its own name, must be file-backed, and `__main__` /
    `__mp_main__` are excluded outright.
    """
    name = getattr(module, "__name__", None)
    if not name or name in _DILL_NEVER_BY_REFERENCE:
        return False
    if sys.modules.get(name) is not module:
        return False
    spec = getattr(module, "__spec__", None)
    if spec is None or getattr(spec, "name", None) != name:
        return False
    origin = getattr(spec, "origin", None)
    if not origin or not files:
        return False
    try:
        real = os.path.realpath(origin)
    except Exception:
        return False
    if real in files:
        return True
    # Bytecode-only deployments: RECORD names .py while the spec points at .pyc.
    stem, ext = os.path.splitext(real)
    return ext in (".pyc", ".pyo") and stem + ".py" in files


def _compact_reduce(plain, rebuild_args):
    import marshal
    try:
        # Marshal v2 writes no references, so equal content gives equal bytes for fingerprints.
        return marshal.loads, (marshal.dumps(plain, 2),)
    except ValueError:
        return type(plain), rebuild_args


class _CompactDict(dict):
    def __reduce_ex__(self, protocol):
        items = list(self.items())
        try:
            # get_vocab() order varies per process; datasets ignores dict order, so this must too.
            items = sorted(items, key = lambda item: (item[1], item[0]))
        except TypeError:
            pass
        return _compact_reduce(dict(items), (items,))

    def __deepcopy__(self, memo):
        load, args = self.__reduce_ex__(4)
        return type(self)(load(*args))


class _CompactList(list):
    def __reduce_ex__(self, protocol):
        return _compact_reduce(list(self), (tuple(self),))

    __deepcopy__ = _CompactDict.__deepcopy__


def fix_slow_tokenizer_pickling():
    """transformers 5 keeps `_vocab` and `_merges` in Python; datasets and dill walk every entry for each map."""
    try:
        from transformers.tokenization_utils_tokenizers import TokenizersBackend
    except Exception:
        return False
    original = TokenizersBackend.__init__
    if getattr(original, "_unsloth_compact_vocab", False):
        return False

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        for name in ("_vocab", "_merges"):
            value = self.__dict__.get(name)
            if type(value) is dict:
                self.__dict__[name] = _CompactDict(value)
            elif type(value) is list:
                self.__dict__[name] = _CompactList(value)

    __init__._unsloth_compact_vocab = True
    TokenizersBackend.__init__ = __init__
    return True


def fix_dill_module_by_value_pickling():
    """Let dill pickle importable modules by reference on an off-prefix install.

    No-op unless the environment is one dill would otherwise choke on, so a
    normal install keeps dill's behaviour byte for byte, fingerprints included.
    """
    if os.environ.get(_DILL_FIX_ENV, "0") in ("1", "True", "true"):
        return False
    if not _dill_environment_is_affected():
        return False
    try:
        import dill._dill as _dill_module
    except Exception:
        return False

    original = getattr(_dill_module, "_is_builtin_module", None)
    if original is None or getattr(original, _DILL_FIX_SENTINEL, False):
        return False

    # Ask dill itself before touching anything: the gate above is a copy of dill's rule and a copy can go stale.
    probe = None
    roots = []
    for name in ("datasets", "pyarrow"):
        candidate = sys.modules.get(name)
        if candidate is None:
            try:
                spec = importlib.util.find_spec(name)
            except Exception:
                spec = None
            if spec is None or not getattr(spec, "origin", None):
                continue
            candidate = importlib.util.module_from_spec(spec)
        try:
            if not original(candidate):
                probe = probe or candidate
                root = _dill_install_root(getattr(candidate, "__file__", None))
                if root and root not in roots:
                    roots.append(root)
        except Exception:
            continue
    if probe is None or not roots:
        return False

    # Scan every off-prefix path entry with metadata, once at patch time.
    for entry in list(sys.path):
        if not entry or not os.path.isdir(entry):
            continue
        if not _dill_path_pickles_by_value(os.path.join(entry, "__unsloth_probe__.py")):
            continue
        real_entry = os.path.realpath(entry)
        if real_entry not in roots:
            roots.append(real_entry)

    owned_files = set()
    for root in roots:
        owned_files |= _dill_distribution_paths(root)
    if not owned_files:
        return False

    @functools.wraps(original)
    def _is_builtin_module(
        module,
        _original = original,
        _files = frozenset(owned_files),
    ):
        try:
            if _original(module):
                return True
        except Exception:
            return False
        try:
            return _dill_module_is_importable_by_name(module, _files)
        except Exception:
            return False

    setattr(_is_builtin_module, _DILL_FIX_SENTINEL, True)
    _dill_module._is_builtin_module = _is_builtin_module
    # dill.session binds the name at import, so patch it too.
    session = sys.modules.get("dill.session")
    if session is not None and getattr(session, "_is_builtin_module", None) is original:
        session._is_builtin_module = _is_builtin_module
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            "Unsloth: patched dill to pickle importable modules by reference; "
            f"{getattr(probe, '__name__', '?')} is installed outside a "
            "site-packages tree."
        )
    return True


# Windows Smart App Control can refuse unsigned .pyd probes; never import sentencepiece there.
DISABLE_SENTENCEPIECE_VARIABLE = "UNSLOTH_DISABLE_SENTENCEPIECE"
_SENTENCEPIECE_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SENTENCEPIECE_FALSY = frozenset({"0", "false", "no", "off"})


def sentencepiece_should_be_disabled():
    """Whether to make sentencepiece absent in this process.

    Windows by default; every other platform only when asked. WSL reports ``linux`` and is
    treated as the Linux box it is, since App Control does not enforce over ELF binaries in
    the guest.

    An unrecognised value falls back to the platform default rather than raising. This runs at
    the very top of the process, where a typo in an environment variable must not be fatal.
    """
    value = (os.environ.get(DISABLE_SENTENCEPIECE_VARIABLE) or "").strip().lower()
    if value in _SENTENCEPIECE_TRUTHY:
        return True
    if value in _SENTENCEPIECE_FALSY:
        return False
    return sys.platform == "win32"


def disable_sentencepiece_on_windows():
    """Make ``import sentencepiece`` fail the way an uninstalled package does.

    A ``None`` entry in ``sys.modules`` is CPython's documented sentinel for this: the import
    raises ``ModuleNotFoundError`` (an ``ImportError``, so every ``try/except ImportError`` in
    transformers already handles it) and nothing on disk is opened, so the compiled extension
    is never handed to the Windows loader and there is no dialog to see.

    Deliberately NOT a monkey patch of ``is_sentencepiece_available``. transformers derives
    that from ``find_spec``, which now finds the sentinel and answers False on its own, so the
    process is in the ordinary "sentencepiece was never installed" configuration rather than a
    state where the flag and the package disagree. That distinction is load bearing: on
    transformers 4.52 through 4.57 a flag that lies sends ``tokenizer_class_from_name`` into a
    fallback that imports the slow tokenizer module and reaches its unguarded
    ``import sentencepiece as spm``, which is the loader error this is meant to prevent.

    Must run before transformers is imported, since transformers reads availability during
    its own import. Once transformers is in sys.modules this declines rather than installing a
    sentinel it has already contradicted. Returns True only when this call is what made it
    absent.
    """
    if not sentencepiece_should_be_disabled():
        return False
    if "sentencepiece" in sys.modules:
        # Replacing a live module here would break whoever holds it.
        return sys.modules["sentencepiece"] is None
    if "transformers" in sys.modules:
        # Too late: transformers already cached sentencepiece as installed, and a sentinel would break tokenizers that load today
        return False
    sys.modules["sentencepiece"] = None
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            "Unsloth: sentencepiece is not imported on Windows, so a code integrity policy "
            "cannot refuse its extension. Models needing it will say so. Set "
            f"{DISABLE_SENTENCEPIECE_VARIABLE}=0 to import it again."
        )
    return True


# compressed-tensors fake-quantizes W8A8 activations under no_grad; STE so LoRA gets input gradients.
_CT_FORWARD_MODULE = "compressed_tensors.quantization.lifecycle.forward"
_CT_BY_NAME_MODULES = (
    "compressed_tensors.modeling.kvcache",
    "compressed_tensors.modeling.attention",
)
_CT_STE_SENTINEL = "_unsloth_activation_ste"
_CT_FINDER_SENTINEL = "__unsloth_compressed_tensors_ste_finder__"


def _compressed_tensors_ste_forward_quantize(original):
    import torch

    class _StraightThrough(torch.autograd.Function):
        # Not `value + (out - value).detach()`: that rounds where a static scale saturates.
        @staticmethod
        def forward(ctx, value, quantized):
            ctx.value_dtype = value.dtype
            return quantized.to(value.dtype).view_as(quantized)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output.to(ctx.value_dtype), None

    @functools.wraps(original)
    def forward_quantize(*args, **kwargs):
        out = original(*args, **kwargs)
        if not torch.is_grad_enabled():
            return out
        value = args[1] if len(args) > 1 else kwargs.get("value")
        base_name = args[2] if len(args) > 2 else kwargs.get("base_name")
        if (
            base_name != "weight"
            and isinstance(value, torch.Tensor)
            and isinstance(out, torch.Tensor)
            and value.requires_grad
            and not out.requires_grad
            and out.shape == value.shape
        ):
            return _StraightThrough.apply(value, out)
        return out

    setattr(forward_quantize, _CT_STE_SENTINEL, True)
    return forward_quantize


def _patch_compressed_tensors_forward_module(module):
    original = getattr(module, "forward_quantize", None)
    if not callable(original):
        return False
    if getattr(original, _CT_STE_SENTINEL, False):
        return True
    patched = _compressed_tensors_ste_forward_quantize(original)
    module.forward_quantize = patched
    # Modules that imported the function by name before this ran hold the original.
    for name in _CT_BY_NAME_MODULES:
        other = sys.modules.get(name)
        if other is not None and getattr(other, "forward_quantize", None) is original:
            other.forward_quantize = patched
    return True


class _CompressedTensorsSTELoader(importlib.abc.Loader):
    __slots__ = ("_loader",)

    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        if create_module is None:
            return None
        return create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            _patch_compressed_tensors_forward_module(module)
        except Exception as e:
            logger.info(f"Unsloth: compressed-tensors activation gradient patch skipped: {e}")

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _CompressedTensorsSTEFinder(importlib.abc.MetaPathFinder):
    __slots__ = (_CT_FINDER_SENTINEL,)

    def __init__(self):
        setattr(self, _CT_FINDER_SENTINEL, True)

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname != _CT_FORWARD_MODULE:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self or getattr(finder, _CT_FINDER_SENTINEL, False):
                continue
            finder_find_spec = getattr(finder, "find_spec", None)
            if finder_find_spec is None:
                continue
            try:
                spec = finder_find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _CompressedTensorsSTELoader(spec.loader)
        return spec


def fix_compressed_tensors_activation_quant_gradient():
    if importlib.util.find_spec("compressed_tensors") is None:
        return
    module = sys.modules.get(_CT_FORWARD_MODULE)
    if module is not None:
        _patch_compressed_tensors_forward_module(module)
        return
    for finder in sys.meta_path:
        if getattr(finder, _CT_FINDER_SENTINEL, False):
            return
    sys.meta_path.insert(0, _CompressedTensorsSTEFinder())


def _ct_kv_cache_hook_outside_training(hook):
    """The hook swaps in a rounding cache in every mode, even in training without a cache."""

    @functools.wraps(hook)
    def _kv_cache_attention_hook(module, args, kwargs):
        if module.training and os.environ.get("UNSLOTH_COMPRESSED_TENSORS_KV_CACHE_QUANT") != "1":
            return args, kwargs
        return hook(module, args, kwargs)

    _kv_cache_attention_hook._unsloth_skips_training = True
    return _kv_cache_attention_hook


def fix_transformers_awq_gptqmodel_meta_import():
    """gptqmodel 7.15.0 calls Tensor.item() at import, which fails on the meta device (fixed upstream after 7.15.0)."""
    try:
        from transformers.quantizers import quantizer_awq
    except Exception:
        return
    if not hasattr(quantizer_awq, "is_gptqmodel_available"):
        return
    original = quantizer_awq.AwqQuantizer.validate_environment
    if getattr(original, "_unsloth_gptqmodel_first", False):
        return

    @functools.wraps(original)
    def validate_environment(self, *args, **kwargs):
        try:
            import gptqmodel  # noqa: F401
        except Exception:
            pass  # not installed: transformers raises its own error
        return original(self, *args, **kwargs)

    validate_environment._unsloth_gptqmodel_first = True
    quantizer_awq.AwqQuantizer.validate_environment = validate_environment


def fix_compressed_tensors_kv_cache_in_training():
    """Train FP8 / NVFP4 checkpoints with a `kv_cache_scheme` without rounding keys and values; inference still
    rounds. UNSLOTH_COMPRESSED_TENSORS_KV_CACHE_QUANT=1 keeps the rounding in training."""
    if importlib.util.find_spec("compressed_tensors") is None:
        return
    try:
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
    except Exception:
        return
    method = CompressedTensorsHfQuantizer.__dict__.get("_process_model_before_weight_loading")
    if method is None or getattr(method, "_unsloth_kv_cache_in_training", False):
        return

    @functools.wraps(method)
    def _process_model_before_weight_loading(self, *args, **kwargs):
        # Here, because importing compressed_tensors with Unsloth would slow down every start.
        try:
            from compressed_tensors.modeling import kvcache
            hook = kvcache._kv_cache_attention_hook
            if not getattr(hook, "_unsloth_skips_training", False):
                kvcache._kv_cache_attention_hook = _ct_kv_cache_hook_outside_training(hook)
        except (ImportError, AttributeError):
            pass  # a version without these hooks
        return method(self, *args, **kwargs)

    _process_model_before_weight_loading._unsloth_kv_cache_in_training = True
    CompressedTensorsHfQuantizer._process_model_before_weight_loading = (
        _process_model_before_weight_loading
    )


def _ct_wrapper_module_names(model):
    """Modules that only hold a `linear` child (Gemma 4's clipped vision and audio layers). A target like
    `self_attn.q_proj$` also matches them, and compressed-tensors before 0.21 refuses a module that is no Linear."""
    import torch
    return [
        name
        for name, module in model.named_modules()
        if name
        and not isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
        and isinstance(module._modules.get("linear"), torch.nn.Linear)
    ]


def _ct_formats_in_file(names, checkpoint_files):
    """{layer name: format its weights are stored in}, from the safetensors headers. Layers of any other format, and
    names the file does not hold or holds twice, are left out."""
    from safetensors import safe_open

    stems = {}
    for path in checkpoint_files or ():
        if not str(path).endswith(".safetensors"):
            return {}
        with safe_open(str(path), framework = "pt") as file:
            for key in file.keys():
                stem, _, part = key.rpartition(".")
                if part in ("weight_packed", "weight_global_scale", "weight_scale"):
                    stems.setdefault(stem, set()).add(part)
                elif part == "weight" and file.get_slice(key).get_dtype() == "F8_E4M3":
                    stems.setdefault(stem, set()).add("fp8")
    formats = {}
    for name in names:
        # A text-only class drops a prefix the file has.
        tail = name.removeprefix("model.")
        stem = [name] if name in stems else [s for s in stems if s.endswith("." + tail)]
        parts = stems[stem[0]] if len(stem) == 1 else ()
        if "weight_packed" in parts and "weight_global_scale" in parts:
            formats[name] = "nvfp4-pack-quantized"
        elif "fp8" in parts and "weight_scale" in parts:
            formats[name] = "float-quantized"
    return formats


def _ct_layers_in_another_group(model, config, checkpoint_files):
    """{group: (layer names, targets)} for the layers that match several config groups and that compressed-tensors gives
    another format than the file. Between two patterns it takes the one that sorts first as text, so the FP8 MLPs of
    the Gemma 4 E2B, E4B and 31B NVFP4 checkpoints were set up as NVFP4. Every other layer keeps the library's group."""
    import torch

    groups = config.config_groups
    if len(groups) < 2 or not checkpoint_files:
        return {}
    try:
        from compressed_tensors.utils.match import is_match, match_targets
    except ImportError:  # before 0.11
        return {}

    def format_of(group):
        value = getattr(groups[group], "format", None) or config.format
        return str(getattr(value, "value", value))

    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
    ]
    group_of = {target: group for group, s in groups.items() for target in s.targets}
    shared = {}
    for name, module in layers:
        matches = [group for group, s in groups.items() if is_match(name, module, s.targets)]
        if len({format_of(group) for group in matches}) > 1:
            shared[name] = (matches, group_of[match_targets(name, module, group_of)[0]])
    if not shared:
        return {}
    moved = {}
    for name, stored in _ct_formats_in_file(shared, checkpoint_files).items():
        matches, chosen = shared[name]
        fitting = [group for group in matches if format_of(group) == stored]
        if fitting and chosen not in fitting:
            moved.setdefault(fitting[0], []).append(name)

    def spent(group, names):
        """Targets that match no other layer: kept, they would be reported as unmatched."""
        names = set(names)
        found = {
            target: {name for name, module in layers if is_match(name, module, target)}
            for target in groups[group].targets
        }
        return {target for target, matched in found.items() if matched and matched <= names}

    return {group: (names, spent(group, names)) for group, names in moved.items()}


def _ct_ignored_under_another_name(model, config):
    """Vision layers the config ignores by a name this transformers no longer uses: Gemma 3 FP8 files say
    `vision_tower.vision_model.encoder`, transformers 5.27 `vision_tower.encoder`. Their 16-bit weights would be read
    as FP8 without a scale. Only this rename: a looser match also hits quantized text layers."""
    names = {name for name, _ in model.named_modules()}
    renamed = {
        entry: entry.replace("vision_tower.vision_model.", "vision_tower.", 1)
        for entry in config.ignore or []
        if not entry.startswith("re:") and entry not in names
    }
    return [new for old, new in renamed.items() if new != old and new in names]


def _ct_heads_differ_per_layer(model):
    """Gemma 4: transformers 5 has no single head count or head size for the model and raises on reading it."""
    config = getattr(model, "config", None)
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    for name in ("num_attention_heads", "num_key_value_heads", "head_dim"):
        try:
            getattr(config, name, None)
        except RuntimeError:  # AmbiguousGlobalPerLayerAttributeError
            return True
    return False


def _ct_config_for_unsloth(
    model,
    config,
    checkpoint_files = None,
):
    """The quantization config a compressed-tensors load applies to the modules: no wrapper modules, each layer in
    the group its weights are stored in, and no KV cache scheme where the library cannot set one up."""
    skipped = _ct_wrapper_module_names(model) + _ct_ignored_under_another_name(model, config)
    drop_cache = getattr(
        config, "kv_cache_scheme", None
    ) is not None and _ct_heads_differ_per_layer(model)
    moved = _ct_layers_in_another_group(model, config, checkpoint_files)
    if not skipped and not drop_cache and not moved:
        return config
    config = config.model_copy(deep = True)
    for group, (names, spent) in moved.items():
        scheme = config.config_groups[group]
        scheme.targets = names + [target for target in scheme.targets if target not in spent]
    if skipped:
        config.ignore = list(config.ignore or []) + skipped
    if drop_cache:
        config.kv_cache_scheme = None
        ignored = getattr(model, "_keys_to_ignore_on_load_unexpected", None)
        if ignored is None:
            import transformers

            # transformers 5 joins it with a set, 4.x adds a list.
            ignored = set() if int(transformers.__version__.split(".")[0]) >= 5 else []
        model._keys_to_ignore_on_load_unexpected = type(ignored)(
            [*ignored, r"\.[kv]_(scale|zero_point)$"]
        )
    return config


def _ct_prepare_packed_embeddings(model, buffers):
    """A packed embedding (Gemma 4 E2B / E4B `embed_tokens_per_layer`) has no `weight` until it is decompressed, but
    transformers' weight init reads it when it fills the buffers of the module, here `embed_scale`: hand it an empty
    one marked as loaded. compressed-tensors also turns the buffers into parameters that no checkpoint holds."""
    import torch

    packed = []
    for module, names in buffers.items():
        if "weight" in module._parameters or "weight_packed" not in module._parameters:
            continue
        for name in names:
            value = module._parameters.pop(name, None)
            if value is not None:
                module.register_buffer(name, value.data, persistent = False)
        placeholder = torch.empty(0)
        placeholder._is_hf_initialized = True
        module.__dict__["weight"] = placeholder
        packed.append(module)
    return packed


@contextlib.contextmanager
def _ct_compress_on_every_rank():
    """With a process group open, compressed-tensors >= 0.17 compresses each layer on one rank and broadcasts it. Before the
    weights are read the model is on the meta device and has nothing to send, so every rank prepares all layers itself."""
    try:
        from compressed_tensors.compressors.model_compressors import model_compressor
        shared = model_compressor.is_distributed
    except (ImportError, AttributeError):
        yield
        return
    model_compressor.is_distributed = lambda: False
    try:
        yield
    finally:
        model_compressor.is_distributed = shared


def fix_compressed_tensors_model_setup():
    """Load the compressed-tensors checkpoints (FP8, NVFP4) that _ct_config_for_unsloth describes."""
    if importlib.util.find_spec("compressed_tensors") is None:
        return
    try:
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
    except Exception:
        return
    method = CompressedTensorsHfQuantizer.__dict__.get("_process_model_before_weight_loading")
    if method is None or getattr(method, "_unsloth_model_setup", False):
        return

    @functools.wraps(method)
    def _process_model_before_weight_loading(self, model, *args, **kwargs):
        import compressed_tensors.quantization as ct_quantization
        import torch

        apply = ct_quantization.apply_quantization_config

        def apply_quantization_config(target, config, *a, **k):
            config = _ct_config_for_unsloth(target, config, kwargs.get("checkpoint_files"))
            return apply(target, config, *a, **k)

        buffers = {
            module: list(module._non_persistent_buffers_set)
            for module in model.modules()
            if isinstance(module, torch.nn.Embedding)
        }
        # Transformers imports the function inside this method, so it is replaced only for this load.
        ct_quantization.apply_quantization_config = apply_quantization_config
        try:
            with _ct_compress_on_every_rank():
                result = method(self, model, *args, **kwargs)
        finally:
            ct_quantization.apply_quantization_config = apply
        self._unsloth_packed_embeddings = _ct_prepare_packed_embeddings(model, buffers)
        return result

    after = CompressedTensorsHfQuantizer._process_model_after_weight_loading

    @functools.wraps(after)
    def _process_model_after_weight_loading(self, model, *args, **kwargs):
        for module in self.__dict__.pop("_unsloth_packed_embeddings", ()):
            module.__dict__.pop("weight", None)
        result = after(self, model, *args, **kwargs)
        # Compiled layers cannot trace what the first forward leaves behind. The CPU backend compiles none and must
        # not import the GPU model package.
        if not getattr(sys.modules.get(__package__), "_IS_CPU_BACKEND", False):
            from .models.mxfp4_compressed_linear import _unwrap_offload_after_lazy_decompress
            _unwrap_offload_after_lazy_decompress(model)
        return result

    CompressedTensorsHfQuantizer._process_model_after_weight_loading = (
        _process_model_after_weight_loading
    )
    _process_model_before_weight_loading._unsloth_model_setup = True
    CompressedTensorsHfQuantizer._process_model_before_weight_loading = (
        _process_model_before_weight_loading
    )


def fix_transformers_longcat_lsa_config():
    """Answer AutoConfig's "Unrecognized model" on a LongcatCausalLM config (no model_type,
    auto_map or modeling code) with ``models/longcat_lsa.py``; all other loads are untouched."""
    try:
        from transformers import AutoConfig
        from transformers.configuration_utils import PretrainedConfig
    except Exception:
        return
    current = AutoConfig.__dict__.get("from_pretrained")
    original = getattr(current, "__func__", None)
    if original is None or getattr(original, "_unsloth_longcat_lsa", False):
        return
    try:
        import transformers.models.longcat_flash  # noqa: F401
    except Exception:
        return

    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        try:
            return original(cls, pretrained_model_name_or_path, *args, **kwargs)
        except ValueError as error:
            message = str(error)
            if "Unrecognized model" not in message and "longcat_flash_lsa" not in message:
                raise
            from .models.longcat_lsa import (
                is_longcat_lsa_config_dict,
                load_longcat_lsa_config,
            )

            hub_kwargs = {
                key: kwargs[key]
                for key in (
                    "cache_dir",
                    "force_download",
                    "local_files_only",
                    "token",
                    "revision",
                    "subfolder",
                )
                if key in kwargs
            }
            try:
                config_dict, _ = PretrainedConfig.get_config_dict(
                    pretrained_model_name_or_path, **hub_kwargs
                )
            except Exception:
                raise error
            if not is_longcat_lsa_config_dict(config_dict):
                raise
            return load_longcat_lsa_config(pretrained_model_name_or_path, *args, **kwargs)

    from_pretrained._unsloth_longcat_lsa = True
    from_pretrained.__wrapped__ = original
    AutoConfig.from_pretrained = classmethod(from_pretrained)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            "Unsloth: LongcatCausalLM configs without a model_type load on transformers' longcat_flash."
        )


def _native_model_module(name):
    import importlib

    import unsloth

    if getattr(unsloth, "_IS_CPU_BACKEND", False):
        # The __init__ of unsloth.models needs Triton and puts the GPU trainers into TRL.
        return unsloth._cpu_init._import_without_triton(f"models.{name}")
    return importlib.import_module(f"unsloth.models.{name}")


def fix_transformers_deepseek_v41_native():
    """On AutoConfig's unknown-architecture error for deepseek_v41, register the native implementation and retry."""
    try:
        import importlib.util
        from transformers import AutoConfig
    except Exception:
        return
    try:
        if importlib.util.find_spec("transformers.models.deepseek_v41") is not None:
            return
    except Exception:
        pass
    current = AutoConfig.__dict__.get("from_pretrained")
    original = getattr(current, "__func__", None)
    if original is None or getattr(original, "_unsloth_deepseek_v41", False):
        return

    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        try:
            return original(cls, pretrained_model_name_or_path, *args, **kwargs)
        except (ValueError, KeyError) as error:
            if "deepseek_v41" not in str(error):
                raise
            if _native_model_module("deepseek_v41").register_deepseek_v41() is None:
                raise
            return original(cls, pretrained_model_name_or_path, *args, **kwargs)

    from_pretrained._unsloth_deepseek_v41 = True
    from_pretrained.__wrapped__ = original
    AutoConfig.from_pretrained = classmethod(from_pretrained)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            "Unsloth: deepseek_v41 configs load on Unsloth's native DeepSeek-V4.1 implementation."
        )


def names_nemochonk(model_name):
    """False for every other model, whose load then needs nothing from unsloth.models."""
    name = str(model_name)
    return "nemochonk" in name.lower() or os.path.isfile(os.path.join(name, "params.json"))


def fix_transformers_nemochonk_native():
    try:
        from transformers import AutoConfig, AutoTokenizer
    except Exception:
        return
    hub_names = ("token", "revision", "cache_dir", "local_files_only")
    current = AutoConfig.__dict__.get("from_pretrained")
    original = getattr(current, "__func__", None)
    if original is None or getattr(original, "_unsloth_nemochonk", False):
        return

    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        try:
            return original(cls, pretrained_model_name_or_path, *args, **kwargs)
        except (OSError, ValueError, KeyError) as error:
            if "`nemochonk`" in str(error):
                _native_model_module("nemochonk").register_nemochonk()
                return original(cls, pretrained_model_name_or_path, *args, **kwargs)
            # The release has params.json and no config.json: read its converted copy (an adapter names the release).
            if not names_nemochonk(pretrained_model_name_or_path):
                raise
            path = _native_model_module("nemochonk").resolve_nemochonk(
                pretrained_model_name_or_path, *map(kwargs.get, hub_names)
            )
            if path == pretrained_model_name_or_path:
                raise
            return original(cls, path, *args, **{**kwargs, "revision": None})

    from_pretrained._unsloth_nemochonk = True
    from_pretrained.__wrapped__ = original
    AutoConfig.from_pretrained = classmethod(from_pretrained)

    tokenizer_original = AutoTokenizer.from_pretrained.__func__

    @functools.wraps(tokenizer_original)
    def tokenizer_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        # The release has only tekken.json, which the Auto class cannot read; an adapter without a tokenizer names it.
        if not names_nemochonk(pretrained_model_name_or_path):
            return tokenizer_original(cls, pretrained_model_name_or_path, *args, **kwargs)
        path = _native_model_module("nemochonk").resolve_nemochonk(
            pretrained_model_name_or_path, *map(kwargs.get, hub_names), tokenizer = True
        )
        if path != pretrained_model_name_or_path:
            kwargs["revision"] = None
        return tokenizer_original(cls, path, *args, **kwargs)

    AutoTokenizer.from_pretrained = classmethod(tokenizer_from_pretrained)


# Tekken tokenizer.json conversions such as Devstral and Magistral shipped Llama 3's split, not tekken.json's.
_TEKKEN_WRONG_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _use_tekken_split(tokenizer):
    state = json.loads(tokenizer.pre_tokenizer.__getstate__())
    first = (state.get("pretokenizers") or [{}])[0]
    if (first.get("pattern") or {}).get("Regex") == _TEKKEN_WRONG_SPLIT:
        from tokenizers import Regex, pre_tokenizers
        tokenizer.pre_tokenizer[0] = pre_tokenizers.Split(Regex(_TEKKEN_SPLIT), "isolated")
    return tokenizer


def fix_transformers_mistral_tokenizer_choice():
    """Prefer tokenizer.json when present: MistralCommonBackend has no Jinja chat template and rejects chats ending in
    a reply. Its token ids are kept, also where tokenizer.json has the wrong split."""
    try:
        from transformers.models.auto import tokenization_auto
        from transformers.tokenization_utils_tokenizers import TokenizersBackend
        from transformers.utils import cached_file
    except Exception:
        return
    original = getattr(tokenization_auto, "_use_mistral_format", None)
    if original is None or getattr(original, "_unsloth_prefers_tokenizer_json", False):
        return
    chosen = threading.local()

    @functools.wraps(original)
    def _use_mistral_format(
        pretrained_model_name_or_path,
        mistral_format = None,
        **kwargs,
    ):
        chosen.repo = None
        use = original(pretrained_model_name_or_path, mistral_format = mistral_format, **kwargs)
        if not use or mistral_format is not None:
            return use
        hub_names = ("subfolder", "revision", "token", "cache_dir", "local_files_only")
        hub_kwargs = {name: kwargs[name] for name in hub_names if kwargs.get(name) is not None}

        def find(filename):
            return cached_file(
                pretrained_model_name_or_path,
                filename,
                _raise_exceptions_for_gated_repo = False,
                _raise_exceptions_for_missing_entries = False,
                _raise_exceptions_for_connection_errors = False,
                **hub_kwargs,
            )

        if find("tokenizer.json") is None:
            return True
        config = find("config.json")
        if config is not None:
            model_type = json.loads(Path(config).read_text(encoding = "utf-8")).get("model_type")
            # VoxtralProcessor calls mistral-common's own audio encoder.
            if str(model_type).startswith("voxtral"):
                return True
        chosen.repo = str(pretrained_model_name_or_path)
        return False

    _use_mistral_format._unsloth_prefers_tokenizer_json = True
    tokenization_auto._use_mistral_format = _use_mistral_format

    regex_patch = TokenizersBackend.__dict__.get("_patch_mistral_regex")
    if not isinstance(regex_patch, classmethod):
        return
    regex_patch = regex_patch.__func__

    @functools.wraps(regex_patch)
    def _patch_mistral_regex(cls, tokenizer, pretrained_model_name_or_path, *args, **kwargs):
        repo, chosen.repo = getattr(chosen, "repo", None), None
        if (
            repo is not None
            and repo == str(pretrained_model_name_or_path)
            and kwargs.get("fix_mistral_regex") is None
        ):
            return _use_tekken_split(tokenizer)
        return regex_patch(cls, tokenizer, pretrained_model_name_or_path, *args, **kwargs)

    TokenizersBackend._patch_mistral_regex = classmethod(_patch_mistral_regex)


class _BailingHybridLowRankQuery:
    """`q_b_proj(q_a_layernorm(q_a_proj(x)))` standing in for the attention's `q_proj` call. Not a
    module, so the state dict holds the three checkpoint tensors and no `q_proj`."""

    __slots__ = ("attention",)

    def __init__(self, attention):
        self.attention = attention

    def __call__(self, hidden_states):
        attention = self.attention
        return attention.q_b_proj(attention.q_a_layernorm(attention.q_a_proj(hidden_states)))


def fix_transformers_bailing_hybrid_low_rank_query():
    """transformers' bailing_hybrid (5.20) builds the full-attention query as one `q_proj`, so a Ling
    3.x checkpoint with `q_lora_rank` set (Ling-3.0-tiny, Ling-3.1-flash: `q_a_proj`, `q_a_layernorm`,
    `q_b_proj` on disk) loads those layers with a randomly initialised query (#13948). Build the
    low-rank query the checkpoint and its own modeling code carry; `q_lora_rank = None` (Ling-3.0-flash)
    is untouched. Lazy: called from the loader once the config names bailing_hybrid."""
    try:
        from transformers.models.bailing_hybrid import modeling_bailing_hybrid as module
    except Exception:
        return
    cls = getattr(module, "BailingHybridAttention", None)
    norm = getattr(module, "BailingHybridRMSNorm", None)
    if cls is None or norm is None or getattr(cls.__init__, "_unsloth_low_rank_query", False):
        return
    try:
        if "q_a_proj" in inspect.getsource(cls):
            return
    except Exception:
        return
    import torch

    original = cls.__init__

    @functools.wraps(original)
    def __init__(self, config, *args, **kwargs):
        original(self, config, *args, **kwargs)
        rank = getattr(config, "q_lora_rank", None)
        query = self.__dict__.get("_modules", {}).get("q_proj")
        if not rank or not isinstance(query, torch.nn.Linear):
            return
        del self.q_proj
        self.q_a_proj = torch.nn.Linear(
            config.hidden_size, rank, bias = bool(getattr(config, "use_qkv_bias", False))
        )
        self.q_a_layernorm = norm(rank)  # the checkpoint's own code keeps the default eps
        self.q_b_proj = torch.nn.Linear(rank, query.out_features, bias = False)
        object.__setattr__(self, "q_proj", _BailingHybridLowRankQuery(self))

    __init__._unsloth_low_rank_query = True
    cls.__init__ = __init__


def separate_avx2_compile_cache():
    """CPU only. Inductor's cache key lacks the instruction set, so an AVX2 run reuses 16 wide AVX512 loops and silently
    skips elements. simdlen is in the key, and 256 is what Inductor picks under AVX2 anyway."""
    try:
        import torch
        from torch._inductor import config
        if config.cpp.simdlen is None and torch.backends.cpu.get_cpu_capability() == "AVX2":
            config.cpp.simdlen = 256
            return True
    except Exception:
        pass
    return False
