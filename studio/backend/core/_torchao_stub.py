# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stubs torchao and xformers on Windows ROCm (no RCCL); install before importing transformers or diffusers."""

from __future__ import annotations

import os
import re
import sys
import types
import importlib.abc
import importlib.metadata
import importlib.machinery
import importlib.util
from typing import Optional

_STUB_SENTINEL = object()


# peft's isinstance() against a stub must not raise.
class _StubTypeMeta(type):
    def __instancecheck__(cls, instance):
        return False

    def __subclasscheck__(cls, subclass):
        return False

    def __getattr__(cls, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        child = _StubTypeMeta(attr, (), {})
        setattr(cls, attr, child)
        return child

    def __call__(cls, *args, **kwargs):
        return None


def _make_stub_type(name):
    return _StubTypeMeta(name, (), {})


# Below every version minimum; transformers 5 parses this when there is no dist-info.
STUB_VERSION = "0.0.0"


def _make_mod_stub(mod_name):
    m = types.ModuleType(mod_name)
    m.__path__ = []
    m.__package__ = mod_name
    m.__version__ = STUB_VERSION
    m._unsloth_stub = _STUB_SENTINEL
    m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader = None, is_package = True)

    def _ga(
        attr,
        _m = m,
        _n = mod_name,
    ):
        if attr.startswith("__"):
            raise AttributeError(attr)
        child = _make_stub_type(f"{_n}.{attr}")
        setattr(_m, attr, child)
        return child

    m.__getattr__ = _ga
    return m


class _StubSubpackageLoader(importlib.abc.Loader):
    def __init__(self, mod_name):
        self._mod_name = mod_name

    def create_module(self, spec):
        return _make_mod_stub(self._mod_name)

    def exec_module(self, module):
        pass


class _StubSubpackageFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname,
        path,
        target = None,
    ):
        if "." not in fullname:
            return None
        parent = sys.modules.get(fullname.rsplit(".", 1)[0])
        if parent is None:
            return None
        if getattr(parent, "_unsloth_stub", None) is not _STUB_SENTINEL:
            return None
        return importlib.machinery.ModuleSpec(
            fullname, _StubSubpackageLoader(fullname), is_package = True
        )


def _module_is_rocm(mod) -> bool:
    return bool(
        getattr(getattr(mod, "version", None), "hip", None)
        or "rocm" in getattr(mod, "__version__", "").lower()
    )


# CUDA builds have ``hip: Optional[str] = None``.
_HIP_LINE_RE = re.compile(r"^hip\s*(?::[^=]*)?=\s*(.+?)\s*$", re.MULTILINE)


def _version_is_rocm_tagged() -> Optional[bool]:
    try:
        from importlib.metadata import version
        return "rocm" in version("torch").lower()
    except Exception:  # noqa: BLE001 -- no dist-info / unreadable METADATA
        return None


def _hip_field_is_set() -> Optional[bool]:
    try:
        spec = importlib.util.find_spec("torch")
        origin = getattr(spec, "origin", None) if spec is not None else None
        if not origin:
            return None
        with open(
            os.path.join(os.path.dirname(origin), "version.py"),
            encoding = "utf-8",
            errors = "replace",
        ) as handle:
            found = _HIP_LINE_RE.search(handle.read())
        if found is None:
            return None
        return found.group(1).strip().strip("\"'") not in ("None", "")
    except Exception:  # noqa: BLE001 -- an unreadable tree is not a verdict
        return None


def _installed_torch_is_rocm() -> Optional[bool]:
    """Reads disk, not torch: an early torch import sizes OpenMP/BLAS pools."""
    tagged = _version_is_rocm_tagged()
    if tagged:
        return True
    hip = _hip_field_is_set()
    if hip:
        return True
    return False if (tagged is False and hip is False) else None


def torch_is_rocm() -> bool:
    mod = sys.modules.get("torch")
    if mod is not None:
        return _module_is_rocm(mod)
    verdict = _installed_torch_is_rocm()
    if verdict is not None:
        return verdict
    try:
        import torch
    except Exception:
        return False
    return _module_is_rocm(torch)


def _is_windows_rocm() -> bool:
    return sys.platform == "win32" and torch_is_rocm()


def _ensure_finder() -> None:
    if not any(isinstance(f, _StubSubpackageFinder) for f in sys.meta_path):
        sys.meta_path.append(_StubSubpackageFinder())


def is_stubbed(package: str) -> bool:
    """Stub imports succeed, so check this before using the package."""
    return getattr(sys.modules.get(package), "_unsloth_stub", None) is _STUB_SENTINEL


def install_torchao_windows_rocm_stub() -> None:
    """Run before importing transformers or unsloth_zoo on Windows ROCm."""
    if _is_windows_rocm():
        _ensure_finder()
        for _tao_name in (
            "torchao",
            "torchao.quantization",
            "torchao.dtypes",
            "torchao.float8",
            "torchao.utils",
        ):
            if _tao_name not in sys.modules:
                sys.modules[_tao_name] = _make_mod_stub(_tao_name)


_FQN_TO_CONFIG_SINCE = (0, 15)


def _alias_fqn_to_config_now() -> None:
    if is_stubbed("torchao"):
        return
    try:
        version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return
    nums = re.findall(r"\d+", version.split("+", 1)[0])[:2]
    if len(nums) < 2 or (int(nums[0]), int(nums[1])) >= _FQN_TO_CONFIG_SINCE:
        return
    try:
        import torchao.quantization as quantization
    except Exception:  # noqa: BLE001 -- an unimportable torchao fails later with its own error
        return
    if not hasattr(quantization, "FqnToConfig") and hasattr(quantization, "ModuleFqnToConfig"):
        quantization.FqnToConfig = quantization.ModuleFqnToConfig


class _FqnAliasBeforeDiffusers(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname == "diffusers":
            try:
                _alias_fqn_to_config_now()
            except Exception:  # noqa: BLE001 -- must never break the diffusers import it precedes
                pass
        return None


def alias_torchao_fqn_to_config() -> None:
    """diffusers 0.41 needs FqnToConfig, which torchao < 0.15 lacks."""
    if "diffusers" in sys.modules or "torchao.quantization" in sys.modules:
        _alias_fqn_to_config_now()
    elif not any(isinstance(f, _FqnAliasBeforeDiffusers) for f in sys.meta_path):
        sys.meta_path.insert(0, _FqnAliasBeforeDiffusers())


def _load_torchao_nodist():
    """Load unsloth/_torchao_nodist.py by path, as importing unsloth would start its GPU stack. May return None."""
    try:
        spec = importlib.util.find_spec("unsloth")
        locations = list(spec.submodule_search_locations or ()) if spec else []
        path = os.path.join(locations[0], "_torchao_nodist.py") if locations else None
        if not path or not os.path.isfile(path):
            return None
        module_spec = importlib.util.spec_from_file_location("_studio_torchao_nodist", path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module
    except Exception:
        return None


_TORCHAO_EXPORT_MIN = "0.15.0"


def _torchao_below(version: str, floor: str) -> bool:
    try:
        from packaging.version import Version
        return Version(version) < Version(floor)
    except Exception:  # noqa: BLE001 -- packaging missing or an unparseable version
        have = re.match(r"(\d+)\.(\d+)", version or "")
        need = re.match(r"(\d+)\.(\d+)", floor or "")
        return bool(have and need) and (int(have[1]), int(have[2])) < (int(need[1]), int(need[2]))


def _transformers_torchao_min() -> Optional[str]:
    try:
        spec = importlib.util.find_spec("transformers")
        locations = list(spec.submodule_search_locations or ()) if spec else []
        if not locations:
            return None
        with open(os.path.join(locations[0], "utils", "import_utils.py"), encoding = "utf-8") as f:
            found = re.search(r"^TORCHAO_MIN_VERSION\s*=\s*[\"']([^\"']+)[\"']", f.read(), re.M)
        return found[1] if found else None
    except Exception:  # noqa: BLE001 -- unreadable: do not guess a floor
        return None


def torchao_too_old_for_export() -> Optional[str]:
    try:
        version = importlib.metadata.version("torchao")
    except Exception:  # noqa: BLE001 -- absent or unreadable: nothing to name
        return None
    floor = _transformers_torchao_min()
    if not version or not floor:
        return None
    return version if _torchao_below(version, floor) else None


def torchao_export_loadable() -> bool:
    """False if torchao is too old for export; Windows ROCm also needs unsloth's shim. Imports neither."""
    if not _is_windows_rocm():
        return torchao_too_old_for_export() is None
    try:
        if importlib.machinery.PathFinder.find_spec("torchao") is None:
            return False
        version = importlib.metadata.version("torchao")
        if not re.match(r"\d+\.\d+", version or "") or _torchao_below(version, _TORCHAO_EXPORT_MIN):
            return False
        spec = importlib.util.find_spec("unsloth")
        locations = list(spec.submodule_search_locations or ()) if spec else []
        return bool(locations) and os.path.isfile(os.path.join(locations[0], "_torchao_nodist.py"))
    except Exception:
        return False


_STUB_CONSUMERS = ("transformers", "peft", "diffusers", "accelerate", "unsloth", "unsloth_zoo")


def install_torchao_windows_rocm_real_or_stub() -> bool:
    """Load real torchao on Windows ROCm if its no-distributed shim works; return True if loaded."""
    if not _is_windows_rocm():
        return False
    # A spawn child's __mp_main__ may have stubbed torchao first.
    if is_stubbed("torchao") and not any(m in sys.modules for m in _STUB_CONSUMERS):
        for name in [n for n in sys.modules if n == "torchao" or n.startswith("torchao.")]:
            if getattr(sys.modules[name], "_unsloth_stub", None) is _STUB_SENTINEL:
                del sys.modules[name]
    if "torchao" not in sys.modules and torchao_export_loadable():
        module = _load_torchao_nodist()
        try:
            if module is not None and module.fix_torchao_without_torch_distributed():
                return True
        except Exception:
            pass
    install_torchao_windows_rocm_stub()
    return not is_stubbed("torchao") and "torchao" in sys.modules


def install_xformers_windows_rocm_stub() -> None:
    """Must precede diffusers: import xformers.ops dies in torch.distributed on ROCm."""
    if _is_windows_rocm():
        _ensure_finder()
        for _xf_name in ("xformers", "xformers.ops"):
            if _xf_name not in sys.modules:
                sys.modules[_xf_name] = _make_mod_stub(_xf_name)


_XFORMERS_NEEDS_MSLK = (
    "xformers needs mslk, which is not installed. Run `unsloth install-kernels xformers`"
)
_xformers_hidden_reason: Optional[str] = None


def xformers_hidden_reason() -> Optional[str]:
    return _xformers_hidden_reason


def _mslk_missing() -> bool:
    if "mslk" in sys.modules:
        return sys.modules["mslk"] is None
    return importlib.util.find_spec("mslk") is None


def hide_xformers_built_for_another_torch() -> None:
    global _xformers_hidden_reason
    if "xformers" in sys.modules:
        return
    try:
        if importlib.util.find_spec("xformers") is None:
            return
        from utils.wheel_utils import xformers_requires_mslk, xformers_torch_requirement_unmet

        mismatch = xformers_torch_requirement_unmet()
        if mismatch is None and not (xformers_requires_mslk() and _mslk_missing()):
            return
    except Exception:  # noqa: BLE001 -- a check that cannot answer leaves xformers alone
        return
    sys.modules["xformers"] = None
    found = sys.modules.get("diffusers.utils.import_utils")
    if getattr(found, "_xformers_available", False):
        found._xformers_available = False
    if mismatch is None:
        _xformers_hidden_reason = _XFORMERS_NEEDS_MSLK
        return
    xformers_version, requirement, torch_version = mismatch
    print(
        f"Unsloth: xformers {xformers_version} requires torch{requirement} but torch "
        f"{torch_version} is installed, so it cannot be imported. Using PyTorch attention "
        "instead.",
        file = sys.stderr,
        flush = True,
    )
