# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Studio's Windows ROCm run.py puts an xformers stub in sys.modules without installing xformers;
a spawned worker re-runs run.py, so `import unsloth` meets that stub."""

import importlib.machinery
import importlib.metadata
import json
import os
import subprocess
import sys
import textwrap
import types

from unsloth import import_fixes


def test_xformers_stub_without_metadata_is_skipped(monkeypatch):
    stub = types.ModuleType("xformers")
    stub.__spec__ = importlib.machinery.ModuleSpec("xformers", loader = None, is_package = True)
    monkeypatch.setitem(sys.modules, "xformers", stub)

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(import_fixes, "importlib_version", missing)
    assert import_fixes.fix_xformers_performance_issue() is None


def test_studios_stand_in_counts_as_not_installed():
    """`python run.py` on Windows ROCm: every name in the stand-in exists, as a class whose call returns None, so
    attention went to it and training stopped at `out.view`."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = """
        import json, sys
        sys.path.insert(0, "studio/backend")
        from core import _torchao_stub as stub
        stub._is_windows_rocm = lambda: True
        sys.modules.pop("xformers", None)
        stub.install_xformers_windows_rocm_stub()
        import xformers.ops.fmha
        assert xformers.ops.fmha.memory_efficient_attention(1, 2, 3) is None  # looks installed
        import unsloth
        from unsloth.models import _utils
        from unsloth.utils import attention_dispatch
        print("OUT " + json.dumps([_utils.xformers is None, _utils.xformers_attention is None,
            attention_dispatch.HAS_XFORMERS, attention_dispatch.select_attention_backend(use_varlen = True)]))
    """
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])}
    env.pop(
        "UNSLOTH_DISABLE_CPU_FALLBACK", None
    )  # the spoofed GPU of tests/conftest.py is not in the new process
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output = True,
        text = True,
        cwd = root,
        env = env,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("OUT ")]
    assert done.returncode == 0 and lines, done.stdout[-2000:] + done.stderr[-2000:]
    assert json.loads(lines[-1][4:])[:3] == [True, True, False]
    assert json.loads(lines[-1][4:])[3] != "xformers"
    assert (
        "xformers does not load" not in done.stdout
    )  # a message about a broken install would mislead
