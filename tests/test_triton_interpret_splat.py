# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tests/_shared/triton_interpret_splat.py: a block mask combined with a scalar comparison loads under the Triton
interpreter once the fix is applied, the probe agrees with what the interpreter actually builds, and a second call
is a no-op. TRITON_INTERPRET must be set before triton imports, so the check runs in a subprocess."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("triton")

SHARED = Path(__file__).resolve().parent / "_shared"

CHECK = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, sys.argv[1])
    import numpy as np, torch, triton, triton.language as tl
    import triton.runtime.interpreter as interp
    from triton_interpret_splat import fix_scalar_splat_dtype, splat_keeps_the_result_dtype

    @triton.jit
    def masked_copy(X, Y, N, ROWS):
        n = tl.load(N)
        r = tl.arange(0, 4)
        j = tl.arange(0, 8)
        mask = (r < tl.load(ROWS))[:, None] & (n > 0)
        v = tl.load(X + r[:, None] * 8 + j[None, :], mask = mask, other = 0.0)
        tl.store(Y + r[:, None] * 8 + j[None, :], v)

    seen = []
    _ib = type(interp.interpreter_builder)
    _load = _ib.create_masked_load
    def recording(self, ptrs, mask, *rest):
        seen.append(mask.data.dtype)
        return _load(self, ptrs, mask, *rest)
    _ib.create_masked_load = recording

    def run(n):
        y = torch.full((32,), -1.0)
        masked_copy[(1,)](torch.arange(32, dtype = torch.float32), y, torch.tensor([n]), torch.tensor([3]))
        return y

    probe_before = splat_keeps_the_result_dtype()
    seen.clear()
    try:
        run(1)
        unfixed_ok = True
    except Exception:
        unfixed_ok = False
    # the probe must describe what the interpreter really does: False exactly when the load mask is not bool
    assert probe_before == (seen[-1] == np.dtype(bool)), (probe_before, seen)

    patched = fix_scalar_splat_dtype()
    assert patched == (not probe_before), (patched, probe_before)
    assert splat_keeps_the_result_dtype()
    assert fix_scalar_splat_dtype() is False  # idempotent

    seen.clear()
    y = run(1)
    assert seen[-1] == np.dtype(bool), seen
    expect = torch.cat([torch.arange(24, dtype = torch.float32), torch.zeros(8)])
    assert torch.equal(y, expect), y
    assert torch.equal(run(0), torch.zeros(32))  # the scalar condition still masks every lane
    print("SPLAT_OK", probe_before, unfixed_ok, patched)
    """
)


def test_scalar_condition_in_a_block_mask_loads_under_the_interpreter(tmp_path):
    script = tmp_path / "check.py"
    script.write_text(CHECK, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(SHARED)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "SPLAT_OK" in out.stdout, out.stdout[-2000:]
