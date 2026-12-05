# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoraConfig(use_dora = True) on a packed GGUF model that native FSDP2 loaded as per-rank chunks
(fsdp2_load._load_gguf_chunks) refuses with fsdp2_load's DoRA message, not PEFT's raw shape mismatch.

An UnslothGGUFLinear's `weight` is a property that decodes this rank's rows of weight_packed into a fresh
tensor, so the guard must read the chunk marker on the module's own parameters, and the chunked GGUF loader
must install the guard like the other sharded loaders do. Each case runs in a fresh interpreter on this
checkout's unsloth/models (bare packages, as the gloo ranks do), with PEFT's DoraLinearLayer unpatched."""

import os
import subprocess
import sys
import textwrap

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

_SCRIPT = textwrap.dedent(
    """
    import os, sys
    repo, case, scratch = sys.argv[1:4]
    sys.path[:0] = [os.path.join(repo, "tests"), os.path.join(repo, "tests", "_shared")]
    from test_gguf_packed_parallel_gloo import _llama_from_gguf, _stub_packages
    _stub_packages()
    from types import SimpleNamespace
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import dora
    from unsloth.models import fsdp2_load as load, gguf_packed as gp
    assert load.__file__.startswith(repo) and gp.__file__.startswith(repo), (load.__file__, gp.__file__)
    assert not getattr(dora.DoraLinearLayer.update_layer, "_unsloth_fsdp2_load_guard", False)

    def refused(model, targets):
        try:
            get_peft_model(model, LoraConfig(r = 2, use_dora = True, target_modules = targets))
        except ValueError as exc:
            assert "use_dora = True" in str(exc), exc
            return True
        return False

    if case == "guard":
        q8_0 = gp._ref.GGML_TYPE_IDS["Q8_0"]
        cols, rows_out = 32, 8
        row_bytes = gp._ref.row_bytes(q8_0, cols)

        def model(chunk):
            rows = rows_out // 2 if chunk else rows_out
            linear = gp.UnslothGGUFLinear.from_packed(
                torch.zeros(rows_out, row_bytes, dtype = torch.uint8), q8_0, in_features = cols, out_features = rows_out
            )
            packed = torch.nn.Parameter(torch.zeros(rows, row_bytes, dtype = torch.uint8), requires_grad = False)
            if chunk:
                info = {"shape": (rows_out, row_bytes), "ranks": [0, 1], "world": 2, "rank": 0, "rows": (0, rows), "packed": False}
                setattr(packed, load._PRELOAD, info)
            linear._parameters["weight_packed"] = packed
            return torch.nn.Sequential(linear)

        load._guard_dora_init()
        assert refused(model(chunk = True), ["0"])
        assert not refused(model(chunk = False), ["0"])  # a whole GGUF linear still takes DoRA
    elif gp.gguf_packed_supported() is not None:
        print("SKIP")
        sys.exit(0)
    else:
        from test_gguf_packed_lora import _write_llama_gguf
        path = os.path.join(scratch, "tiny.gguf")
        _write_llama_gguf(path)
        mesh = SimpleNamespace(ndim = 1, size = lambda: 2, mesh = torch.tensor([0, 1]), get_local_rank = lambda: 0)
        with load.fsdp2_sharded_loading(mesh):
            model = _llama_from_gguf(path)
        assert load._preload(model.model.layers[0].self_attn.q_proj.weight_packed) is not None
        assert refused(model, ["q_proj"])
    print("OK")
    """
)


def _run(case, tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("gguf")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_ALLOW_CPU = "1",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_GGUF_KERNELS = "reference",
    )
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, _REPO, case, str(tmp_path)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    if out.returncode == 0 and out.stdout.rstrip().endswith("SKIP"):
        pytest.skip("packed GGUF loading needs a newer transformers")
    assert out.returncode == 0 and out.stdout.rstrip().endswith("OK"), (
        out.stdout[-2000:] + out.stderr[-4000:]
    )


def test_guard_refuses_a_gguf_linear_whose_packed_blocks_are_a_chunk(tmp_path):
    _run("guard", tmp_path)


def test_chunked_gguf_load_refuses_dora_with_the_sharded_load_message(tmp_path):
    _run("load", tmp_path)
