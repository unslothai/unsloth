# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A native FSDP2 sharded GGUF load keeps only the weights a `.scale` tensor scales whole: the other packed weights
of the same file load as row chunks whose concatenation is bitwise the full load's. Each rank of a 2-rank mesh
loads in a fresh interpreter on this checkout (bare packages, as the gloo ranks do)."""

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
    repo, scratch = sys.argv[1:3]
    sys.path[:0] = [os.path.join(repo, "tests"), os.path.join(repo, "tests", "_shared")]
    from test_gguf_packed_parallel_gloo import _llama_from_gguf, _stub_packages
    _stub_packages()
    from types import SimpleNamespace
    import torch
    from unsloth.models import fsdp2_load as load, gguf_packed as gp
    assert load.__file__.startswith(repo) and gp.__file__.startswith(repo), (load.__file__, gp.__file__)
    if gp.gguf_packed_supported() is not None:
        print("SKIP")
        sys.exit(0)
    from test_gguf_packed_offload_auto import _write_llama_gguf
    path = os.path.join(scratch, "scaled", "tiny.gguf")
    os.makedirs(os.path.dirname(path))
    _write_llama_gguf(path, scaled = ("attn_q",), scale = 2.0)

    def tensors(model):
        out = {}
        for name, p in model.named_parameters():
            out[name] = (p.detach().clone(), load._preload(p))
        for name, b in model.named_buffers():
            out[name] = (b.detach().clone(), None)
        return out

    full = tensors(_llama_from_gguf(path))
    ranks = []
    for rank in range(2):
        mesh = SimpleNamespace(ndim = 1, size = lambda: 2, mesh = torch.tensor([0, 1]), get_local_rank = lambda r = rank: r)
        with load.fsdp2_sharded_loading(mesh):
            model = _llama_from_gguf(path)
        ranks.append((tensors(model), dict(model.__dict__[load._STATS])))
    chunked, whole = set(), set()
    for name, (t, _) in full.items():
        parts = [r[0][name] for r in ranks]
        infos = [info for _, info in parts]
        if infos[0] is None:
            assert infos[1] is None, name
            for local, _ in parts:
                assert torch.equal(local, t), name
            whole.add(name)
            continue
        assert [i["rows"] for i in infos] == [(0, infos[0]["rows"][1]), (infos[0]["rows"][1], t.shape[0])], (name, infos)
        assert torch.equal(torch.cat([local for local, _ in parts]), t), name
        chunked.add(name)
    q = [n for n in full if ".q_proj." in n]
    k = [n for n in full if ".k_proj." in n and n.endswith("weight_packed")]
    assert q and not any(n in chunked for n in q), sorted(chunked)
    assert k and all(n in chunked for n in k), (k, sorted(chunked))
    for _, stats in ranks:
        print("STATS", {key: stats[key] for key in ("rank", "kept_bytes", "whole_bytes", "loaded_bytes", "sharded_tensors")})
    print("CHUNKED", len(chunked), "WHOLE_PACKED", sorted(n for n in whole if full[n][0].dtype == torch.uint8))
    print("OK")
    """
)


def test_fsdp2_gguf_load_chunks_unscaled_weights_of_a_scaled_file(tmp_path):
    pytest.importorskip("gguf")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_ALLOW_CPU = "1",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_GGUF_KERNELS = "reference",
    )
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, _REPO, str(tmp_path)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    if out.returncode == 0 and out.stdout.rstrip().endswith("SKIP"):
        pytest.skip(reason = "packed GGUF loading needs a newer transformers")
    assert out.returncode == 0 and out.stdout.rstrip().endswith("OK"), (
        out.stdout[-2000:] + out.stderr[-4000:]
    )
    print(out.stdout[-1500:])
