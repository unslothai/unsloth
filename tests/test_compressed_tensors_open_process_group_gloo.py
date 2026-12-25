# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An NVFP4 / FP8 checkpoint loads when a process group is already open, as it is under FSDP2: compressed-tensors >= 0.17
then compresses each layer on one rank and broadcasts it, which stops on a model that is still on the meta device."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("compressed_tensors")
pytest.importorskip("transformers")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _rendezvous_port import free_port  # noqa: E402

WORKER = r"""
import hashlib, importlib.util, json, os, sys, time
sys.path.insert(0, sys.argv[1])
# conftest's device spoof, which a subprocess does not get by itself.
spec = importlib.util.spec_from_file_location("_ct_conftest", os.path.join(sys.argv[1], "conftest.py"))
spec.loader.exec_module(importlib.util.module_from_spec(spec))
import torch
if "RANK" in os.environ:
    torch.distributed.init_process_group("gloo")
from transformers import AutoModelForCausalLM
from unsloth.import_fixes import fix_compressed_tensors_model_setup
from unsloth.models.loader_utils import _decompress_compressed_tensors_model
fix_compressed_tensors_model_setup()
model = AutoModelForCausalLM.from_pretrained(sys.argv[2], dtype = torch.bfloat16)
def digest():
    out = {}
    for name, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        out[name] = [str(tensor.dtype), hashlib.sha256(data).hexdigest()]
    return out
report = {"packed": digest()}
start = time.perf_counter()
report["decompressed"] = _decompress_compressed_tensors_model(model)
report["seconds"] = time.perf_counter() - start
report["full"] = digest()
json.dump(report, open(sys.argv[3] + os.environ.get("RANK", "one"), "w"))
"""


@pytest.fixture(scope = "module")
def checkpoint(tmp_path_factory):
    import _nvfp4_fixtures as fx

    folder = str(tmp_path_factory.mktemp("ct_open_group"))
    kinds = fx.build(folder, "qwen3")
    assert set(kinds.values()) == {"nvfp4", "fp8"}, kinds
    return folder


def _load(tmp_path, checkpoint, world):
    script, out = tmp_path / "worker.py", str(tmp_path / "report_")
    script.write_text(WORKER, encoding = "utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2")
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(HERE), env.get("PYTHONPATH", "")])
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(name, None)
    ranks, port = ["one"], str(free_port())
    if world > 1:
        ranks = [str(rank) for rank in range(world)]
    procs = []
    for rank in ranks:
        own = dict(env)
        if world > 1:
            own.update(RANK = rank, LOCAL_RANK = rank, WORLD_SIZE = str(world))
            own.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = port)
        log = open(tmp_path / f"log_{rank}", "w+", encoding = "utf-8")
        command = [sys.executable, str(script), HERE, checkpoint, out]
        procs.append((subprocess.Popen(command, env = own, stdout = log, stderr = log), log))
    try:
        codes = [proc.wait(timeout = 300) for proc, _ in procs]
    finally:
        for proc, _ in procs:
            proc.kill()
    logs = []
    for _, log in procs:
        log.seek(0)
        logs.append(log.read()[-3000:])
        log.close()
    assert not any(codes), "\n".join(logs)
    return [json.load(open(out + rank, encoding = "utf-8")) for rank in ranks]


def test_every_rank_holds_the_tensors_one_process_loads(tmp_path, checkpoint):
    (alone,) = _load(tmp_path, checkpoint, 1)
    dtypes = {dtype for dtype, _ in alone["packed"].values()}
    assert {"torch.uint8", "torch.float8_e4m3fn"} <= dtypes, dtypes
    assert alone["decompressed"] is True
    for rank, report in enumerate(_load(tmp_path, checkpoint, 2)):
        assert report["packed"] == alone["packed"], rank
        assert report["decompressed"] is True, rank
        assert report["full"] == alone["full"], rank
