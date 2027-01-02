# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Every tensor of our checkpoints has a place. The Hub part needs the network but no weights: UNSLOTH_TEST_HUB_HEADERS=1."""

import collections
import json
import os
import re
import shutil
import struct
import sys

import pytest
import torch

import unsloth  # noqa: F401

transformers = pytest.importorskip("transformers")
pytest.importorskip("compressed_tensors")

REPOS = [
    "gemma-4-E2B-it-NVFP4",
    "gemma-4-E4B-it-NVFP4",
    "gemma-4-12b-it-NVFP4",
    "gemma-4-26B-A4B-it-NVFP4",
    "gemma-4-31B-it-NVFP4",
    "Qwen3.6-27B-NVFP4",
    "Qwen3.6-35B-A3B-NVFP4",
    "Qwen3.8-27B-NVFP4",
    "Qwen3.8-27B-FP8",
    "Qwen3.8-Flash-Next-FP8",
    "Qwen4-35B-A3B-FP8",
    "GLM-4.7-Flash-NVFP4",
    "gemma-3-4b-it-FP8-Dynamic",
]


def _headers_only(repo, folder):
    import requests
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    for sibling in HfApi().model_info(repo).siblings:
        name = sibling.rfilename
        if "/" in name:
            continue
        if name.endswith(".safetensors"):

            def read(start, stop):
                headers = {**build_hf_headers(), "Range": f"bytes={start}-{stop}"}
                reply = requests.get(hf_hub_url(repo, name), headers = headers, timeout = 120)
                assert reply.status_code == 206, (name, reply.status_code)
                return reply.content

            size = struct.unpack("<Q", read(0, 7))[0]
            header = read(8, 7 + size)
            ends = [
                v["data_offsets"][1] for k, v in json.loads(header).items() if k != "__metadata__"
            ]
            with open(folder / name, "wb") as file:
                file.write(struct.pack("<Q", size) + header)
                file.truncate(8 + size + max(ends, default = 0))
        elif name.endswith(".json") and not name.startswith("tokenizer"):
            shutil.copy(hf_hub_download(repo, name), folder / name)
    return folder


@pytest.fixture
def shapes_only(monkeypatch):
    """The expert fill, which reads the values, only compares shapes here."""
    from unsloth.models import packed_expert_loader as loader

    filled = []

    def fill(item, *where):
        module, entries = item["module"], item["entries"]
        code = "weight_packed" if item["fmt"] == "nvfp4" else "weight"
        for stack, projections in item["order"].items():
            codes = module._parameters.pop(f"{loader._PLACEHOLDER}{stack}_codes")
            scales = module._parameters.pop(f"{loader._PLACEHOLDER}{stack}_scales")
            module._parameters.pop(f"{loader._PLACEHOLDER}{stack}_global", None)
            experts, rows, columns = codes.shape
            for expert in range(experts):
                for projection in projections:
                    want = (rows // len(projections), columns)
                    assert entries[(expert, projection, code)][1] == want
                    want = (rows // len(projections), scales.shape[2])
                    assert entries[(expert, projection, "weight_scale")][1] == want
            module.__dict__.pop(stack, None)
            module._parameters[stack] = torch.nn.Parameter(
                torch.empty(1, device = "meta"), requires_grad = False
            )
        filled.append(item["name"])

    monkeypatch.setattr(loader, "_fill", fill)
    monkeypatch.setattr(loader, "_offloads", lambda *a: False)  # "meta" stands for the card
    if not loader.install_packed_expert_loading():
        pytest.skip("this transformers loads no packed experts")
    return filled


def test_the_expert_shapes_of_a_local_checkpoint(tmp_path, shapes_only):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_packed_expert_loader import _write_checkpoint

    _write_checkpoint(str(tmp_path), "nvfp4")
    transformers.AutoModelForCausalLM.from_pretrained(
        str(tmp_path), device_map = {"": "meta"}, dtype = torch.bfloat16
    )
    assert [name.split(".")[2] for name in shapes_only] == ["0", "1"]


@pytest.mark.skipif(
    os.environ.get("UNSLOTH_TEST_HUB_HEADERS") != "1",
    reason = "reads headers from the Hub: set UNSLOTH_TEST_HUB_HEADERS=1",
)
@pytest.mark.parametrize("repo", REPOS)
def test_every_tensor_has_a_place(repo, tmp_path, shapes_only, monkeypatch):
    from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING

    folder = _headers_only(f"unsloth/{repo}", tmp_path)
    try:
        config = transformers.AutoConfig.from_pretrained(folder)
        cls = getattr(transformers, config.architectures[0])
    except (ValueError, AttributeError) as error:
        pytest.skip(f"transformers {transformers.__version__}: {str(error)[:80]}")
    quantizer = AUTO_QUANTIZER_MAPPING["fp8"]
    monkeypatch.setattr(quantizer, "validate_environment", lambda self, *a, **k: None)  # no card
    _, info = cls.from_pretrained(
        folder,
        device_map = {"": "meta"},
        output_loading_info = True,
        ignore_mismatched_sizes = True,
        dtype = torch.bfloat16,
    )
    problems = {}
    for kind, names in info.items():
        names = [n[0] if isinstance(n, tuple) else n for n in names or ()]
        if names:
            layers = collections.Counter(re.sub(r"\.\d+(?=\.|$)", ".N", n) for n in names)
            problems[kind] = dict(layers.most_common(6))
    assert not problems, problems
    if any(word in repo for word in ("26B-A4B", "35B-A3B-NVFP4", "4.7-Flash-NVFP4")):
        assert shapes_only, "the experts went another way"
