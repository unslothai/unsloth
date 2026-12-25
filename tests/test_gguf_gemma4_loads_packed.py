# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A Gemma 4 GGUF opened without gguf_packed used to be unpacked by transformers, which misses its shared key / value
layers, score cap and layer scales: E4B loaded as another model without an error, the other sizes and gpt-oss stopped
with a config error. They load packed now, on the GPU and the CPU path."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("gguf")
from unsloth.models import gguf_packed as gp

if gp.gguf_packed_supported() is not None:
    pytest.skip(
        f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}",
        allow_module_level = True,
    )


def _file(
    folder,
    arch,
    name = "m.gguf",
):
    import gguf

    folder.mkdir(parents = True, exist_ok = True)
    writer = gguf.GGUFWriter(str(folder / name), arch)
    writer.add_uint32(f"{arch}.block_count", 1)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(folder)


# The CPU path replaces modules when it is imported, so it runs in a process of its own.
_CPU = r"""
import json, sys
import unsloth
from unsloth import _cpu_init
assert unsloth.DEVICE_TYPE == "cpu"
_cpu_init._cpu_from_pretrained = lambda *args, unsloth_tiled_mlp = False, **kwargs: kwargs
folder, kwargs = json.loads(sys.argv[1])
try:
    got = {"gguf_packed": _cpu_init._cpu_load(folder, **kwargs).get("gguf_packed")}
except Exception as error:
    got = {"error": [type(error).__name__, str(error)]}
print("PROBE " + json.dumps(got))
"""


def _load_cpu(folder, **kwargs):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DISABLE_CPU_FALLBACK"}
    env.update(UNSLOTH_FORCE_CPU = "1", HF_HUB_OFFLINE = "1", CUDA_VISIBLE_DEVICES = "")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", _CPU, json.dumps([folder, kwargs])],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    line = next((x for x in run.stdout.splitlines() if x.startswith("PROBE ")), None)
    assert line, run.stderr[-3000:]
    got = json.loads(line[len("PROBE ") :])
    if "error" in got:
        kind, text = got["error"]
        raise {"ValueError": ValueError, "NotImplementedError": NotImplementedError}[kind](text)
    return got


@pytest.fixture(params = ["gpu", "cpu"])
def load(request, monkeypatch):
    """The kwargs a loader gets for a call of from_pretrained."""
    if request.param == "cpu":
        if importlib.util.find_spec("unsloth_zoo.cpu") is None:
            pytest.skip("this unsloth_zoo has no CPU backend")
        return _load_cpu
    monkeypatch.setattr(gp, "restore_gguf_rope_freqs", lambda *a, **k: None)
    monkeypatch.setattr(gp, "_remember_gguf_load", lambda *a, **k: None)
    return gp.gguf_packed_config_scope(lambda *args, **kwargs: kwargs)


@pytest.mark.parametrize("arch", ["gemma4", "gpt-oss"])
def test_loads_packed_without_the_flag(tmp_path, load, arch):
    folder = _file(tmp_path, arch)
    assert load(folder, gguf_file = "m.gguf").get("gguf_packed") is True


def test_other_files_are_still_unpacked(tmp_path, load):
    folder = _file(tmp_path, "qwen3")
    assert not load(folder, gguf_file = "m.gguf").get("gguf_packed")


def test_file_in_a_subfolder_and_behind_an_adapter(tmp_path, load):
    base = _file(tmp_path / "base", "gemma4")
    _file(tmp_path / "base" / "Q4", "gemma4", "s.gguf")
    assert load(base, gguf_file = "s.gguf", subfolder = "Q4").get("gguf_packed") is True
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    assert load(str(adapter), gguf_file = "m.gguf", revision = "main").get("gguf_packed") is True


@pytest.mark.parametrize(
    "request_, error",
    [({"gguf_packed": False}, ValueError), ({"full_finetuning": True}, NotImplementedError)],
)
def test_a_request_for_the_unpacked_model_says_why_not(tmp_path, load, request_, error):
    folder = _file(tmp_path, "gemma4")
    with pytest.raises(error, match = "gemma4"):
        load(folder, gguf_file = "m.gguf", **request_)


def test_an_adapter_trained_on_the_unpacked_model_still_loads(tmp_path, load):
    from unsloth._gguf_load import ADAPTER_GGUF_RECORD, recorded_gguf_retry_kwargs

    base = _file(tmp_path / "base", "gemma4")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    record = {"gguf_file": "m.gguf", "gguf_packed": False}
    (adapter / ADAPTER_GGUF_RECORD).write_text(json.dumps(record))
    kwargs = recorded_gguf_retry_kwargs(str(adapter), {})
    assert load(str(adapter), **kwargs).get("gguf_packed") is True
    kwargs = recorded_gguf_retry_kwargs(str(adapter), {"gguf_packed": False})
    with pytest.raises(ValueError, match = "gemma4"):
        load(str(adapter), **kwargs)
