"""Check the real installed platform bundle on the host without creating a graph, ACL context or tensor on NPU."""

import ctypes
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

target = Path(sys.argv[1]).resolve()
report = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(target))
import torch
import torch_npu
from transformers import Qwen3Config, Qwen3ForCausalLM
import unsloth_pto_backend as package
import unsloth_pto_tokens as tokens

entry = package.native_directory()
assert Path(package.__file__).resolve().is_relative_to(target)
assert Path(tokens.__file__).resolve().is_relative_to(target)
assert not torch.npu.is_initialized()
modules = ["grpo_decoder_graph", "grpo_decoder_runtime", "streaming_backend", "quantization"]
files = {}
for module in modules:
    m = importlib.import_module("unsloth_pto_backend." + module)
    files[module] = m.__file__
    assert Path(m.__file__).resolve().is_relative_to(target)
ctor = importlib.import_module("unsloth_pto_backend.streaming_backend").Runtime.__module__
import unsloth_pto_backend.grpo_decoder_runtime as rt

manifest = json.loads((entry / "libraries.json").read_text())
vendor = package.load_vendor_runtime()
assert vendor.rtDevBinaryRegister
handles = []
loaded = {}
for index, (rel, row) in enumerate(manifest.items()):
    path = entry / rel
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert (
        digest
        == row["sha256"]
        == json.loads((entry / row["manifest"]).read_text())["artifact_sha256"]
    )
    if path.name.startswith("_"):
        so = rt.load(path.stem, path)
        assert Path(so.__file__).resolve() == path
        handle = so
        interfaces = [key for key in dir(so) if not key.startswith("_")]
        kind = "CPython extension"
    else:
        handle = ctypes.CDLL(str(path), mode = os.RTLD_NOW | os.RTLD_LOCAL)
        interfaces = []
        kind = "RTLD_NOW"
    handles.append(handle)
    dynamic = subprocess.check_output(["readelf", "-d", str(path)], text = True)
    loaded[rel] = dict(
        kind = kind,
        sha256 = digest,
        interfaces = interfaces,
        linkage = [
            line.split(")")[-1].strip()
            for line in dynamic.splitlines()
            if any(s in line for s in ("(RPATH)", "(RUNPATH)", "(NEEDED)"))
        ],
    )
native = rt.load("_decoder_operator_runtime", entry / "operators-v1/source/native_operators.py")
assert Path(native.__file__).resolve().is_relative_to(target)
assert native.ROOT == entry / "operators-v1"
assert Path(native._methods.__file__).resolve() == entry / "operators-v1/source/module_install.py"
# These real constructors perform only dlopen/dlsym and create a host capsule.
from types import SimpleNamespace
from unsloth_pto_backend.native_ticket_queue import Queue

operators = native.Runtime("v17", host_build = "native-v3", queue_build = "queue-v1")
queue = Queue(SimpleNamespace(stage = entry), [], max_tickets = 16)
from unsloth_pto_backend.attention_routes import select_route
from collections import Counter

routes = Counter(select_route(b, 16, 8, s, 128) for b in (1, 2, 4) for s in range(1, 8193))
assert routes == {"general": 24576}
# Valid real CPU API controls; no vendor device operation.
torch.manual_seed(111)
config = Qwen3Config(
    vocab_size = 96,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 8,
    pad_token_id = 0,
    eos_token_id = 95,
)
model = Qwen3ForCausalLM(config).eval()
ids = torch.tensor([[1, 5, 8]])
kwargs = dict(
    max_new_tokens = 2,
    do_sample = False,
    attention_mask = torch.ones_like(ids),
    pad_token_id = 0,
    eos_token_id = 95,
)
plain = model.generate(ids, **kwargs)
actual = tokens.generate_tokens(model, ids, **kwargs)
assert torch.equal(actual, plain)
try:
    with package.decoder(model):
        raise AssertionError("wrong geometry admitted")
except ValueError as e:
    assert "geometry" in str(e)
runtime_maps = {
    line.split(maxsplit = 5)[-1].strip()
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "/" in line
}
for f in loaded:
    assert str(entry / f) in runtime_maps, f
vendor_aliases = [
    m
    for m in runtime_maps
    if "/entry-graph17-v1/" in m or "/cache/rebuilt-v79" in m or "/release-validation/v22/" in m
]
assert not vendor_aliases, vendor_aliases
assert not torch.npu.is_initialized()
report.write_text(
    json.dumps(
        dict(
            profile_runtime = ctor,
            wheel_library_count = len(loaded),
            loaded = loaded,
            module_files = files,
            entry = str(entry),
            static_geometry_routes = dict(routes),
            module_install_sha256 = hashlib.sha256(
                Path(native._methods.__file__).read_bytes()
            ).hexdigest(),
            companion_version = importlib.metadata.version("unsloth-pto-decoder-local"),
            frontend_version = importlib.metadata.version("unsloth-pto-tokens"),
            host_operator_capsule = type(operators.cap).__name__,
            host_attention_queue_capsule = type(queue.cap).__name__,
            private_core_shared_objects_in_maps = sum(str(entry / x) in runtime_maps for x in loaded),
            historical_private_maps = vendor_aliases,
            external_sdk_maps = sorted(
                m
                for m in runtime_maps
                if any(
                    x in m
                    for x in (
                        "libascendcl.so",
                        "libtorch_npu.so",
                        "libtorch_cpu.so",
                        "libruntime.so",
                    )
                )
            ),
            torch_npu_context_initialized = False,
            release = "host-loader-only",
            native_token_ids = actual.tolist(),
            numpy = importlib.metadata.version("numpy"),
        ),
        indent = 2,
    )
    + "\n"
)
print(
    "loaded",
    len(loaded),
    "installer-relative libraries; CPU native ids",
    actual.tolist(),
    "NPU initialized",
    torch.npu.is_initialized(),
)
