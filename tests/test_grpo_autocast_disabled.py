# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import re
import sys
import textwrap
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RL_REPLACEMENTS = REPO_ROOT / "unsloth" / "models" / "rl_replacements.py"
RL_PY = REPO_ROOT / "unsloth" / "models" / "rl.py"
SRC = RL_REPLACEMENTS.read_text(encoding = "utf-8")


# autocast is a no-op on CPU, so pretend CUDA is present.
class _pretend_cuda:
    def __init__(self, has_bf16):
        self.has_bf16 = has_bf16

    def __enter__(self):
        self._saved = (torch.cuda.is_available, torch.cuda.is_bf16_supported)
        torch.cuda.is_available = lambda *args, **kwargs: True
        torch.cuda.is_bf16_supported = lambda *args, **kwargs: self.has_bf16
        return self

    def __exit__(self, *exc):
        torch.cuda.is_available, torch.cuda.is_bf16_supported = self._saved


def test_bfloat16_autocast_raises_without_hardware_support():
    with _pretend_cuda(has_bf16 = False):
        with pytest.raises(RuntimeError, match = "does not support bfloat16"):
            with torch.amp.autocast(device_type = "cuda", dtype = torch.bfloat16):
                pass


def test_disabling_autocast_skips_that_check():
    with _pretend_cuda(has_bf16 = False):
        with torch.amp.autocast(device_type = "cuda", dtype = torch.bfloat16, enabled = False):
            pass


def _prepare_inputs_snippet() -> str:
    start = SRC.index('"with torch.inference_mode(), "')
    end = SRC.index('",\n', start)
    return ast.literal_eval("(" + SRC[start : end + 1] + ")")


def _autocast_helper_source() -> str:
    parts = [
        ast.get_source_segment(SRC, node)
        for node in ast.parse(SRC).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_unsloth_grpo_autocast")
    ]
    assert parts, "expected the shared autocast helper"
    return "\n\n".join(parts)


def _namespace(env):
    from contextlib import nullcontext

    namespace = {
        "torch": torch,
        "os": type(sys)("os"),
        "nullcontext": nullcontext,
        "self": type("Trainer", (), {})(),
        "seen": [],
        "DEVICE_TYPE_TORCH": "cuda",
    }
    namespace["os"].environ = env
    exec(_autocast_helper_source(), namespace)
    return namespace


def test_the_injected_snippet_is_valid_python():
    ast.parse(_prepare_inputs_snippet() + "\n    pass\n")


@pytest.mark.parametrize(
    "precision,has_bf16,expect_enabled",
    [
        ("no", False, False),
        ("fp16", False, True),
        (None, False, True),
        ("no", True, False),
        ("bf16", True, True),
    ],
)
def test_the_injected_snippet_only_autocasts_when_asked(precision, has_bf16, expect_enabled):
    env = {"UNSLOTH_FORCE_FLOAT32": "0"}
    if precision is not None:
        env["ACCELERATE_MIXED_PRECISION"] = precision

    namespace = _namespace(env)
    with _pretend_cuda(has_bf16 = has_bf16):
        exec(
            _prepare_inputs_snippet() + "\n    seen.append(torch.is_autocast_enabled('cuda'))\n",
            namespace,
        )
    assert namespace["seen"] == [expect_enabled]


def test_the_generated_trainer_imports_the_device_type_it_autocasts_with():
    """getsource skips imports, so rl.py's template must import the name."""
    preamble = "from unsloth_zoo.device_type import DEVICE_TYPE, DEVICE_TYPE_TORCH"
    assert preamble in RL_PY.read_text(encoding = "utf-8"), "rl.py's trainer template must import it"


def test_no_autocast_call_pins_the_device_type_to_cuda():
    calls = re.findall(r"torch\.amp\.autocast\((?:[^()]|\([^()]*\))*\)", SRC)
    pinning = [c for c in calls if re.search(r"device_type\s*=\s*[\"']cuda[\"']", c)]
    assert pinning == [], pinning
    typed = [c for c in calls if "device_type" in c]
    assert typed, "expected the autocast call sites to still choose a device_type"


def test_every_autocast_call_passes_enabled():
    calls = re.findall(r"torch\.amp\.autocast\((?:[^()]|\([^()]*\))*\)", SRC)
    using = [c for c in calls if "self._autocast_dtype" in c]
    assert using, "expected the shared autocast dtype to be used"
    missing = [c for c in using if "_autocast_enabled" not in c]
    assert missing == [], missing


def test_the_flag_is_recorded_beside_the_dtype():
    lines = SRC.splitlines()
    dtype_at = [i for i, l in enumerate(lines) if "self._autocast_dtype = " in l]
    flag_at = [i for i, l in enumerate(lines) if "self._autocast_enabled = " in l]
    assert len(dtype_at) == 3, dtype_at
    for i in dtype_at:
        assert any(0 < j - i <= 8 for j in flag_at), (i, lines[i].strip())


# The packing leak probe (#18335) runs without autocast; bf16 fallback raises on T4/V100.
_UNLATCHED_PROBES = ("_unsloth_grpo_packing_leaks",)
_ENABLED_READ = r"getattr\(self, \"_autocast_enabled\"[^)]*\)"


def _top_level_source(name):
    node = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(SRC, node)


def test_reading_it_tolerates_an_older_trainer():
    src = SRC
    for name in _UNLATCHED_PROBES:
        src = src.replace(_top_level_source(name), "")
    calls = re.findall(_ENABLED_READ, src)
    assert calls, "expected the scoring call sites to read the latched flag"
    for call in calls:
        assert call.endswith("True)"), call


@pytest.mark.parametrize("name", _UNLATCHED_PROBES)
def test_an_unlatched_probe_runs_without_autocast(name):
    calls = re.findall(_ENABLED_READ, _top_level_source(name))
    assert calls, f"{name} no longer reads the latched flag"
    for call in calls:
        assert call.endswith("False)"), call


def test_force_float32_still_autocasts_in_float16():
    """UNSLOTH_FORCE_FLOAT32 models (Gemma3, gpt_oss) keep fp16 autocast despite `no`."""
    for match in re.finditer(r'UNSLOTH_FORCE_FLOAT32", "0"\) == "1":\n(.+?)\n\n', SRC, re.S):
        block = match.group(1)
        if "_autocast_dtype" not in block:
            continue
        assert "self._autocast_enabled = True" in block, block


def test_forced_float32_still_autocasts_in_the_injected_header():
    namespace = _namespace(
        {
            "ACCELERATE_MIXED_PRECISION": "no",
            "UNSLOTH_FORCE_FLOAT32": "1",
        }
    )
    namespace["self"].model = type("Model", (), {})()
    namespace["self"].model._unsloth_forced_float32 = True
    with _pretend_cuda(has_bf16 = False):
        exec(
            _prepare_inputs_snippet()
            + "\n    seen.append(torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else None)\n",
            namespace,
        )
    assert namespace["seen"] == [torch.float16]


def test_chunk_sizing_reads_the_model_dtype_when_autocast_is_off():
    line = next(l for l in SRC.splitlines() if "forward_dtype = (" in l)
    block = SRC[SRC.index(line) : SRC.index(line) + 400]
    assert "_autocast_enabled" in block, block
    assert "lm_head.dtype" in block, block
    assert "dtype_bytes = 16 if forward_dtype in" in block, block


def test_chunk_sizing_by_execution():
    for head_dtype, expected in ((torch.bfloat16, 16), (torch.float32, 32)):
        scope = {
            "torch": torch,
            "self": type(
                "T",
                (),
                {
                    "_autocast_dtype": torch.bfloat16,
                    "_autocast_enabled": False,
                },
            )(),
            "lm_head": torch.zeros(2, 2, dtype = head_dtype),
        }
        line = next(l for l in SRC.splitlines() if "forward_dtype = (" in l)
        start = SRC.index(line)
        end = SRC.index("dtype_bytes = 16 if forward_dtype in", start)
        end = SRC.index("\n", end)
        exec(textwrap.dedent(SRC[start:end]), scope)
        assert scope["dtype_bytes"] == expected, (head_dtype, scope["dtype_bytes"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
