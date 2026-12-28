# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Without bitsandbytes: each way a script asks for it runs on Unsloth's stand-in or ends
in one line saying `pip install bitsandbytes`.
"""

import importlib.machinery
import json
import os
import subprocess
import sys

import pytest
from real_accelerator import has_real_cuda

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# The package may be installed where the tests run: Python's own finder does not see it there.
HIDE = """
import importlib.machinery as _m
_find, _dists = _m.PathFinder.find_spec, _m.PathFinder.find_distributions
_m.PathFinder.find_spec = lambda name, path = None, target = None: None if name == "bitsandbytes" and path is None else _find(name, path, target)
_m.PathFinder.find_distributions = lambda *a, **k: (d for d in _dists(*a, **k) if "bitsandbytes" not in str(getattr(d, "_path", "")).lower().rsplit("site-packages", 1)[-1])
"""


pytestmark = pytest.mark.timeout(900)


TINY = """
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
def tiny(**kw):
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)).save_pretrained("tiny")
    return AutoModelForCausalLM.from_pretrained("tiny", quantization_config = BitsAndBytesConfig(**kw), dtype = torch.float32)
ids = (torch.arange(48).view(2, 24) % 64).to("cuda" if torch.cuda.is_available() else "cpu")
"""
LORA = """
import peft
def lora(model):
    torch.manual_seed(1)
    return peft.get_peft_model(model, peft.LoraConfig(r = 8, target_modules = ["q_proj", "v_proj"]))
"""


def run(
    tmp_path,
    body,
    fails = False,
    path = ROOT,
    hide = HIDE,
    **env,
):
    # No conftest switches: one turns off running without a graphics card.
    full = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_", "BNB_"))}
    full.update(
        PYTHONPATH = os.pathsep.join([path, os.environ.get("PYTHONPATH", "")]),
        PYTHONUTF8 = "1",
        HF_HUB_OFFLINE = "1",
        WANDB_DISABLED = "true",
        UNSLOTH_FORCE_GPU_PATH = "1",  # a Mac with MLX has a way of its own
        **env,
    )
    p = subprocess.run(
        [sys.executable, "-c", hide + body], env = full, cwd = tmp_path, capture_output = True,
        text = True, encoding = "utf-8", errors = "replace",
    )  # fmt: skip
    if fails:
        assert p.returncode, p.stdout[-2000:]
        return p.stdout + p.stderr
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


CONFIGS = {
    "nf4": dict(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = True),
    "fp4": dict(load_in_4bit = True, bnb_4bit_quant_type = "fp4"),
    "8bit": dict(load_in_8bit = True),
}


EARLY = {
    "unsloth first": "",
    "transformers and peft first": "import accelerate, peft, transformers, trl\nfrom peft import LoraConfig\n",
    "transformers' own module first": "import transformers.integrations.bitsandbytes\n",
}


@pytest.mark.parametrize("order", EARLY)
@pytest.mark.parametrize("name", CONFIGS)
def test_config_loads_trains_saves(tmp_path, name, order):
    body = f"""{EARLY[order]}import unsloth, json{TINY}{LORA}
model = tiny(**{CONFIGS[name]!r})
kind = type(model.model.layers[0].self_attn.q_proj).__name__
model = lora(model); opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2); losses = []
for _ in range(6):
    loss = model(ids, labels = ids).loss; loss.backward(); opt.step(); opt.zero_grad(); losses.append(float(loss))
model.save_pretrained("adapter")
merged = model.merge_and_unload(); merged.save_pretrained("merged")
from transformers.utils import is_bitsandbytes_available
from peft.import_utils import is_bnb_4bit_available, is_bnb_available
from accelerate.utils import is_4bit_bnb_available, is_8bit_bnb_available
print("OUT " + json.dumps([kind, losses, [bool(f()) for f in (is_bitsandbytes_available, is_bnb_available,
    is_bnb_4bit_available, is_4bit_bnb_available, is_8bit_bnb_available)]]))
"""
    kind, losses, checks = run(tmp_path, body, UNSLOTH_BNB_SHIM_INT8 = "1")
    assert kind == ("Linear8bitLt" if name == "8bit" else "Linear4bit") and all(checks)
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("on_cpu", ["0", "1"], ids = ["as shipped", "8-bit states on a CPU"])
def test_trainer_takes_every_optimizer_name(tmp_path, on_cpu):
    body = """
import unsloth, json
from transformers import Trainer, TrainingArguments
from transformers.training_args import OptimizerNames
import torch
names = sorted(str(n.value) for n in OptimizerNames if "bnb" in str(n.value) or "8bit" in str(n.value))
out = {}
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.l = torch.nn.Linear(128, 64)
    def forward(s, x, labels = None): return {"loss": s.l(x).pow(2).mean()}
for name in names:
    torch.manual_seed(0); model = M(); before = model.l.weight.detach().clone()
    t = Trainer(model = model, args = TrainingArguments("o", optim = name, max_steps = 3, learning_rate = 1e-2, report_to = "none",
        save_strategy = "no", per_device_train_batch_size = 2), train_dataset = [{"x": torch.randn(128)} for _ in range(8)])
    try: t.train()
    except ImportError as error:  # GaLore: a package of its own
        assert "bitsandbytes" not in str(error), error
        print("NEEDS", name, error); continue
    out[name] = [type(t.optimizer.optimizer).__module__, not torch.equal(before, model.l.weight.cpu())]
out["card"] = torch.cuda.is_available()
print("OUT " + json.dumps(out))
"""
    out = run(tmp_path, body, UNSLOTH_CPU_8BIT_OPTIMIZER = on_cpu)
    card = out.pop("card")
    assert len(out) >= 10, out
    assert all(changed for _, changed in out.values()), out
    # Without a card Unsloth trains with PyTorch's AdamW, with the package too; the switch keeps AdamW's 8-bit states.
    ours = {name for name, (module, _) in out.items() if module.startswith("bitsandbytes.")}
    if card:
        assert ours == {
            name for name in out if name != "adamw_torch_8bit" and name != "adafactor_8bit"
        }, out
    else:
        assert ours == (
            {"adamw_8bit", "adamw_bnb_8bit"} & set(out) if on_cpu == "1" else set()
        ), out


# What Studio's installer wrote to an AMD PC's environment when it still installed the package.
OLD_SITECUSTOMIZE = """# BEGIN Unsloth BNB_ROCM_VERSION
import os as _unsloth_os
_unsloth_existing_bnb_rocm = _unsloth_os.environ.get('BNB_ROCM_VERSION')
_unsloth_os.environ.setdefault('BNB_ROCM_VERSION', '72')
if _unsloth_existing_bnb_rocm is None and _unsloth_os.environ.get('BNB_ROCM_VERSION') == '72':
    _unsloth_os.environ.setdefault('UNSLOTH_BNB_ROCM_VERSION_SOURCE', 'sitecustomize')
del _unsloth_existing_bnb_rocm
# END Unsloth BNB_ROCM_VERSION
"""


def test_sitecustomize_of_an_old_installation_does_no_harm(tmp_path):
    body = f"""import json, os
version = os.environ.get("BNB_ROCM_VERSION")
import unsloth{TINY}{LORA}
import bitsandbytes as bnb
model = lora(tiny(load_in_4bit = True, bnb_4bit_quant_type = "nf4"))
opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr = 1e-2); losses = []
for _ in range(4):
    loss = model(ids, labels = ids).loss; loss.backward(); opt.step(); opt.zero_grad(); losses.append(float(loss))
print("OUT " + json.dumps([version, bnb.__unsloth_shim__, losses]))
"""
    old = tmp_path / "old"
    old.mkdir()
    (old / "sitecustomize.py").write_text(OLD_SITECUSTOMIZE, encoding = "utf-8")
    with_it = run(tmp_path, body, path = os.pathsep.join([str(old), ROOT]))
    without = run(tmp_path, body)
    assert (
        without[0] is None
        and with_it[0] == "72"
        and with_it[1:] == without[1:]
        and with_it[1] is True
    )


def test_every_optimizer_class_steps(tmp_path):
    body = """
import unsloth, json, torch, bitsandbytes as bnb
out = {}
for name in ("Adagrad", "Adam", "AdamW", "AdEMAMix", "LAMB", "LARS", "Lion", "RMSprop", "SGD"):
    for bits in ("", "8bit", "32bit"):
        for paged in ("", "Paged"):
            cls = getattr(bnb.optim, paged + name + bits, None)
            if cls is None: continue
            torch.manual_seed(0); w = torch.nn.Parameter(torch.randn(128, 128)); before = w.detach().clone(); first = None
            kw = {"momentum": 0.9} if name in ("LARS", "SGD") else {}
            opt = cls([w], lr = 1e-2, **kw)
            for _ in range(5):
                loss = (w * w).mean(); first = first or float(loss); loss.backward(); opt.step(); opt.zero_grad()
            opt.load_state_dict(opt.state_dict())
            out[cls.__name__] = bool(torch.isfinite(w).all() and float((w * w).mean()) < first)
print("OUT " + json.dumps(out))
"""
    out = run(tmp_path, body)
    assert all(out.values()), out
    assert {
        "LAMB8bit",
        "LARS8bit",
        "PagedAdamW8bit",
        "RMSprop8bit",
        "Adagrad8bit",
        "SGD8bit",
    } <= set(out)


@pytest.mark.skipif(
    sys.platform == "win32" or importlib.machinery.PathFinder.find_spec("bitsandbytes") is None,
    reason = "Windows never uses the package, and elsewhere it has to be installed for this",
)
@pytest.mark.parametrize("order", ["import unsloth, bitsandbytes", "import bitsandbytes, unsloth"])
def test_an_installed_package_keeps_serving(tmp_path, order):
    body = f"""{order}
import json, sys, importlib.metadata
from unsloth import bnb_shim
print("OUT " + json.dumps([bool(getattr(bitsandbytes, "__unsloth_shim__", False)), bnb_shim.is_active(),
    any(getattr(f, "_unsloth_bnb_shim", False) for f in sys.meta_path), "bnb_shim" in bitsandbytes.__file__,
    importlib.metadata.version("bitsandbytes") == bitsandbytes.__version__]))
"""
    assert run(tmp_path, body, hide = "") == [False, False, False, False, True]


def test_package_imported_first_is_pythons_own_line(tmp_path):
    out = run(tmp_path, "import bitsandbytes", fails = True)
    assert "No module named 'bitsandbytes'" in out


def test_import_after_unsloth_works(tmp_path):
    body = """
import json
try: import bitsandbytes
except ImportError: pass
import unsloth
import bitsandbytes as bnb
from bitsandbytes.nn import Linear4bit, Linear8bitLt
print("OUT " + json.dumps([bnb.__unsloth_shim__]))
"""
    assert run(tmp_path, body) == [True]


@pytest.mark.parametrize("code, extra", [
    ("import bitsandbytes.functional as F; F.get_ptr(None)", {}),
    ("import bitsandbytes as bnb; bnb.cextension.lib.cquantize_blockwise_cpu_fp32()", {}),
    ("import bitsandbytes as bnb; bnb.nn.Linear8bitLt(8, 8)", {"UNSLOTH_BNB_SHIM_INT8": "0"}),
    ("import torch, bitsandbytes as bnb; bnb.optim.AdamW8bit([torch.nn.Parameter(torch.ones(8, 8))], skip_zeros = True)", {}),
    ("tiny(load_in_4bit = True)", {"UNSLOTH_BNB_SHIM": "0"}),
    ("tiny(load_in_8bit = True)", {"UNSLOTH_BNB_SHIM": "0"}),
], ids = ["get_ptr", "native", "8-bit off", "skip_zeros", "switched off 4-bit", "switched off 8-bit"])  # fmt: skip
def test_what_needs_the_package_says_how_to_get_it(tmp_path, code, extra):
    out = run(tmp_path, f"import unsloth{TINY}\n{code}", fails = True, **extra)
    last = [line for line in out.splitlines() if line.strip()][-6:]
    if "Linear8bitLt" in code:
        assert "UNSLOTH_BNB_SHIM_INT8=1" in last[-1]
    hint = any("pip install" in line and "bitsandbytes" in line for line in last)
    # Transformers 4.x says it its own way.
    assert hint or "metadata was found for bitsandbytes" in last[-1], "\n".join(last)


@pytest.mark.skipif(has_real_cuda(), reason = "a card keeps no decoded weights in RAM")
def test_out_of_ram_drops_the_kept_weights_then_says_what_helps(tmp_path):
    body = f"""import unsloth, json{TINY}
import bitsandbytes.functional as F
model = tiny(load_in_4bit = True, bnb_4bit_quant_type = "nf4")
with torch.no_grad():
    want = model(ids).logits; held = len(F._CPU_DENSE)
    real, calls = F._dequantize_4bit_once, []
    def short(times):
        def decode(*a):
            calls.append(len(F._CPU_DENSE))
            if len(calls) <= times: raise RuntimeError("[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory: you tried to allocate 1 bytes.")
            return real(*a)
        return decode
    F._forget_cpu_dense(next(iter(F._CPU_DENSE)))
    F._dequantize_4bit_once = short(1); same = torch.equal(model(ids).logits, want); first = calls[:2]
    for key in list(F._CPU_DENSE): F._forget_cpu_dense(key)
    calls.clear(); F._dequantize_4bit_once = short(99)
    try: model(ids); text = ""
    except RuntimeError as error: text = str(error)
print("OUT " + json.dumps([held, first, bool(same), text, F._free_ram()]))
"""
    held, (before, after), same, text, free = run(tmp_path, body)
    assert held > 1 and before == held - 1 and after == 0 and same
    assert (
        "ran out of RAM" in text
        and "pip install bitsandbytes" in text
        and "UNSLOTH_BNB_SHIM=0" in text
    )
    assert free > 0


LEND = f"""
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("shim", {os.path.join(ROOT, "unsloth", "bnb_shim", "__init__.py")!r})
shim = importlib.util.module_from_spec(spec); spec.loader.exec_module(shim)  # not installed: nobody imported unsloth
def seen():
    from transformers.utils import is_bitsandbytes_available
    from peft.import_utils import is_bnb_available
    from accelerate.utils import is_bnb_available as accelerate_sees_it
    try: import bitsandbytes; found = True
    except ImportError: found = False
    return [bool(is_bitsandbytes_available()), bool(is_bnb_available()), bool(accelerate_sees_it()), found,
            any(m.split(".")[0] == "bitsandbytes" for m in sys.modules), os.environ.get("UNSLOTH_BNB_SHIM_CPU_CACHE")]
"""


@pytest.mark.skipif(sys.platform == "win32", reason = "on Windows the stand-in always serves")
@pytest.mark.parametrize("order", EARLY)
def test_lent_for_one_block_and_gone_after_it(tmp_path, order):
    body = f"""{EARLY[order]}{LEND}{TINY}
before, kinds, during = seen(), [], []
for again in range(2):
    with shim.lend() as bnb:
        model = tiny(load_in_4bit = True, bnb_4bit_quant_type = "nf4")
        kinds.append(type(model.model.layers[0].self_attn.q_proj)); during.append(seen())
        plain = type(model.dequantize().model.layers[0].self_attn.q_proj).__name__
after = seen()
try:
    with shim.lend(): raise KeyError("a load that fails")
except KeyError: pass
print("OUT " + json.dumps([before, during, after, seen(), kinds[0] is kinds[1], kinds[0].__name__, plain]))
"""
    before, during, after, failed, same, kind, plain = run(tmp_path, body)
    assert before == after == failed == [False] * 5 + [None]
    assert during == [[True] * 5 + ["0"]] * 2
    assert same and (kind, plain) == ("Linear4bit", "Linear")


@pytest.mark.skipif(sys.platform == "win32", reason = "on Windows the stand-in always serves")
def test_lend_keeps_the_package_and_the_switches(tmp_path):
    body = f"""{LEND}
def tried(*a, **env):
    os.environ.update(env)
    try:
        with shim.lend(*a) as bnb: return bool(getattr(bnb, "__unsloth_shim__", False))
    except ImportError as error: return str(error)
out = [tried(True, UNSLOTH_BNB_SHIM_INT8 = "0"), tried(True, UNSLOTH_BNB_SHIM_INT8 = "1"), tried(UNSLOTH_BNB_SHIM = "0")]
import types
package = sys.modules["bitsandbytes"] = types.ModuleType("bitsandbytes")
package.__file__, package.__spec__ = "x", importlib.util.spec_from_loader("bitsandbytes", None, origin = "x")
print("OUT " + json.dumps(out + [tried(), sys.modules["bitsandbytes"] is package]))
"""
    refused, eight_bit, off, package, kept = run(tmp_path, body)
    assert "UNSLOTH_BNB_SHIM_INT8=1" in refused and eight_bit is True and "No module named" in off
    assert package is False and kept


def test_kept_weights_take_a_quarter_of_the_computer_not_of_each_process(tmp_path):
    body = """import unsloth, json, os, sys, types
import bitsandbytes.functional as F
F._CPU_DENSE_CHECK_SECONDS, out = 0, []
real, F._free_ram = F._free_ram, lambda: 8000
for processes in ("1", "2", "4", "x"):
    os.environ["LOCAL_WORLD_SIZE"] = processes; out.append(F._cpu_dense_limit())
sys.modules["unsloth_zoo.cpu.runtime"] = types.SimpleNamespace(available_ram = lambda: 100)
out.append(real())
print("OUT " + json.dumps(out))
"""
    *limits, container = run(tmp_path, body)
    assert limits == [2000, 1000, 500, 2000]
    assert container == 100 or sys.platform == "win32"
