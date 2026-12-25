# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`import unsloth` leaves the TRL trainers it patches unbuilt until their class is asked for, and then hands out the
same classes, whatever is asked first and through whichever module. CPU only, in fresh processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")

ROOT = Path(__file__).resolve().parents[1]

_HEAD = r"""
import hashlib, importlib, json, os, pickle, sys, threading
import torch, torch.nn.functional
import _zoo_aggressive_cuda_spoof as spoof
spoof.apply()
import unsloth, trl, trl.trainer
from unsloth.models import _lazy_trainers as lazy
"""

_CLASSES = (
    _HEAD
    + r"""
from transformers import Trainer
before = dict(vars(Trainer))
pending = list(lazy._PENDING)
found = {}

def digest(cls):
    out = hashlib.sha256()
    for base in cls.__mro__:
        out.update(f"{base.__module__}.{base.__qualname__}".encode())
        for name, value in sorted(vars(base).items()):
            if name == "_unsloth_config_pickle_target":
                continue  # set on a config's base once the base's own trainer is built
            while value is not None:
                value = getattr(value, "__func__", value)
                code = getattr(value, "__code__", None)
                out.update(f"{name} {getattr(value, '__qualname__', type(value).__name__)}".encode())
                out.update(code.co_code + repr(code.co_names).encode() if code else b"")
                value = getattr(value, "__wrapped__", None) if code else None
    return out.hexdigest()

names = [("trl", n) for n in dir(trl) if n.endswith(("Trainer", "Config"))]
from unsloth.models.rl import _TRL_EXPERIMENTAL_TRAINERS
for part in _TRL_EXPERIMENTAL_TRAINERS:
    try:
        module = importlib.import_module(f"trl.experimental.{part}")
    except Exception:
        continue
    names += [(module.__name__, n) for n in vars(module) if n.endswith(("Trainer", "Config"))]
if sys.argv[1] == "backwards":
    names.reverse()
for module, name in names:
    try:
        cls = getattr(sys.modules[module], name)
    except Exception as error:
        found[f"{module}.{name}"] = type(error).__name__
        continue
    source = getattr(sys.modules[cls.__module__], "__file__", None)
    source = hashlib.sha256(open(source, "rb").read()).hexdigest() if source else None
    found[f"{module}.{name}"] = [cls.__module__, cls.__qualname__, digest(cls), source]
assert not lazy._PENDING, lazy._PENDING
assert dict(vars(Trainer)) == before, "a build changed transformers' Trainer"
print("RESULT " + json.dumps(dict(pending = pending, found = found)))
"""
)


def _run(script, tmp_path, *args, **env):
    tmp_path.mkdir(exist_ok = True)
    keep = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "WORLD_SIZE")}
    keep.update(env, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1", HF_HUB_OFFLINE = "1")
    keep["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), str(ROOT / "tests"), os.environ.get("PYTHONPATH")])
    )
    out = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd = tmp_path,
        env = keep,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-3000:]
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


def test_the_same_classes_as_built_at_import(tmp_path):
    eager = _run(_CLASSES, tmp_path / "e", "forwards", UNSLOTH_LAZY_TRAINERS = "0")
    assert eager["pending"] == []
    for order in ("forwards", "backwards"):
        lazy = _run(_CLASSES, tmp_path / order, order)
        assert {"dpo_trainer", "grpo_trainer"} <= set(lazy["pending"])
        assert "sft_trainer" not in lazy["pending"]
        different = [k for k in eager["found"] if eager["found"][k] != lazy["found"].get(k)]
        assert set(lazy["found"]) == set(eager["found"]) and not different, different
    assert eager["found"]["trl.DPOTrainer"][1] == "UnslothDPOTrainer"


_ACCESS = (
    _HEAD
    + r"""
how = sys.argv[1]
before = [type(trl).__name__, sorted(dir(trl)), sorted(dir(trl.trainer))]
assert "dpo_trainer" in lazy._PENDING
if how == "from":
    from trl import DPOTrainer
elif how == "module":
    DPOTrainer = importlib.import_module("trl.trainer.dpo_trainer").DPOTrainer
elif how == "config":
    importlib.import_module("trl.trainer.dpo_config").DPOConfig
    assert "dpo_trainer" not in lazy._PENDING
    DPOTrainer = vars(trl)["DPOTrainer"]
elif how == "threads":
    got = []
    threads = [threading.Thread(target = lambda: got.append(trl.trainer.DPOTrainer)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(got) == 8 and len(set(got)) == 1
    DPOTrainer = got[0]
elif how == "old arguments":
    from trl import DPOTrainer
    assert DPOTrainer.__init__.__globals__["__name__"] == "unsloth.trainer"
assert DPOTrainer.__name__ == "UnslothDPOTrainer"
assert trl.DPOTrainer is trl.trainer.DPOTrainer is trl.trainer.dpo_trainer.DPOTrainer is DPOTrainer
assert "dpo_trainer" not in lazy._PENDING and "grpo_trainer" in lazy._PENDING
config = trl.DPOConfig(output_dir = "out", beta = 0.25)
assert pickle.loads(pickle.dumps(config)).beta == 0.25
assert before[1:] == [sorted(dir(trl)), sorted(dir(trl.trainer))] and type(trl).__name__ == before[0]
assert issubclass(DPOTrainer, trl.trainer.dpo_trainer.DPOTrainer)
print("RESULT true")
"""
)


@pytest.mark.parametrize("how", ["from", "module", "config", "threads", "old arguments"])
def test_every_way_to_ask_gives_the_patched_class(tmp_path, how):
    assert _run(_ACCESS, tmp_path / "a", how)


_LEFT_ALONE = (
    "import trl\nfrom trl import KTOTrainer as taken\n"
    + _HEAD
    + "print('RESULT ' + json.dumps(list(lazy._PENDING)))"
)


def test_built_at_import_when_ranks_must_agree_or_the_class_was_taken(tmp_path):
    several = _HEAD + "print('RESULT ' + json.dumps(list(lazy._PENDING)))"
    assert _run(several, tmp_path / "w", WORLD_SIZE = "2") == []
    pending = _run(_LEFT_ALONE, tmp_path / "t")
    assert "kto_trainer" not in pending and "dpo_trainer" in pending


_DATASET_HASH = (
    _HEAD
    + r"""
from datasets.fingerprint import Hasher
names = {"trl": trl, "__name__": "__main__", "__builtins__": __builtins__}
exec("def rows(x):\n    return trl.trainer, x\n", names)
print("RESULT " + json.dumps(Hasher.hash(names["rows"])))
"""
)


@pytest.mark.parametrize("call", ["rl.patch_trl_rl_trainers()", "rl.PatchFastRL()"])
def test_a_direct_call_builds_every_trainer_at_once(tmp_path, call):
    code = """
from unsloth.models import rl
waiting = {file.replace("_trainer", "").replace("_", "") for file in lazy._PENDING}
CALL
built = {name[len("Unsloth"):-len("Trainer")].lower() for name in sys.modules if name.startswith("Unsloth")}
print("RESULT " + json.dumps([len(waiting), sorted(waiting - built), len(lazy._PENDING), rl.PATCHED_TRAINER_BUILD_ERRORS]))
"""
    waiting, missing, pending, errors = _run(_HEAD + code.replace("CALL", call), tmp_path / "w")
    assert waiting > 5 and not missing and not pending and not errors


def test_a_function_that_uses_trl_keeps_its_dataset_cache(tmp_path):
    eager = _run(_DATASET_HASH, tmp_path / "e", UNSLOTH_LAZY_TRAINERS = "0")
    assert _run(_DATASET_HASH, tmp_path / "l") == eager


_SUBCLASS = r"""
if sys.argv[1] == "sft":
    from trl import SFTConfig as Config, SFTTrainer as Base
else:
    from trl import DPOConfig as Config, DPOTrainer as Base

class Mine(Base):
    def log(self, *args, **kwargs):
        return super().log(*args, **kwargs)

@__import__("dataclasses").dataclass
class MyConfig(Config):
    extra: int = 3

config = MyConfig(output_dir = "out", extra = 5)
assert pickle.loads(pickle.dumps(config)).extra == 5
plain = pickle.loads(pickle.dumps(Config(output_dir = "out", learning_rate = 1e-3)))
assert plain.learning_rate == 1e-3
print("RESULT " + json.dumps(dict(
    trainer = [f"{c.__module__}.{c.__qualname__}" for c in Mine.__mro__],
    config = [f"{c.__module__}.{c.__qualname__}" for c in MyConfig.__mro__],
    plain = f"{type(plain).__module__}.{type(plain).__qualname__}",
    same = [Base is getattr(trl, Base.__name__.replace("Unsloth", "")), isinstance(plain, Config)])))
"""


@pytest.mark.parametrize("trl_first", [False, True])
@pytest.mark.parametrize("which", ["sft", "dpo"])
def test_a_subclass_and_its_config_are_as_before(tmp_path, which, trl_first):
    """Also with `from trl import ...` above `import unsloth`: the script then holds the class TRL gave it."""
    names = "SFTConfig, SFTTrainer" if which == "sft" else "DPOConfig, DPOTrainer"
    script = (f"from trl import {names}\n" if trl_first else "") + _HEAD + _SUBCLASS
    eager = _run(script, tmp_path / "e", which, UNSLOTH_LAZY_TRAINERS = "0")
    assert _run(script, tmp_path / "l", which) == eager
    if not trl_first:
        assert any("Unsloth" in name for name in eager["trainer"][1:3])


@pytest.mark.parametrize(
    "where", ["trl.trainer.dpo_config DPOConfig", "trl.experimental.orpo ORPOConfig"]
)
def test_a_config_taken_from_its_own_module_before_unsloth_still_pickles(tmp_path, where):
    module, name = where.split()
    if module.startswith("trl.experimental"):
        pytest.importorskip(module)
    script = f"from {module} import {name} as Config\n" + _HEAD
    script += """
config = pickle.loads(pickle.dumps(Config(output_dir = "out", learning_rate = 1e-3)))
print("RESULT " + json.dumps([config.learning_rate, list(lazy._PENDING)]))
"""
    rate, pending = _run(script, tmp_path / "t")
    assert rate == 1e-3 and "grpo_trainer" in pending
    assert name[: -len("Config")].lower() + "_trainer" not in pending


def test_a_class_the_script_puts_in_place_of_a_trainer_stays(tmp_path):
    script = (
        _HEAD
        + """
class Mine:
    pass

trl.DPOTrainer = Mine
trl.trainer.grpo_trainer.GRPOTrainer = Mine
trl.DPOConfig, trl.GRPOConfig
print("RESULT " + json.dumps([trl.DPOTrainer is Mine, trl.trainer.grpo_trainer.GRPOTrainer is Mine]))
"""
    )
    assert _run(script, tmp_path / "s") == [True, True]
