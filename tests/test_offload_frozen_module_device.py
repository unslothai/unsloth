# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A bare 'cuda' is the current device, which moved a cuda:1 copy onto cuda:0."""

import types
import pytest
from real_accelerator import (
    has_real_cuda,
)
import torch


def _load_helper():
    """Exec from source: importing llama.py would pull hardware probes."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "unsloth" / "models" / "llama.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_offload_frozen_module_for_training"
    )
    # Annotations are evaluated at def time, so the names must be real here.
    from typing import Optional

    ns = {"torch": torch, "Optional": Optional, "ModulesToSaveWrapper": object}
    module = ast.Module(body = [fn], type_ignores = [])
    exec(compile(ast.fix_missing_locations(module), "<llama>", "exec"), ns)
    return ns["_offload_frozen_module_for_training"]


offload = _load_helper()


class _Recorder:
    def __init__(
        self,
        device,
        dtype = torch.float32,
    ):
        self.weight = types.SimpleNamespace(
            device = torch.device(device),
            dtype = dtype,
        )
        self.to_calls = []
        self.requires_grad_calls = []

    def to(self, **kwargs):
        self.to_calls.append(kwargs)
        if "device" in kwargs:
            self.weight.device = torch.device(kwargs["device"])
        if "dtype" in kwargs:
            self.weight.dtype = kwargs["dtype"]
        return self

    def requires_grad_(self, flag):
        self.requires_grad_calls.append(flag)
        return self


class _Wrapper:
    def __init__(
        self,
        copy_device,
        original_device = None,
        dtype = torch.float32,
    ):
        self.modules_to_save = types.SimpleNamespace(
            default = _Recorder(copy_device, dtype),
        )
        self.original_module = _Recorder(original_device or copy_device, dtype)


def _moved_to(wrapper):
    call = wrapper.modules_to_save.default.to_calls[-1]
    return torch.device(call["device"])


def test_a_copy_on_the_second_card_stays_on_the_second_card():
    w = _Wrapper("cuda:1")
    offload(w, "cuda")
    assert _moved_to(w) == torch.device("cuda", 1)


def test_a_copy_on_the_third_card_stays_on_the_third_card():
    w = _Wrapper("cuda:3")
    offload(w, "cuda")
    assert _moved_to(w) == torch.device("cuda", 3)


def test_a_copy_on_the_first_card_is_unchanged():
    w = _Wrapper("cuda:0")
    offload(w, "cuda")
    assert _moved_to(w) == torch.device("cuda", 0)


def test_a_copy_on_cpu_is_still_moved_onto_the_accelerator():
    w = _Wrapper("cpu")
    offload(w, "cuda")
    assert torch.device(_moved_to(w)).type == "cuda"


def test_a_copy_on_meta_is_still_moved_onto_the_accelerator():
    w = _Wrapper("meta")
    offload(w, "cuda")
    assert torch.device(_moved_to(w)).type == "cuda"


def test_mps_keeps_its_own_device_rather_than_being_sent_to_cuda():
    w = _Wrapper("mps")
    offload(w, "mps")
    assert torch.device(_moved_to(w)).type == "mps"


def test_float16_is_still_promoted_to_float32():
    """PR #1200: Tesla T4 must train these in float32."""
    w = _Wrapper("cuda:1", dtype = torch.float16)
    offload(w, "cuda")
    assert w.modules_to_save.default.to_calls[-1]["dtype"] == torch.float32


def test_bfloat16_is_left_alone():
    w = _Wrapper("cuda:1", dtype = torch.bfloat16)
    offload(w, "cuda")
    assert w.modules_to_save.default.to_calls[-1]["dtype"] == torch.bfloat16


def test_the_trainable_copy_is_the_only_one_that_requires_grad():
    w = _Wrapper("cuda:1")
    offload(w, "cuda")
    assert w.modules_to_save.default.requires_grad_calls == [True]
    assert w.original_module.requires_grad_calls == [False]


def test_the_frozen_original_is_offloaded_to_cpu():
    w = _Wrapper("cuda:1")
    offload(w, "cuda")
    assert torch.device(w.original_module.to_calls[-1]["device"]) == torch.device("cpu")


def test_offload_device_none_leaves_the_frozen_original_in_place():
    w = _Wrapper("cuda:1")
    offload(w, "cuda", offload_device = None)
    assert w.original_module.to_calls == []
    assert w.original_module.requires_grad_calls == [False]


def test_a_module_without_modules_to_save_is_untouched():
    plain = _Recorder("cuda:1")
    assert offload(plain, "cuda") is None
    assert plain.to_calls == []


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA device")
def test_on_real_hardware_a_module_on_the_current_card_is_unchanged():
    class _Real:
        def __init__(self):
            self.modules_to_save = types.SimpleNamespace(
                default = torch.nn.Linear(4, 4).cuda(),
            )
            self.original_module = torch.nn.Linear(4, 4).cuda()

    w = _Real()
    before = w.modules_to_save.default.weight.device
    offload(w, "cuda")
    assert w.modules_to_save.default.weight.device == before
    assert w.original_module.weight.device == torch.device("cpu")
    assert w.modules_to_save.default.weight.requires_grad
    assert not w.original_module.weight.requires_grad


def test_a_copy_rebuilt_on_cpu_by_the_disk_offload_uses_the_recorded_device():
    w = _Wrapper("cpu")
    offload(w, "cuda", original_device = torch.device("cuda", 1))
    assert _moved_to(w) == torch.device("cuda", 1)


def test_the_recorded_device_is_used_for_the_first_card_too():
    w = _Wrapper("cpu")
    offload(w, "cuda", original_device = torch.device("cuda", 0))
    assert _moved_to(w) == torch.device("cuda", 0)


def test_a_copy_that_still_has_an_index_beats_the_recorded_device():
    w = _Wrapper("cuda:1")
    offload(w, "cuda", original_device = torch.device("cuda", 0))
    assert _moved_to(w) == torch.device("cuda", 1)


def test_a_recorded_cpu_device_does_not_pin_the_copy_to_cpu():
    w = _Wrapper("cpu")
    offload(w, "cuda", original_device = torch.device("cpu"))
    assert torch.device(_moved_to(w)).type == "cuda"


def test_no_recorded_device_behaves_exactly_as_before():
    w = _Wrapper("cpu")
    offload(w, "cuda", original_device = None)
    assert torch.device(_moved_to(w)).type == "cuda"


def test_a_meta_copy_also_uses_the_recorded_device():
    w = _Wrapper("meta")
    offload(w, "cuda", original_device = torch.device("cuda", 2))
    assert _moved_to(w) == torch.device("cuda", 2)


def test_the_continued_pretraining_call_sites_pass_the_recorded_device():
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "unsloth" / "models" / "llama.py").read_text(encoding = "utf-8"))

    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "id", None) != "_offload_frozen_module_for_training":
            continue
        kwargs = {kw.arg for kw in node.keywords}
        if "offload_device" not in kwargs:
            continue  # The pre-wrapped PEFT branch records nothing.
        assert "original_device" in kwargs, (
            "a continued-pretraining call dropped original_device, so a copy "
            "rebuilt on CPU by the disk offload lands on cuda:0"
        )
        checked += 1
    assert checked == 2, f"expected 2 continued-pretraining call sites, found {checked}"
