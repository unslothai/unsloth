# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""OnlineDPO / XPO / NashMD score the reference through model.disable_adapter() when TRL sets ref_model None.
TRL makes that choice from peft_config, which Unsloth never passes (the model is already a PeftModel), so the
generated __init__ keys it on the model: a full fine-tune keeps TRL's frozen policy copy."""

import importlib.util
import sys
import textwrap
import types

import pytest

# trl 0.22.2 trainer/online_dpo_trainer.py .. 1.19 experimental/online_dpo/online_dpo_trainer.py, reference part.
_TRL_SOURCE = """
class OnlineDPOTrainer:
    def __init__(self, model, ref_model = None, peft_config = None):
        if peft_config is not None or (is_peft_available() and isinstance(model, PeftModel)):
            model = prepare_peft_model(model, peft_config, args)

        if ref_model is None:  # No ref model provided, the most common case
            if peft_config is None:
                self.ref_model = create_reference_model(model)  # copy, disable gradients, set eval mode
            else:
                self.ref_model = None  # we don't need a ref model here, we can just disable the adapter.
        else:  # rare case, the user provided a ref model
            self.ref_model = ref_model
"""


class _Peft:
    def disable_adapter(self):
        return None


def _patched_class(tmp_path):
    from unsloth.models.rl import patch_functions

    path = tmp_path / "online_dpo_trainer_ref_source.py"
    path.write_text(textwrap.dedent(_TRL_SOURCE))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    source = patch_functions(
        module.OnlineDPOTrainer, "online_dpo_trainer", "OnlineDPOTrainer", [], []
    )
    namespace = {
        "is_peft_available": lambda: True,
        "PeftModel": _Peft,
        "create_reference_model": lambda model: ("copy", model),
    }
    exec(source, namespace)
    return namespace["_UnslothOnlineDPOTrainer"]


def test_full_finetune_keeps_a_reference_copy(tmp_path):
    model = types.SimpleNamespace()
    trainer = _patched_class(tmp_path)(model)
    assert trainer.ref_model == ("copy", model)


def test_peft_model_scores_through_disable_adapter(tmp_path):
    trainer = _patched_class(tmp_path)(_Peft())
    assert trainer.ref_model is None


def test_explicit_ref_model_is_kept(tmp_path):
    ref = object()
    trainer = _patched_class(tmp_path)(types.SimpleNamespace(), ref_model = ref)
    assert trainer.ref_model is ref


def test_installed_trl_online_dpo_init_is_rewritten():
    # The file text: importing Unsloth wraps the installed trainer's __init__.
    spec = None
    for name in (
        "trl.experimental.online_dpo.online_dpo_trainer",
        "trl.trainer.online_dpo_trainer",
    ):
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        if spec is not None and spec.origin:
            break
    if spec is None or not spec.origin:
        pytest.skip("this TRL has no OnlineDPOTrainer")
    from unsloth.models.rl import _ONLINE_DPO_REF_COPY

    with open(spec.origin, encoding = "utf-8") as f:
        source = f.read()
    assert "create_reference_model(model)" in source
    rewritten = _ONLINE_DPO_REF_COPY.sub(
        r"\g<head>not hasattr(model, 'disable_adapter'):\g<body>", source
    )
    assert "if not hasattr(model, 'disable_adapter'):" in rewritten
