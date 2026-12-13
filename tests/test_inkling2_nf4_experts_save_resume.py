# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Experts-only NF4 Inkling 2 (UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1): full saves reload, merged exports pick their
base like QLoRA merges, adapter resumes key on the adapter's base, the offline gate checks the requested revision,
and the packed reader's chunked w13 reorder matches the one-shot reorder."""

import json
import os
from unittest.mock import PropertyMock, patch

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import inkling2_default_load as idl
from unsloth.models import inkling2_packed, loader

GiB = 1024**3
MINI = "unsloth/Inkling-2-Mini"
ENV = "UNSLOTH_NF4_HYBRID_EXPERTS_ONLY"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (ENV, "UNSLOTH_INKLING2_DEFAULT_LOAD", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising = False)


def _cached_snapshot(
    cache,
    repo,
    commit,
    ref = "main",
):
    root = cache / ("models--" + repo.replace("/", "--"))
    snapshot = root / "snapshots" / commit
    snapshot.mkdir(parents = True)
    if ref is not None:
        (root / "refs").mkdir(exist_ok = True)
        (root / "refs" / ref).write_text(commit)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").touch()


def test_offline_gate_checks_the_requested_revision(tmp_path):
    cached, missing = "a" * 40, "b" * 40
    _cached_snapshot(tmp_path, MINI, cached)
    reach = idl._released_weights_reachable
    kw = dict(local_files_only = True, use_exact_model_name = True, cache_dir = tmp_path)
    assert reach(MINI, **kw) is True
    assert reach(MINI, revision = missing, **kw) is False
    assert reach(MINI, revision = cached, **kw) is True
    (tmp_path / ("models--" + MINI.replace("/", "--")) / "refs" / "main").unlink()
    assert reach(MINI, **kw) is False
    assert reach(MINI, revision = cached, **kw) is True


@pytest.mark.parametrize("variable", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_offline_gate_honours_either_offline_variable(tmp_path, monkeypatch, variable):
    monkeypatch.setenv(variable, "1")
    assert idl._released_weights_reachable(MINI, cache_dir = tmp_path) is False


def test_resolvers_pass_the_revision_to_the_gate(monkeypatch):
    seen = []
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(
        idl, "_released_weights_reachable", lambda *a, **k: seen.append(a[4:] or k) or False
    )

    @idl.inkling2_default_load_scope
    def _resolve():
        flags = idl.resolve_inkling2_default_load(MINI, True, device_map = {"": 0}, revision = "v1")
        return idl.resolve_inkling2_nf4_experts_only(
            MINI, *flags, device_map = {"": 0}, revision = "v1", packed_supported = True
        )

    assert _resolve() == (True, False)
    assert seen == [("v1",), ("v1",)]


def _adapter(tmp_path, base, **extra):
    path = tmp_path / "adapter"
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base, "peft_type": "LORA", **extra})
    )
    return str(path)


def test_resolver_target_checks_the_revision_the_base_loads_at(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "1")
    adapter = _adapter(tmp_path, MINI, revision = "c" * 40)
    assert idl.inkling2_resolver_target(adapter, "r") == (MINI, None)


def test_resolver_target_reads_an_adapters_base_only_when_opted_in(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path, MINI)
    assert idl.inkling2_resolver_target(adapter, "r") == (adapter, "r")
    monkeypatch.setenv(ENV, "0")
    assert idl.inkling2_resolver_target(adapter) == (adapter, None)
    monkeypatch.setenv(ENV, "1")
    assert idl.inkling2_resolver_target(adapter, "r") == (MINI, None)
    assert idl.inkling2_resolver_target(MINI, "r") == (MINI, "r")
    other = tmp_path / "other"
    other.mkdir()
    (other / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "x/y"}))
    assert idl.inkling2_resolver_target(str(other)) == (str(other), None)


class _Resolved(Exception):
    pass


@pytest.mark.parametrize("cls_name", ["FastModel", "FastLanguageModel"])
def test_adapter_resume_resolves_like_its_base(tmp_path, monkeypatch, cls_name):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(idl, "_device_free_bytes", lambda *_: 24 * GiB)
    monkeypatch.setattr(idl, "_packed_supported", lambda: True)
    monkeypatch.setattr(idl, "_released_weights_reachable", lambda *_a, **_k: True)
    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", True)

    def _stop(
        model_name,
        load_in_4bit = True,
        **_,
    ):
        raise _Resolved((load_in_4bit, idl.inkling2_nf4_experts_only()))

    monkeypatch.setattr(loader, "get_model_name", _stop)
    results = []
    for name in (MINI, _adapter(tmp_path, MINI)):
        with pytest.raises(_Resolved) as info:
            getattr(loader, cls_name).from_pretrained(name, load_in_4bit = True)
        results.append(info.value.args[0])
    assert results[0] == (False, True)
    assert results[1] == results[0]


@pytest.mark.parametrize("shape", [(5, 8, 3), (7, 6, 4, 2), (1, 2, 1)])
@pytest.mark.parametrize("step", [1, 2, 3, 64])
def test_chunked_deinterleave_matches_one_shot(shape, step):
    t = torch.randint(0, 255, shape, dtype = torch.uint8)
    expected = inkling2_packed._deinterleave_rows(t)
    assert torch.equal(inkling2_packed._deinterleave_chunked(t, "cpu", step), expected)
    assert torch.equal(inkling2_packed._to_device_deinterleaved(t, "cpu"), expected)


def _nf4_model(tmp_path):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    pytest.importorskip("bitsandbytes")
    from transformers import AutoModelForImageTextToText
    from unsloth.models import inkling2 as ink

    try:
        from unsloth_zoo import packed_experts
        from unsloth_zoo.temporary_patches.inkling2 import patch_inkling2_moe_experts
    except Exception:
        pytest.skip(reason = "unsloth_zoo without packed Inkling 2 experts")
    from tests.test_inkling2_support import _quantized_checkpoint

    if not ink.register_inkling2_expert_dequantization():
        pytest.skip(reason = "transformers without the Inkling 2 expert converters")
    assert inkling2_packed.install_inkling2_packed_expert_loading()
    src, _ = _quantized_checkpoint(tmp_path, True)
    with patch.dict(os.environ, {"UNSLOTH_INKLING2_PACKED_EXPERTS": "1"}):
        model = AutoModelForImageTextToText.from_pretrained(src, dtype = torch.bfloat16)
    patch_inkling2_moe_experts()
    nf4 = inkling2_packed._nf4_converter()
    if nf4 is None:
        pytest.skip(reason = "unsloth_zoo without the NF4 expert converter")
    converted = 0
    # CPU bitsandbytes stands in for the GPU: only the placement check is bypassed.
    with patch.object(
        packed_experts._PackedExpertParam, "is_cuda", new_callable = PropertyMock, return_value = True
    ):
        for module in model.modules():
            converted += inkling2_packed._module_packed_to_nf4(module, nf4)[0]
    if not converted:
        pytest.skip(reason = "the NF4 expert forward is not routed in this unsloth_zoo")
    live = {
        name: inkling2_packed.inkling2_nf4_expert_dense(param)
        for name, param in inkling2_packed.inkling2_nf4_expert_stacks(model).items()
    }
    assert len(live) == converted
    return model, live


def _reload_experts(path, packed = "0"):
    from transformers import AutoModelForImageTextToText
    with patch.dict(os.environ, {"UNSLOTH_INKLING2_PACKED_EXPERTS": packed}):
        model = AutoModelForImageTextToText.from_pretrained(path, dtype = torch.bfloat16)
    return {n: p.detach() for n, p in model.named_parameters() if ".experts." in n}


def _differing(live, got):
    assert live.keys() <= got.keys(), sorted(set(live) - set(got))[:3]
    return sum(int((got[k] != v).sum()) for k, v in live.items())


@pytest.mark.parametrize("supplied", [False, True])
def test_full_save_of_nf4_experts_reloads_their_values(tmp_path, supplied):
    from unsloth.save import patch_saving_functions

    model, live = _nf4_model(tmp_path)
    patch_saving_functions(model)
    kwargs = {"state_dict": model.state_dict()} if supplied else {}
    model.save_pretrained(tmp_path / "full", **kwargs)
    assert _differing(live, _reload_experts(tmp_path / "full")) == 0
    assert _differing(live, _reload_experts(tmp_path / "full", packed = "1")) == 0


def test_merged_export_base_follows_qlora_merge_base(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from unsloth.models import inkling2 as ink

    model, live = _nf4_model(tmp_path)
    targets = ink.inkling2_lora_target_modules(model, ["q_proj", "o_proj"])
    model = peft.get_peft_model(model, peft.LoraConfig(r = 2, target_modules = targets))
    total = sum(v.numel() for v in live.values())
    monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
    ink.save_inkling2_merged_16bit(model, None, tmp_path / "released", dequantize_experts = True)
    assert _differing(live, _reload_experts(tmp_path / "released")) > total // 2
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    ink.save_inkling2_merged_16bit(model, None, tmp_path / "nf4")
    assert _differing(live, _reload_experts(tmp_path / "nf4")) == 0
