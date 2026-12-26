# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rank handling for the PEFT merged and GGUF saves (unsloth/save.py), with a faked process group:
is_main_process gating, rank-0-only plain DDP Hub uploads, and no veto inside an FSDP2 gather."""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

import unsloth_zoo.saving_utils as zoo_saving_utils  # noqa: E402
from unsloth import save as unsloth_save  # noqa: E402
from unsloth.models import fsdp2_save  # noqa: E402


def _tiny_peft_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model

    config = LlamaConfig(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        vocab_size = 32,
    )
    model = LlamaForCausalLM(config)
    return get_peft_model(
        model,
        LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"]),
    )


def _counted_merge(monkeypatch):
    """merge_and_overwrite_lora -> call recorder; the Hub prewarm never runs."""
    calls = []

    def fake_merge(*args, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(zoo_saving_utils, "merge_and_overwrite_lora", fake_merge)
    monkeypatch.setattr(unsloth_save, "_prewarm_base_model_hub_cache", lambda *a, **k: None)
    return calls


def _fake_ddp(
    monkeypatch,
    rank,
    world = 2,
):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: world)


def _fake_gguf_push(monkeypatch, tmp_path):
    """unsloth_save_pretrained_gguf and HfApi -> call recorders."""
    calls = {"save": 0, "hub": []}
    gguf_file = tmp_path / "model.Q8_0.gguf"
    gguf_file.write_bytes(b"gguf")

    def fake_save_gguf(self, save_directory, **kwargs):
        calls["save"] += 1
        return {
            "save_directory": save_directory,
            "gguf_directory": save_directory,
            "gguf_files": [str(gguf_file)],
            "modelfile_location": None,
            "want_full_precision": False,
            "is_vlm": False,
            "fix_bos_token": False,
        }

    class FakeHub:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            def record(*args, **kwargs):
                calls["hub"].append(name)
                return {"name": "user"} if name == "whoami" else None

            return record

    monkeypatch.setattr(unsloth_save, "unsloth_save_pretrained_gguf", fake_save_gguf)
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    return calls


def _as_fsdp1(monkeypatch, model):
    """Mark `model` FSDP1-wrapped the way the save code detects it, with no process group."""
    import torch.distributed.fsdp as fsdp

    class FakeFSDP(torch.nn.Module):
        pass

    monkeypatch.setattr(fsdp, "FullyShardedDataParallel", FakeFSDP)
    model.add_module("_fsdp1_unit", FakeFSDP())
    return model


def _generic_save(model, directory, **kwargs):
    return unsloth_save.unsloth_generic_save(
        model = model,
        tokenizer = None,
        save_directory = directory,
        save_method = "merged_16bit",
        **kwargs,
    )


def test_non_main_process_skips_the_merge(monkeypatch, tmp_path):
    calls = _counted_merge(monkeypatch)
    model = _tiny_peft_model()
    _generic_save(model, str(tmp_path / "main"), is_main_process = True)
    assert len(calls) == 1
    _generic_save(model, str(tmp_path / "other"), is_main_process = False)
    assert len(calls) == 1
    assert not (tmp_path / "other").exists()


def test_fsdp2_writer_inside_gather_ignores_the_flag(monkeypatch, tmp_path):
    """The gather already chose its writer, which need not be global rank 0: an
    `is_main_process = False` there must not veto the save."""
    calls = _counted_merge(monkeypatch)
    monkeypatch.setattr(fsdp2_save, "fsdp2_gather_active", lambda: True)
    model = _tiny_peft_model()
    _generic_save(model, str(tmp_path / "writer"), is_main_process = False)
    assert len(calls) == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_push_to_hub_merged_uploads_from_rank0_only(monkeypatch, tmp_path, rank):
    calls = _counted_merge(monkeypatch)
    _fake_ddp(monkeypatch, rank)
    out = unsloth_save.unsloth_generic_push_to_hub_merged(
        _tiny_peft_model(), "user/repo", None, token = "hf_x"
    )
    if rank == 0:
        assert len(calls) == 1 and calls[0]["push_to_hub"] is True
    else:
        assert out is None and calls == []


@pytest.mark.parametrize("rank", [0, 1])
def test_save_pretrained_merged_under_ddp_pushes_from_rank0_only(monkeypatch, tmp_path, rank):
    calls = _counted_merge(monkeypatch)
    _fake_ddp(monkeypatch, rank)
    model = _tiny_peft_model()
    unsloth_save.unsloth_generic_save_pretrained_merged(
        model, str(tmp_path / "local"), None, save_method = "merged_16bit"
    )
    assert len(calls) == 1 and calls[0]["push_to_hub"] is False
    out = unsloth_save.unsloth_generic_save_pretrained_merged(
        model,
        "user/repo",
        None,
        save_method = "merged_16bit",
        push_to_hub = True,
        token = "hf_x",
    )
    if rank == 0:
        assert len(calls) == 2 and calls[-1]["push_to_hub"] is True
    else:
        assert out is None and len(calls) == 1


@pytest.mark.parametrize("rank", [0, 1])
def test_push_to_hub_gguf_uploads_from_rank0_only(monkeypatch, tmp_path, rank):
    calls = _fake_gguf_push(monkeypatch, tmp_path)
    _fake_ddp(monkeypatch, rank)
    out = unsloth_save.unsloth_push_to_hub_gguf(
        _tiny_peft_model(), "user/repo", object(), token = "hf_x"
    )
    if rank == 0:
        assert calls["save"] == 1 and calls["hub"]
    else:
        assert out is None and calls["save"] == 0 and calls["hub"] == []


def test_save_pretrained_gguf_skips_everything_off_main(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(unsloth_save, "unsloth_generic_save", lambda **kwargs: ran.append(kwargs))
    out = unsloth_save.unsloth_save_pretrained_gguf(
        _tiny_peft_model(), str(tmp_path / "gguf"), object(), is_main_process = False
    )
    assert out is None and ran == []


def test_save_pretrained_gguf_inside_fsdp2_gather_ignores_the_flag(monkeypatch, tmp_path):
    """The same flag gate must yield to an FSDP2 gather already in progress."""
    monkeypatch.setattr(fsdp2_save, "fsdp2_gather_active", lambda: True)
    monkeypatch.setattr(unsloth_save, "_gguf_remote_code_approved", lambda *a, **k: True)
    monkeypatch.setattr(
        unsloth_save, "_preflight_gguf_disk", lambda **kwargs: (kwargs["save_directory"], True)
    )
    monkeypatch.setattr(unsloth_save, "_resolve_imatrix_file", lambda *a, **k: None)
    monkeypatch.setattr(unsloth_save, "fix_tokenizer_bos_token", lambda *a, **k: (False, None))
    monkeypatch.setattr(unsloth_save, "create_ollama_modelfile", lambda *a, **k: None)
    from unsloth import tokenizer_utils

    monkeypatch.setattr(tokenizer_utils, "_tokenizer_objects", lambda *a: [])
    merged, converted = [], []

    import inspect

    real_save = inspect.signature(unsloth_save.unsloth_generic_save)
    # bind(): the forwarded kwargs must be ones the real merge accepts.
    monkeypatch.setattr(
        unsloth_save,
        "unsloth_generic_save",
        lambda **kwargs: merged.append(real_save.bind(**kwargs)),
    )
    monkeypatch.setattr(
        unsloth_save,
        "save_to_gguf",
        lambda **kwargs: (converted.append(1) or ([str(tmp_path / "m.gguf")], False, False)),
    )
    out = unsloth_save.unsloth_save_pretrained_gguf(
        _tiny_peft_model(),
        str(tmp_path / "gguf"),
        object(),
        is_main_process = False,
        quantization_method = "q8_0",
    )
    assert len(merged) == 1 and converted == [1]
    assert out["gguf_files"] == [str(tmp_path / "m.gguf")]


def test_save_pretrained_gguf_on_fsdp1_keeps_every_rank(monkeypatch, tmp_path):
    """FSDP1 state dict hooks all-gather: a rank skipping the export would hang the writer."""
    monkeypatch.setattr(unsloth_save, "_gguf_remote_code_approved", lambda *a, **k: True)
    monkeypatch.setattr(
        unsloth_save, "_preflight_gguf_disk", lambda **kwargs: (kwargs["save_directory"], True)
    )
    monkeypatch.setattr(unsloth_save, "_resolve_imatrix_file", lambda *a, **k: None)
    monkeypatch.setattr(unsloth_save, "fix_tokenizer_bos_token", lambda *a, **k: (False, None))
    monkeypatch.setattr(unsloth_save, "create_ollama_modelfile", lambda *a, **k: None)
    from unsloth import tokenizer_utils

    monkeypatch.setattr(tokenizer_utils, "_tokenizer_objects", lambda *a: [])
    merged, converted = [], []

    import inspect

    real_save = inspect.signature(unsloth_save.unsloth_generic_save)
    # bind(): the forwarded kwargs must be ones the real merge accepts.
    monkeypatch.setattr(
        unsloth_save,
        "unsloth_generic_save",
        lambda **kwargs: merged.append(real_save.bind(**kwargs)),
    )
    monkeypatch.setattr(
        unsloth_save,
        "save_to_gguf",
        lambda **kwargs: (converted.append(1) or ([str(tmp_path / "m.gguf")], False, False)),
    )
    out = unsloth_save.unsloth_save_pretrained_gguf(
        _as_fsdp1(monkeypatch, _tiny_peft_model()),
        str(tmp_path / "gguf"),
        object(),
        is_main_process = False,
        quantization_method = "q8_0",
    )
    assert len(merged) == 1 and converted == [1]
    assert out["gguf_files"] == [str(tmp_path / "m.gguf")]


def test_push_to_hub_gguf_inside_fsdp2_gather_ignores_the_flag(monkeypatch, tmp_path):
    """An FSDP2 sub-mesh writer with is_main_process=False must still run push_to_hub_gguf."""
    monkeypatch.setattr(fsdp2_save, "fsdp2_gather_active", lambda: True)
    calls = _fake_gguf_push(monkeypatch, tmp_path)
    unsloth_save.unsloth_push_to_hub_gguf(
        _tiny_peft_model(), "user/repo", object(), token = "hf_x", is_main_process = False
    )
    assert calls["save"] == 1 and calls["hub"]


def test_full_model_inside_fsdp2_gather_ignores_the_flag(monkeypatch, tmp_path):
    """The non-PEFT branch (also the staged save of a merged Hub push) honours the gather too."""
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.setattr(fsdp2_save, "fsdp2_gather_active", lambda: True)
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            vocab_size = 32,
        )
    )
    _generic_save(model, str(tmp_path / "full"), is_main_process = False)
    assert (tmp_path / "full" / "config.json").exists()


class _Staged(Exception):
    pass


def test_staged_hub_save_runs_as_the_writer(monkeypatch):
    """The FSDP2 writer's staged save (full model, merge or adapter) must not see the false flag."""
    monkeypatch.setattr(fsdp2_save, "fsdp2_gather_active", lambda: True)
    monkeypatch.setattr(unsloth_save, "_determine_username", lambda *a: ("user/repo", "user"))
    monkeypatch.setattr(unsloth_save, "_refuse_private_push_to_public_repo", lambda *a, **k: None)
    monkeypatch.setattr(
        unsloth_save,
        "HfApi",
        type(
            "Api", (), {"__init__": lambda self, **k: None, "create_repo": lambda self, **k: None}
        ),
    )
    seen = []

    def staged(**kwargs):
        seen.append(kwargs["is_main_process"])
        raise _Staged

    monkeypatch.setattr(unsloth_save, "unsloth_generic_save", staged)
    with pytest.raises(_Staged):
        unsloth_save._push_merged_to_hub_revision(
            dict(
                model = None,
                is_main_process = False,
                token = "hf_x",
                save_directory = "user/repo",
                private = False,
                revision = None,
                create_pr = True,
                save_method = "lora",
            )
        )
    assert seen == [True]


def test_in_place_merges_still_run_on_every_rank(monkeypatch, tmp_path):
    """merged_4bit merges into the live model: a replica that skipped it would diverge from rank 0."""
    calls = _counted_merge(monkeypatch)
    _fake_ddp(monkeypatch, 1)
    model = _tiny_peft_model()
    unsloth_save.unsloth_generic_push_to_hub_merged(
        model, "user/repo", None, save_method = "merged_4bit_forced", token = "hf_x"
    )
    assert len(calls) == 1
    _generic_save(model, str(tmp_path / "local"), is_main_process = False)
    unsloth_save.unsloth_generic_save(
        model = model,
        tokenizer = None,
        save_directory = str(tmp_path / "inplace"),
        save_method = "merged_4bit_forced",
        is_main_process = False,
    )
    assert len(calls) == 2


def test_peft_merge_on_fsdp1_keeps_every_rank(monkeypatch, tmp_path):
    calls = _counted_merge(monkeypatch)
    model = _as_fsdp1(monkeypatch, _tiny_peft_model())
    _generic_save(model, str(tmp_path / "fsdp1"), is_main_process = False)
    assert len(calls) == 1


def _counted_lora_gguf(monkeypatch):
    """_unsloth_save_lora_gguf -> call recorder: no adapter staging or llama.cpp subprocess."""
    calls = []
    monkeypatch.setattr(
        unsloth_save, "_unsloth_save_lora_gguf", lambda *a, **k: calls.append(k) or "gguf"
    )
    return calls


@pytest.mark.parametrize("rank", [0, 1])
def test_push_to_hub_ggml_uploads_from_rank0_only(monkeypatch, rank):
    """The GGML LoRA push gates like push_to_hub_gguf: rank 0 alone converts and uploads."""
    calls = _counted_lora_gguf(monkeypatch)
    _fake_ddp(monkeypatch, rank)
    out = unsloth_save.unsloth_convert_lora_to_ggml_and_push_to_hub(
        _tiny_peft_model(), object(), "user/repo", token = "hf_x"
    )
    if rank == 0:
        assert calls and out == "gguf"
    else:
        assert out is None and calls == []


@pytest.mark.parametrize("rank", [0, 1])
def test_save_pretrained_ggml_skips_everything_off_main(monkeypatch, tmp_path, rank):
    """Same gate as save_pretrained_gguf: a non-main rank never converts into the shared dir."""
    calls = _counted_lora_gguf(monkeypatch)
    _fake_ddp(monkeypatch, rank)
    out = unsloth_save.unsloth_convert_lora_to_ggml_and_save_locally(
        _tiny_peft_model(),
        str(tmp_path / "ggml"),
        object(),
        is_main_process = (rank == 0),
    )
    if rank == 0:
        assert calls and out == "gguf"
    else:
        assert out is None and calls == []


def test_save_pretrained_ggml_inside_fsdp2_gather_ignores_the_flag(monkeypatch, tmp_path):
    """An FSDP2 writer with is_main_process=False must still run the GGML export."""
    calls = _counted_lora_gguf(monkeypatch)
    monkeypatch.setattr(fsdp2_save, "fsdp2_gather_active", lambda: True)
    out = unsloth_save.unsloth_convert_lora_to_ggml_and_save_locally(
        _tiny_peft_model(), str(tmp_path / "ggml"), object(), is_main_process = False
    )
    assert calls and out == "gguf"
