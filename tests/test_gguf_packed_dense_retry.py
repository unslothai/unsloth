# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import pytest

from unsloth.models import gguf_packed as gp


def _transformers_refusal(arch, quoted = False):
    if quoted:
        return ValueError(f"GGUF architecture {arch!r} is not supported yet. Supported: ['llama'].")
    return ValueError(f"GGUF model with architecture {arch} is not supported yet.")


def _as_the_loader_raises(arch):
    try:
        try:
            raise _transformers_refusal(arch)
        except Exception:
            raise ValueError(
                "`unsloth/Qwen3.8-Flash-Next-GGUF` is not supported yet in `transformers==5.18.0`.\n"
                "Please update transformers via `pip install --upgrade transformers` and try again."
            )
    except ValueError as error:
        return error


@pytest.mark.parametrize("quoted", [False, True])
def test_arch_read_from_either_wording_and_the_context(quoted):
    assert gp.packed_only_gguf_arch(_transformers_refusal("qwen4exp", quoted)) == "qwen4exp"
    assert gp.packed_only_gguf_arch(_as_the_loader_raises("qwen4exp")) == "qwen4exp"
    assert gp.packed_only_gguf_arch(_as_the_loader_raises("deepseek41")) == "deepseek41"


def test_other_errors_are_not_retried():
    assert gp.packed_only_gguf_arch(_as_the_loader_raises("someunknownarch")) is None
    assert gp.packed_only_gguf_arch(ValueError("ggml type 99 is not supported yet.")) is None
    assert gp.packed_only_gguf_arch(OSError("no file named config.json")) is None
    assert gp.gguf_packed_retry_kwargs(OSError("offline"), {"gguf_file": "a.gguf"}) is None


@pytest.fixture
def scope(monkeypatch):
    calls = []
    monkeypatch.setattr(gp, "gguf_packed_supported", lambda: None)
    monkeypatch.setattr(gp, "restore_gguf_rope_freqs", lambda *a, **k: None)
    monkeypatch.setattr(gp, "adapter_base", lambda *a, **k: None)

    @gp.gguf_packed_config_scope
    def from_pretrained(model_name, **kwargs):
        calls.append(dict(kwargs))
        if not kwargs.get(gp.GGUF_PACKED_KWARG):
            raise _as_the_loader_raises("qwen4exp")
        return "model", "tokenizer"

    return from_pretrained, calls


def test_dense_request_loads_packed(scope, capsys):
    from_pretrained, calls = scope
    out = from_pretrained("unsloth/Qwen3.8-Flash-Next-GGUF", gguf_file = "Q8_0/x-00001-of-00006.gguf")
    assert out == ("model", "tokenizer")
    assert [c.get(gp.GGUF_PACKED_KWARG) for c in calls] == [None, True]
    assert calls[1]["gguf_file"] == "Q8_0/x-00001-of-00006.gguf"
    assert "gguf_packed = True" in capsys.readouterr().out


def test_explicit_dense_says_how_to_load(scope):
    from_pretrained, calls = scope
    with pytest.raises(ValueError, match = r"`qwen4exp` GGUF.*drop gguf_packed = False"):
        from_pretrained("repo", gguf_file = "x.gguf", gguf_packed = False)
    assert len(calls) == 1


@pytest.mark.parametrize("flag", ["full_finetuning", "fast_inference", "load_in_fp8"])
def test_packed_only_refuses_what_packed_cannot_do(scope, flag):
    from_pretrained, calls = scope
    with pytest.raises(NotImplementedError, match = rf"`qwen4exp` GGUF.*does not support {flag}"):
        from_pretrained("repo", gguf_file = "x.gguf", **{flag: True})
    assert len(calls) == 1


def test_old_transformers_names_the_minimum(scope, monkeypatch):
    from_pretrained, calls = scope
    monkeypatch.setattr(
        gp, "gguf_packed_supported", lambda: "transformers 4.57.6 is older than 5.18.0"
    )
    with pytest.raises(ImportError, match = rf"transformers>={gp.GGUF_PACKED_MIN_TRANSFORMERS}"):
        from_pretrained("repo", gguf_file = "x.gguf")
    assert len(calls) == 1


def test_unrelated_dense_failure_is_unchanged(monkeypatch):
    monkeypatch.setattr(gp, "restore_gguf_rope_freqs", lambda *a, **k: None)
    monkeypatch.setattr(gp, "adapter_base", lambda *a, **k: None)
    calls = []

    @gp.gguf_packed_config_scope
    def from_pretrained(model_name, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match = "CUDA out of memory"):
        from_pretrained("repo", gguf_file = "x.gguf")
    assert len(calls) == 1


def test_arch_names_without_the_mappings(monkeypatch):
    import sys

    known = gp._packed_config_archs()
    assert {"qwen4exp", "deepseek41", "inkling2"} <= known
    monkeypatch.setitem(sys.modules, "unsloth.models.gguf_packed_archs", None)
    assert gp._packed_config_archs() == known
    assert gp.packed_only_gguf_arch(_as_the_loader_raises("qwen4exp")) == "qwen4exp"


_DENSE_NOTE = "and the model loads in 16bit"


@pytest.fixture
def scope_with_note(monkeypatch):
    """The fake loader runs the real dense-load steps around the note: gguf_drop_bitsandbytes (load_in_4bit is
    the default), then AutoConfig on the GGUF (hooked like the real loader's), then the weights."""
    import types

    import transformers

    from unsloth.models._utils import gguf_drop_bitsandbytes

    monkeypatch.setattr(gp, "gguf_packed_supported", lambda: None)
    monkeypatch.setattr(gp, "restore_gguf_rope_freqs", lambda *a, **k: None)
    monkeypatch.setattr(gp, "adapter_base", lambda *a, **k: None)
    monkeypatch.setattr(gp, "_AUTOCONFIG_HOOKED", [])
    readable = {"ok": True}

    def config(name, *args, **kwargs):
        if not readable["ok"]:
            raise _transformers_refusal("qwen4exp")
        return types.SimpleNamespace(gguf_file = kwargs.get("gguf_file"))

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", config)

    @gp.gguf_packed_config_scope
    def from_pretrained(model_name, **kwargs):
        gguf_drop_bitsandbytes(
            kwargs.get("gguf_file"), True, False, gguf_packed = bool(kwargs.get(gp.GGUF_PACKED_KWARG))
        )
        try:
            transformers.AutoConfig.from_pretrained(model_name)
        except Exception:
            if not kwargs.get(gp.GGUF_PACKED_KWARG):
                raise _as_the_loader_raises("qwen4exp")
        print("loading the weights")
        return "model", "tokenizer"

    return from_pretrained, readable


def test_a_load_retried_packed_prints_no_16bit_note(scope_with_note, capsys):
    """The retried packed load keeps the GGUF's blocks: "load_in_4bit is ignored, loads in 16bit" was wrong there."""
    from_pretrained, readable = scope_with_note
    readable["ok"] = False
    assert from_pretrained("unsloth/Qwen3.8-Flash-Next-GGUF", gguf_file = "x.gguf") == (
        "model",
        "tokenizer",
    )
    out = capsys.readouterr().out
    assert "loading it with gguf_packed = True" in out
    assert _DENSE_NOTE not in out


def test_a_dense_load_prints_its_16bit_note_before_the_weights(scope_with_note, capsys):
    from_pretrained, readable = scope_with_note
    from_pretrained("unsloth/Qwen3-0.6B-GGUF", gguf_file = "x.gguf")
    out = capsys.readouterr().out
    assert out.count(_DENSE_NOTE) == 1
    assert out.index(_DENSE_NOTE) < out.index("loading the weights")
    from unsloth.models._utils import gguf_drop_bitsandbytes

    assert gguf_drop_bitsandbytes("x.gguf", True, False) == (False, False)
    assert _DENSE_NOTE in capsys.readouterr().out


def test_a_failed_dense_load_still_prints_its_note(scope_with_note, capsys, monkeypatch):
    from_pretrained, readable = scope_with_note
    monkeypatch.setattr(gp, "gguf_packed_retry_kwargs", lambda error, kwargs, stop = None: None)
    readable["ok"] = False
    with pytest.raises(ValueError):
        from_pretrained("repo", gguf_file = "x.gguf")
    assert capsys.readouterr().out.count(_DENSE_NOTE) == 1


def test_adapter_gguf_record_reads_unsloth_and_studio_records(tmp_path):
    import json

    from unsloth._gguf_load import ADAPTER_GGUF_RECORD, adapter_gguf_load_kwargs

    base = tmp_path / "base"
    (base / "UD-IQ1_S").mkdir(parents = True)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {"base_model_name_or_path": str(base), "peft_type": "LORA"}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    assert adapter_gguf_load_kwargs(str(adapter)) is None
    # Unsloth's own record, beside adapter_config.json.
    (adapter / ADAPTER_GGUF_RECORD).write_text(
        json.dumps({"gguf_file": "UD-IQ1_S/m-00001-of-00003.gguf", "gguf_packed": True})
    )
    assert adapter_gguf_load_kwargs(str(adapter)) == {
        "gguf_file": "UD-IQ1_S/m-00001-of-00003.gguf",
        "gguf_packed": True,
    }
    (adapter / ADAPTER_GGUF_RECORD).unlink()
    # Studio's absolute path: inside the base folder, or inside a Hub snapshot.
    config["unsloth_gguf_file"] = str(base / "UD-IQ1_S" / "m-00001-of-00003.gguf")
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    assert adapter_gguf_load_kwargs(str(adapter)) == {
        "gguf_file": "UD-IQ1_S/m-00001-of-00003.gguf",
        "gguf_packed": True,
    }
    config["base_model_name_or_path"] = "unsloth/Qwen3.8-Flash-Next-GGUF"
    config["unsloth_gguf_file"] = (
        "/h/hub/models--unsloth--Qwen3.8-Flash-Next-GGUF/snapshots/abc123/UD-IQ1_S/m-00001-of-00003.gguf"
    )
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    assert adapter_gguf_load_kwargs(str(adapter))["gguf_file"] == "UD-IQ1_S/m-00001-of-00003.gguf"
    # A file outside the base folder is not this base's.
    config["base_model_name_or_path"] = str(base)
    config["unsloth_gguf_file"] = str(tmp_path / "elsewhere.gguf")
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    assert adapter_gguf_load_kwargs(str(adapter)) is None


def test_gguf_only_hint_sees_a_local_base_quantization_subfolders(tmp_path):
    from unsloth._gguf_load import gguf_only_base_hint

    base = tmp_path / "base"
    (base / "UD-IQ1_S").mkdir(parents = True)
    (base / "UD-IQ1_S" / "m-00001-of-00003.gguf").write_bytes(b"")
    (base / ".cache").mkdir()
    (base / ".cache" / "x.safetensors").write_bytes(b"")
    assert "UD-IQ1_S/m-00001-of-00003.gguf" in gguf_only_base_hint(str(base)).replace("\\", "/")
    (base / "BF16").mkdir()
    (base / "BF16" / "model.safetensors").write_bytes(b"")
    assert gguf_only_base_hint(str(base)) is None


def test_offline_reload_uses_a_cached_recorded_gguf(tmp_path, monkeypatch):
    import json

    import huggingface_hub

    from unsloth._gguf_load import ADAPTER_GGUF_RECORD, recorded_gguf_retry_kwargs

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", offline)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/m-GGUF", "peft_type": "LORA"})
    )
    (adapter / ADAPTER_GGUF_RECORD).write_text(
        json.dumps({"gguf_file": "UD-IQ1_S/m-00001-of-00003.gguf", "gguf_packed": True})
    )
    cache = tmp_path / "hub"
    kwargs = {"cache_dir": str(cache), "local_files_only": True}
    assert recorded_gguf_retry_kwargs(str(adapter), kwargs) is None
    repo = cache / "models--org--m-GGUF"
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text("abc123")
    (repo / "snapshots" / "abc123" / "UD-IQ1_S").mkdir(parents = True)
    (repo / "snapshots" / "abc123" / "UD-IQ1_S" / "m-00001-of-00003.gguf").write_bytes(b"")
    assert recorded_gguf_retry_kwargs(str(adapter), kwargs) == {
        **kwargs,
        "gguf_file": "UD-IQ1_S/m-00001-of-00003.gguf",
        "gguf_packed": True,
    }
    assert (
        recorded_gguf_retry_kwargs(str(adapter), {**kwargs, "gguf_packed": False})["gguf_packed"]
        is False
    )


def test_gguf_load_record_keeps_the_subfolder():
    import types

    from unsloth.models import gguf_packed as gp

    model = types.SimpleNamespace()
    gp._remember_gguf_load(model, "m.gguf")
    assert model._unsloth_gguf_load_args["gguf_file"] == "m.gguf"
    gp._remember_gguf_load(model, "m.gguf", "Q4/")
    assert model._unsloth_gguf_load_args["gguf_file"] == "Q4/m.gguf"


def test_recorded_gguf_retry_forgets_the_failed_config_probe(monkeypatch):
    from unsloth.models import gguf_packed as gp
    from unsloth.models.loader_utils import _LOAD_PROBE_MEMO

    memo = {"failed base probe": (None, OSError("config"))}
    token = _LOAD_PROBE_MEMO.set(memo)
    calls = []

    def load(model_name, **kwargs):
        calls.append((dict(memo), kwargs.get("gguf_file")))
        if not kwargs.get("gguf_file"):
            raise OSError("no config.json")
        return "model"

    retry = {"gguf_file": "m.gguf", "gguf_packed": True}
    monkeypatch.setattr(gp, "recorded_gguf_retry_kwargs", lambda name, kwargs: retry)
    monkeypatch.setattr(gp, "_install_autoconfig_hook", lambda: None)
    monkeypatch.setattr(gp, "adapter_base", lambda *a, **k: None)
    monkeypatch.setattr(gp, "restore_gguf_rope_freqs", lambda *a, **k: None)
    monkeypatch.setattr(gp, "_remember_gguf_load", lambda *a, **k: None)
    try:
        assert gp.gguf_packed_config_scope(load)("adapter") == "model"
    finally:
        _LOAD_PROBE_MEMO.reset(token)
    assert calls[-1] == ({}, "m.gguf")
