# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FastFlowLM Q4NX export for the AMD NPU, with the converter stubbed."""

from __future__ import annotations

import weakref

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_export_gguf_discovery import _backend, _gguf  # noqa: E402


_HF_TOKENIZER = {"added_tokens": [{"id": 7, "content": "<|im_end|>"}], "model": {"vocab": {}}}


class _Tokenizer:
    def save_pretrained(self, path):
        path = Path(path)
        (path / "tokenizer.json").write_text(json.dumps(_HF_TOKENIZER))
        (path / "tokenizer_config.json").write_text(
            '{"eos_token": "<|im_end|>", "bos_token": null}'
        )
        for name in ("chat_template.jinja", "special_tokens_map.json"):
            (path / name).write_text(f"hf {name}")


class _Model:
    # like Phi-4-mini: the chat-turn stop id is only in generation_config
    generation_config = type("G", (), {"eos_token_id": [7, 9]})()

    def __init__(self):
        self.calls = 0

    def save_pretrained_gguf(self, model_save_path, tokenizer, quantization_method):
        self.calls += 1
        out = Path(model_save_path)
        out.mkdir(parents = True)
        (out / "config.json").write_text('{"model_type": "qwen3"}')
        quants = (
            quantization_method if isinstance(quantization_method, list) else [quantization_method]
        )
        return {"gguf_files": [str(_gguf(out / f"Model.{q.upper()}.gguf")) for q in quants]}


def _fake_converter(
    export_mod,
    monkeypatch,
    calls,
    fail = False,
    configs = None,
    mismatched = (),
):
    configs = [] if configs is None else configs

    def convert(
        gguf_path,
        out_dir,
        config = None,
    ):
        if fail:
            raise RuntimeError("unsupported architecture")
        calls.append(Path(gguf_path).name)
        configs.append(config)
        if Path(gguf_path).name in mismatched:
            raise export_mod.q4nx.SourceMismatch(f"{Path(gguf_path).name} does not fit")
        out_dir.mkdir(parents = True, exist_ok = True)
        (out_dir / "model.q4nx").write_bytes(b"q4nx")
        (out_dir / "tokenizer.json").write_text('{"added_tokens": []}')

    monkeypatch.setattr(export_mod.q4nx, "convert_gguf_to_q4nx", convert)


def test_q4nx_folder_matches_the_flm_layout(monkeypatch, tmp_path):
    model = _Model()
    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, model)
    backend.current_tokenizer = _Tokenizer()
    calls, configs = [], []
    _fake_converter(export_mod, monkeypatch, calls, configs = configs)

    success, message, output_path = backend.export_gguf(
        str(save_dir), ["q8_0", "q4_1", "q4_k_m"], npu_q4nx = True
    )

    assert success is True, message
    assert calls == ["Model.Q4_1.gguf"]
    assert configs == [{"model_type": "qwen3"}]
    q4nx = save_dir / "npu-q4nx"
    # no config.json: copied over a catalog model it would drop FLM's flm_version
    assert sorted(p.name for p in q4nx.iterdir()) == [
        "chat_template.jinja",
        "model.q4nx",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    assert json.loads((q4nx / "tokenizer.json").read_text()) == _HF_TOKENIZER
    tokenizer_config = json.loads((q4nx / "tokenizer_config.json").read_text())
    assert tokenizer_config["eos_token_id"] == [7, 9]
    assert output_path == str(save_dir.resolve())


def test_no_q4nx_source_quant_fails_before_exporting(monkeypatch, tmp_path):
    model = _Model()
    _m, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, model)

    success, message, output_path = backend.export_gguf(str(save_dir), ["q8_0"], npu_q4nx = True)

    assert success is False
    assert "Q4_0, Q4_1 or Q4_K_M" in message
    assert model.calls == 0
    assert output_path is None


def test_a_failed_conversion_keeps_and_reports_the_ggufs(monkeypatch, tmp_path):
    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, _Model())
    backend.current_tokenizer = _Tokenizer()
    _fake_converter(export_mod, monkeypatch, [], fail = True)

    success, message, output_path = backend.export_gguf(str(save_dir), "q4_0", npu_q4nx = True)

    assert success is False
    assert "GGUF files were saved" in message and "unsupported architecture" in message
    assert (save_dir / "Model.Q4_0.gguf").is_file()
    assert output_path == str(save_dir.resolve())


def test_without_the_flag_nothing_is_converted(monkeypatch, tmp_path):
    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, _Model())
    calls = []
    _fake_converter(export_mod, monkeypatch, calls)

    success, message, _out = backend.export_gguf(str(save_dir), "q4_1")

    assert success is True, message
    assert calls == []
    assert not (save_dir / "npu-q4nx").exists()


def _real_gguf(
    path: Path,
    architecture: str,
    vocab: int = 0,
    template = None,
) -> str:
    import gguf

    path.parent.mkdir(parents = True, exist_ok = True)
    writer = gguf.GGUFWriter(str(path), architecture)
    if vocab:
        writer.add_token_list([f"t{i}" for i in range(vocab)])
        writer.add_token_scores([0.0] * vocab)
    if template is not None:
        writer.add_chat_template(template)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


@pytest.mark.parametrize(
    "architecture, expected",
    [("llama", "Q4_0"), ("qwen3", "Q4_0"), ("qwen35", "Q4_K_M"), ("qwen35moe", "Q4_K_M")],
)
def test_source_prefers_a_quant_the_converter_packs_directly(
    monkeypatch, tmp_path, architecture, expected
):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    ggufs = [_real_gguf(tmp_path / f"M.{q}.gguf", architecture) for q in ("Q4_0", "Q4_K_M", "Q8_0")]
    chosen = export_mod.q4nx.source_ggufs(ggufs, ["q8_0", "q4_k_m", "q4_0"])
    assert chosen[0] == str(tmp_path / f"M.{expected}.gguf")
    assert len(chosen) == 2
    assert export_mod.q4nx.source_ggufs(ggufs, ["q8_0"]) == []


def test_a_source_that_does_not_fit_the_model_falls_to_the_next(monkeypatch, tmp_path):
    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, _Model())
    backend.current_tokenizer = _Tokenizer()
    calls = []
    _fake_converter(export_mod, monkeypatch, calls, mismatched = {"Model.Q4_0.gguf"})

    success, message, _out = backend.export_gguf(str(save_dir), ["q4_0", "q4_1"], npu_q4nx = True)

    assert success is True, message
    assert calls == ["Model.Q4_0.gguf", "Model.Q4_1.gguf"]
    assert (save_dir / "npu-q4nx" / "model.q4nx").is_file()


def test_when_no_source_fits_the_last_refusal_is_reported(monkeypatch, tmp_path):
    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, _Model())
    backend.current_tokenizer = _Tokenizer()
    calls = []
    _fake_converter(
        export_mod, monkeypatch, calls, mismatched = {"Model.Q4_0.gguf", "Model.Q4_1.gguf"}
    )

    success, message, output_path = backend.export_gguf(
        str(save_dir), ["q4_0", "q4_1"], npu_q4nx = True
    )

    assert success is False
    assert "GGUF files were saved" in message and "Model.Q4_1.gguf does not fit" in message
    assert calls == ["Model.Q4_0.gguf", "Model.Q4_1.gguf"]
    assert not (save_dir / "npu-q4nx").exists()
    assert output_path == str(save_dir.resolve())


def test_source_falls_back_to_a_requantized_q4_k_m(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    ggufs = [_real_gguf(tmp_path / f"M.{q}.gguf", "llama") for q in ("Q4_K_M", "Q8_0")]
    assert export_mod.q4nx.source_ggufs(ggufs, ["q8_0", "q4_k_m"]) == [ggufs[0]]


def test_header_reads_skip_the_vocab_without_gguf_reader(monkeypatch, tmp_path):
    import gguf

    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    path = _real_gguf(tmp_path / "M.Q4_0.gguf", "qwen35", vocab = 5000, template = "{{ chat }}")

    def _no_full_parse(*_a, **_k):
        raise AssertionError("GGUFReader parses every vocab array")

    monkeypatch.setattr(gguf, "GGUFReader", _no_full_parse)
    assert export_mod.q4nx._gguf_architecture(path) == "qwen35"
    assert export_mod.q4nx._gguf_chat_template(Path(path)) == "{{ chat }}"
    assert export_mod.q4nx._gguf_architecture(str(tmp_path / "missing.gguf")) == ""


def _stub_installer(
    export_mod,
    monkeypatch,
    tmp_path,
    architecture = "qwen3",
):
    """Installer stub recording which pinned converter each architecture asked for."""
    real = export_mod.q4nx._installer()
    installed = []

    class _Installer:
        converter_for_architecture = staticmethod(real.converter_for_architecture)

        @staticmethod
        def install(root, name):
            installed.append(name)
            script = tmp_path / name / "convert.py"
            script.parent.mkdir(exist_ok = True)
            return script

    monkeypatch.setattr(export_mod.q4nx, "_installer", lambda: _Installer)
    monkeypatch.setattr(export_mod.q4nx, "_gguf_architecture", lambda _p: architecture)
    monkeypatch.setattr(export_mod.q4nx, "_has_merged_linear_attention", lambda _p: False)
    monkeypatch.setattr(export_mod.q4nx, "require_converter_deps", lambda: None)
    return installed


def _fake_popen(
    export_mod,
    monkeypatch,
    returncode = 0,
    stderr = "",
):
    ran = {}

    class _Popen:
        def __init__(self, cmd, cwd, **kwargs):
            ran.update(cmd = cmd, cwd = cwd, preexec_fn = kwargs.get("preexec_fn"), env = kwargs.get("env"))
            self.returncode = returncode
            if returncode == 0:
                (Path(cmd[4]) / "model.q4nx").write_bytes(b"q4nx")

        def communicate(self):
            return None, stderr

    monkeypatch.setattr(export_mod.q4nx.subprocess, "Popen", _Popen)
    return ran


@pytest.mark.parametrize(
    "architecture, converter", [("qwen3", "q4nx"), ("llama", "q4nx"), ("qwen35", "q4k")]
)
def test_converter_runs_in_this_interpreter(monkeypatch, tmp_path, architecture, converter):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    installed = _stub_installer(export_mod, monkeypatch, tmp_path, architecture)
    ran = _fake_popen(export_mod, monkeypatch)
    out = tmp_path / "out"
    export_mod.q4nx.convert_gguf_to_q4nx("/x/M.Q4_1.gguf", out)

    assert installed == [converter]
    assert ran["cmd"][:2] == [sys.executable, "-c"]
    assert ran["cmd"][3:] == ["/x/M.Q4_1.gguf", str(out)]
    assert ran["cwd"] == str(tmp_path / converter)
    assert ran["env"]["PYTHONIOENCODING"] == "utf-8"
    if sys.platform.startswith("linux"):
        assert callable(ran["preexec_fn"])


@pytest.mark.parametrize(
    "architecture, config, family",
    [
        ("qwen35", {"model_type": "qwen3_5"}, ["Qwen3.5"]),
        ("qwen35", {"model_type": "qwen3_5_text"}, ["Qwen3.5"]),
        ("qwen35", {"model_type": "minicpmv4_6"}, []),
        ("qwen35", None, []),
        ("qwen35moe", {"model_type": "qwen3_5_moe"}, []),
        ("qwen3", {"model_type": "qwen3_5"}, []),
    ],
)
def test_qwen35_fine_tunes_name_their_family(monkeypatch, tmp_path, architecture, config, family):
    # A fine-tune's GGUF is named "Model", which the q4k converter cannot size by itself.
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _stub_installer(export_mod, monkeypatch, tmp_path, architecture)
    ran = _fake_popen(export_mod, monkeypatch)
    out = tmp_path / "out"
    export_mod.q4nx.convert_gguf_to_q4nx("/x/M.Q4_K_M.gguf", out, config)
    assert ran["cmd"][3:] == ["/x/M.Q4_K_M.gguf", str(out), *family]


def test_merged_linear_attention_is_refused_before_converting(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _stub_installer(export_mod, monkeypatch, tmp_path, "qwen35")
    monkeypatch.setattr(export_mod.q4nx, "_has_merged_linear_attention", lambda _p: True)
    ran = _fake_popen(export_mod, monkeypatch)
    with pytest.raises(RuntimeError, match = "merged"):
        export_mod.q4nx.convert_gguf_to_q4nx("/x/M.Q4_K_M.gguf", tmp_path / "out")
    assert ran == {}


@pytest.mark.parametrize(
    "names, merged",
    [
        (["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"], False),
        (["blk.0.attn_qkv_gate.weight"], True),
        (["blk.3.ssm_beta_alpha.weight"], True),
    ],
)
def test_merged_linear_attention_is_read_from_tensor_names(monkeypatch, names, merged):
    import types

    from core.export import q4nx

    reader = types.SimpleNamespace(tensors = [types.SimpleNamespace(name = n) for n in names])
    monkeypatch.setitem(sys.modules, "gguf", types.SimpleNamespace(GGUFReader = lambda _p: reader))
    assert q4nx._has_merged_linear_attention("m.gguf") is merged


def _fake_q4nx_package(root):
    pkg = root / "q4nx"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "import json, sys\n"
        "class _C:\n"
        "    def __init__(self, family): self.family = family\n"
        "    def convert(self, q4nx_path, weights_type):\n"
        "        open(q4nx_path + '/ran.json', 'w').write(json.dumps([self.family, weights_type]))\n"
        "def create_converter(path, family): return _C(family)\n"
    )
    (pkg / "constants.py").write_text("ModelArchNames = {'Q08': ['qwen35-0.8B', 'qwen3.5-0.8B']}\n")
    (pkg / "model_converter.py").write_text(
        "def _resolve_qwen35(reader, basename, name):\n"
        "    assert (reader, basename, name) == ('R', 'Qwen3.5', None)\n"
        "    return 'Q08'\n"
    )
    (pkg / "gguf_tensor.py").write_text("class GGUFTensor:\n    def unpack(self, target): pass\n")
    (root / "gguf.py").write_text(
        "import enum\n"
        "GGMLQuantizationType = enum.Enum('T', 'Q4_0 Q4_1 Q4_K Q8_0')\n"
        "GGUFReader = lambda path: 'R'\n"
    )


@pytest.mark.parametrize("extra, family", [([], ""), (["Qwen3.5"], "qwen35-0.8B")])
def test_the_converter_script_maps_the_family_hint(tmp_path, extra, family):
    import subprocess

    from core.export import q4nx

    _fake_q4nx_package(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    subprocess.run(
        [sys.executable, "-c", q4nx._RUN_CONVERTER, "m.gguf", str(out), *extra],
        cwd = tmp_path,
        check = True,
    )
    assert json.loads((out / "ran.json").read_text()) == [family, "language"]


def test_a_symlinked_output_folder_is_refused(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = tmp_path / "exports" / "M.Q4_1-q4nx"
    link.parent.mkdir()
    link.symlink_to(elsewhere, target_is_directory = True)

    with pytest.raises(RuntimeError, match = "symlink"):
        with export_mod.q4nx.staged_output(link) as staging:
            (staging / "model.q4nx").write_bytes(b"q4nx")
    assert list(elsewhere.iterdir()) == []


def test_a_symlink_planted_during_conversion_is_refused_at_publish(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "model.q4nx").write_bytes(b"someone else's")
    out = tmp_path / "exports" / "M.Q4_1-q4nx"

    with pytest.raises(RuntimeError, match = "symlink"):
        with export_mod.q4nx.staged_output(out) as staging:
            (staging / "model.q4nx").write_bytes(b"q4nx")
            out.symlink_to(elsewhere, target_is_directory = True)
    assert (elsewhere / "model.q4nx").read_bytes() == b"someone else's"


def test_a_reconversion_replaces_the_previous_model_files(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    out = tmp_path / "out"
    out.mkdir()
    for stale in ("chat_template.jinja", "config.json", "model.q4nx", "notes.txt"):
        (out / stale).write_text("previous model")

    with export_mod.q4nx.staged_output(out) as staging:
        (staging / "model.q4nx").write_bytes(b"new")

    assert sorted(p.name for p in out.iterdir()) == ["model.q4nx", "notes.txt"]
    assert (out / "model.q4nx").read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".out-")] == []


def test_a_failed_reconversion_keeps_the_previous_export(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.q4nx").write_bytes(b"previous")
    (out / "tokenizer_config.json").write_text("previous")

    with pytest.raises(RuntimeError, match = "converter died"):
        with export_mod.q4nx.staged_output(out) as staging:
            (staging / "model.q4nx").write_bytes(b"partial")
            raise RuntimeError("converter died")

    assert (out / "model.q4nx").read_bytes() == b"previous"
    assert (out / "tokenizer_config.json").read_text() == "previous"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".out-")] == []


def test_converter_failure_names_its_last_stderr_line(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _stub_installer(export_mod, monkeypatch, tmp_path)

    _fake_popen(
        export_mod,
        monkeypatch,
        returncode = 1,
        stderr = "Traceback ...\nValueError: Unsupported model architecture: mistral3\n",
    )

    with pytest.raises(RuntimeError, match = "Unsupported model architecture: mistral3"):
        export_mod.q4nx.convert_gguf_to_q4nx("/x/M.Q4_1.gguf", tmp_path / "out")


def test_missing_converter_deps_fail_before_installing(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    q4nx = export_mod.q4nx
    real_find_spec = q4nx.importlib.util.find_spec
    monkeypatch.setattr(
        q4nx.importlib.util,
        "find_spec",
        lambda name, *a: None if name in ("torch", "einops") else real_find_spec(name, *a),
    )
    monkeypatch.setattr(q4nx, "_installer", lambda: pytest.fail("installer must not run"))

    with pytest.raises(RuntimeError, match = "torch, einops"):
        q4nx.convert_gguf_to_q4nx("/x/M.Q4_1.gguf", tmp_path / "out")


def _base_folder(tmp_path, files):
    base = tmp_path / "base"
    base.mkdir()
    for name, text in files.items():
        (base / name).write_text(text)
    return base


def test_existing_gguf_takes_companions_from_the_base_model(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _fake_converter(export_mod, monkeypatch, calls := [], configs = (configs := []))
    monkeypatch.setattr(export_mod.q4nx, "_gguf_chat_template", lambda _p: "{{ gguf }}")
    tokenizer = json.dumps({"added_tokens": [{"id": 3, "content": "x"}]})
    base = _base_folder(
        tmp_path,
        {
            "config.json": '{"eos_token_id": 5}',
            "generation_config.json": '{"eos_token_id": [5, 6]}',
            "tokenizer.json": tokenizer,
            "tokenizer_config.json": '{"eos_token": "x"}',
        },
    )
    gguf = _gguf(tmp_path / "hub" / "Qwen3-0.6B-Q4_1.gguf")

    out = export_mod.q4nx.convert_existing_gguf(gguf, str(base), tmp_path / "exports")

    assert out == tmp_path / "exports" / "Qwen3-0.6B-Q4_1-q4nx"
    assert calls == ["Qwen3-0.6B-Q4_1.gguf"]
    assert configs == [{"eos_token_id": 5}]
    assert (out / "tokenizer.json").read_text() == tokenizer
    assert not (out / "config.json").exists()
    assert json.loads((out / "tokenizer_config.json").read_text())["eos_token_id"] == [3, 5, 6]
    assert (out / "chat_template.jinja").read_text() == "{{ gguf }}"


def test_existing_gguf_keeps_a_template_already_in_tokenizer_config(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _fake_converter(export_mod, monkeypatch, [])
    base = _base_folder(
        tmp_path,
        {"config.json": '{"eos_token_id": 2}', "tokenizer_config.json": '{"chat_template": "t"}'},
    )

    out = export_mod.q4nx.convert_existing_gguf(_gguf(tmp_path / "m.gguf"), str(base), tmp_path)

    assert not (out / "chat_template.jinja").exists()


def test_a_bos_token_gets_the_id_flm_requires(monkeypatch, tmp_path):
    q4nx = _backend(monkeypatch, tmp_path, object())[0].q4nx
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"added_tokens": [{"id": 128000, "content": "<|begin_of_text|>"}]})
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>"}'
    )

    q4nx.write_flm_tokenizer_config(tmp_path, {"eos_token_id": [128001, 128008, 128009]})

    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["bos_token_id"] == 128000
    assert config["eos_token_id"] == [128001, 128008, 128009]


def test_no_eos_id_anywhere_fails(monkeypatch, tmp_path):
    q4nx = _backend(monkeypatch, tmp_path, object())[0].q4nx
    (tmp_path / "tokenizer_config.json").write_text('{"eos_token": "<unknown>"}')
    with pytest.raises(RuntimeError, match = "end-of-sequence"):
        q4nx.write_flm_tokenizer_config(tmp_path, None, {})




def test_a_reconversion_removes_stale_source_and_generation_metadata(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    out = tmp_path / "out"
    out.mkdir()
    for stale in ("q4nx_source.json", "generation_config.json"):
        (out / stale).write_text("previous model")

    with export_mod.q4nx.staged_output(out) as staging:
        (staging / "model.q4nx").write_bytes(b"new")

    assert sorted(p.name for p in out.iterdir()) == ["model.q4nx"]


def test_unigram_vocab_entries_resolve_eos_and_bos_ids(monkeypatch, tmp_path):
    q4nx = _backend(monkeypatch, tmp_path, object())[0].q4nx
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [],
                "model": {"vocab": [["<bos>", 0.0], ["<eos>", 0.0], ["word", -1.0]]},
            }
        )
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bos_token": "<bos>", "eos_token": "<eos>"}'
    )

    q4nx.write_flm_tokenizer_config(tmp_path)

    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["bos_token_id"] == 0
    assert config["eos_token_id"] == [1]


def test_nested_vlm_text_config_supplies_eos_and_bos_ids(monkeypatch, tmp_path):
    q4nx = _backend(monkeypatch, tmp_path, object())[0].q4nx
    (tmp_path / "tokenizer.json").write_text('{"added_tokens": [], "model": {"vocab": {}}}')
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bos_token": "<bos>", "eos_token": "<eos>"}'
    )

    q4nx.write_flm_tokenizer_config(
        tmp_path,
        {"text_config": {"bos_token_id": 10, "eos_token_id": [11, 12]}},
    )

    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["bos_token_id"] == 10
    assert config["eos_token_id"] == [11, 12]

def test_standalone_conversions_do_not_overlap(monkeypatch, tmp_path):
    import threading
    import time

    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    active, overlaps = [0], []

    def convert(
        gguf_path,
        out_dir,
        config = None,
    ):
        active[0] += 1
        overlaps.append(active[0])
        time.sleep(0.2)
        out_dir.mkdir(parents = True, exist_ok = True)
        (out_dir / "model.q4nx").write_bytes(b"q4nx")
        active[0] -= 1

    monkeypatch.setattr(export_mod.q4nx, "convert_gguf_to_q4nx", convert)
    monkeypatch.setattr(export_mod.q4nx, "_gguf_chat_template", lambda _p: None)
    base = _base_folder(
        tmp_path, {"config.json": '{"eos_token_id": 2}', "tokenizer_config.json": "{}"}
    )
    gguf = _gguf(tmp_path / "m.gguf")
    threads = [
        threading.Thread(
            target = export_mod.q4nx.convert_existing_gguf,
            args = (gguf, str(base), tmp_path / f"out{i % 2}"),
        )
        for i in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert overlaps == [1, 1, 1]


def test_existing_gguf_without_tokenizer_config_fails_before_converting(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _fake_converter(export_mod, monkeypatch, calls := [])
    base = _base_folder(tmp_path, {"config.json": "{}"})

    try:
        export_mod.q4nx.convert_existing_gguf(_gguf(tmp_path / "m.gguf"), str(base), tmp_path)
    except RuntimeError as e:
        assert "tokenizer_config.json" in str(e)
    else:
        raise AssertionError("expected a RuntimeError")
    assert calls == []


@pytest.mark.parametrize("pruned", [True, False])
def test_q4nx_folder_carries_the_current_reap_report(monkeypatch, tmp_path, pruned):
    # The NPU folder is deployed on its own, so its pruning provenance travels with it; a stale
    # report from an earlier pruned conversion never survives an unpruned one.
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "core.export.reap", Path(__file__).resolve().parents[1] / "core/export/reap.py"
    )
    reap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reap)
    monkeypatch.setitem(sys.modules, "core.export.reap", reap)
    model = _Model()
    model._unsloth_reap_report = {"model.layers.0.mlp": [0, 2]}
    export_mod, backend, save_dir, _cwd = _backend(monkeypatch, tmp_path, model)
    backend.current_tokenizer = _Tokenizer()
    backend._reap_key = (0.5, 512, None) if pruned else None
    backend._reap_model = weakref.ref(model)
    _fake_converter(export_mod, monkeypatch, [])
    q4nx = save_dir / "npu-q4nx"
    q4nx.mkdir(parents = True)
    (q4nx / "reap_report.json").write_text('{"kept_experts": {"old": [1]}}')

    success, message, _ = backend.export_gguf(str(save_dir), ["q4_1"], npu_q4nx = True)

    assert success is True, message
    report = q4nx / "reap_report.json"
    assert report.is_file() is pruned
    if pruned:
        assert json.loads(report.read_text())["kept_experts"] == {"model.layers.0.mlp": [0, 2]}


def _gguf_with(path: Path, arch: str, layers: int, hidden: int, **extra) -> str:
    import gguf

    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_block_count(layers)
    writer.add_embedding_length(hidden)
    for key, value in extra.items():
        if isinstance(value, str):
            writer.add_string(key.format(arch = arch), value)
        else:
            writer.add_uint32(key.format(arch = arch), value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


_EXPERTS = "{arch}.expert_count"
_COMPAT = Path(__file__).parent / "fixtures" / "npu_compat"


@pytest.fixture(autouse = True)
def _fastflowlm_shapes(monkeypatch, tmp_path):
    """FastFlowLM's runnable shapes from the fixture catalog, never this host's install."""
    from core.inference import npu_compat

    flm = tmp_path / "flm-bin" / "flm"
    flm.parent.mkdir()
    (flm.parent / "model_list.json").write_bytes((_COMPAT / "flm" / "model_list.json").read_bytes())
    configs = json.loads((_COMPAT / "hf_configs.json").read_text(encoding = "utf-8"))
    shapes = npu_compat.flm_shapes(
        flm,
        tmp_path / "flm-models",
        tmp_path / "flm-cache.json",
        lambda url: configs.get(url.split("/FastFlowLM/")[1].split("/")[0]),
    )
    compat = npu_compat.build_compat(shapes, None)
    monkeypatch.setattr(npu_compat, "current", lambda install_converter = True: compat)
    return compat


@pytest.mark.parametrize(
    "arch, layers, hidden, extra, nearest",
    [
        ("llama", 80, 8192, {}, "Llama-3.1-8B"),  # Llama 3.3 70B
        ("llama", 40, 5120, {}, "Llama-3.1-8B"),  # phi-4 14B, Llama-format GGUF
        ("gemma4", 30, 2816, {_EXPERTS: 128}, "Gemma4-E4B-IT"),  # Gemma 4 26B-A4B
        ("gemma4", 60, 5376, {}, "Gemma4-12B-IT"),  # Gemma 4 31B
        ("qwen35moe", 48, 3072, {_EXPERTS: 256}, "Qwen3.6-35B-A3B"),  # 122B-A10B
        ("qwen35", 48, 6144, {"general.basename": "Qwen3.5-72B"}, "Qwen3.8-27B"),
        ("qwen3", 40, 5120, {}, "Qwen3-8B"),  # Qwen3 14B
    ],
)
def test_unsupported_geometry_is_refused_before_installing(
    monkeypatch, tmp_path, arch, layers, hidden, extra, nearest
):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    q4nx = export_mod.q4nx
    monkeypatch.setattr(q4nx, "require_converter_deps", lambda: None)
    monkeypatch.setattr(q4nx, "_installer", lambda: pytest.fail("installer must not run"))
    monkeypatch.setattr(q4nx, "_gguf_architecture", lambda _p: pytest.fail("full GGUF parse"))
    source = _gguf_with(tmp_path / "m.gguf", arch, layers, hidden, **extra)

    with pytest.raises(RuntimeError, match = "cannot be exported for the AMD NPU") as refused:
        q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")
    assert f"nearest first: {nearest}" in str(refused.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "arch, layers, hidden, extra, converter",
    [
        ("qwen35", 32, 4096, {}, "q4k"),  # Qwen3.5 9B
        ("qwen35", 33, 4096, {"{arch}.nextn_predict_layers": 1}, "q4k"),  # 9B with its MTP block
        ("qwen35", 40, 3072, {"general.basename": "Qwen3.5-Omni"}, "q4k"),
        ("qwen35moe", 40, 2048, {_EXPERTS: 256}, "q4k"),  # Qwen3.6 35B-A3B
        ("llama", 32, 4096, {}, "q4nx"),  # Llama 3.1 8B
        ("gpt-oss", 24, 2880, {_EXPERTS: 32}, "q4nx"),
        ("qwen35", 64, 5120, {"general.basename": "Qwen3.8-27B"}, "q4k"),  # a shape FLM runs
    ],
)
def test_supported_geometry_converts(monkeypatch, tmp_path, arch, layers, hidden, extra, converter):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    read_architecture = export_mod.q4nx._gguf_architecture
    installed = _stub_installer(export_mod, monkeypatch, tmp_path)
    monkeypatch.setattr(export_mod.q4nx, "_gguf_architecture", read_architecture)
    _fake_popen(export_mod, monkeypatch)
    source = _gguf_with(tmp_path / "m.gguf", arch, layers, hidden, **extra)

    export_mod.q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")
    assert installed == [converter]


def test_an_architecture_fastflowlm_has_no_kernels_for_is_refused(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    q4nx = export_mod.q4nx
    monkeypatch.setattr(q4nx, "require_converter_deps", lambda: None)
    monkeypatch.setattr(q4nx, "_installer", lambda: pytest.fail("installer must not run"))
    source = _gguf_with(tmp_path / "m.gguf", "lfm2", 16, 2048)

    with pytest.raises(RuntimeError, match = "has no NPU kernels for the lfm2 architecture"):
        q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")


def test_without_fastflowlm_installed_the_converter_decides(monkeypatch, tmp_path):
    from core.inference import npu_compat

    unknown = npu_compat.build_compat(None, None)
    monkeypatch.setattr(npu_compat, "current", lambda install_converter = True: unknown)
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    read_architecture = export_mod.q4nx._gguf_architecture
    installed = _stub_installer(export_mod, monkeypatch, tmp_path)
    monkeypatch.setattr(export_mod.q4nx, "_gguf_architecture", read_architecture)
    _fake_popen(export_mod, monkeypatch)
    source = _gguf_with(tmp_path / "m.gguf", "llama", 80, 8192)

    export_mod.q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")
    assert installed == ["q4nx"]


def test_a_refused_source_is_a_source_mismatch(monkeypatch, tmp_path):
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    _stub_installer(export_mod, monkeypatch, tmp_path)
    _fake_popen(
        export_mod,
        monkeypatch,
        returncode = export_mod.q4nx._MISMATCH_EXIT,
        stderr = "blk.0.attn_k.weight is Q4_0, which ...\n",
    )

    with pytest.raises(export_mod.q4nx.SourceMismatch, match = "blk.0.attn_k.weight is Q4_0"):
        export_mod.q4nx.convert_gguf_to_q4nx("/x/M.Q4_0.gguf", tmp_path / "out")


# A stand-in for the pinned converter: one tensor, unpacked to the target its config asks for.
_STUB_CONVERTER = """
from .gguf_tensor import GGUFTensor
from gguf import GGMLQuantizationType as T
import os, sys

class _Converter:
    def convert(self, q4nx_path, weights_type):
        GGUFTensor(T[os.environ["SRC"]]).unpack(T[os.environ["TARGET"]])
        open(os.path.join(q4nx_path, "model.q4nx"), "wb").close()

def create_converter(gguf_path, override):
    return _Converter()
"""

# GGUFTensor.get_used_quantization_type at each pin: the type the tensor is packed as.
_STUB_TENSOR = """
from gguf import GGMLQuantizationType as T
KEPT = {kept}
EXPLICIT = {explicit}

class GGUFTensor:
    name = 'blk.0.attn_k.weight'
    def __init__(self, tensor_type): self.tensor_type = tensor_type
    def get_used_quantization_type(self, target):
        if target in EXPLICIT:
            return target
        return self.tensor_type if self.tensor_type in KEPT else target
    def unpack(self, target): return None
"""
_PINNED_TENSORS = {
    # dd0993c
    "q4nx": {"kept": "(T.F32, T.F16, T.BF16, T.Q4_0, T.Q4_1, T.Q8_0, T.MXFP4)", "explicit": "()"},
    # ea1df7e: an 8-bit or float target always wins
    "q4k": {
        "kept": "(T.F32, T.F16, T.BF16, T.Q4_0, T.Q4_1, T.Q8_0, T.MXFP4, T.Q4_K)",
        "explicit": "(T.Q8_0, T.BF16, T.F32, T.F16)",
    },
}


@pytest.mark.parametrize(
    "converter, src, target, refused",
    [
        ("q4nx", "Q4_0", "Q4_1", True),  # Qwen3 / Llama from a Q4_0 GGUF
        ("q4nx", "Q4_1", "Q4_0", True),  # Qwen2 / LFM2 from a Q4_1 GGUF
        ("q4nx", "Q8_0", "Q4_1", True),
        ("q4nx", "Q8_0", "Q4_0", True),
        ("q4nx", "Q4_0", "Q4_0", False),
        ("q4nx", "Q4_1", "Q4_1", False),
        ("q4nx", "Q4_K", "Q4_0", False),  # re-quantized
        ("q4nx", "Q6_K", "Q4_1", False),
        ("q4nx", "F32", "Q4_1", False),
        ("q4nx", "Q8_0", "Q8_0", False),
        ("q4nx", "Q4_0", "BF16", False),
        ("q4nx", "MXFP4", "Q4_1", False),  # gpt-oss experts have their own packer
        ("q4k", "Q4_0", "Q4_K", True),  # Qwen3.5 from a Q4_0 GGUF
        ("q4k", "Q4_1", "Q4_K", True),
        ("q4k", "Q8_0", "Q4_K", True),
        # A config slot left at Q4_1: the 0.8B ssm_out before #17759.
        ("q4k", "Q4_K", "Q4_1", True),
        ("q4k", "Q4_K", "Q4_K", False),
        ("q4k", "Q5_K", "Q4_K", False),
        ("q4k", "Q6_K", "Q4_K", False),
        ("q4k", "Q4_0", "Q8_0", False),  # re-quantized to the 8-bit target
        ("q4k", "Q8_0", "Q8_0", False),  # ssm_alpha / ssm_beta of a stock Q4_K_M
        ("q4k", "F32", "BF16", False),
    ],
)
def test_the_converter_refuses_blocks_it_would_pack_in_the_wrong_layout(
    monkeypatch, tmp_path, converter, src, target, refused
):
    pytest.importorskip("gguf")
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    package = tmp_path / "converter" / "q4nx"
    package.mkdir(parents = True)
    (package / "__init__.py").write_text(_STUB_CONVERTER)
    (package / "gguf_tensor.py").write_text(_STUB_TENSOR.format(**_PINNED_TENSORS[converter]))
    out = tmp_path / "out"
    out.mkdir()
    env = {**os.environ, "SRC": src, "TARGET": target}
    result = subprocess.run(
        [sys.executable, "-c", export_mod.q4nx._RUN_CONVERTER, "m.gguf", str(out)],
        cwd = str(package.parent),
        env = env,
        capture_output = True,
        text = True,
    )

    if refused:
        assert result.returncode == export_mod.q4nx._MISMATCH_EXIT, result.stderr
        assert f"is {src}" in result.stderr and f"reads {target}" in result.stderr
        assert not (out / "model.q4nx").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (out / "model.q4nx").exists()


def test_a_nanbeige_gguf_of_a_shape_fastflowlm_runs_converts(monkeypatch, tmp_path):
    from core.inference import npu_compat

    shape = {
        "architecture": "llama",
        "layers": 32,
        "hidden": 2560,
        "experts": 0,
        "checkpoints": ["nanbeige4.1:3b"],
        "names": ["Nanbeige4.1-3B"],
        "sizes": ["3b"],
    }
    compat = npu_compat.build_compat([shape], None)
    monkeypatch.setattr(npu_compat, "current", lambda install_converter = True: compat)
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    read_architecture = export_mod.q4nx._gguf_architecture
    installed = _stub_installer(export_mod, monkeypatch, tmp_path)
    monkeypatch.setattr(export_mod.q4nx, "_gguf_architecture", read_architecture)
    _fake_popen(export_mod, monkeypatch)
    source = _gguf_with(tmp_path / "m.gguf", "nanbeige", 32, 2560)

    export_mod.q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")
    assert installed == ["q4nx"]


@pytest.mark.parametrize("layers, hidden, refused", [(48, 3072, True), (40, 2048, False)])
def test_without_fastflowlm_s_table_a_fixed_config_architecture_is_still_checked(
    monkeypatch, tmp_path, layers, hidden, refused
):
    from core.inference import npu_compat

    unknown = npu_compat.build_compat(None, None)
    monkeypatch.setattr(npu_compat, "current", lambda install_converter = True: unknown)
    export_mod, _b, _s, _c = _backend(monkeypatch, tmp_path, object())
    read_architecture = export_mod.q4nx._gguf_architecture
    installed = _stub_installer(export_mod, monkeypatch, tmp_path)
    monkeypatch.setattr(export_mod.q4nx, "_gguf_architecture", read_architecture)
    _fake_popen(export_mod, monkeypatch)
    source = _gguf_with(tmp_path / "m.gguf", "qwen35moe", layers, hidden, **{_EXPERTS: 256})

    if refused:
        with pytest.raises(RuntimeError, match = "cannot be exported for the AMD NPU"):
            export_mod.q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")
        assert installed == []
    else:
        export_mod.q4nx.convert_gguf_to_q4nx(source, tmp_path / "out")
        assert installed == ["q4k"]
