# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import transformers

from unsloth import save


def test_the_refusal_names_the_exports_that_work(monkeypatch):
    monkeypatch.setattr(transformers, "__version__", "5.22.0")
    monkeypatch.delenv("UNSLOTH_COMPRESSED_QUANTIZE_PYTHONPATH", raising = False)
    monkeypatch.setattr(save, "install_llm_compressor", lambda **kwargs: pytest.fail("installed"))
    with pytest.raises(RuntimeError) as error:
        save._unsloth_save_compressed_tensors(None, None, "model", "MXFP8", False, "mxfp8")
    message = str(error.value)
    for text in ("5.22.0", 'save_method = "merged_16bit"', '"torchao_fp8"', "save_pretrained_gguf"):
        assert text in message, message
    assert save._normalize_torchao_method("torchao_fp8") is not None
    assert "torchao_fp8" not in save.COMPRESSED_EXPORT_SCHEMES


def test_a_failed_install_names_them_too(monkeypatch):
    monkeypatch.setattr(save, "_llm_compressor_imports_in_subprocess", lambda: False)
    monkeypatch.setitem(sys.modules, "llmcompressor", None)
    monkeypatch.delenv("UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL", raising = False)

    def fail(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "check_call", fail)
    for allowed in (True, False):
        with pytest.raises(RuntimeError) as error:
            save.install_llm_compressor(install_missing_dependencies = allowed)
        assert save._WITHOUT_LLM_COMPRESSOR in str(error.value)

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "pip" else find_spec(name, *a)
    )
    monkeypatch.setattr(save.shutil, "which", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match = "neither pip nor uv") as error:
        save.install_llm_compressor()
    assert save._WITHOUT_LLM_COMPRESSOR in str(error.value)


@pytest.mark.parametrize("linked", [None, "folder", "file"])
def test_the_runner_does_not_take_unsloths_folders_for_packages(tmp_path, linked):
    """Run by path, Python puts the real file's folder first on sys.path, shadowing packages."""
    source = (Path(save.__file__).parent / "_compressed_quantize.py").read_text(encoding = "utf-8")
    folder = tmp_path / "unsloth"
    (folder / "kernels").mkdir(parents = True)
    (folder / "kernels" / "__init__.py").write_text("print('ours')")
    runner = folder / "_compressed_quantize.py"
    runner.write_text(
        source.replace(
            'if __name__ == "__main__":\n    main()', "print(sys.path[0])\nimport kernels"
        ),
        encoding = "utf-8",
    )
    if linked:
        link = tmp_path / "link"
        try:
            if linked == "folder":
                link.symlink_to(folder, target_is_directory = True)
                runner = link / runner.name
            else:
                link.symlink_to(runner)
                runner = link
        except OSError:
            pytest.skip("this user may not make links")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONSAFEPATH"}
    result = subprocess.run(
        [sys.executable, str(runner)], capture_output = True, text = True, cwd = tmp_path, env = env
    )
    assert result.stdout and "ours" not in result.stdout, result.stderr


def test_weights_stay_unpacked_until_the_lora_was_rounded(monkeypatch):
    """llm-compressor 0.16 packs every layer during the run, before `_keep_lora` could round it."""
    import types

    from unsloth import _compressed_quantize as runner

    class New:
        __dataclass_fields__ = {"layerwise_compression": None}

    class Old:
        __dataclass_fields__ = {}

    for options, want in ((New, {"layerwise_compression": False}), (Old, {})):
        args = types.ModuleType("llmcompressor.args")
        args.DatasetArguments = options
        package = types.ModuleType("llmcompressor")
        package.args = args
        monkeypatch.setitem(sys.modules, "llmcompressor", package)
        monkeypatch.setitem(sys.modules, "llmcompressor.args", args)
        assert runner._pack_when_saving() == want


def test_a_failed_export_shows_the_error_of_its_process(tmp_path):
    """It ended in "llm-compressor subprocess exit 1", and a notebook can hide what that process prints."""
    pytest.importorskip("llmcompressor")
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text('{"model_type": "nobody_knows_this_model"}')
    file = tmp_path / "error.txt"
    runner = Path(save.__file__).parent / "_compressed_quantize.py"
    run = subprocess.run(
        [sys.executable, str(runner), "--model", str(tmp_path / "m"), "--scheme", "MXFP4"]
        + ["--out", str(tmp_path / "o")],
        env = {**os.environ, "UNSLOTH_EXPORT_ERROR_FILE": str(file)},
        capture_output = True,
    )
    assert run.returncode == 1
    message = save._compressed_quantize_error("MXFP4", 1, str(file))
    assert "MXFP4" in message and "nobody_knows_this_model" in message


def test_the_message_of_a_failed_export(tmp_path):
    file = tmp_path / "error.txt"
    message = save._compressed_quantize_error("NVFP4", -9, str(file))
    assert "signal 9" in message and "RAM" in message
    assert "RAM" not in save._compressed_quantize_error("NVFP4", -11, str(file))
    assert "exit code 2" in save._compressed_quantize_error("NVFP4", 2, str(file))
    file.write_text("Unsloth: use merged_16bit.")
    message = save._compressed_quantize_error("NVFP4", 1, str(file))
    assert message.count("Unsloth") == 1 and message.endswith("use merged_16bit.")
