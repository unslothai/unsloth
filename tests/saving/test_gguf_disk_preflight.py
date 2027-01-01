# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import math
import os
import types

import pytest

from unsloth import save as S

GB = 1024**3


def _with_merge_headroom(n_bytes):
    """The zoo merge guard checks int(free * 0.95)."""
    return math.ceil(n_bytes / 0.95)


def _merge_preflight_ask(total_bytes, merge_bytes):
    """The 5% reserve covers only the merge; other artefacts are charged at face value."""
    return max(math.ceil(total_bytes), _with_merge_headroom(merge_bytes))


class _FakeModel:
    """Not a PeftModel; the preflight is called with an explicit needs_merge."""


class _ModelWithLayers:
    """Only .model.layers layouts get a rebuilt dict; others pass the caller's dict through."""

    class _Inner:
        layers = ()

    def __init__(self):
        self.model = self._Inner()


class _FakeAdapterModel:
    """Stands in for PeftModel: the preflight only uses isinstance, and a real one needs a base model."""


class _ModelWithEmbeddings:
    class _Weight:
        def __init__(self, numel):
            self._numel = numel

        def numel(self):
            return self._numel

    class _Embedding:
        def __init__(self, weight):
            self.weight = weight

    def __init__(
        self,
        input_numel,
        output_numel = 0,
        tied = False,
    ):
        self._input = self._Embedding(self._Weight(input_numel))
        if tied:
            self._output = self._input
        elif output_numel:
            self._output = self._Embedding(self._Weight(output_numel))
        else:
            self._output = None

    def get_input_embeddings(self):
        return self._input

    def get_output_embeddings(self):
        return self._output


@pytest.fixture
def stub_sizing(monkeypatch):
    """need excludes the cached base model; need_with_cache includes it."""
    state = {"need": 0, "need_with_cache": 0, "free": None, "redirect": (None, None)}

    def fake_estimate(**kwargs):
        return state["need_with_cache"] if kwargs.get("base_cache_copy") else state["need"]

    def fake_free(path):
        return state["free"]

    def fake_redirect(
        save_directory,
        need_bytes = 0,
        what = "export",
    ):
        target, message = state["redirect"]
        if message is None:
            return save_directory, None
        return target, message

    monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
    monkeypatch.setattr(S, "free_bytes", fake_free)
    monkeypatch.setattr(S, "kaggle_tmp_redirect", fake_redirect)
    # Charge the cache with the export wherever the host keeps it (Windows runner: D: vs C:).
    monkeypatch.setattr(S, "_hub_cache_directory", lambda: None)
    monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
    monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)

    def configure(**kwargs):
        state.update(kwargs)
        return state

    return configure


class TestNormalizeQuantizationMethods:
    def test_friendly_aliases(self):
        assert S._normalize_quantization_methods("fast_quantized") == ["q8_0"]
        assert S._normalize_quantization_methods("quantized") == ["q4_k_m"]
        assert S._normalize_quantization_methods("not_quantized") == ["f16"]

    def test_list_and_case(self):
        assert S._normalize_quantization_methods(["Q4_K_M", "Q8_0"]) == ["q4_k_m", "q8_0"]

    def test_none_entries_become_the_default(self):
        assert S._normalize_quantization_methods([None]) == ["q8_0"]

    def test_none_and_junk_are_empty(self):
        assert S._normalize_quantization_methods(None) == []
        assert S._normalize_quantization_methods(object()) == []


class TestPreflightOutcomes:
    def test_plenty_of_room_changes_nothing(self, stub_sizing):
        stub_sizing(need = 30 * GB, need_with_cache = 44 * GB, free = 500 * GB)
        directory, prewarm_ok = S._preflight_gguf_disk(
            _FakeModel(), "model", "q4_k_m", first_conversion = "f16"
        )
        assert directory == "model"
        assert prewarm_ok is True

    def test_fits_only_without_the_prewarm(self, stub_sizing, capsys):
        stub_sizing(need = 148 * GB, need_with_cache = 206 * GB, free = 174 * GB)
        directory, prewarm_ok = S._preflight_gguf_disk(
            _FakeModel(), "model", "q8_0", first_conversion = "f16"
        )
        assert directory == "model"
        assert prewarm_ok is False, "refusing here would decline an export that fits"
        out = capsys.readouterr().out
        assert "pre-warm" in out

    def test_does_not_fit_at_all_raises_with_the_numbers(self, stub_sizing):
        stub_sizing(need = 40 * GB, need_with_cache = 54 * GB, free = 19 * GB)
        with pytest.raises(RuntimeError) as excinfo:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", first_conversion = "f16")
        message = str(excinfo.value)
        assert "40.0GB" in message and "19.0GB" in message
        assert "push_to_hub_gguf" in message
        assert "UNSLOTH_DISK_PREFLIGHT=0" in message
        assert "q4_k_m" in message

    def test_unmeasurable_model_never_blocks(self, stub_sizing, monkeypatch):
        redirect_calls = []
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda *a, **k: redirect_calls.append((a, k)) or (a[0], None),
        )
        stub_sizing(need = 0, need_with_cache = 0, free = 0)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)
        assert redirect_calls == []

    def test_unmeasurable_disk_never_blocks(self, stub_sizing):
        stub_sizing(need = 10**15, need_with_cache = 10**15, free = None)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)

    def test_sizing_that_raises_never_blocks(self, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("no")

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", boom)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", "OFF"])
    def test_kill_switch(self, stub_sizing, monkeypatch, value):
        stub_sizing(need = 10**15, need_with_cache = 10**15, free = 1)
        monkeypatch.setenv("UNSLOTH_DISK_PREFLIGHT", value)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)

    def test_prewarm_already_off_is_not_offered_as_a_saving(self, stub_sizing, monkeypatch):
        monkeypatch.setenv("UNSLOTH_PREWARM_HUB_CACHE", "0")
        stub_sizing(need = 148 * GB, need_with_cache = 206 * GB, free = 174 * GB)
        directory, prewarm_ok = S._preflight_gguf_disk(
            _FakeModel(), "model", "q8_0", first_conversion = "f16"
        )
        assert (directory, prewarm_ok) == ("model", True)

    def test_non_peft_export_has_no_merge_and_no_cache_copy(self, stub_sizing, monkeypatch):
        seen = {}

        def fake_estimate(**kwargs):
            seen.update(kwargs)
            return 1

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        stub_sizing(free = 10 * GB)
        S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", needs_merge = False)
        assert seen["needs_merge"] is False
        assert seen.get("base_cache_copy") in (None, False)


class TestKaggleRedirectWiring:
    def test_redirect_is_taken_and_announced_once(self, stub_sizing, capsys):
        stub_sizing(
            need = 34 * GB,
            need_with_cache = 48 * GB,
            free = 1000 * GB,
            redirect = ("/tmp/unsloth_saves/model", "Unsloth: moved, /tmp is not saved"),
        )
        directory, prewarm_ok = S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert directory == "/tmp/unsloth_saves/model"
        out = capsys.readouterr().out
        assert out.count("Unsloth: moved") == 1

    def test_the_redirected_directory_is_what_gets_size_checked(self, stub_sizing, monkeypatch):
        probed = []

        def fake_free(path):
            probed.append(path)
            return 1000 * GB

        stub_sizing(
            need = 34 * GB,
            need_with_cache = 48 * GB,
            redirect = ("/tmp/unsloth_saves/model", "moved"),
        )
        monkeypatch.setattr(S, "free_bytes", fake_free)
        S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert probed[0] == "/tmp/unsloth_saves/model"
        assert "model" not in probed
        assert set(probed) <= {
            "/tmp/unsloth_saves/model",
            "/tmp/unsloth_saves/model_gguf",
            os.getcwd(),
        }

    def test_merge_preflight_never_rewrites_a_repo_id(self, monkeypatch):
        """`push_to_hub=True` makes save_directory "user/model", not a path."""
        called = []
        monkeypatch.setattr(
            S, "kaggle_tmp_redirect", lambda *a, **k: called.append(a) or ("/tmp/x", "moved")
        )
        monkeypatch.setattr(S, "estimate_gguf_export_bytes", lambda **k: 10 * GB)
        result = S._preflight_merge_disk(
            _FakeModel(), "danielhanchen/my-model", "merged_16bit", push_to_hub = True
        )
        assert result == "danielhanchen/my-model"
        assert called == []

    def test_merge_preflight_skips_an_export_that_writes_no_checkpoint(self, monkeypatch):
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("/tmp/x", "moved"))
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        assert S._preflight_merge_disk(_FakeModel(), "model", "merged_4bit") == "model"

    def test_merge_preflight_skips_adapters(self, monkeypatch):
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("/tmp/x", "moved"))
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        assert S._preflight_merge_disk(_FakeAdapterModel(), "model", "lora") == "model"

    def test_merge_preflight_takes_the_redirect(self, monkeypatch, capsys):
        monkeypatch.setattr(
            S, "kaggle_tmp_redirect", lambda *a, **k: ("/tmp/unsloth_saves/model", "moved")
        )
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        assert S._preflight_merge_disk(_FakeModel(), "model", "merged_16bit") == (
            "/tmp/unsloth_saves/model"
        )
        assert "moved" in capsys.readouterr().out

    def test_merge_preflight_never_raises(self, monkeypatch):
        def boom(model):
            raise RuntimeError("no")

        monkeypatch.setattr(S, "model_16bit_bytes", boom)
        assert S._preflight_merge_disk(_FakeModel(), "model", "merged_16bit") == "model"


class TestPrewarmContextManager:
    def test_disables_and_restores_a_previous_value(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_PREWARM_HUB_CACHE", "1")
        with S._hub_cache_prewarm_disabled(True):
            assert os.environ["UNSLOTH_PREWARM_HUB_CACHE"] == "0"
        assert os.environ["UNSLOTH_PREWARM_HUB_CACHE"] == "1"

    def test_removes_the_variable_it_invented(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        with S._hub_cache_prewarm_disabled(True):
            assert os.environ["UNSLOTH_PREWARM_HUB_CACHE"] == "0"
        assert "UNSLOTH_PREWARM_HUB_CACHE" not in os.environ

    def test_restores_on_an_exception(self, monkeypatch):
        monkeypatch.setenv("UNSLOTH_PREWARM_HUB_CACHE", "1")
        with pytest.raises(ValueError):
            with S._hub_cache_prewarm_disabled(True):
                raise ValueError("merge blew up")
        assert os.environ["UNSLOTH_PREWARM_HUB_CACHE"] == "1"

    def test_no_op_when_not_disabling(self, monkeypatch):
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        with S._hub_cache_prewarm_disabled(False):
            assert "UNSLOTH_PREWARM_HUB_CACHE" not in os.environ


class TestNoLeakIntoSaveKwargs:
    def test_preflight_locals_never_reach_unsloth_generic_save(self):
        """dict(locals()) forwards every local; new ones need a del or the GGUF export breaks."""
        import inspect

        source = inspect.getsource(S.unsloth_save_pretrained_gguf)
        assert "_gguf_prewarm_ok" in source
        assert 'del arguments["_gguf_prewarm_ok"]' in source

        accepted = set(inspect.signature(S.unsloth_generic_save).parameters)
        deleted = set()
        for line in source.splitlines():
            line = line.strip()
            if line.startswith('del arguments["'):
                deleted.add(line.split('"')[1])
        introduced = {
            "self",
            "base_model_name",
            "model_name",
            "is_vlm",
            "is_processor",
            "is_gpt_oss",
            "_gguf_prewarm_ok",
            "quantization_method",
            "first_conversion",
            "imatrix_file",
        }
        for name in introduced - accepted:
            assert name in deleted, f"{name} would be passed to unsloth_generic_save"


# Copies of unsloth_zoo.disk_utils signatures; a wrong argument's TypeError is swallowed by callers.
def _zoo_estimate_gguf_export_bytes(
    model = None,
    quantization_methods = (),
    first_conversion = "f16",
    needs_merge = True,
    n_parameters = None,
    base_cache_copy = False,
):
    return 10 * GB


def _zoo_model_16bit_bytes(model):
    return 10 * GB


def _zoo_kaggle_tmp_redirect(
    save_directory,
    need_bytes = 0,
    what = "export",
    subdirectory = "unsloth_saves",
):
    return "/tmp/unsloth_saves/model", "moved"


@pytest.fixture
def zoo_api(monkeypatch):
    monkeypatch.setattr(S, "estimate_gguf_export_bytes", _zoo_estimate_gguf_export_bytes)
    monkeypatch.setattr(S, "model_16bit_bytes", _zoo_model_16bit_bytes)
    monkeypatch.setattr(S, "kaggle_tmp_redirect", _zoo_kaggle_tmp_redirect)
    monkeypatch.setattr(S, "free_bytes", lambda path: 1000 * GB)
    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)


class TestCallsBindToTheZooApi:
    def test_merge_preflight_reaches_the_redirect(self, zoo_api):
        assert (
            S._preflight_merge_disk(_FakeModel(), "model", "merged_16bit")
            == "/tmp/unsloth_saves/model"
        )

    def test_gguf_preflight_reaches_the_redirect(self, zoo_api):
        directory, _ = S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert directory == "/tmp/unsloth_saves/model"

    def test_reference_signatures_match_the_installed_zoo(self):
        import inspect
        disk_utils = pytest.importorskip("unsloth_zoo.disk_utils")
        for reference, name in (
            (_zoo_estimate_gguf_export_bytes, "estimate_gguf_export_bytes"),
            (_zoo_model_16bit_bytes, "model_16bit_bytes"),
            (_zoo_kaggle_tmp_redirect, "kaggle_tmp_redirect"),
        ):
            assert inspect.signature(reference) == inspect.signature(
                getattr(disk_utils, name)
            ), f"{name} drifted; the stubs above no longer prove anything"


class TestMergeSizing:
    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    def test_a_plain_merge_is_two_bytes_per_parameter(self, sized):
        S._preflight_merge_disk(_FakeModel(), "model", "merged_16bit")
        # No headroom: `_FakeModel` has no adapter, so no merge_and_overwrite_lora runs.
        assert sized == [_merge_preflight_ask(10 * GB, 0)]

    def test_a_float32_merge_is_four_bytes_per_parameter(self, sized):
        """unsloth#5186: a float32 merge doubles the checkpoint."""
        S._preflight_merge_disk(_FakeModel(), "model", "merged_16bit", widen_to_float32 = True)
        assert sized == [_merge_preflight_ask(20 * GB, 0)]

    @pytest.mark.parametrize("save_method", ["merged 16bit", "MERGED_16BIT", " merged-16bit "])
    def test_supported_spellings_are_measured_too(self, sized, save_method):
        S._preflight_merge_disk(_FakeModel(), "model", save_method)
        assert sized == [_merge_preflight_ask(10 * GB, 0)]

    @pytest.mark.parametrize(
        "save_method,expected_gb",
        [
            ("fp8", 15),  # 16-bit merge + an 8-bit sibling
            ("mxfp8", 15),
            ("int8", 15),
            ("mxfp4", 12.5),  # 16-bit merge + a 4-bit sibling
            ("nvfp4", 12.5),
            ("w4a16", 12.5),
        ],
    )
    def test_every_compressed_export_sizes_its_sibling(self, sized, save_method, expected_gb):
        S._preflight_merge_disk(_FakeModel(), "model", save_method)
        assert sized == [pytest.approx(_merge_preflight_ask(expected_gb * GB, 10 * GB))]

    def test_an_unsupported_near_miss_is_left_to_its_own_error(self, sized):
        assert S._preflight_merge_disk(_FakeModel(), "model", "fp4_banana") == "model"
        assert sized == []

    @pytest.mark.parametrize(
        "save_method", ["torchao_fp8", "torchao_int8", "portable_fp8", "portable-int8"]
    )
    def test_a_torchao_export_is_sized_by_its_sibling_alone(self, sized, save_method):
        """Torchao merges into a temp dir, so save_directory holds only the sibling; no reserve."""
        S._preflight_merge_disk(_FakeModel(), "model", save_method)
        assert sized == [_merge_preflight_ask(5 * GB, 0)]

    def test_the_embeddings_are_not_priced_as_quantized(self, sized):
        """Weight-only schemes quantize Linear alone, so embeddings and untied lm_head stay 16-bit."""
        model = _ModelWithEmbeddings(input_numel = 1024**3, output_numel = 1024**3 // 2)
        # 10GB merge, 3GB embeddings -> 7GB at 8 bits + 3GB copied.
        S._preflight_merge_disk(model, "model", "fp8")
        assert sized == [_merge_preflight_ask(10 * GB + 3 * GB + int(3.5 * GB), 10 * GB)]

    def test_tied_embeddings_are_counted_once(self, sized):
        model = _ModelWithEmbeddings(input_numel = 1024**3, tied = True)
        S._preflight_merge_disk(model, "model", "fp8")
        assert sized == [_merge_preflight_ask(10 * GB + 2 * GB + 4 * GB, 10 * GB)]

    def test_a_model_that_does_not_answer_is_sized_as_before(self, sized):
        S._preflight_merge_disk(_FakeModel(), "model", "fp8")
        assert sized == [_merge_preflight_ask(15 * GB, 10 * GB)]

    def test_the_torchao_merge_really_is_staged_elsewhere(self):
        import inspect

        source = inspect.getsource(S._unsloth_save_torchao)
        assert "mkdtemp" in source
        assert "save_directory = staging" in source
        assert 'out_dir = base + "-" + suffix' in source


class _FakeParameter:
    def __init__(self, numel):
        self._numel = numel

    def numel(self):
        return self._numel


class _FakeModule:
    """parameters() recurses like torch's, so a parent also reports its children's weights."""

    def __init__(
        self,
        parameters = (),
        children = None,
    ):
        self._parameters = list(parameters)
        self._children = dict(children or {})

    def parameters(self):
        for parameter in self._parameters:
            yield parameter
        for child in self._children.values():
            yield from child.parameters()

    def named_modules(self, prefix = ""):
        yield prefix, self
        for name, child in self._children.items():
            yield from child.named_modules(f"{prefix}.{name}" if prefix else name)


class _ShapedModel(_FakeModule):
    def __init__(
        self,
        children,
        config,
        input_embeddings = None,
        output_embeddings = None,
    ):
        super().__init__(children = children)
        self.config = config
        self._input = input_embeddings
        self._output = output_embeddings

    def get_input_embeddings(self):
        return self._input

    def get_output_embeddings(self):
        return self._output


class _Config:
    def __init__(self, **kwargs):
        self.model_type = ""
        for key, value in kwargs.items():
            setattr(self, key, value)


def _embedding(numel):
    parameter = _FakeParameter(numel)
    module = _FakeModule(parameters = [parameter])
    module.weight = parameter
    return module


def _sibling_bytes(merge_bytes, unquantized_bytes, weight_bits):
    return int((merge_bytes - unquantized_bytes) * weight_bits / 16) + unquantized_bytes


class TestTheRecipesIgnoredModulesStay16Bit:
    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    def _vlm(self):
        embeddings = _embedding(1024**3)
        visual = _FakeModule(
            children = {
                "blocks": _FakeModule(
                    children = {
                        "0": _FakeModule(
                            children = {
                                "attn": _FakeModule(parameters = [_FakeParameter(1024**3 // 2)]),
                            }
                        ),
                    }
                ),
            }
        )
        return _ShapedModel(
            children = {
                "model": _FakeModule(children = {"embed_tokens": embeddings, "visual": visual}),
            },
            config = _Config(model_type = "qwen3_vl"),
            input_embeddings = embeddings,
        )

    def test_a_vision_tower_is_not_priced_as_quantized(self, sized):
        S._preflight_merge_disk(self._vlm(), "model", "fp8")
        # 2GB embeddings + 1GB vision tower stay 16-bit; the other 7GB go to 8.
        expected = 10 * GB + _sibling_bytes(10 * GB, 3 * GB, 8)
        assert sized == [_merge_preflight_ask(expected, 10 * GB)]
        assert sized[0] > _merge_preflight_ask(
            10 * GB + _sibling_bytes(10 * GB, 2 * GB, 8), 10 * GB
        )

    @pytest.mark.parametrize("save_method, bits, kept", [("nvfp4", 4, 3), ("nvfp4a16", 4, 2)])
    def test_layers_that_calibration_skips_are_priced_in_16_bits(
        self, sized, save_method, bits, kept
    ):
        embeddings = _embedding(1024**3)
        attn = _FakeModule(parameters = [_FakeParameter(1024**3 // 2)])
        layers = _FakeModule(children = {"3": _FakeModule(children = {"cross_attn": attn})})
        config = _Config(model_type = "mllama")
        config.text_config = types.SimpleNamespace(cross_attention_layers = [3])
        model = _ShapedModel(
            children = {
                "model": _FakeModule(children = {"embed_tokens": embeddings, "layers": layers}),
            },
            config = config,
            input_embeddings = embeddings,
        )
        S._preflight_merge_disk(model, "model", save_method)
        expected = 10 * GB + _sibling_bytes(10 * GB, kept * GB, bits)
        assert sized == [_merge_preflight_ask(expected, 10 * GB)]

    def test_a_part_beside_the_text_model_is_priced_in_16_bits(self):
        import torch

        with torch.device("meta"):
            model = torch.nn.ModuleDict(
                {name: torch.nn.Linear(8, 4, bias = False) for name in ("text", "other")}
            )
        model.config = types.SimpleNamespace(vision_config = object())
        model.get_decoder = lambda: model["text"]
        assert S._unquantized_parameter_bytes(model, S._compressed_ignore_patterns(model)) == 64

    def test_the_vision_tower_is_counted_once(self):
        model = self._vlm()
        patterns = S._compressed_ignore_patterns(model)
        assert S._unquantized_parameter_bytes(model, patterns) == 3 * GB

    def test_a_torchao_export_is_charged_none_of_them(self, sized):
        """torchao quantizes with no ignore list."""
        S._preflight_merge_disk(self._vlm(), "model", "torchao_fp8")
        assert sized == [_merge_preflight_ask(_sibling_bytes(10 * GB, 2 * GB, 8), 0)]

    def test_an_lm_head_module_is_not_counted_twice(self):
        embeddings = _embedding(1024**3)
        head = _embedding(1024**3)
        model = _ShapedModel(
            children = {"model": _FakeModule(children = {"embed_tokens": embeddings}), "lm_head": head},
            config = _Config(model_type = "llama"),
            input_embeddings = embeddings,
            output_embeddings = head,
        )
        patterns = S._compressed_ignore_patterns(model)
        assert "lm_head" in patterns
        assert S._unquantized_parameter_bytes(model, patterns) == 4 * GB

    def test_the_moe_gates_are_counted_and_gate_proj_is_not(self):
        embeddings = _embedding(1024**3)
        layer = _FakeModule(
            children = {
                "mlp": _FakeModule(
                    children = {
                        "gate": _FakeModule(parameters = [_FakeParameter(1024**3 // 2)]),
                        "gate_proj": _FakeModule(parameters = [_FakeParameter(1024**3)]),
                    }
                ),
            }
        )
        model = _ShapedModel(
            children = {
                "model": _FakeModule(
                    children = {
                        "embed_tokens": embeddings,
                        "layers": _FakeModule(children = {"0": layer}),
                    },
                ),
            },
            config = _Config(model_type = "qwen3_moe", num_experts = 128),
            input_embeddings = embeddings,
        )
        patterns = S._compressed_ignore_patterns(model)
        assert "re:.*\\.gate$" in patterns
        # 2GB embeddings + 1GB router gate; `gate_proj` (2GB) quantizes.
        assert S._unquantized_parameter_bytes(model, patterns) == 3 * GB

    @pytest.mark.parametrize("model_type, kept", [("gpt_oss", 8), ("qwen3_moe", 2)])
    def test_the_experts_of_gpt_oss_are_priced_in_16_bits(self, model_type, kept):
        embeddings = _embedding(1024**3)
        experts = _FakeModule(parameters = [_FakeParameter(3 * 1024**3)])
        layer = _FakeModule(children = {"mlp": _FakeModule(children = {"experts": experts})})
        model = _ShapedModel(
            children = {
                "model": _FakeModule(children = {"embed_tokens": embeddings, "layers": layer}),
            },
            config = _Config(model_type = model_type, num_local_experts = 32),
            input_embeddings = embeddings,
        )
        patterns = S._compressed_ignore_patterns(model)
        assert S._unquantized_parameter_bytes(model, patterns) == kept * GB

    def test_a_dense_model_gets_no_gate_patterns(self):
        model = _ShapedModel(children = {}, config = _Config(model_type = "llama"))
        assert "re:.*\\.gate$" not in S._compressed_ignore_patterns(model)

    def test_a_model_whose_modules_cannot_be_walked_keeps_the_old_figure(self):
        model = self._vlm()

        def explode():
            raise RuntimeError("no modules here")

        model.named_modules = explode
        assert S._unquantized_parameter_bytes(model, S._compressed_ignore_patterns(model)) == 2 * GB

    def test_a_missing_recipe_symbol_leaves_the_estimate_alone(self, monkeypatch):
        import unsloth._compressed_quantize as Q
        monkeypatch.delattr(Q, "compressed_ignore_patterns")
        assert S._compressed_ignore_patterns(self._vlm()) == []

    def test_an_unparseable_pattern_matches_nothing(self):
        module = _FakeModule(parameters = [_FakeParameter(1024**3)])
        assert not S._matches_ignore_pattern("model.visual.attn", module, ["re:*["])

    def test_the_matcher_mirrors_compressed_tensors(self):
        """`re:` is `re.match` (start-anchored, not full); plain is an exact name."""
        module = _FakeModule()
        assert S._matches_ignore_pattern("visual.blocks.0", module, ["re:visual.*"])
        assert not S._matches_ignore_pattern("model.visual.blocks", module, ["re:visual.*"])
        assert S._matches_ignore_pattern("model.visual.blocks", module, ["re:.*\\.visual\\..*"])
        assert S._matches_ignore_pattern("model.mtp.layers.0", module, ["re:.*mtp.*"])
        assert S._matches_ignore_pattern("lm_head", module, ["lm_head"])
        assert not S._matches_ignore_pattern("model.lm_head", module, ["lm_head"])
        # Plain entries also match a parent class name, as `_match_class` does.
        assert S._matches_ignore_pattern("anything", module, ["_FakeModule"])

    def test_the_recipe_is_read_from_the_runner_not_restated(self):
        import inspect

        source = inspect.getsource(S._compressed_ignore_patterns)
        assert "from unsloth._compressed_quantize import compressed_ignore_patterns" in source
        import unsloth._compressed_quantize as Q

        assert "compressed_ignore_patterns(config)" in inspect.getsource(Q._ignored_layers)
        for export in (Q._export_loaded, Q._export_from_files):
            source = inspect.getsource(export)
            assert "_ignored_layers" in source
            assert "re:.*mtp.*" not in source, "the export must not rebuild the list"


class TestTorchaoStagingSharesTheRedirectDestination:
    @pytest.fixture(autouse = True)
    def kaggle(self, monkeypatch):
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", True)

    @pytest.fixture
    def redirected(self, monkeypatch, tmp_path):
        target = str(tmp_path)
        free = {"bytes": 0}
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (target, "moved"),
        )
        monkeypatch.setattr(S, "free_bytes", lambda path: free["bytes"])
        monkeypatch.setattr(S, "_same_filesystem", lambda left, right: True)
        return target, free

    # No headroom: the merge is staged in a temp dir, so no merge guard measures this filesystem.
    _SIBLING = 5 * GB

    def test_room_for_the_sibling_alone_is_not_enough(self, redirected):
        target, free = redirected
        free["bytes"] = self._SIBLING + 10 * GB - 1
        assert S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8") == "model"

    def test_room_for_both_takes_the_redirect(self, redirected):
        target, free = redirected
        free["bytes"] = self._SIBLING + 10 * GB
        assert S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8") == target

    def test_a_separate_staging_filesystem_is_not_charged(self, redirected, monkeypatch):
        """Off Kaggle `tempfile` can be its own mount."""
        target, free = redirected
        free["bytes"] = self._SIBLING
        monkeypatch.setattr(S, "_same_filesystem", lambda left, right: False)
        assert S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8") == target

    @pytest.mark.parametrize("save_method", ["merged_16bit", "fp8", "mxfp4"])
    def test_an_export_that_stages_nothing_is_never_cancelled(self, redirected, save_method):
        target, free = redirected
        free["bytes"] = 0
        assert S._preflight_merge_disk(_FakeModel(), "model", save_method) == target

    def test_an_unmeasurable_destination_takes_the_redirect(self, redirected):
        target, free = redirected
        free["bytes"] = None
        assert S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8") == target

    def test_the_staging_is_not_charged_to_the_working_directory(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")
        assert asked == [self._SIBLING]

    def test_a_cancelled_redirect_says_the_filesystem_is_short(self, monkeypatch, capsys):
        """A cancelled redirect leaves a short disk that no later guard measures."""
        import tempfile

        working, scratch = 4 * GB, 12 * GB
        on_tmp = lambda path: str(path).startswith("/tmp") or str(path) == tempfile.gettempdir()
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                ("/tmp/unsloth_saves/model", "moved")
                if working < need_bytes <= scratch
                else (save_directory, None)
            ),
        )
        monkeypatch.setattr(S, "free_bytes", lambda path: scratch if on_tmp(path) else working)
        monkeypatch.setattr(
            S, "_same_filesystem", lambda left, right: on_tmp(left) == on_tmp(right)
        )
        assert (
            S._preflight_merge_disk(_FakeModel(), "kaggle/working/model", "torchao_fp8")
            == "kaggle/working/model"
        )
        printed = capsys.readouterr().out
        assert "4.0GB free" in printed
        assert "5.0GB" in printed

    def test_a_cancelled_redirect_onto_a_roomy_filesystem_is_silent(self, monkeypatch, capsys):
        """`UNSLOTH_KAGGLE_USE_TMP=1` moves without measuring, so silence is right."""
        import tempfile

        on_tmp = lambda path: str(path).startswith("/tmp") or str(path) == tempfile.gettempdir()
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                "/tmp/unsloth_saves/model",
                "moved",
            ),
        )
        monkeypatch.setattr(S, "free_bytes", lambda path: 12 * GB if on_tmp(path) else 500 * GB)
        monkeypatch.setattr(
            S, "_same_filesystem", lambda left, right: on_tmp(left) == on_tmp(right)
        )
        assert (
            S._preflight_merge_disk(_FakeModel(), "kaggle/working/model", "torchao_fp8")
            == "kaggle/working/model"
        )
        assert capsys.readouterr().out == ""

    def test_a_real_stat_of_the_destination_cancels_the_redirect(self, monkeypatch):
        """Only a real cancellation proves both stats resolved; every failure inside takes the redirect."""
        import shutil
        import tempfile

        destination = tempfile.mkdtemp(prefix = "unsloth-staging-test-")
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (destination, "moved"),
        )
        monkeypatch.setattr(S, "free_bytes", lambda path: self._SIBLING + 10 * GB - 1)
        try:
            assert S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8") == "model"
        finally:
            shutil.rmtree(destination, ignore_errors = True)

    def test_the_redirect_creates_its_target_before_returning_it(self, monkeypatch, tmp_path):
        """The redirect creates its target before returning a message, so stat-ing it is safe."""
        from unsloth.disk_utils import HAS_ZOO_DISK_UTILS

        if not HAS_ZOO_DISK_UTILS:
            assert S.kaggle_tmp_redirect("model", need_bytes = GB)[1] is None
            return

        import unsloth_zoo.disk_utils as zoo

        working = tmp_path / "kaggle" / "working"
        scratch = tmp_path / "tmp"
        working.mkdir(parents = True)
        scratch.mkdir()
        monkeypatch.setattr(zoo, "KAGGLE_WORKING", str(working))
        monkeypatch.setattr(zoo, "KAGGLE_TMP", str(scratch))
        monkeypatch.setenv("UNSLOTH_IS_KAGGLE", "1")
        monkeypatch.delenv("UNSLOTH_KAGGLE_USE_TMP", raising = False)
        monkeypatch.setattr(
            zoo,
            "free_bytes",
            lambda path: 1 if os.path.abspath(str(path)) == str(working) else 1000 * GB,
        )
        monkeypatch.chdir(working)
        target, message = zoo.kaggle_tmp_redirect(
            "model",
            need_bytes = GB,
            what = "16-bit merge",
        )
        assert message is not None, "the redirect never fired, so nothing was proven"
        assert os.path.isdir(target)


class TestASeparateStagingFilesystemIsStillMeasured:
    """A short staging mount only warns: declining the redirect would not move the TMPDIR merge."""

    _STAGING = 10 * GB

    @pytest.fixture
    def separate(self, monkeypatch, tmp_path):
        import tempfile

        staging = tmp_path / "tmp"
        staging.mkdir()
        # `tempfile.gettempdir()` caches its answer, so setting the env var alone is not enough.
        monkeypatch.setattr(tempfile, "tempdir", str(staging))
        # Elsewhere the merge is made beside the output.
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", True)
        free = {"staging": 0, "other": 1000 * GB}
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: self._STAGING)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: (a[0], None))
        monkeypatch.setattr(S, "_same_filesystem", lambda left, right: False)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: free["staging"] if str(path) == str(staging) else free["other"],
        )
        monkeypatch.setenv("TMPDIR", str(staging))
        return free

    def test_a_short_staging_filesystem_is_named(self, separate, capsys):
        separate["staging"] = _with_merge_headroom(self._STAGING) - 1
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")
        out = capsys.readouterr().out
        assert "TMPDIR" in out
        # 10GB of merge over the 0.95 the merge guard reserves.
        assert "10.5GB" in out

    def test_a_staging_filesystem_with_room_says_nothing(self, separate, capsys):
        separate["staging"] = _with_merge_headroom(self._STAGING)
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")
        assert capsys.readouterr().out == ""

    def test_the_warning_carries_the_merge_guards_own_reserve(self, separate, capsys):
        separate["staging"] = self._STAGING
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")
        assert "TMPDIR" in capsys.readouterr().out

        separate["staging"] = self._STAGING - 1
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")
        assert "TMPDIR" in capsys.readouterr().out

    @pytest.mark.parametrize("save_method", ["merged_16bit", "fp8", "mxfp4"])
    def test_an_export_that_stages_nothing_is_silent(self, separate, capsys, save_method):
        separate["staging"] = 0
        S._preflight_merge_disk(_FakeModel(), "model", save_method)
        assert capsys.readouterr().out == ""

    def test_a_shared_staging_filesystem_is_left_to_the_other_helper(
        self, separate, capsys, monkeypatch
    ):
        """On Kaggle both are /tmp, and that case is already charged for."""
        separate["staging"] = 0
        monkeypatch.setattr(S, "_same_filesystem", lambda left, right: True)
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")
        assert capsys.readouterr().out == ""

    def test_it_warns_rather_than_refusing(self, separate):
        separate["staging"] = 0
        assert S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8") == "model"

    def test_an_unmeasurable_staging_filesystem_says_nothing(self, separate, monkeypatch):
        monkeypatch.setattr(S, "free_bytes", lambda path: None)
        S._preflight_merge_disk(_FakeModel(), "model", "torchao_fp8")

    def test_the_staging_really_is_a_full_second_copy(self):
        import inspect

        source = inspect.getsource(S._unsloth_save_torchao)
        assert 'tempfile.mkdtemp(prefix = ".unsloth-torchao-", dir = parent)' in source
        assert "save_pretrained_merged" in source or "merge" in source.lower()


class TestTheStagingWarningSurvivesAFreshDestination:
    """A first export's save_directory does not exist yet. Fake os.stat: the bug is in _same_filesystem."""

    _STAGING = 10 * GB

    @pytest.fixture
    def fresh(self, monkeypatch, tmp_path):
        import tempfile

        staging = tmp_path / "tmp"
        staging.mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", True)
        monkeypatch.setattr(tempfile, "tempdir", str(staging))
        monkeypatch.setenv("TMPDIR", str(staging))

        class _Device:
            def __init__(self, st_dev):
                self.st_dev = st_dev

        devices = {str(staging): 20, str(tmp_path): 10}
        real_stat = os.stat

        def fake_stat(path, *args, **kwargs):
            result = real_stat(path, *args, **kwargs)
            device = devices.get(str(path), None)
            return result if device is None else _Device(device)

        monkeypatch.setattr(os, "stat", fake_stat)
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: self._STAGING)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: (a[0], None))
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: 0 if str(path) == str(staging) else 1000 * GB,
        )
        return tmp_path

    def test_an_absent_destination_still_gets_the_warning(self, fresh, capsys):
        destination = str(fresh / "model")
        assert not os.path.exists(destination)
        S._preflight_merge_disk(_FakeModel(), destination, "torchao_fp8")
        assert "TMPDIR" in capsys.readouterr().out

    def test_a_shared_filesystem_is_still_silent(self, fresh, capsys, monkeypatch):
        monkeypatch.setattr(S, "_filesystem_id", lambda path: 10)
        S._preflight_merge_disk(_FakeModel(), str(fresh / "model"), "torchao_fp8")
        assert capsys.readouterr().out == ""

    def test_an_unidentifiable_path_cancels_the_probe(self, fresh, capsys, monkeypatch):
        monkeypatch.setattr(S, "_filesystem_id", lambda path: None)
        S._preflight_merge_disk(_FakeModel(), str(fresh / "model"), "torchao_fp8")
        assert capsys.readouterr().out == ""


class TestMergeHeadroomMatchesTheZooGuard:
    @pytest.fixture(autouse = True)
    def adapter(self, monkeypatch):
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)

    @pytest.fixture
    def kaggle(self, monkeypatch):
        free_working = 31 * GB

        def fake_redirect(
            save_directory,
            need_bytes = 0,
            what = "export",
        ):
            if need_bytes <= 0 or free_working >= need_bytes:
                return save_directory, None
            return "/tmp/unsloth_saves/model", "moved"

        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 30 * GB)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", fake_redirect)

    def test_a_merge_that_only_just_fits_is_still_redirected(self, kaggle):
        assert S._preflight_merge_disk(
            _FakeAdapterModel(),
            "model",
            "merged_16bit",
            forwards_state_dict = True,
            writer_runs_merge_guard = True,
        ) == ("/tmp/unsloth_saves/model")

    def test_the_ask_clears_the_guard_that_comes_next(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 30 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        S._preflight_merge_disk(
            _FakeAdapterModel(),
            "model",
            "merged_16bit",
            forwards_state_dict = True,
            writer_runs_merge_guard = True,
        )
        assert int(asked[0] * 0.95) >= 30 * GB
        assert int(31 * GB * 0.95) < 30 * GB


class TestSixteenBitCheckpointDetection:
    """`needs_merge` is "does a 16-bit checkpoint get written", not "is it PEFT"."""

    class _NonPeft:
        class config:
            _name_or_path = "unsloth/Qwen3-32B"

    class _NonPeftFromDisk:
        def __init__(self, directory):
            self.config = type("cfg", (), {"_name_or_path": directory})()

    def test_a_hub_id_still_writes_a_checkpoint(self):
        assert S._gguf_writes_16bit_checkpoint(self._NonPeft()) is True

    def test_an_existing_local_checkpoint_is_reused(self, tmp_path):
        assert S._gguf_writes_16bit_checkpoint(self._NonPeftFromDisk(str(tmp_path))) is False

    def test_no_config_at_all_is_counted(self):
        assert S._gguf_writes_16bit_checkpoint(_FakeModel()) is True

    def test_a_packed_gguf_model_from_a_local_folder_writes_its_dense_base(self, tmp_path):
        import torch
        from unsloth.kernels import gguf_reference as ref
        from unsloth.models import gguf_packed as gp

        q8_0 = ref.GGML_TYPE_IDS["Q8_0"]
        model = torch.nn.Module()
        model.q_proj = gp.UnslothGGUFLinear.from_packed(
            torch.zeros(32, ref.row_bytes(q8_0, 32), dtype = torch.uint8), q8_0, 32, 32
        )
        model.config = type("cfg", (), {"_name_or_path": str(tmp_path)})()
        assert S._gguf_writes_16bit_checkpoint(model) is True


class TestFallbackCheckpointDtype:
    """Non-PEFT fallback writes the model at its own dtype, so fp32 costs twice the 2-byte estimate."""

    @pytest.fixture
    def sized_from_parameters(self, monkeypatch):
        import torch
        monkeypatch.setattr(
            S,
            "model_16bit_bytes",
            lambda model: sum(p.numel() for p in model.parameters()) * 2,
        )
        return torch

    def test_float32_parameters_cost_the_difference(self, sized_from_parameters):
        torch = sized_from_parameters
        model = torch.nn.Linear(8, 8, dtype = torch.float32)
        n_parameters = sum(p.numel() for p in model.parameters())
        assert S._fallback_checkpoint_extra_bytes(model) == n_parameters * 2

    def test_a_sixteen_bit_model_adds_nothing(self, sized_from_parameters):
        torch = sized_from_parameters
        model = torch.nn.Linear(8, 8, dtype = torch.bfloat16)
        assert S._fallback_checkpoint_extra_bytes(model) == 0

    def test_a_reused_checkpoint_on_disk_adds_nothing(self, sized_from_parameters, tmp_path):
        torch = sized_from_parameters
        model = torch.nn.Linear(8, 8, dtype = torch.float32)
        model.config = type("cfg", (), {"_name_or_path": str(tmp_path)})()
        assert S._fallback_checkpoint_extra_bytes(model) == 0

    def test_a_supplied_state_dict_is_what_gets_sized(self, sized_from_parameters, tmp_path):
        torch = sized_from_parameters
        model = torch.nn.Linear(8, 8, dtype = torch.bfloat16)
        model.config = type("cfg", (), {"_name_or_path": str(tmp_path)})()
        state_dict = {k: v.float() for k, v in model.state_dict().items()}
        n_parameters = sum(p.numel() for p in model.parameters())
        assert S._fallback_checkpoint_extra_bytes(model, state_dict) == n_parameters * 2

    def test_an_unmeasurable_model_adds_nothing(self):
        assert S._fallback_checkpoint_extra_bytes(_FakeModel()) == 0

    def test_the_gguf_preflight_asks_for_it(self, sized_from_parameters, monkeypatch):
        torch = sized_from_parameters
        asked = []
        model = torch.nn.Linear(8, 8, dtype = torch.float32)
        n_parameters = sum(p.numel() for p in model.parameters())
        monkeypatch.setattr(S, "estimate_gguf_export_bytes", lambda **kwargs: 100 * GB)
        monkeypatch.setattr(S, "free_bytes", lambda path: 1000 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        S._preflight_gguf_disk(model, "model", "q4_k_m", needs_merge = True)
        assert asked == [100 * GB + n_parameters * 2]


class TestFullModelSavedAsLora:
    """A "lora" save with no adapter writes the whole model, so it is sized like a merge."""

    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        # Deliberately not the checkpoint size: a full-model save is written with no cast.
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    @staticmethod
    def _float32_model():
        import torch
        return torch.nn.Linear(8, 8, dtype = torch.float32)

    def test_a_full_model_lora_save_is_sized(self, sized):
        model = self._float32_model()
        expected = sum(p.numel() * p.element_size() for p in model.parameters())
        S._preflight_merge_disk(model, "model", "lora")
        assert sized == [_merge_preflight_ask(expected, 0)]

    def test_it_is_sized_at_the_tensors_own_dtype(self, sized):
        model = self._float32_model()
        n_parameters = sum(p.numel() for p in model.parameters())
        assert S._full_model_checkpoint_bytes(model) == n_parameters * 4
        S._preflight_merge_disk(model, "model", "lora")
        assert sized == [_merge_preflight_ask(n_parameters * 4, 0)]

    def test_a_sixteen_bit_model_is_sized_at_two_bytes(self):
        import torch

        model = torch.nn.Linear(8, 8, dtype = torch.bfloat16)
        n_parameters = sum(p.numel() for p in model.parameters())
        assert S._full_model_checkpoint_bytes(model) == n_parameters * 2

    def test_an_adapter_save_is_still_skipped(self, sized, monkeypatch):
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        assert S._preflight_merge_disk(_FakeAdapterModel(), "model", "lora") == "model"
        assert sized == []

    @pytest.mark.parametrize("save_method", ["LoRA", " lora "])
    def test_the_supported_spellings_are_measured_too(self, sized, save_method):
        S._preflight_merge_disk(self._float32_model(), "model", save_method)
        assert len(sized) == 1

    def test_an_unmeasurable_model_is_left_alone(self, sized):
        assert S._preflight_merge_disk(_FakeModel(), "model", "lora") == "model"
        assert sized == []

    def test_the_redirect_is_taken(self, monkeypatch, capsys):
        monkeypatch.setattr(
            S, "kaggle_tmp_redirect", lambda *a, **k: ("/tmp/unsloth_saves/model", "moved")
        )
        assert S._preflight_merge_disk(self._float32_model(), "model", "lora") == (
            "/tmp/unsloth_saves/model"
        )
        assert "moved" in capsys.readouterr().out

    def test_the_message_does_not_call_it_a_merge(self, monkeypatch):
        described = []
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                described.append(what) or (save_directory, None)
            ),
        )
        S._preflight_merge_disk(self._float32_model(), "model", "lora")
        assert described == ["model checkpoint"]

    def test_the_fallback_really_writes_the_whole_model(self):
        import inspect

        source = inspect.getsource(S.unsloth_generic_save)
        assert "_is_peft = isinstance(model, PeftModel)" in source
        assert "model.save_pretrained(save_directory, **_save_kwargs)" in source

    def test_a_caller_state_dict_is_what_gets_measured(self, sized):
        """Only 16bit saves cast the dict; lora saves may write fp32."""
        import torch

        model = torch.nn.Linear(8, 8, dtype = torch.float16)
        state_dict = {name: tensor.to(torch.float32) for name, tensor in model.state_dict().items()}
        n_parameters = sum(p.numel() for p in model.parameters())
        assert S._full_model_checkpoint_bytes(model, state_dict) == n_parameters * 4
        S._preflight_merge_disk(model, "model", "lora", state_dict = state_dict)
        assert sized == [_merge_preflight_ask(n_parameters * 4, 0)]

    def test_no_state_dict_measures_the_model(self, sized):
        model = self._float32_model()
        n_parameters = sum(p.numel() for p in model.parameters())
        assert S._full_model_checkpoint_bytes(model, None) == n_parameters * 4
        S._preflight_merge_disk(model, "model", "lora", state_dict = None)
        assert sized == [_merge_preflight_ask(n_parameters * 4, 0)]

    def test_an_explicitly_empty_state_dict_is_not_no_state_dict(self, sized):
        """Empty state_dict writes nothing; never fall back to sizing the resident model."""
        model = self._float32_model()
        assert S._full_model_checkpoint_bytes(model, {}) == 0
        assert S._preflight_merge_disk(model, "model", "lora", state_dict = {}) == "model"
        assert sized == [], "nothing is written, so nothing is asked for"

    def test_the_writer_really_forwards_an_empty_dict(self):
        import inspect
        source = inspect.getsource(S.unsloth_generic_save)
        assert (
            'if state_dict is not None:\n            _save_kwargs["state_dict"] = state_dict'
            in source
        )

    def test_both_call_sites_forward_the_dict(self, monkeypatch):
        """Driven, not grepped, since the call text recurs."""
        import torch

        seen = []
        monkeypatch.setattr(
            S,
            "_preflight_merge_disk",
            lambda *args, **kwargs: seen.append(kwargs.get("state_dict", "MISSING")) or args[1],
        )
        state_dict = {"weight": torch.zeros(4)}
        for function in (
            S.unsloth_save_pretrained_merged,
            S.unsloth_generic_save_pretrained_merged,
        ):
            with contextlib.suppress(Exception):
                function(
                    self._float32_model(),
                    "model",
                    tokenizer = None,
                    save_method = "lora",
                    state_dict = state_dict,
                )
        assert seen == [state_dict, state_dict]


class TestASuppliedDictIsWhatASixteenBitSaveWrites:
    """unsloth_generic_save writes the caller's dict, not the model, so the dict sets the size."""

    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    @staticmethod
    def _model():
        import torch
        return torch.nn.Linear(8, 8, dtype = torch.float16)

    @staticmethod
    def _dict(numel = 4096):
        import torch
        return {"model.embed_tokens.weight": torch.zeros(numel, dtype = torch.float32, device = "meta")}

    def test_floats_are_charged_at_two_bytes_whatever_they_arrived_as(self):
        """The writer casts every floating entry to bf16/fp16 before saving."""
        assert S._cast_16bit_state_dict_bytes(self._dict(4096)) == 4096 * 2

    def test_an_integer_entry_keeps_its_own_width(self):
        import torch
        state_dict = {"buffer": torch.zeros(16, dtype = torch.int64)}
        assert S._cast_16bit_state_dict_bytes(state_dict) == 16 * 8

    def test_the_dict_is_measured_and_not_the_model(self, sized):
        state_dict = self._dict(8 * 1024**3 // 2)
        expected = S._cast_16bit_state_dict_bytes(state_dict)
        S._preflight_merge_disk(
            self._model(),
            "model",
            "merged_16bit",
            state_dict = state_dict,
            forwards_state_dict = True,
        )
        assert expected == 8 * GB
        # No adapter: the dict is written with bare `save_pretrained`, so nothing to reserve.
        assert sized == [_merge_preflight_ask(expected, 0)]

    def test_an_empty_dict_writes_nothing(self, sized):
        assert (
            S._preflight_merge_disk(
                self._model(),
                "model",
                "merged_16bit",
                state_dict = {},
                forwards_state_dict = True,
            )
            == "model"
        )
        assert sized == [], "nothing is written, so nothing is asked for"

    def test_no_dict_measures_the_model(self, sized):
        S._preflight_merge_disk(
            self._model(),
            "model",
            "merged_16bit",
            state_dict = None,
            forwards_state_dict = True,
        )
        assert sized == [_merge_preflight_ask(10 * GB, 0)]

    def test_an_adapter_merge_ignores_the_dict(self, sized, monkeypatch):
        """`merge_and_overwrite_lora` takes no state_dict."""
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        S._preflight_merge_disk(
            _FakeAdapterModel(),
            "model",
            "merged_16bit",
            state_dict = self._dict(),
            forwards_state_dict = True,
            writer_runs_merge_guard = True,
        )
        assert sized == [_merge_preflight_ask(10 * GB, 10 * GB)]

    def test_the_other_writer_rebuilds_the_dict(self, sized):
        """`unsloth_save_model` merges the layers itself, so the model is sized."""
        S._preflight_merge_disk(
            self._model(),
            "model",
            "merged_16bit",
            state_dict = self._dict(),
        )
        # It writes the shards itself with no zoo guard: 2 bytes/param, no reserve.
        assert sized == [_merge_preflight_ask(10 * GB, 0)]

    def test_each_call_site_says_what_its_writer_does_with_the_dict(self, monkeypatch):
        """Only on the .model.layers path does unsloth_save_model rebuild the dict."""
        import torch

        seen = []
        monkeypatch.setattr(
            S,
            "_preflight_merge_disk",
            lambda *args, **kwargs: (
                seen.append(
                    (
                        kwargs.get("forwards_state_dict", False),
                        kwargs.get("writes_model_verbatim", False),
                        kwargs.get("writer_runs_merge_guard", False),
                    )
                )
                or args[1]
            ),
        )
        for function in (
            S.unsloth_save_pretrained_merged,
            S.unsloth_generic_save_pretrained_merged,
        ):
            with contextlib.suppress(Exception):
                function(
                    _ModelWithLayers(),
                    "model",
                    tokenizer = None,
                    save_method = "merged_16bit",
                    state_dict = {"weight": torch.zeros(4)},
                )
        # Third flag is the merge guard: only `unsloth_generic_save` with an adapter runs it.
        assert seen == [(False, False, False), (True, False, True)]

    def test_the_writers_really_differ(self):
        import inspect

        generic = inspect.getsource(S.unsloth_generic_save)
        assert '("16bit" in save_method or is_qwen3_5_vlm) and state_dict is None' in generic
        assert "state_dict = _cast_state_dict_16bit(model, state_dict, _target_dtype)" in generic
        assert "state_dict = OrderedDict()" in inspect.getsource(S.unsloth_save_model)


class TestTheGgufSiblingIsMeasuredToo:
    @pytest.fixture
    def split(self, monkeypatch):
        state = {"free": 1000 * GB, "sibling_free": 1000 * GB, "separate": False}

        def fake_free(path):
            return state["sibling_free"] if str(path).endswith("_gguf") else state["free"]

        def fake_estimate(**kwargs):
            if kwargs.get("base_cache_copy"):
                return 48 * GB
            return 34 * GB if kwargs.get("needs_merge", True) else 18 * GB

        monkeypatch.setattr(S, "free_bytes", fake_free)
        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        # Only save-dir and sibling split; conversion goes with sibling, checkpoint is alone.
        monkeypatch.setattr(
            S,
            "_on_separate_filesystems",
            lambda left, right: state["separate"]
            if (str(left), str(right)) == ("model", "model_gguf")
            else False,
        )
        monkeypatch.setattr(S, "_shares_filesystem", lambda left, right: False)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def test_a_tighter_sibling_filesystem_refuses(self, split):
        """`model` is a symlink onto a big disk; `model_gguf` is not."""
        split.update(free = 1000 * GB, sibling_free = 10 * GB, separate = True)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert "model_gguf" in str(error.value)

    @pytest.mark.parametrize(
        "free_gb,expected",
        [(1000, ("model", True)), (40, ("model", False))],
    )
    def test_one_filesystem_is_unchanged(self, split, free_gb, expected):
        split.update(free = free_gb * GB, sibling_free = free_gb * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == expected

    def test_a_roomier_sibling_is_not_a_refusal(self, split):
        """5GB holds neither half, so this is the checkpoint's own refusal."""
        split.update(free = 5 * GB, sibling_free = 1000 * GB, separate = True)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert "model_gguf" not in str(error.value)

    def test_the_sibling_is_sized_without_the_checkpoint(self, split):
        """20GB holds the quants but not the merge, and only the quants go there."""
        split.update(free = 1000 * GB, sibling_free = 20 * GB, separate = True)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)

    def test_an_unmeasurable_sibling_leaves_the_decision_alone(self, split, monkeypatch):
        split["separate"] = True
        monkeypatch.setattr(
            S, "free_bytes", lambda path: None if str(path).endswith("_gguf") else 1000 * GB
        )
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)

    def test_an_unmeasurable_save_directory_leaves_the_decision_alone(self, split, monkeypatch):
        split["separate"] = True
        monkeypatch.setattr(
            S, "free_bytes", lambda path: 1 * GB if str(path).endswith("_gguf") else None
        )
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)

    def test_the_sibling_measured_is_the_redirect_target(self, split, monkeypatch):
        probed = []
        monkeypatch.setattr(
            S, "kaggle_tmp_redirect", lambda *a, **k: ("/tmp/unsloth_saves/model", "moved")
        )
        monkeypatch.setattr(S, "free_bytes", lambda path: probed.append(path) or 1000 * GB)
        S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert probed == ["/tmp/unsloth_saves/model", "/tmp/unsloth_saves/model_gguf"]

    def test_an_estimator_that_cannot_size_the_sibling_keeps_the_main_guard(
        self, split, monkeypatch
    ):
        def fake_estimate(**kwargs):
            if not kwargs.get("needs_merge", True):
                raise TypeError("older unsloth_zoo")
            return 48 * GB if kwargs.get("base_cache_copy") else 34 * GB

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        split.update(free = 10 * GB, sibling_free = 10 * GB)
        with pytest.raises(RuntimeError):
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")

    def test_the_export_writes_where_the_preflight_measured(self):
        import inspect

        assert S._gguf_output_directory("model") == "model_gguf"
        source = inspect.getsource(S.unsloth_save_pretrained_gguf)
        assert "gguf_directory = _gguf_output_directory(save_directory)" in source
        assert 'f"{save_directory}_gguf"' not in inspect.getsource(S._preflight_gguf_disk)


class TestEachFilesystemIsChargedForWhatItHolds:
    CHECKPOINT = 16 * GB
    SIBLING = 18 * GB
    AGGREGATE = 34 * GB
    AGGREGATE_WITH_CACHE = 48 * GB

    @pytest.fixture
    def split(self, monkeypatch):
        state = {"free": 1000 * GB, "sibling_free": 1000 * GB, "separate": True}

        def fake_estimate(**kwargs):
            if not kwargs.get("needs_merge", True):
                return self.SIBLING
            if kwargs.get("base_cache_copy"):
                return self.AGGREGATE_WITH_CACHE
            return self.AGGREGATE

        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: state["sibling_free"] if str(path).endswith("_gguf") else state["free"],
        )
        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(
            S,
            "_on_separate_filesystems",
            lambda left, right: state["separate"]
            if (str(left), str(right)) == ("model", "model_gguf")
            else False,
        )
        monkeypatch.setattr(S, "_shares_filesystem", lambda left, right: False)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        # The reserve belongs to `merge_and_overwrite_lora`, which only a PEFT model reaches.
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def test_a_split_export_that_fits_is_not_refused(self, split):
        split.update(free = 20 * GB, sibling_free = 1000 * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", False)

    @pytest.mark.parametrize("free_gb,fits", [(17, True), (16, False)])
    def test_the_checkpoint_portion_is_the_boundary(self, split, free_gb, fits):
        """The 0.95 reserve puts the checkpoint boundary at 16.85GB, not 16GB."""
        split.update(free = free_gb * GB, sibling_free = 1000 * GB)
        if fits:
            assert S._preflight_gguf_disk(_FakeAdapterModel(), "model", "q4_k_m") == (
                "model",
                False,
            )
        else:
            with pytest.raises(RuntimeError) as error:
                S._preflight_gguf_disk(_FakeAdapterModel(), "model", "q4_k_m")
            assert "about 16.8GB" in str(error.value)

    def test_the_cache_copy_is_charged_here_too(self, split):
        split.update(free = 30 * GB, sibling_free = 1000 * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", True)
        split.update(free = 29 * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", False)

    def test_the_split_carries_the_merge_guards_own_reserve(self, split):
        split.update(free = 16 * GB, sibling_free = 1000 * GB)
        with pytest.raises(RuntimeError):
            S._preflight_gguf_disk(_FakeAdapterModel(), "model", "q4_k_m")
        assert S.free_bytes("model") * S._MERGE_FREE_SPACE_RESERVE < self.CHECKPOINT

    def test_only_a_lora_merge_is_charged_the_reserve(self, split):
        split.update(free = 16 * GB, sibling_free = 1000 * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", False)

    def test_the_non_peft_writer_really_has_no_guard(self):
        import inspect

        source = inspect.getsource(S.unsloth_save_pretrained_gguf)
        fallback = source.split("Saving directly without LoRA merge")[1]
        assert "self.save_pretrained(save_directory" in fallback
        assert "merge_and_overwrite_lora" not in fallback

    def test_an_export_writing_no_merge_is_not_charged_the_reserve(self, split):
        split.update(free = 1 * GB, sibling_free = 1000 * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", needs_merge = False) == (
            "model",
            True,
        )

    def test_the_reserve_never_exceeds_the_aggregate(self, split, monkeypatch):
        monkeypatch.setattr(
            S,
            "estimate_gguf_export_bytes",
            lambda **kwargs: (
                1 * GB
                if not kwargs.get("needs_merge", True)
                else (
                    self.AGGREGATE_WITH_CACHE if kwargs.get("base_cache_copy") else self.AGGREGATE
                )
            ),
        )
        split.update(free = 34 * GB, sibling_free = 1000 * GB)
        assert S._preflight_gguf_disk(_FakeAdapterModel(), "model", "q4_k_m") == ("model", False)

    def test_a_short_sibling_roomier_than_the_checkpoint_disk_still_refuses(self, split):
        split.update(free = 5 * GB, sibling_free = 10 * GB)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert "model_gguf" in str(error.value)

    @pytest.mark.parametrize(
        "free_gb,expected",
        [
            (5, "raises"),
            (16, "raises"),
            (20, "raises"),
            (34, ("model", False)),
            (40, ("model", False)),
            (48, ("model", True)),
            (1000, ("model", True)),
        ],
    )
    def test_one_filesystem_is_unchanged_across_the_range(self, split, free_gb, expected):
        split.update(free = free_gb * GB, sibling_free = free_gb * GB, separate = False)
        if expected == "raises":
            with pytest.raises(RuntimeError) as error:
                S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
            assert "about 34.0GB" in str(error.value)
            assert "model_gguf" not in str(error.value)
        else:
            assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == expected

    def test_one_filesystem_that_moved_between_the_probes_is_still_one(self, split):
        split.update(free = 20 * GB, sibling_free = 20 * GB - 4096, separate = False)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert "about 34.0GB" in str(error.value)

    def test_two_filesystems_with_the_same_free_space_are_still_two(self, split):
        split.update(free = 20 * GB, sibling_free = 20 * GB, separate = True)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m") == ("model", False)

    def test_an_unmeasurable_sibling_charges_the_aggregate(self, split, monkeypatch):
        monkeypatch.setattr(
            S, "free_bytes", lambda path: None if str(path).endswith("_gguf") else 20 * GB
        )
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert "about 34.0GB" in str(error.value)

    def test_a_sibling_the_estimator_cannot_size_charges_the_aggregate(self, split, monkeypatch):
        def fake_estimate(**kwargs):
            if not kwargs.get("needs_merge", True):
                raise TypeError("older unsloth_zoo")
            return self.AGGREGATE_WITH_CACHE if kwargs.get("base_cache_copy") else self.AGGREGATE

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        split.update(free = 20 * GB, sibling_free = 1000 * GB)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
        assert "about 34.0GB" in str(error.value)

    def _outcome_before(self, free, sibling_free):
        if sibling_free < free and sibling_free < self.SIBLING:
            return "raises"
        if free >= self.AGGREGATE_WITH_CACHE:
            return ("model", True)
        if free >= self.AGGREGATE:
            return ("model", False)
        return "raises"

    def test_the_split_never_refuses_where_the_aggregate_allowed(self, split):
        for free_gb in (1, 5, 16, 17, 20, 34, 48, 100):
            for sibling_gb in (1, 5, 17, 18, 19, 50, 1000):
                split.update(free = free_gb * GB, sibling_free = sibling_gb * GB)
                try:
                    now = S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m")
                except RuntimeError:
                    now = "raises"
                before = self._outcome_before(free_gb * GB, sibling_gb * GB)
                if now == "raises":
                    assert before == "raises", (free_gb, sibling_gb)

    def test_the_probe_matches_free_bytes_on_one_filesystem(self, tmp_path):
        directory = tmp_path / "model"
        directory.mkdir()
        assert S._on_separate_filesystems(str(directory), f"{directory}_gguf") is False
        assert S._filesystem_id(str(directory)) == S._filesystem_id(f"{directory}_gguf")

    def test_the_probe_sees_a_real_second_filesystem(self, tmp_path):
        other = "/dev/shm"
        if not os.path.isdir(other) or os.stat(other).st_dev == os.stat(tmp_path).st_dev:
            pytest.skip("no second filesystem available here")
        directory = tmp_path / "model"
        directory.symlink_to(other)
        assert S._on_separate_filesystems(str(directory), f"{directory}_gguf") is True

    def test_an_unidentifiable_path_is_not_split(self):
        class _Unusable:
            def __str__(self):
                raise ValueError("not a path")

        assert S._filesystem_id(_Unusable()) is None
        assert S._on_separate_filesystems(_Unusable(), "model_gguf") is False

    def test_a_zero_device_id_is_unmeasurable(self, tmp_path, monkeypatch):
        directory = tmp_path / "model"
        directory.mkdir()

        class _Zero:
            st_dev = 0

        real_stat = os.stat
        monkeypatch.setattr(
            S.os,
            "stat",
            lambda path, *a, **k: _Zero()
            if str(path) == str(directory)
            else real_stat(path, *a, **k),
        )
        assert S._filesystem_id(str(directory)) is None
        assert S._on_separate_filesystems(str(directory), f"{directory}_gguf") is False


class TestDisabledImatrixIsNotSizedAsAnImatrix:
    @pytest.mark.parametrize("value", [None, False])
    def test_agrees_with_the_resolver(self, value):
        assert S._imatrix_is_enabled(value) is False
        assert S._resolve_imatrix_file(_FakeModel(), value, None, "unused") is None

    def test_a_real_path_is_enabled(self, tmp_path):
        path = tmp_path / "imatrix.gguf"
        path.write_bytes(b"x")
        assert S._imatrix_is_enabled(str(path)) is True
        assert S._resolve_imatrix_file(_FakeModel(), str(path), None, str(tmp_path)) == str(path)

    def test_a_disabled_imatrix_keeps_the_single_pass_conversion(self):
        assert S._choose_first_conversion(["q8_0"], "f16", has_imatrix = False) == "q8_0"
        assert S._choose_first_conversion(["q8_0"], "f16", has_imatrix = True) == "f16"


class TestKaggleNeverPricesACacheCopy:
    @pytest.fixture
    def asked(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            S,
            "estimate_gguf_export_bytes",
            lambda **kwargs: seen.append(kwargs)
            or (44 * GB if kwargs.get("base_cache_copy") else 30 * GB),
        )
        monkeypatch.setattr(S, "free_bytes", lambda path: 1000 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                seen.append({"need_bytes": need_bytes}) or (save_directory, None)
            ),
        )
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return seen

    @pytest.mark.parametrize("environment", ["IS_KAGGLE_ENVIRONMENT", "IS_COLAB_ENVIRONMENT"])
    def test_the_redirect_is_priced_without_the_cache(self, asked, monkeypatch, environment):
        monkeypatch.setattr(S, environment, True)
        S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", needs_merge = True)
        assert not any(call.get("base_cache_copy") for call in asked)
        assert asked[-1]["need_bytes"] == 30 * GB

    def test_an_ordinary_machine_still_prices_it(self, asked, monkeypatch):
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", needs_merge = True)
        assert any(call.get("base_cache_copy") for call in asked)
        assert asked[-1]["need_bytes"] == 44 * GB


class _Packed4bitParameter:
    class _QuantState:
        def __init__(self, shape):
            self.shape = shape

    def __init__(self, logical):
        self.logical_numel = logical
        self.quant_state = self._QuantState((logical,))

    def numel(self):
        return self.logical_numel // 2


class _NamedModule(_FakeModule):
    def named_parameters(self, prefix = ""):
        for index, parameter in enumerate(self._parameters):
            yield f"{prefix}weight{index}", parameter
        for name, child in self._children.items():
            yield from child.named_parameters(f"{prefix}{name}.")


class TestIgnoredModulesAreSizedFromLogicalShapes:
    @pytest.fixture
    def logical(self, monkeypatch):
        seen = []

        def fake_logical_numel(parameter, name = ""):
            seen.append(name)
            return getattr(parameter, "logical_numel", parameter.numel())

        monkeypatch.setattr(S, "logical_numel", fake_logical_numel)
        return seen

    def _model(self):
        return _ShapedModel(
            children = {
                "model": _NamedModule(
                    children = {
                        "layers": _NamedModule(
                            children = {
                                "0": _NamedModule(
                                    children = {
                                        "linear_attn": _NamedModule(
                                            children = {
                                                "in_proj_qkvz": _NamedModule(
                                                    parameters = [_Packed4bitParameter(4 * GB)],
                                                ),
                                            },
                                        ),
                                    },
                                ),
                            },
                        ),
                    },
                ),
            },
            config = _Config(model_type = "qwen3_next"),
        )

    def test_a_four_bit_ignored_module_is_charged_its_logical_size(self, logical):
        model = self._model()
        patterns = S._compressed_ignore_patterns(model)
        # 4e9 logical parameters at 2 bytes, not the 2e9 packed ones.
        assert S._unquantized_parameter_bytes(model, patterns) == 8 * GB

    def test_the_packed_count_is_not_what_is_used(self, monkeypatch):
        monkeypatch.setattr(S, "logical_numel", lambda parameter, name = "": parameter.numel())
        model = self._model()
        patterns = S._compressed_ignore_patterns(model)
        assert S._unquantized_parameter_bytes(model, patterns) == 4 * GB

    def test_the_parameter_name_reaches_the_helper(self, logical):
        """MXFP4 packing has no `quant_state`; only the name gives it away."""
        model = self._model()
        S._unquantized_parameter_bytes(model, S._compressed_ignore_patterns(model))
        assert "weight0" in logical

    def test_the_embeddings_go_through_it_too(self, logical):
        model = _ShapedModel(
            children = {},
            config = _Config(),
            input_embeddings = _embedding(1 * GB),
        )
        assert S._unquantized_parameter_bytes(model) == 2 * GB
        assert logical, "the embedding weight was measured without the helper"

    def test_a_head_trained_in_full_is_counted_once(self, logical):
        trained = _embedding(1 * GB)
        copies = _NamedModule(children = {"default": _NamedModule([trained.weight])})
        original = _NamedModule([_FakeParameter(1 * GB)])
        head = _NamedModule(children = {"original_module": original, "modules_to_save": copies})
        model = _ShapedModel(
            children = {
                "base_model": _NamedModule(
                    children = {"model": _NamedModule(children = {"lm_head": head})},
                ),
            },
            config = _Config(),
            output_embeddings = trained,
        )
        patterns = S._compressed_ignore_patterns(model)
        assert S._unquantized_parameter_bytes(model, patterns) == 2 * GB

    def test_a_module_that_cannot_name_its_parameters_still_counts(self, logical):
        model = _ShapedModel(
            children = {
                "visual": _FakeModule(parameters = [_FakeParameter(1 * GB)]),
            },
            config = _Config(),
        )
        assert S._unquantized_parameter_bytes(model, ["re:.*visual.*"]) == 2 * GB

    def test_the_helper_is_the_one_the_merge_estimate_uses(self):
        from unsloth import disk_utils
        assert S.logical_numel is disk_utils.logical_numel
        assert "logical_numel" in disk_utils.__all__

    def test_a_helper_that_raises_leaves_the_estimate_standing(self, monkeypatch):
        def boom(parameter, name = ""):
            raise RuntimeError("no")

        monkeypatch.setattr(S, "logical_numel", boom)
        model = self._model()
        assert S._unquantized_parameter_bytes(model, S._compressed_ignore_patterns(model)) == 0


class TestADisposableMergeIsNotChargedForAllThreeAtOnce:
    AGGREGATE = 141 * GB
    AGGREGATE_WITH_CACHE = 204 * GB
    MERGE_PHASE = 123 * GB  # merge + intermediate, before reclamation
    QUANT_PHASE = 78 * GB  # intermediate + quants, after it

    @pytest.fixture
    def phases(self, monkeypatch, tmp_path):
        state = {"free": 132 * GB, "separate": False}

        def fake_estimate(**kwargs):
            if not kwargs.get("needs_merge", True):
                return self.QUANT_PHASE if kwargs.get("quantization_methods") else 60 * GB
            if not kwargs.get("quantization_methods"):
                return self.MERGE_PHASE
            return self.AGGREGATE_WITH_CACHE if kwargs.get("base_cache_copy") else self.AGGREGATE

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: 1000 * GB if str(path).endswith("_gguf") else state["free"],
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: (a[0], None))
        monkeypatch.setattr(
            S,
            "_on_separate_filesystems",
            lambda left, right: state["separate"] and str(right).endswith("_gguf"),
        )
        monkeypatch.setattr(S, "_shares_filesystem", lambda left, right: False)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        # Without bf16 support the preflight lowers bf16 to f16, adding a quantize pass.
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda *a, **k: True)
        state["directory"] = str(tmp_path / "model")
        return state

    def _preflight(self, phases, **kwargs):
        kwargs.setdefault("merge_is_disposable", True)
        return S._preflight_gguf_disk(
            _FakeAdapterModel(),
            phases["directory"],
            "q4_k_m",
            first_conversion = "bf16",
            **kwargs,
        )

    def test_the_export_the_reclamation_makes_work_is_not_refused(self, phases):
        assert self._preflight(phases) == (phases["directory"], False)

    def test_a_merge_that_is_not_disposable_still_needs_all_three(self, phases):
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases, merge_is_disposable = False)
        assert "141.0GB" in str(error.value)

    def test_the_default_is_the_aggregate(self, phases):
        with pytest.raises(RuntimeError):
            S._preflight_gguf_disk(
                _FakeModel(), phases["directory"], "q4_k_m", first_conversion = "bf16"
            )

    @pytest.mark.parametrize("free_gb,fits", [(123, True), (122, False)])
    def test_the_larger_phase_is_the_boundary(self, phases, free_gb, fits):
        phases.update(free = free_gb * GB)
        if fits:
            assert self._preflight(phases) == (phases["directory"], False)
        else:
            with pytest.raises(RuntimeError) as error:
                self._preflight(phases)
            assert "123.0GB" in str(error.value)

    def test_the_cache_copy_rides_on_top_of_the_peak(self, phases):
        """204 - 141 = 63GB of cached base, on top of the 123GB peak."""
        phases.update(free = 186 * GB)
        assert self._preflight(phases) == (phases["directory"], True)
        phases.update(free = 185 * GB)
        assert self._preflight(phases) == (phases["directory"], False)

    def test_an_export_with_no_merge_is_unchanged(self, phases):
        phases.update(free = 70 * GB)
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases, needs_merge = False)
        assert "78.0GB" in str(error.value)

    def test_a_single_pass_export_gets_no_relief(self, phases):
        phases.update(free = 132 * GB)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(
                _FakeModel(),
                phases["directory"],
                "bf16",
                first_conversion = "bf16",
                merge_is_disposable = True,
            )
        assert "141.0GB" in str(error.value)

    def test_a_reused_output_directory_gets_no_relief(self, phases):
        directory = phases["directory"]
        os.makedirs(directory, exist_ok = True)
        with open(os.path.join(directory, "model.safetensors"), "w") as handle:
            handle.write("x")
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases)
        assert "141.0GB" in str(error.value)

    def test_an_unrelated_file_in_the_output_directory_is_not_a_merge(self, phases):
        directory = phases["directory"]
        os.makedirs(directory, exist_ok = True)
        with open(os.path.join(directory, "optimizer.pt"), "w") as handle:
            handle.write("x")
        assert self._preflight(phases) == (directory, False)

    def test_an_unreadable_output_directory_gets_no_relief(self, phases, monkeypatch):
        def boom(path):
            raise PermissionError("no")

        monkeypatch.setattr(S.os, "listdir", boom)
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases)
        assert "141.0GB" in str(error.value)

    def test_split_storage_charges_each_side_instead(self, phases):
        phases.update(separate = True, free = 62 * GB)
        # 141 - 78 = 63GB checkpoint, 66.3GB with the merge's 0.95 reserve.
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases)
        assert "66.3GB" in str(error.value)

    def test_it_can_only_ever_lower_the_figure(self, phases, monkeypatch):
        monkeypatch.setattr(
            S,
            "estimate_gguf_export_bytes",
            lambda **kwargs: 300 * GB
            if kwargs.get("base_cache_copy")
            else (200 * GB if not kwargs.get("quantization_methods") else 141 * GB),
        )
        phases.update(free = 132 * GB)
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases)
        assert "141.0GB" in str(error.value)

    def test_an_estimator_that_cannot_size_a_phase_charges_the_aggregate(self, phases, monkeypatch):
        real = S.estimate_gguf_export_bytes

        def fake_estimate(**kwargs):
            if kwargs.get("needs_merge", True) and not kwargs.get("quantization_methods"):
                raise RuntimeError("no")
            return real(**kwargs)

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        with pytest.raises(RuntimeError) as error:
            self._preflight(phases)
        assert "141.0GB" in str(error.value)

    def _redirect_ask(self, phases, monkeypatch, **kwargs):
        asked = []
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", True)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        try:
            self._preflight(phases, **kwargs)
        except RuntimeError:
            # The ask is recorded before the refusal.
            pass
        return asked

    def test_the_redirect_is_asked_for_the_peak_and_not_the_aggregate(self, phases, monkeypatch):
        assert self._redirect_ask(phases, monkeypatch) == [self.MERGE_PHASE]

    def test_a_merge_that_is_not_disposable_still_asks_the_aggregate(self, phases, monkeypatch):
        asked = self._redirect_ask(phases, monkeypatch, merge_is_disposable = False)
        assert asked == [self.AGGREGATE]

    def test_split_storage_asks_the_aggregate(self, phases, monkeypatch):
        phases.update(separate = True)
        asked = self._redirect_ask(phases, monkeypatch)
        assert asked == [self.AGGREGATE]

    def _reuse(self, phases):
        directory = phases["directory"]
        os.makedirs(directory, exist_ok = True)
        with open(os.path.join(directory, "model.safetensors"), "w") as handle:
            handle.write("x")
        return directory

    def test_a_reused_output_directory_asks_the_aggregate_first(self, phases, monkeypatch):
        self._reuse(phases)
        assert self._redirect_ask(phases, monkeypatch) == [self.AGGREGATE, self.MERGE_PHASE]

    def test_a_reused_output_directory_with_room_here_is_asked_once(self, phases, monkeypatch):
        self._reuse(phases)
        phases.update(free = self.AGGREGATE)
        assert self._redirect_ask(phases, monkeypatch) == [self.AGGREGATE]

    def _zoo_redirect(self, phases, monkeypatch, tmp_path, working_free, tmp_free):
        target = str(tmp_path / "overlay" / "unsloth_saves" / "model")
        asked = []

        def redirect(
            save_directory,
            need_bytes = 0,
            what = "export",
        ):
            asked.append(need_bytes)
            if tmp_free <= working_free or need_bytes <= 0:
                return save_directory, None
            if working_free >= need_bytes or tmp_free < need_bytes:
                return save_directory, None
            os.makedirs(target, exist_ok = True)
            return target, f"Unsloth: moved to {target}"

        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", True)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", redirect)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: tmp_free if str(path).startswith(target) else working_free,
        )
        directory, _ = self._preflight(phases)
        return asked, directory

    def test_a_reused_directory_is_relocated_instead_of_refused(
        self, phases, monkeypatch, tmp_path, capsys
    ):
        self._reuse(phases)
        phases.update(free = 100 * GB)
        asked, directory = self._zoo_redirect(
            phases, monkeypatch, tmp_path, working_free = 100 * GB, tmp_free = 130 * GB
        )
        assert asked == [self.AGGREGATE, self.MERGE_PHASE]
        assert directory == str(tmp_path / "overlay" / "unsloth_saves" / "model")
        assert "moved to" in capsys.readouterr().out

    def test_a_move_the_aggregate_would_have_made_is_not_cancelled(
        self, phases, monkeypatch, tmp_path
    ):
        self._reuse(phases)
        phases.update(free = 130 * GB)
        asked, directory = self._zoo_redirect(
            phases, monkeypatch, tmp_path, working_free = 130 * GB, tmp_free = 200 * GB
        )
        assert asked == [self.AGGREGATE]
        assert directory == str(tmp_path / "overlay" / "unsloth_saves" / "model")

    def test_save_to_gguf_passes_the_flag_through(self):
        import inspect

        source = inspect.getsource(S.unsloth_save_pretrained_gguf)
        assert "merge_is_disposable = merge_is_disposable" in source
        assert source.index("_preflight_gguf_disk(") < source.index(
            'del arguments["merge_is_disposable"]'
        )


class TestTheConversionWorkingDirectoryIsMeasured:
    TMP = "/tmp/unsloth_saves/model"
    WORKING = "/kaggle/working"

    @pytest.fixture
    def kaggle(self, monkeypatch):
        state = {"cwd_free": 19 * GB, "conversion": self.WORKING}

        def fake_estimate(**kwargs):
            total = 60 * GB if kwargs.get("needs_merge", True) else 0
            total += 30 * GB
            if kwargs.get("quantization_methods"):
                total += 9 * GB
            return total

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: 1000 * GB if str(path).startswith("/tmp") else state["cwd_free"],
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: (self.TMP, "moved to /tmp"))
        monkeypatch.setattr(
            S,
            "_on_separate_filesystems",
            lambda left, right: str(left).startswith("/tmp") != str(right).startswith("/tmp"),
        )
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: state["conversion"])
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def _preflight(self):
        return S._preflight_gguf_disk(
            _FakeModel(), "/kaggle/working/model", "q4_k_m", first_conversion = "bf16"
        )

    def test_a_redirect_that_cannot_hold_the_conversion_is_refused(self, kaggle):
        with pytest.raises(RuntimeError) as error:
            self._preflight()
        message = str(error.value)
        assert self.WORKING in message and f"{self.TMP}_gguf" in message
        assert "19.0GB free" in message and "30.0GB" in message
        assert "UNSLOTH_DISK_PREFLIGHT=0" in message

    def test_a_working_directory_with_room_changes_nothing(self, kaggle):
        kaggle.update(cwd_free = 31 * GB)
        assert self._preflight() == (self.TMP, True)

    def test_the_boundary_is_the_conversion_alone(self, kaggle):
        kaggle.update(cwd_free = 30 * GB)
        assert self._preflight() == (self.TMP, True)
        kaggle.update(cwd_free = 29 * GB)
        with pytest.raises(RuntimeError):
            self._preflight()

    def test_a_working_directory_on_the_same_filesystem_is_not_charged(self, kaggle):
        kaggle.update(conversion = "/tmp/somewhere", cwd_free = 1 * GB)
        assert self._preflight() == (self.TMP, True)

    def test_an_unmeasurable_working_directory_leaves_the_decision_alone(self, kaggle):
        kaggle.update(cwd_free = None)
        assert self._preflight() == (self.TMP, True)

    def test_a_working_directory_that_cannot_be_identified_is_not_charged(self, kaggle):
        kaggle.update(conversion = None)
        assert self._preflight() == (self.TMP, True)

    def test_it_is_not_reached_when_the_preflight_is_disabled(self, kaggle, monkeypatch):
        monkeypatch.setenv("UNSLOTH_DISK_PREFLIGHT", "0")
        assert self._preflight() == ("/kaggle/working/model", True)

    def test_a_staged_conversion_does_not_charge_the_working_directory(self, kaggle, monkeypatch):
        seen = []
        monkeypatch.setattr(
            S, "_gguf_conversion_is_staged", lambda directory: seen.append(directory) or True
        )
        kaggle.update(cwd_free = 1 * GB)
        assert self._preflight() == (self.TMP, True)
        assert seen == [f"{self.TMP}_gguf"]


class TestWhereTheConversionWrites:
    def test_a_writable_working_directory_wins(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert S._gguf_conversion_directory("model") == os.getcwd()

    def test_an_unwritable_working_directory_falls_back_to_the_model(self, monkeypatch):
        monkeypatch.setattr(S, "_directory_is_writable", lambda directory: False)
        assert S._gguf_conversion_directory("model") == "model"

    def test_an_unreadable_working_directory_is_unmeasurable(self, monkeypatch):
        def boom():
            raise OSError("no")

        monkeypatch.setattr(S.os, "getcwd", boom)
        assert S._gguf_conversion_directory("model") is None


class TestTheStagingPrediction:
    def test_a_writable_parent_stages(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S, "IS_WINDOWS", False)
        target = tmp_path / "a" / "model_gguf"
        assert S._gguf_conversion_is_staged(str(target))
        staging, created = S._gguf_conversion_staging(str(target))
        assert staging is not None and created

    def test_an_unwritable_parent_does_not(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S, "IS_WINDOWS", False)
        monkeypatch.setattr(S, "_directory_is_writable", lambda directory: False)
        assert not S._gguf_conversion_is_staged(str(tmp_path / "model_gguf"))

    def test_windows_keeps_the_working_directory_charge(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S, "IS_WINDOWS", True)
        assert not S._gguf_conversion_is_staged(str(tmp_path / "model_gguf"))

    def test_the_probe_answers_for_real_directories(self, tmp_path):
        assert S._directory_is_writable(str(tmp_path)) is True
        assert S._directory_is_writable(str(tmp_path / "nope")) is False

    def test_the_probe_leaves_nothing_behind(self, tmp_path):
        S._directory_is_writable(str(tmp_path))
        assert list(tmp_path.iterdir()) == []


class TestAColocatedConversionIsChargedWithTheCheckpoint:
    CHECKPOINT = 60 * GB
    SIBLING = 60 * GB
    CONVERSION = 60 * GB

    @pytest.fixture
    def colocated(self, monkeypatch):
        state = {"free": 100 * GB, "devices": {"model": 1, "model_gguf": 2, "work": 1}}

        def fake_estimate(**kwargs):
            if not kwargs.get("needs_merge", True):
                return self.SIBLING if kwargs.get("quantization_methods") else self.CONVERSION
            return self.CHECKPOINT + self.SIBLING

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: 1000 * GB if str(path).endswith("_gguf") else state["free"],
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: "work")
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        monkeypatch.setattr(S, "_filesystem_id", lambda path: state["devices"].get(str(path)))
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def _preflight(self):
        return S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", first_conversion = "bf16")

    def test_both_artefacts_are_charged_to_the_one_filesystem(self, colocated):
        with pytest.raises(RuntimeError) as error:
            self._preflight()
        assert "120.0GB" in str(error.value)

    def test_room_for_the_pair_is_not_refused(self, colocated):
        colocated.update(free = 120 * GB)
        assert self._preflight() == ("model", True)

    def test_a_conversion_elsewhere_is_charged_only_once(self, colocated):
        colocated["devices"]["work"] = 2
        assert self._preflight() == ("model", True)

    def test_an_unmeasurable_working_directory_charges_nothing_extra(self, colocated, monkeypatch):
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: None)
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        assert self._preflight() == ("model", True)

    def test_the_predicate_never_guesses(self, monkeypatch):
        monkeypatch.setattr(S, "_filesystem_id", lambda path: None)
        assert S._shares_filesystem("a", "b") is False
        assert S._on_separate_filesystems("a", "b") is False


class TestTheMergeGuardAndTheConversionAreTwoPhases:
    CHECKPOINT = 60 * GB
    SIBLING = 60 * GB
    CONVERSION = 60 * GB

    @pytest.fixture
    def colocated_merge(self, monkeypatch):
        state = {"free": 122 * GB, "conversion": self.CONVERSION}

        def fake_estimate(**kwargs):
            if not kwargs.get("needs_merge", True):
                return self.SIBLING if kwargs.get("quantization_methods") else state["conversion"]
            return self.CHECKPOINT + self.SIBLING

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", fake_estimate)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: 1000 * GB if str(path).endswith("_gguf") else state["free"],
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: "work")
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        monkeypatch.setattr(
            S,
            "_filesystem_id",
            lambda path: 2 if str(path) == "model_gguf" else 1,
        )
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def _preflight(self):
        return S._preflight_gguf_disk(
            _FakeAdapterModel(), "model", "q4_k_m", first_conversion = "bf16"
        )

    def test_the_taller_phase_decides_and_not_their_sum(self, colocated_merge):
        assert self._preflight() == ("model", True)

    def test_the_pair_is_still_charged_in_full(self, colocated_merge):
        colocated_merge.update(free = 119 * GB)
        with pytest.raises(RuntimeError) as error:
            self._preflight()
        assert "120.0GB" in str(error.value)

    def test_the_merge_reserve_survives_a_small_conversion(self, colocated_merge):
        colocated_merge.update(conversion = 1 * GB, free = 62 * GB)
        with pytest.raises(RuntimeError) as error:
            self._preflight()
        assert "63.2GB" in str(error.value)

    def test_a_non_peft_export_is_unchanged(self, colocated_merge):
        colocated_merge.update(free = 120 * GB)
        assert S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", first_conversion = "bf16") == (
            "model",
            True,
        )

    def test_the_guard_really_runs_before_the_conversion(self):
        import inspect

        source = inspect.getsource(S.unsloth_save_pretrained_gguf)
        assert source.index("unsloth_generic_save(**arguments)") < source.index("save_to_gguf(")
        assert "merge_and_overwrite_lora" in inspect.getsource(S.unsloth_generic_save)


class TestTheFallbackFollowsTheReusedCheckpoint:
    class _NonPeftFromDisk:
        def __init__(self, directory):
            self.config = type("cfg", (), {"_name_or_path": directory})()

    def test_the_reused_checkpoint_is_staged_inside_the_gguf_folder(self, tmp_path):
        model = self._NonPeftFromDisk(str(tmp_path))
        assert S._gguf_model_input_directory(model, "model") == "model_gguf"

    def test_a_merged_model_still_reads_the_output(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        assert S._gguf_model_input_directory(_FakeAdapterModel(), "model") == "model"

    def test_a_hub_id_is_not_a_directory(self):
        model = self._NonPeftFromDisk("unsloth/Qwen3-32B")
        assert S._gguf_model_input_directory(model, "model") == "model"

    def test_a_model_with_no_config_reads_the_output(self):
        assert S._gguf_model_input_directory(_FakeModel(), "model") == "model"

    def test_the_probe_measures_the_staged_inputs_filesystem(self, tmp_path, monkeypatch):
        checkpoint = tmp_path / "base"
        checkpoint.mkdir()
        model = self._NonPeftFromDisk(str(checkpoint))
        monkeypatch.setattr(S, "_directory_is_writable", lambda directory: False)
        monkeypatch.setattr(
            S,
            "estimate_gguf_export_bytes",
            lambda **kwargs: 30 * GB if kwargs.get("quantization_methods") else 20 * GB,
        )
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: 1 * GB if str(path) == "output_gguf" else 1000 * GB,
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: (a[0], None))
        monkeypatch.setattr(
            S,
            "_on_separate_filesystems",
            lambda left, right: str(left) != str(right),
        )
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        with pytest.raises(RuntimeError) as error:
            S._preflight_gguf_disk(
                model, "output", "q4_k_m", first_conversion = "bf16", needs_merge = False
            )
        message = str(error.value)
        assert "output_gguf" in message and str(checkpoint) not in message
        assert "1.0GB free" in message

    def test_the_converter_really_falls_back_to_its_input_folder(self):
        import inspect

        from unsloth_zoo import llama_cpp

        source = inspect.getsource(llama_cpp.convert_to_gguf)
        assert "os.path.abspath(input_folder)" in source
        assert '"--outfile": output_file' in source


class TestWhetherTheMergeCanBeReclaimed:
    def test_a_directory_that_does_not_exist_yet(self, tmp_path):
        assert S._merge_reclamation_is_possible(str(tmp_path / "new")) is True

    def test_an_empty_directory(self, tmp_path):
        assert S._merge_reclamation_is_possible(str(tmp_path)) is True

    def test_a_directory_already_holding_a_checkpoint(self, tmp_path):
        (tmp_path / "model.safetensors").write_text("x")
        assert S._merge_reclamation_is_possible(str(tmp_path)) is False

    def test_a_directory_holding_only_training_artifacts(self, tmp_path):
        (tmp_path / "optimizer.pt").write_text("x")
        (tmp_path / "training_args.bin").write_text("x")
        assert S._merge_reclamation_is_possible(str(tmp_path)) is True

    def test_an_unreadable_directory(self, monkeypatch):
        def boom(path):
            raise PermissionError("no")

        monkeypatch.setattr(S.os, "listdir", boom)
        assert S._merge_reclamation_is_possible("model") is False


class TestTheGenericFallbackCopiesWhatItHolds:
    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    @staticmethod
    def _fp32_dict(numel = 4 * 1024**3 // 4):
        import torch
        return {"model.embed_tokens.weight": torch.zeros(numel, dtype = torch.float32, device = "meta")}

    def test_the_dispositions_split_on_the_layout(self):
        import torch
        assert S._merge_writer_disposition(torch.nn.Linear(8, 8), "merged_16bit") == (True, True)
        assert S._merge_writer_disposition(_ModelWithLayers(), "merged_16bit") == (False, False)

    def test_a_supplied_dict_is_written_uncast(self, sized):
        import torch

        state_dict = self._fp32_dict()
        S._preflight_merge_disk(
            torch.nn.Linear(8, 8),
            "model",
            "merged_16bit",
            state_dict = state_dict,
            forwards_state_dict = True,
            writes_model_verbatim = True,
        )
        assert S._cast_16bit_state_dict_bytes(state_dict) == 2 * GB
        assert sized == [_merge_preflight_ask(4 * GB, 0)]

    def test_no_dict_is_the_resident_model_at_its_own_dtype(self, sized):
        import torch

        model = torch.nn.Linear(1024, 1024, bias = False, dtype = torch.float32)
        S._preflight_merge_disk(
            model,
            "model",
            "merged_16bit",
            forwards_state_dict = True,
            writes_model_verbatim = True,
        )
        assert sized == [_merge_preflight_ask(1024 * 1024 * 4, 0)]

    def test_nothing_is_reserved_for_a_merge_that_never_runs(self, sized):
        import torch
        S._preflight_merge_disk(
            torch.nn.Linear(8, 8),
            "model",
            "merged_16bit",
            state_dict = self._fp32_dict(),
            forwards_state_dict = True,
            writes_model_verbatim = True,
        )
        assert sized == [4 * GB], "a reserve would round this up"

    def test_an_adapter_is_left_exactly_as_it_was(self, sized, monkeypatch):
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        S._preflight_merge_disk(
            _FakeAdapterModel(),
            "model",
            "merged_16bit",
            state_dict = self._fp32_dict(),
            forwards_state_dict = True,
            writes_model_verbatim = True,
        )
        # `unsloth_save_model` merges and writes shards itself, so no reserve.
        assert sized == [_merge_preflight_ask(10 * GB, 0)]
        assert S._merge_writer_disposition(_FakeAdapterModel(), "merged_16bit") == (False, False)

    def test_the_writer_really_still_forwards_it(self):
        import inspect

        source = inspect.getsource(S.unsloth_save_model)
        assert (
            'or (not hasattr(model, "model") or not hasattr(internal_model.model, "layers"))'
            in source
        )
        assert "model.save_pretrained(**save_pretrained_settings)" in source


class TestASpecialExportStagesFromTheSuppliedDict:
    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10 * GB)
        monkeypatch.setattr(S, "_unquantized_parameter_bytes", lambda model, patterns = (): 0)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    @staticmethod
    def _dict(gigabytes = 8):
        import torch
        return {
            "model.embed_tokens.weight": torch.zeros(
                gigabytes * 1024**3 // 2, dtype = torch.float16, device = "meta"
            )
        }

    def test_a_compressed_export_measures_the_dict(self, sized):
        import torch
        S._preflight_merge_disk(
            torch.nn.Linear(8, 8),
            "model",
            "fp8",
            state_dict = self._dict(8),
            forwards_state_dict = True,
        )
        # Unreserved: with no adapter `unsloth_generic_save` casts the dict and writes it.
        assert sized == [_merge_preflight_ask(8 * GB + 4 * GB, 0)]

    def test_a_torchao_export_measures_the_dict(self, sized):
        import torch
        S._preflight_merge_disk(
            torch.nn.Linear(8, 8),
            "model",
            "torchao_fp8",
            state_dict = self._dict(8),
            forwards_state_dict = True,
        )
        assert sized == [_merge_preflight_ask(4 * GB, 0)]

    def test_the_special_methods_forward_without_casting_twice(self):
        import torch
        for method in ("fp8", "mxfp4", "torchao_fp8", "torchao_int8"):
            assert S._merge_writer_disposition(torch.nn.Linear(8, 8), method) == (
                True,
                False,
            ), method

    def test_both_special_writers_really_pass_the_dict_on(self):
        import inspect

        for function in (S._unsloth_save_compressed_tensors, S._unsloth_save_torchao):
            source = inspect.getsource(function)
            assert "unsloth_generic_save(" in source
            assert "merge_kwargs" in source
        entrypoint = inspect.getsource(S.unsloth_save_pretrained_merged)
        assert entrypoint.count("state_dict = state_dict,") >= 2


class TestOnlyTheGuardedWriterIsCharged:
    MERGE = 10 * GB

    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []
        monkeypatch.setattr(S, "model_16bit_bytes", lambda model: self.MERGE)
        monkeypatch.setattr(S, "_unquantized_parameter_bytes", lambda model, patterns = (): 0)
        monkeypatch.setattr(
            S,
            "kaggle_tmp_redirect",
            lambda save_directory, need_bytes = 0, what = "export": (
                asked.append(need_bytes) or (save_directory, None)
            ),
        )
        return asked

    @pytest.fixture
    def adapter(self, monkeypatch):
        monkeypatch.setattr(S, "PeftModel", _FakeAdapterModel)
        return _FakeAdapterModel()

    def test_a_generic_sixteen_bit_save_with_no_adapter_reserves_nothing(self, sized):
        S._preflight_merge_disk(
            _FakeModel(),
            "model",
            "merged_16bit",
            forwards_state_dict = True,
            writer_runs_merge_guard = True,
        )
        assert sized == [self.MERGE]
        assert sized != [_with_merge_headroom(self.MERGE)]

    @pytest.mark.parametrize("save_method", ["torchao_fp8", "torchao_int8"])
    def test_a_torchao_export_reserves_nothing_here(self, sized, adapter, save_method):
        S._preflight_merge_disk(
            adapter,
            "model",
            save_method,
            forwards_state_dict = True,
            writer_runs_merge_guard = True,
        )
        assert sized == [self.MERGE // 2], "the sibling alone, at face value"

    def test_a_compressed_export_with_no_adapter_reserves_nothing(self, sized):
        S._preflight_merge_disk(_FakeModel(), "model", "fp8", forwards_state_dict = True)
        assert sized == [self.MERGE + self.MERGE // 2]

    def test_an_adapter_merged_by_the_generic_writer_keeps_its_reserve(self, sized, adapter):
        S._preflight_merge_disk(
            adapter,
            "model",
            "merged_16bit",
            forwards_state_dict = True,
            writer_runs_merge_guard = True,
        )
        assert sized == [_with_merge_headroom(self.MERGE)]

    def test_a_compressed_export_of_an_adapter_keeps_its_reserve(self, sized, adapter):
        S._preflight_merge_disk(adapter, "model", "fp8", forwards_state_dict = True)
        # The sibling exceeds the 5%, so the aggregate binds; the reserve is still there.
        assert sized == [max(self.MERGE + self.MERGE // 2, _with_merge_headroom(self.MERGE))]

    def test_the_plain_entrypoint_runs_no_guard_at_all(self, sized, adapter):
        S._preflight_merge_disk(adapter, "model", "merged_16bit")
        assert sized == [self.MERGE]

    def test_the_guarded_writer_is_the_only_one_in_the_module(self):
        import inspect

        source = inspect.getsource(S)
        assert source.count("merge_and_overwrite_lora(\n") == 1
        generic = inspect.getsource(S.unsloth_generic_save)
        before, _, after = generic.partition("merge_and_overwrite_lora(")
        assert "if not _is_peft:" in before
        assert "model.save_pretrained(save_directory, **_save_kwargs)" in before
        assert after.strip(), "the call takes arguments"


class TestTheGgufPreflightIsToldTheModelDtype:
    class _Config:
        def __init__(self, dtype):
            self.torch_dtype = dtype
            self.dtype = dtype
            self._name_or_path = "unsloth/model"

    class _Model:
        def __init__(self, config):
            self.config = config

    @pytest.fixture(autouse = True)
    def bf16_hardware(self, monkeypatch):
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda: True)

    def test_a_bfloat16_model_reports_bf16(self):
        import torch
        assert S._gguf_source_dtype(self._Model(self._Config(torch.bfloat16))) == "bf16"
        assert S._gguf_source_dtype(self._Model(self._Config("bfloat16"))) == "bf16"

    def test_a_float16_model_reports_f16(self):
        import torch
        assert S._gguf_source_dtype(self._Model(self._Config(torch.float16))) == "f16"

    def test_hardware_without_bf16_keeps_bf16_like_the_exporter(self, monkeypatch):
        import torch

        monkeypatch.delenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", raising = False)
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda: False)
        assert S._gguf_source_dtype(self._Model(self._Config(torch.bfloat16))) == "bf16"

    def test_hardware_without_bf16_falls_back_like_the_exporter_when_asked(self, monkeypatch):
        import torch

        monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda: False)
        assert S._gguf_source_dtype(self._Model(self._Config(torch.bfloat16))) == "f16"

    def test_an_unreadable_model_reports_the_exporters_own_fallback(self):
        assert S._gguf_source_dtype(_FakeModel()) == "f16"

    def test_the_wrong_dtype_undercounts_a_whole_checkpoint(self, monkeypatch):
        n = 8_190_735_360  # Qwen3-8B logical parameters

        def estimate(
            model = None,
            quantization_methods = (),
            first_conversion = "f16",
            needs_merge = True,
            n_parameters = None,
            base_cache_copy = False,
        ):
            bits = {"f16": 16.0, "bf16": 16.0, "q4_k_m": 4.9}
            total = n * 2 if needs_merge else 0
            total += int(n * bits[first_conversion] / 8)
            for method in dict.fromkeys(quantization_methods):
                if method != first_conversion:
                    total += int(n * bits[method] / 8)
            return total

        asked = []
        monkeypatch.setattr(S, "estimate_gguf_export_bytes", estimate)
        monkeypatch.setattr(S, "free_bytes", lambda path: 1000 * GB)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(
            S,
            "_fallback_checkpoint_extra_bytes",
            lambda model, *_: asked.append(None) or 0,
        )
        wrong = estimate(quantization_methods = ["f16", "q4_k_m"], first_conversion = "f16")
        right = estimate(quantization_methods = ["f16", "q4_k_m"], first_conversion = "bf16")
        assert (right - wrong) == n * 2
        assert round((right - wrong) / GB, 1) == 15.3

    def test_the_call_site_resolves_it(self, monkeypatch):
        import torch

        seen = []
        monkeypatch.setattr(
            S,
            "_preflight_gguf_disk",
            lambda **kwargs: (
                seen.append(kwargs.get("model_dtype")) or (kwargs["save_directory"], True)
            ),
        )
        with contextlib.suppress(Exception):
            S.unsloth_save_pretrained_gguf(
                self._Model(self._Config(torch.bfloat16)),
                "model",
                # Any object passes the GGUF tokenizer check and fails well after the preflight.
                tokenizer = object(),
                quantization_method = ["f16", "q4_k_m"],
            )
        assert seen == ["bf16"], "the preflight has to be told what the exporter will use"


class TestThePrewarmedCacheIsChargedToItsOwnFilesystem:
    CHECKPOINT = 60 * GB
    SIBLING = 40 * GB
    CACHE = 60 * GB

    @pytest.fixture
    def split(self, monkeypatch):
        # Keep `_hub_cache_directory` real: patching it would pass a build that never calls it.
        state = {"here": 1000 * GB, "there": 1000 * GB, "cache_device": 2}
        devices = {"model": 1, "model_gguf": 2, "work": 2}

        def estimate(**kwargs):
            total = 0
            if kwargs.get("needs_merge", True):
                total += self.CHECKPOINT
            if kwargs.get("base_cache_copy", False):
                total += self.CACHE
            if kwargs.get("quantization_methods"):
                total += self.SIBLING
            return total

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", estimate)
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: state["there"] if str(path).endswith("_gguf") else state["here"],
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: "work")
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        monkeypatch.setattr(
            S, "_filesystem_id", lambda path: devices.get(str(path), state["cache_device"])
        )
        monkeypatch.setattr(S, "_fallback_checkpoint_extra_bytes", lambda model, *_: 0)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def _preflight(self):
        return S._preflight_gguf_disk(_FakeModel(), "model", "q4_k_m", first_conversion = "bf16")

    def test_a_sibling_that_cannot_also_hold_the_cache_drops_the_prewarm(self, split, capsys):
        split.update(there = 60 * GB)
        assert self._preflight() == ("model", False)
        assert "Skipping the Hugging Face cache pre-warm" in capsys.readouterr().out

    def test_a_sibling_with_room_for_both_keeps_it(self, split):
        split.update(there = 120 * GB)
        assert self._preflight() == ("model", True)

    def test_the_checkpoint_is_not_charged_for_bytes_written_elsewhere(self, split):
        split.update(here = math.ceil(self.CHECKPOINT / 0.95), there = 1000 * GB)
        assert self._preflight() == ("model", True)

    def test_a_cache_on_this_filesystem_is_still_charged_here(self, split):
        split.update(cache_device = 1, here = math.ceil(self.CHECKPOINT / 0.95), there = 1000 * GB)
        assert self._preflight() == ("model", False)

    def test_an_unresolvable_cache_is_charged_where_it_always_was(self, split, monkeypatch):
        monkeypatch.setattr(S, "_hub_cache_directory", lambda: None)
        split.update(here = math.ceil(self.CHECKPOINT / 0.95), there = 1000 * GB)
        assert self._preflight() == ("model", False)

    def test_the_resolver_follows_the_same_cache_the_prewarm_downloads_into(self):
        import inspect

        prewarm = inspect.getsource(S._prewarm_base_model_hub_cache)
        assert "from unsloth_zoo.hf_cache import _active_caches" in prewarm
        assert "_active_caches" in inspect.getsource(S._hub_cache_directory)


class TestAnUnsupportedBF16IsNormalizedBeforeEstimating:
    N = 8_190_735_360  # Qwen3-8B logical parameters
    BITS = {"f32": 32.0, "f16": 16.0, "bf16": 16.0, "q4_k_m": 4.9}

    @classmethod
    def _estimate(
        cls,
        model = None,
        quantization_methods = (),
        first_conversion = "f16",
        needs_merge = True,
        n_parameters = None,
        base_cache_copy = False,
    ):
        total = cls.N * 2 if needs_merge else 0
        total += int(cls.N * cls.BITS[first_conversion] / 8)
        for method in dict.fromkeys(quantization_methods):
            if method != first_conversion:
                total += int(cls.N * cls.BITS[method] / 8)
        return total

    @pytest.fixture
    def sized(self, monkeypatch):
        asked = []

        def estimate(**kwargs):
            if kwargs.get("quantization_methods") and kwargs.get("needs_merge"):
                # Asked for both `need` and `need_with_cache`, so dedupe.
                if kwargs["first_conversion"] not in asked:
                    asked.append(kwargs["first_conversion"])
            return self._estimate(**kwargs)

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", estimate)
        monkeypatch.setattr(S, "free_bytes", lambda path: 1000 * GB)
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(S, "_fallback_checkpoint_extra_bytes", lambda model, *_: 0)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        return asked

    def _run(self, first_conversion):
        S._preflight_gguf_disk(
            _FakeModel(),
            "model",
            "bf16",
            first_conversion = first_conversion,
            model_dtype = "bf16",
        )

    @pytest.mark.parametrize("first_conversion", ["bf16", None])
    def test_hardware_without_bf16_is_priced_at_bf16(self, sized, monkeypatch, first_conversion):
        monkeypatch.delenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", raising = False)
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda: False)
        self._run(first_conversion)
        assert sized == ["bf16"]

    @pytest.mark.parametrize("first_conversion", ["bf16", None])
    def test_hardware_without_bf16_is_priced_at_f16_under_the_fallback(
        self, sized, monkeypatch, first_conversion
    ):
        monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda: False)
        self._run(first_conversion)
        assert sized == ["f16"]

    @pytest.mark.parametrize("first_conversion", ["bf16", None])
    def test_hardware_with_bf16_is_left_alone(self, sized, monkeypatch, first_conversion):
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", lambda: True)
        self._run(first_conversion)
        assert sized == ["bf16"]

    def test_an_unanswerable_probe_takes_the_wider_reading(self, sized, monkeypatch):
        def boom():
            raise RuntimeError("no CUDA here")

        monkeypatch.setenv("UNSLOTH_GGUF_BF16_HARDWARE_FALLBACK", "1")
        monkeypatch.setattr(S.torch.cuda, "is_bf16_supported", boom)
        self._run("bf16")
        assert sized == ["f16"]

    def test_the_undercount_is_a_whole_checkpoint(self):
        wrong = self._estimate(quantization_methods = ["bf16"], first_conversion = "bf16")
        right = self._estimate(quantization_methods = ["bf16"], first_conversion = "f16")
        assert (right - wrong) == self.N * 2
        assert round(wrong / GB, 1) == 30.5
        assert round(right / GB, 1) == 45.8
        assert round((right - wrong) / GB, 1) == 15.3

    def test_the_exporter_still_does_the_drop_this_mirrors(self):
        import inspect

        source = inspect.getsource(S.save_to_gguf)
        assert 'first_conversion == "bf16" and _gguf_drops_bf16()' in source
        assert 'first_conversion = "f16"' in source


class TestTheCacheIsChargedOnTheConversionFilesystem:
    N = 8_190_735_360
    BASE = 2 * N  # 16-bit base the pre-warm downloads
    CONVERSION = 4 * N  # f32 intermediate
    WORK = "/work"
    CACHE = "/home/u/.cache/huggingface"

    @pytest.fixture
    def state(self, monkeypatch):
        # Output and `_gguf` sibling are on device 1, CWD on device 2.
        state = {"conversion_free": int(2.5 * self.BASE), "cache_device": 2}
        devices = {"model": 1, "model_gguf": 1, self.WORK: 2}

        def estimate(**kwargs):
            total = self.BASE if kwargs.get("needs_merge", True) else 0
            if kwargs.get("base_cache_copy", False):
                total += self.BASE
            total += self.CONVERSION
            return total

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", estimate)
        monkeypatch.setattr(
            S,
            "_filesystem_id",
            lambda path: devices.get(str(path), state["cache_device"]),
        )
        monkeypatch.setattr(
            S,
            "free_bytes",
            lambda path: state["conversion_free"] if str(path) == self.WORK else 1000 * GB,
        )
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(S, "_fallback_checkpoint_extra_bytes", lambda model, *_: 0)
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: self.WORK)
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        monkeypatch.setattr(S, "_hub_cache_directory", lambda: self.CACHE)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def _preflight(self):
        return S._preflight_gguf_disk(
            _FakeModel(), "model", "f32", first_conversion = "f32", needs_merge = True
        )

    def test_the_prewarms_own_threshold_lets_this_through(self, state):
        assert state["conversion_free"] >= 2 * self.BASE
        assert round(state["conversion_free"] / GB, 1) == 38.1
        assert round(self.CONVERSION / GB, 1) == 30.5
        assert round(self.BASE / GB, 1) == 15.3
        assert round((self.BASE + self.CONVERSION - state["conversion_free"]) / GB, 1) == 7.6

    def test_a_cache_sharing_the_working_directory_drops_the_prewarm(self, state, capsys):
        assert self._preflight() == ("model", False)
        assert "Skipping the Hugging Face cache pre-warm" in capsys.readouterr().out

    def test_room_for_both_keeps_it(self, state):
        state.update(conversion_free = self.BASE + self.CONVERSION)
        assert self._preflight() == ("model", True)

    def test_a_supplied_state_dict_reaches_both_sizing_helpers(self, state, monkeypatch):
        state.update(conversion_free = self.BASE + self.CONVERSION)
        state_dict = {"lm_head.weight": "trained"}
        seen = []
        monkeypatch.setattr(
            S, "_fallback_checkpoint_extra_bytes", lambda model, sd: seen.append(sd) or 0
        )
        monkeypatch.setattr(
            S,
            "_gguf_model_input_directory",
            lambda model, directory, sd: seen.append(sd) or directory,
        )
        S._preflight_gguf_disk(
            _FakeModel(), "model", "f32", first_conversion = "f32", state_dict = state_dict
        )
        assert seen == [state_dict, state_dict]

    def test_a_cache_elsewhere_is_not_charged_here(self, state):
        state.update(cache_device = 3)
        assert self._preflight() == ("model", True)

    def test_an_unresolvable_cache_charges_nothing_new(self, state, monkeypatch):
        monkeypatch.setattr(S, "_hub_cache_directory", lambda: None)
        assert self._preflight() == ("model", True)

    def test_a_conversion_that_does_not_fit_at_all_still_refuses(self, state):
        state.update(conversion_free = self.CONVERSION - 1)
        with pytest.raises(RuntimeError, match = "written to the current working directory"):
            self._preflight()

    def test_no_prewarm_means_no_charge(self, state, monkeypatch):
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", True)
        assert self._preflight() == ("model", True)

    def test_the_message_names_the_filesystem_it_measured(self, state, capsys):
        self._preflight()
        out = capsys.readouterr().out
        assert self.WORK in out
        assert "38.1GB free" in out
        assert "~30.5GB" in out


class TestACacheOnAnotherFilesystemIsNotChargedToTheOutputDisk:
    CHECKPOINT = 60 * GB
    QUANTS = 40 * GB
    CACHE = 60 * GB
    ELSEWHERE = "/hf_cache"

    @pytest.fixture
    def state(self, monkeypatch):
        state = {"free": 120 * GB, "cache_device": 2}
        devices = {"model": 1, "model_gguf": 1, "work": 1}

        def estimate(**kwargs):
            total = 0
            if kwargs.get("needs_merge", True):
                total += self.CHECKPOINT
            if kwargs.get("base_cache_copy", False):
                total += self.CACHE
            if kwargs.get("quantization_methods"):
                total += self.QUANTS
            return total

        monkeypatch.setattr(S, "estimate_gguf_export_bytes", estimate)
        monkeypatch.setattr(S, "free_bytes", lambda path: state["free"])
        monkeypatch.setattr(S, "kaggle_tmp_redirect", lambda *a, **k: ("model", None))
        monkeypatch.setattr(S, "_gguf_conversion_directory", lambda directory: "work")
        monkeypatch.setattr(S, "_gguf_conversion_is_staged", lambda directory: False)
        monkeypatch.setattr(
            S, "_filesystem_id", lambda path: devices.get(str(path), state["cache_device"])
        )
        monkeypatch.setattr(S, "_hub_cache_directory", lambda: self.ELSEWHERE)
        monkeypatch.setattr(S, "_fallback_checkpoint_extra_bytes", lambda model, *_: 0)
        monkeypatch.setattr(S, "IS_KAGGLE_ENVIRONMENT", False)
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", False)
        monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
        monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
        return state

    def _preflight(self, **kwargs):
        return S._preflight_gguf_disk(
            _FakeModel(), "model", "q4_k_m", first_conversion = "bf16", **kwargs
        )

    def test_the_export_is_not_split_across_filesystems(self, state):
        assert S._on_separate_filesystems("model", "model_gguf") is False
        assert S._on_separate_filesystems(self.ELSEWHERE, "model") is True

    def test_a_cache_elsewhere_keeps_the_prewarm(self, state, capsys):
        assert self._preflight() == ("model", True)
        assert "Skipping the Hugging Face cache pre-warm" not in capsys.readouterr().out

    def test_a_cache_on_this_filesystem_still_drops_it(self, state, capsys):
        state.update(cache_device = 1)
        assert self._preflight() == ("model", False)
        assert "Skipping the Hugging Face cache pre-warm" in capsys.readouterr().out

    def test_room_for_both_keeps_it(self, state):
        state.update(cache_device = 1, free = 160 * GB)
        assert self._preflight() == ("model", True)

    def test_an_unresolvable_cache_is_charged_where_it_always_was(self, state, monkeypatch):
        monkeypatch.setattr(S, "_hub_cache_directory", lambda: None)
        assert self._preflight() == ("model", False)

    def test_no_prewarm_means_no_charge_either_way(self, state, monkeypatch):
        monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", True)
        state.update(cache_device = 1)
        assert self._preflight() == ("model", True)

    def test_an_export_that_does_not_fit_is_still_refused(self, state):
        state.update(free = 99 * GB)
        with pytest.raises(RuntimeError) as error:
            self._preflight()
        assert "100.0GB" in str(error.value)

    def test_a_reclaimed_merge_charges_the_cache_where_it_lands(self, state, monkeypatch):
        monkeypatch.setattr(S, "_merge_reclamation_is_possible", lambda directory: True)
        state.update(free = 80 * GB)
        assert self._preflight(merge_is_disposable = True) == ("model", True)
        state.update(cache_device = 1)
        assert self._preflight(merge_is_disposable = True) == ("model", False)
