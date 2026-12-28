# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cancel during a load stops the readers of weight files between two tensors."""

from __future__ import annotations

import contextlib
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
safetensors = pytest.importorskip("safetensors")
transformers = pytest.importorskip("transformers")

from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion_load_stop as stop  # noqa: E402

TENSORS = 12


class _Stop(RuntimeError):
    pass


class _StopAfter:
    """The cancel arrives while tensor ``n`` is worked on."""

    def __init__(self, n):
        self.n, self.seen = n, 0

    def count(self, *_args, **_kwargs):
        self.seen += 1

    def check(self):
        if self.seen >= self.n:
            raise _Stop("Model load cancelled.")


@pytest.fixture(autouse = True)
def _enabled(monkeypatch):
    monkeypatch.delenv(stop.LOAD_STOP_ENV, raising = False)


def _counting(cancel, real):
    def counted(*args, **kwargs):
        cancel.count()
        return real(*args, **kwargs)

    return counted


def _count_reads(monkeypatch, cancel):
    real = safetensors.safe_open

    class _Handle:
        def __init__(self, handle):
            self._handle = handle

        def get_tensor(self, name):
            cancel.count()
            return self._handle.get_tensor(name)

        def get_tensors(self):
            return {name: self.get_tensor(name) for name in self._handle.keys()}

        def __getattr__(self, name):
            return getattr(self._handle, name)

    @contextlib.contextmanager
    def counted(
        path,
        framework = "pt",
        device = "cpu",
        **_backend,
    ):
        with real(path, framework = framework, device = device) as handle:
            yield _Handle(handle)

    monkeypatch.setattr(safetensors, "safe_open", counted)


def _file(tmp_path, dtype = None):
    path = tmp_path / "model.safetensors"
    save_file(
        {f"{i}.weight": torch.ones(4, 4, dtype = dtype or torch.float32) for i in range(TENSORS)},
        str(path),
    )
    return path


class _Net(torch.nn.Sequential):
    def __init__(self):
        super().__init__(*(torch.nn.Linear(4, 4, bias = False) for _ in range(TENSORS)))

    @classmethod
    def from_config(cls, _config):
        return cls()


def _ltx_direct_read_host(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_fast_load, video_ltx2

    path = _file(tmp_path)
    monkeypatch.setattr(
        diffusion_fast_load, "read_exactly", _counting(cancel, diffusion_fast_load.read_exactly)
    )
    return lambda: video_ltx2.load_checkpoint_to_device(path, "cpu")


def _ltx_direct_read_card(monkeypatch, tmp_path, cancel):
    from core.inference import host_pinning, video_ltx2

    class _Stream:
        def __init__(self, **_kwargs):
            pass

        def wait_stream(self, _stream):
            pass

        def synchronize(self):
            pass

    class _Event:
        def record(self, _stream):
            cancel.count()

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *_a, **_k: False)
    path = _file(tmp_path)
    flat = torch.zeros(16, dtype = torch.uint8)
    jobs = [(0, 16, flat, 0) for _ in range(TENSORS)]
    return lambda: video_ltx2._copy_file_chunks(str(path), jobs, "cuda", 16, 4, 2)


def _ltx_cast(monkeypatch, tmp_path, cancel):
    from core.inference import video_ltx2

    class _State(dict):
        def items(self):
            for item in super().items():
                cancel.count()
                yield item

    state = _State({str(i): torch.ones(2) for i in range(TENSORS)})
    return lambda: video_ltx2._to_plain_dtype(state, torch.bfloat16)


def _comfy_text_encoder(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_comfy_components as components
    from .test_diffusion_comfy_components import _tiny_qwen3

    config, model = _tiny_qwen3()
    path = tmp_path / "qwen_3_4b.safetensors"
    save_file({"model." + k: v for k, v in model.state_dict().items()}, str(path))
    _count_reads(monkeypatch, cancel)
    return lambda: components.build_text_encoder(
        str(path), encoder_cls = transformers.Qwen3Model, config = config, dtype = torch.bfloat16
    )


def _original_layout(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_single_file_converters as converters

    monkeypatch.setattr(converters, "charge_cast", cancel.count)
    path = _file(tmp_path)
    return lambda: converters._load_original_layout(_Net, path, {}, None, (), torch.bfloat16, None)


def _anima(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_anima
    from core.inference import diffusion_single_file_converters as converters

    monkeypatch.setattr(converters, "charge_cast", cancel.count)
    state = {k: v.clone() for k, v in _Net().state_dict().items()}
    return lambda: diffusion_anima._assign_on_meta(_Net, {}, state, torch.bfloat16)


def _h3_image_shards(monkeypatch, tmp_path, cancel):
    from core.inference import diffusion_minimax_h3_image as h3i

    path = _file(tmp_path)
    reader = h3i._ShardReader({f"{i}.weight": path for i in range(TENSORS)})

    class _Open:  # _ShardReader keeps its handles open
        def __init__(self, *_args, **_kwargs):
            pass

        def get_tensor(self, _name):
            cancel.count()
            return torch.ones(1)

    monkeypatch.setattr(safetensors, "safe_open", _Open)
    return lambda: [reader.get(key) for key in reader.map]


def _pread_shard(monkeypatch, tmp_path, cancel):
    from core.inference import safetensors_pread as pread

    path = _file(tmp_path)
    _count_reads(monkeypatch, cancel)
    monkeypatch.setattr(pread, "_active_rules", lambda: ((None, frozenset(), True, True),))
    monkeypatch.setattr(pread, "_backend_for", lambda *_a, **_k: "pread")
    monkeypatch.setattr(pread, "_drop_wanted", lambda *_a: False)

    def stock(checkpoint_file, map_location = "cpu"):
        return "the stock reader"

    return lambda: pread._with_pread_state_dict(stock)(str(path))


def _diffusers_from_pretrained(monkeypatch, tmp_path, cancel):
    from diffusers import AutoencoderTiny
    from diffusers.models import model_loading_utils

    AutoencoderTiny().save_pretrained(tmp_path)
    monkeypatch.setattr(
        model_loading_utils,
        "set_module_tensor_to_device",
        _counting(cancel, model_loading_utils.set_module_tensor_to_device),
    )
    return lambda: AutoencoderTiny.from_pretrained(tmp_path, torch_dtype = torch.bfloat16)


def _transformers_from_pretrained(monkeypatch, tmp_path, cancel):
    from .test_diffusion_comfy_components import _tiny_qwen3

    model = _tiny_qwen3()[1]
    model.save_pretrained(tmp_path)
    try:
        from transformers import core_model_loading as loading
        name = "set_param_for_module"
    except ImportError:  # transformers 4
        from transformers import modeling_utils as loading
        name = "_load_parameter_into_model"
    monkeypatch.setattr(loading, name, _counting(cancel, getattr(loading, name)))
    return lambda: transformers.Qwen3Model.from_pretrained(tmp_path, dtype = torch.bfloat16)


READERS = [
    _ltx_direct_read_host,
    _ltx_direct_read_card,
    _ltx_cast,
    _comfy_text_encoder,
    _original_layout,
    _anima,
    _h3_image_shards,
    _pread_shard,
    _diffusers_from_pretrained,
    _transformers_from_pretrained,
]


@pytest.mark.parametrize("reader", READERS)
def test_a_cancel_stops_the_reader_at_the_next_tensor(monkeypatch, tmp_path, reader):
    cancel = _StopAfter(2)
    run = reader(monkeypatch, tmp_path, cancel)
    with stop.load_stop_scope(cancel.check), pytest.raises(_Stop):
        run()
    assert cancel.seen == 2, f"{cancel.seen} tensors were read"


@pytest.mark.parametrize("reader", READERS)
def test_the_reader_reads_everything_when_nobody_cancels(monkeypatch, tmp_path, reader):
    cancel = _StopAfter(10**9)
    run = reader(monkeypatch, tmp_path, cancel)
    with stop.load_stop_scope(cancel.check):
        assert run() != "the stock reader"
    assert cancel.seen >= TENSORS


def _cancelled(*_args, **_kwargs):
    raise _Stop("Model load cancelled.")


def test_a_cancelled_hosted_vae_does_not_start_the_base_vae(monkeypatch):
    from core.inference import diffusion_hosted_vae as hosted

    monkeypatch.setattr(hosted, "hosted_vae_wanted", lambda *_a, **_k: ("repo", "vae.safetensors"))
    monkeypatch.setattr(
        "core.inference.diffusion_te_prequant.te_prequant_mirror_path",
        lambda *_a: "vae.safetensors",
    )
    monkeypatch.setattr(hosted, "_vae_config", lambda *_a, **_k: {})
    monkeypatch.setattr(hosted, "_build_hosted_vae", _cancelled)
    monkeypatch.setattr(hosted, "_dense_vae_kwargs", lambda *_a, **_k: {"vae": "base"})

    def run():
        return hosted.hosted_vae_pipe_kwargs(
            None, "base", kind = "pipeline", dtype = torch.bfloat16, dense_staged = False
        )

    assert run() == {"vae": "base"}, "outside a load it falls back as before"
    with stop.load_stop_scope(_cancelled), pytest.raises(_Stop):
        run()


def test_a_cancelled_component_is_not_reported_as_a_failed_one():
    from core.inference.diffusion_component_fetch import load_components_strict

    started = []

    class _Pipe:
        """diffusers logs a component that fails and goes on with the next."""

        def __init__(self):
            self._component_specs = {
                name: types.SimpleNamespace(load = lambda name = name, **_k: self._read(name))
                for name in ("vae", "text_encoder")
            }

        def _read(self, name):
            started.append(name)
            stop.raise_if_load_stopped()

        def load_components(self, **_kwargs):
            for spec in self._component_specs.values():
                with contextlib.suppress(Exception):
                    spec.load()

    checks = []

    def check():
        checks.append(1)
        if len(checks) > 1:
            _cancelled()

    with stop.load_stop_scope(check), pytest.raises(_Stop):
        load_components_strict(_Pipe())
    assert started == ["vae"]


def test_the_library_steps_are_wrapped_once_and_only_ask_a_running_load(monkeypatch, tmp_path):
    from diffusers.models import model_loading_utils

    with stop.load_stop_scope(lambda: None):
        first = model_loading_utils.set_module_tensor_to_device
    with stop.load_stop_scope(lambda: None):
        assert model_loading_utils.set_module_tensor_to_device is first
    cancel = _StopAfter(0)
    run = _diffusers_from_pretrained(monkeypatch, tmp_path, cancel)
    run()  # no load is running, so nobody is asked
    assert cancel.seen > TENSORS


def _te_prequant(monkeypatch):
    from core.inference import diffusion_te_prequant as te
    monkeypatch.setattr(te, "te_prequant_sources_for_base", _cancelled)
    return (
        lambda: te._te_prequant_pipe_kwargs(
            None, "base", te_quant_mode = "fp8", target = None, dtype = torch.bfloat16
        ),
        {},
    )


def _dense_twin(monkeypatch):
    from core.inference import diffusion_dense_twins as twins

    monkeypatch.setattr(twins, "dense_twin_folder", lambda *_a: "folder")
    monkeypatch.setattr(twins, "_class_spec", lambda *_a: ("transformers", "Qwen3Model"))
    monkeypatch.setattr(twins, "load_twin_component", _cancelled)
    return lambda: twins.dense_twin_pipe_kwargs("base", dtype = torch.bfloat16), {}


def _hosted_h3_video(monkeypatch):
    from core.inference import diffusion_rocm_hosted_int8, video_minimax_h3_rdna
    monkeypatch.setattr(diffusion_rocm_hosted_int8, "rocm_convrot_source", _cancelled)
    return (
        lambda: video_minimax_h3_rdna.load_h3_video_rdna_transformer(
            None,
            "base",
            None,
            config_source = "base",
            subfolder = "transformer",
            device = "cpu",
            hf_token = None,
            cache_dir = None,
            local_files_only = True,
        ),
        None,
    )


def _hosted_h3_image(monkeypatch):
    from core.inference import diffusion_minimax_h3_image_rdna as rdna
    monkeypatch.setattr(rdna, "_resolve_hosted_path", _cancelled)
    return (
        lambda: rdna.load_h3_image_rdna_transformer(
            "base", device = "cpu", hf_token = None, cache_dir = None, local_files_only = True
        ),
        None,
    )


def _lora_merge(monkeypatch):
    from core.inference import diffusion_lora_files
    from core.inference import diffusion_lora_quant_merge as merge

    layer = merge._Layer(None, 0, "layer")
    monkeypatch.setattr(merge, "enabled", lambda: True)
    monkeypatch.setattr(merge, "merged", lambda *_a: False)
    monkeypatch.setattr(merge, "plan", lambda *_a: [layer])
    monkeypatch.setattr(merge, "_host_room", lambda *_a: True)
    monkeypatch.setattr(merge, "_back_up", lambda entry: entry.backup.update(old = 1))
    monkeypatch.setattr(merge, "_live", lambda *_a: {})
    monkeypatch.setattr(merge, "_apply", _cancelled)
    monkeypatch.setattr(merge, "_restore", lambda layers: [e.backup.clear() for e in layers])
    monkeypatch.setattr(diffusion_lora_files, "set_adapter_weights", lambda *_a: None)

    def run():
        try:
            return merge.merge(None, [], {"a": 1.0}, "cpu")
        finally:
            assert not layer.backup, "the weights were not put back"

    return run, False


@pytest.mark.parametrize(
    "fallback", [_te_prequant, _dense_twin, _hosted_h3_video, _hosted_h3_image, _lora_merge]
)
def test_a_cancel_is_not_taken_for_an_unusable_file(monkeypatch, fallback):
    run, replacement = fallback(monkeypatch)
    assert run() == replacement, "outside a load it falls back as before"
    with stop.load_stop_scope(_cancelled), pytest.raises(_Stop):
        run()


def test_tensor_by_tensor_gives_the_same_shard_as_one_call(tmp_path):
    from core.inference import safetensors_pread as pread

    path = tmp_path / "model.safetensors"
    sizes = {"b": torch.float32, "a": torch.float16, "c.10": torch.int64, "c.2": torch.uint8}
    save_file({k: torch.arange(6).to(d).reshape(2, 3) for k, d in sizes.items()}, str(path))
    with safetensors.safe_open(str(path), framework = "pt") as handle:
        if not hasattr(handle, "get_tensors"):
            pytest.skip("this safetensors has no get_tensors")
        whole = handle.get_tensors()
        single = {k: pread._stoppable_tensor(handle, k) for k in pread._file_order(handle)}
    assert list(single) == list(whole)
    for key, value in whole.items():
        assert single[key].dtype == value.dtype and torch.equal(single[key], value)
