# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stopped or failed edit gives its memory back before the blocks it moved out return to the card."""

from __future__ import annotations

import base64
import io
import sys
import types
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
diffusers = pytest.importorskip("diffusers")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import diffusion_multigpu as multigpu  # noqa: E402
from core.inference import diffusion_prefix_kv as kv  # noqa: E402
from test_diffusion_tp2_row_pairs import SIDE, _clean, _Vae  # noqa: E402,F401  (fixture)

LAYERS, STEPS, PICTURE = 4, 4, 512


class _Pipeline(diffusers.QwenImage21Pipeline):
    """The makers' pipeline: its call holds the pictures' keys and values. Only the two encoders are stand-ins."""

    _execution_device = torch.device("cpu")

    def register_modules(self, **kwargs):
        for name, module in kwargs.items():
            self.register_to_config(**{name: (type(module).__module__, type(module).__name__)})
            setattr(self, name, module)

    def encode_prompt(
        self,
        prompt = None,
        image = None,
        **kwargs,
    ):
        slots = sum((im.size[0] // 32) * (im.size[1] // 32) for im in image or ())
        pads = torch.tensor([[False] * 3 + [True] * slots + [False] * 5])
        g = torch.Generator().manual_seed(len(prompt))
        return torch.randn(1, pads.shape[1], 24, generator = g), None, pads

    def _encode_vae_image(self, image, generator):
        _b, _c, _f, h, w = image.shape
        return torch.randn(1, 8, 1, h // 16, w // 16, generator = torch.Generator().manual_seed(5))


class _Card:
    """A pretended card: block copies fail when they do not fit beside the blocks and stored pictures on it."""

    def __init__(self, model):
        self.model, self.total, self.work = model, 1 << 40, lambda: None

    def stored(self):
        caches = [ref() for ref in getattr(self.model, kv._SEEN_ATTR, None) or ()]
        return sum(
            t.nbytes
            for cache in caches
            if cache is not None
            for layer in cache.layer_caches
            for t in vars(layer).values()
            if isinstance(t, torch.Tensor)
        )

    def blocks(self):
        return [
            bool(getattr(g, "_unsloth_resident", False)) for g in dm._offload_groups(self.model)
        ]

    def used(self):
        groups = [
            g for g in dm._offload_groups(self.model) if getattr(g, "_unsloth_resident", False)
        ]
        work = self.work()
        held = self.stored() + (0 if work is None else work.nbytes)
        return held + sum(t.nbytes for g in groups for t in dm._resident_tensors(g))

    def copy(self, src, device):
        if self.used() + src.nbytes > self.total:
            raise torch.OutOfMemoryError("CUDA out of memory (pretended card)")
        return src.clone()


@pytest.fixture
def loaded(monkeypatch):
    from diffusers.hooks import apply_group_offloading

    monkeypatch.delenv("UNSLOTH_DIFFUSION_PARTIAL_RESIDENT", raising = False)
    torch.manual_seed(0)
    model = qmod.QwenImage21Transformer2DModel(
        num_layers = LAYERS,
        attention_head_dim = 16,
        num_attention_heads = 2,
        context_in_dim = 24,
        in_channels = 8,
        out_channels = 8,
        axes_dims_rope = (4, 6, 6),
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    processor = types.SimpleNamespace(
        apply_chat_template = lambda *a, **k: [[0, 1, 2]],
        tokenizer = types.SimpleNamespace(encode = lambda text: [0]),
    )
    pipe = _Pipeline(
        diffusers.FlowMatchEulerDiscreteScheduler(), _Vae(), torch.nn.Linear(1, 1), processor, model
    )
    cpu = torch.device("cpu")
    apply_group_offloading(
        model,
        onload_device = cpu,
        offload_device = cpu,
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    card = _Card(model)
    assert dm._keep_groups_resident(model, 1024, "cpu") >= 0 and all(card.blocks())
    owner = {id(t): g for g in dm._offload_groups(model) for t in dm._resident_tensors(g)}
    monkeypatch.setattr(
        dm,
        "_placed_on",
        lambda t, *_a: bool(getattr(owner.get(id(t)), "_unsloth_resident", True)),
    )
    monkeypatch.setattr(dm, "_resident_device_copy", card.copy)
    # an edit streams the whole denoiser, as on a 12 or 16 GB card; a text picture moves nothing
    monkeypatch.setattr(
        D,
        "measured_request_extra_mib",
        lambda *a, condition_pixels = 0, **k: 1 << 20 if condition_pixels else 0,
    )
    engine = D.DiffusionBackend()
    family = next(f for f in families._FAMILIES if f.name == "qwen-image-2.1")
    engine._state = D._LoadState(pipe, family, "r/k", "r/k", "cpu", "float32", False)
    return engine, card


def _png(side):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (side, side), (200, 40, 40)).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def _picture(
    engine,
    edit = False,
    **kw,
):
    import numpy as np

    call = {"prompt": "a fox", "steps": STEPS, "guidance": 1.0, "width": SIDE, "height": SIDE}
    if edit:
        call.update(init_image = _png(PICTURE), reference_resolution = PICTURE)
    out = engine.generate(**{**call, "seed": 7, "live_preview": False, **kw})
    return np.asarray(out["images"][0].convert("RGB"))


def _measure(engine, card, monkeypatch):
    """The card as tight as a real one: the blocks fit, but not beside the pictures' keys and values."""
    seen = []
    step = engine._state.pipe.scheduler.step
    monkeypatch.setattr(
        engine._state.pipe.scheduler,
        "step",
        lambda *a, **k: seen.append(card.stored()) or step(*a, **k),
    )
    _picture(engine, edit = True)
    assert max(seen) > 0 and all(card.blocks())
    card.total = card.used() + max(seen) // 2
    return step


def _stop_at(engine, monkeypatch, at):
    pipe, calls = engine._state.pipe, []
    step = pipe.scheduler.step

    def stepping(*args, **kwargs):
        calls.append(1)
        if len(calls) == at:
            assert engine.cancel_generate()
        return step(*args, **kwargs)

    monkeypatch.setattr(pipe.scheduler, "step", stepping)


def _oom_at(
    engine,
    monkeypatch,
    at,
    card = None,
):
    block, calls = engine._state.pipe.transformer.transformer_blocks[-1], []
    forward = block.forward

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == at:
            work = torch.zeros(1 << 20)
            if card is not None:
                card.work = weakref.ref(work)
            raise torch.OutOfMemoryError("CUDA out of memory")
        return forward(*args, **kwargs)

    monkeypatch.setattr(block, "forward", failing)


def test_a_finished_edit_brings_every_block_back(loaded, monkeypatch):
    engine, card = loaded
    _measure(engine, card, monkeypatch)
    _picture(engine, edit = True)
    assert all(card.blocks()) and card.stored() == 0


@pytest.mark.parametrize("end", [_stop_at, _oom_at])
def test_a_cut_edit_brings_every_block_back(loaded, monkeypatch, end):
    engine, card = loaded
    want = _picture(engine)
    _measure(engine, card, monkeypatch)
    with monkeypatch.context() as patch:
        end(engine, patch, 2)
        with pytest.raises(Exception, match = "(?i)cancel|memory"):
            _picture(engine, edit = True)
    assert card.stored() == 0
    assert all(
        card.blocks()
    ), f"{card.blocks().count(False)} of {len(card.blocks())} blocks stay in RAM"
    assert (_picture(engine) == want).all() and all(card.blocks())


def test_a_large_picture_that_runs_out_of_memory_brings_every_block_back(loaded, monkeypatch):
    engine, card = loaded
    want = _picture(engine)
    card.total = card.used() + (1 << 20)
    monkeypatch.setattr(
        D, "measured_request_extra_mib", lambda *a, width, **k: 1 << 20 if width > SIDE else 0
    )
    with monkeypatch.context() as patch:
        _oom_at(engine, patch, 2, card)
        with pytest.raises(torch.OutOfMemoryError):
            _picture(engine, width = 2 * SIDE)
    assert all(
        card.blocks()
    ), f"{card.blocks().count(False)} of {len(card.blocks())} blocks stay in RAM"
    assert (_picture(engine) == want).all()


def test_a_layer_the_compiler_still_refers_to_keeps_no_pictures(loaded, monkeypatch):
    engine, card = loaded
    _measure(engine, card, monkeypatch)
    model, layers = card.model, []

    def keep(_module, _args, kwargs):
        if kwargs.get("kv_cache_mode") == "cached":
            layers.append(kwargs["kv_cache"].layer_caches[0])

    handle = model.register_forward_pre_hook(keep, with_kwargs = True)
    with monkeypatch.context() as patch:
        _stop_at(engine, patch, 2)
        with pytest.raises(RuntimeError, match = "(?i)cancel"):
            _picture(engine, edit = True)
    handle.remove()
    assert layers and layers[0].k is None and layers[0].v is None
    assert all(card.blocks())


@pytest.mark.parametrize("end", ["finished", "stopped", "stopped, blocks fail"])
def test_only_a_stop_leaves_the_encoder_to_the_background(loaded, monkeypatch, end):
    engine, card = loaded
    _measure(engine, card, monkeypatch)
    order = []

    def encoder():
        order.append(("inline", all(card.blocks())))

    encoder.parts, encoder.encoders_only, encoder.released_mib = [], True, 0

    def background(_pipe, restore, **_kw):
        if restore is not encoder:
            return False
        order.append(("background", all(card.blocks())))
        return True

    monkeypatch.setattr(D, "take_background_restore", lambda _pipe: encoder)
    monkeypatch.setattr(D, "restore_in_background", background)
    if end == "finished":
        _picture(engine, edit = True)
    else:
        _stop_at(engine, monkeypatch, 2)
        if end != "stopped":
            release = D.release_resident_groups

            def broken():
                raise RuntimeError("the blocks could not return")

            def releasing(*args, **kwargs):
                restore = release(*args, **kwargs)
                if restore is not None:
                    broken.released_mib = restore.released_mib
                return None if restore is None else broken

            monkeypatch.setattr(D, "release_resident_groups", releasing)
        with pytest.raises(RuntimeError, match = "(?i)cancel"):
            _picture(engine, edit = True)
    where = "inline" if end == "finished" else "background"
    assert order == [(where, end != "stopped, blocks fail")]


def test_a_retry_after_running_out_of_memory_keeps_no_second_card_copies(loaded, monkeypatch):
    engine, card = loaded
    pipe = engine._state.pipe
    router = types.SimpleNamespace(
        kv_mirrors = {},
        kv_declined = {},
        end_render = lambda: None,
        module_ref = lambda: card.model,
        between_pictures = True,
        timing_owed = None,
    )
    monkeypatch.setitem(multigpu._CFG_ROUTERS, pipe, router)
    held = []

    def mirror(_module, _args, kwargs):
        cache = kwargs.get("kv_cache")
        if kwargs.get("kv_cache_mode") == "cached":
            router.kv_mirrors[id(cache)] = (cache, [cache.layer_caches[0].k], None)

    def give_up(_pipe):
        held.append(len(router.kv_mirrors))
        return False

    monkeypatch.setattr(D.q21_host_prefix, "give_up_room", give_up)
    handle = card.model.register_forward_pre_hook(mirror, with_kwargs = True)
    _oom_at(engine, monkeypatch, 3)
    with pytest.raises(torch.OutOfMemoryError):
        _picture(engine, edit = True)
    handle.remove()
    assert held == [0]
