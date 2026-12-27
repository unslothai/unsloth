# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import random
import sys
import weakref
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core.training import diffusion_dit_trainer as dit
from core.training import diffusion_train_extras as extras
from core.training.diffusion_train_common import DiffusionLoraConfig


class _Reached(Exception):
    pass


class _Run:
    def __init__(self, monkeypatch, tmp_path):
        self.monkeypatch, self.tmp_path = monkeypatch, tmp_path
        for name, mod in (
            ("diffusers", SimpleNamespace(FlowMatchEulerDiscreteScheduler = object)),
            ("diffusers.optimization", SimpleNamespace(get_scheduler = object)),
            ("diffusers.training_utils", SimpleNamespace(cast_training_params = object)),
            ("peft", SimpleNamespace(LoraConfig = object)),
            ("peft.utils", SimpleNamespace(get_peft_model_state_dict = object)),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr("loggers.config.quiet_third_party_progress_bars", lambda: None)
        monkeypatch.setattr(dit, "plan_image_canvases", lambda *_a: (None, False))
        monkeypatch.setattr(
            dit, "_plan_cache_variants", lambda n, *_a, **_k: [[(0.5, 0.5, False)]] * n
        )
        monkeypatch.setattr(dit, "_resolve_base_precision", lambda *_a: "bf16")
        monkeypatch.setattr(dit, "report_model_load_progress", lambda *_a: contextlib.nullcontext())
        monkeypatch.setattr(dit, "_pin_caption_embeds", self._captions)
        monkeypatch.setattr(dit, "_build_latent_cache", self._build)
        monkeypatch.setattr(extras, "source_revision", lambda *_a: self.revision)
        monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_LATENT_CACHE", raising = False)
        self.revision = "rev-a"
        self.vae = torch.nn.Linear(1, 1)
        self.load_vae = lambda _cfg: self.vae
        self.previews = ()

    def _captions(self, embeds, _device):
        self.captions = {cap: entry[0].clone() for cap, entry in embeds.items()}
        return embeds

    def _build(
        self,
        _spec,
        vae,
        paths,
        *_a,
        pcache = None,
        plan = None,
        **_k,
    ):
        assert vae is self.vae
        self.built += 1
        cache = []
        for path in paths:
            entry = (torch.zeros(1, 1), None)
            pcache.put(pcache.latent_key(path, plan[0][0], content_hash = Path(path).stem), entry)
            cache.append([entry])
        return cache

    def _encode(self, _pipe, captions, _device):
        self.encoded += captions
        return [(torch.full((2,), float(len(c))),) for c in captions]

    def __call__(self, captions, **cfg):
        self.full = self.vae_only = self.built = 0
        self.encoded = []
        self.monkeypatch.setattr(
            extras.PersistentConditioningCache,
            "content_hash",
            staticmethod(lambda path: Path(path).stem),
        )
        plan = SimpleNamespace(encode_texts = list(self.previews)) if self.previews else None
        self.monkeypatch.setattr(dit, "plan_samples", lambda *_a: plan)

        def full(*_a):
            self.full += 1
            return SimpleNamespace(vae = self.vae, text_encoder = "loaded"), self.vae

        def vae_only(c):
            self.vae_only += 1
            return self.load_vae(c)

        def transformer(*_a):
            raise _Reached

        spec = SimpleNamespace(
            family = "flux.1",
            lora_targets = ("to_q",),
            decode_latents = bool(self.previews),
            load_conditioners = full,
            load_transformer = transformer,
            encode_prompts = self._encode,
        )
        if self.load_vae is not None:
            spec.load_vae = vae_only
        pairs = [(str(self.tmp_path / f"{i}.png"), cap) for i, cap in enumerate(captions)]
        config = DiffusionLoraConfig(
            base_model = "unsloth/FLUX.1-dev",
            data_dir = str(self.tmp_path),
            output_dir = str(self.tmp_path / "out"),
            cond_cache_dir = str(self.tmp_path / "cond"),
            **cfg,
        )
        with pytest.raises(_Reached):
            dit._train_dit(
                config,
                spec,
                pairs,
                random.Random(0),
                "cpu",
                None,
                lambda *_a, **_k: None,
                lambda: False,
                lambda: True,
                None,
            )
        return self.full, self.vae_only, self.encoded, self.built


@pytest.fixture
def run(monkeypatch, tmp_path):
    return _Run(monkeypatch, tmp_path)


def test_an_added_picture_with_a_known_caption_loads_the_vae_alone(run):
    assert run(["a", "bb"]) == (1, 0, ["a", "bb"], 1)
    first = run.captions
    assert run(["a", "bb"]) == (0, 0, [], 0)
    assert run(["a", "bb", "a"]) == (0, 1, [], 1)
    assert run.captions.keys() == first.keys()
    assert all(torch.equal(run.captions[c], first[c]) for c in first)


def test_a_warm_run_with_previews_loads_the_vae_alone(run):
    run.previews = ("a", "ccc")
    assert run(["a"]) == (1, 0, ["a", "ccc"], 1)
    assert run(["a"]) == (0, 1, [], 0)


def test_encoding_in_the_loop_loads_the_vae_alone(run):
    assert run(["a"], cache_latents = False) == (1, 0, ["a"], 0)
    assert run(["a"], cache_latents = False) == (0, 1, [], 0)


def test_one_new_caption_or_preview_prompt_loads_the_text_encoders(run):
    run(["a"])
    assert run(["a", "bb"]) == (1, 0, ["bb"], 1)
    run.previews = ("ccc",)
    assert run(["a", "bb"]) == (1, 0, ["ccc"], 0)


def test_the_known_captions_do_not_sit_in_ram_beside_the_text_encoder_load(run, monkeypatch):
    run(["a", "bb"])
    read, held = [], []
    get, load = extras.PersistentConditioningCache.get, dit._load_conditioning

    def tracked(cache, key):
        entry = get(cache, key)
        read.extend(weakref.ref(t) for t in entry or () if t is not None)
        return entry

    def conditioning(spec, *args):
        full = spec.load_conditioners
        spec.load_conditioners = lambda *a: held.append(sum(r() is not None for r in read)) or full(
            *a
        )
        return load(spec, *args)

    monkeypatch.setattr(extras.PersistentConditioningCache, "get", tracked)
    monkeypatch.setattr(dit, "_load_conditioning", conditioning)
    assert run(["a", "bb", "ccc"]) == (1, 0, ["ccc"], 1)
    assert read and held == [0]


def test_a_revision_the_vae_load_moved_encodes_the_captions_again(run):
    run(["a"])

    def moving(_cfg):
        run.revision = "rev-b"
        return run.vae

    run.load_vae = moving
    assert run(["a", "a"]) == (1, 1, ["a"], 1)


def test_a_vae_that_does_not_load_alone_falls_back_to_the_whole_set(run):
    run(["a"])

    def broken(_cfg):
        raise OSError("no vae/ folder")

    run.load_vae = broken
    assert run(["a", "a"]) == (1, 1, [], 1)


def test_a_family_without_a_vae_loader_loads_the_whole_set(run):
    run.load_vae = None
    run(["a"])
    assert run(["a", "a"]) == (1, 0, [], 1)


def _tiny_vae(cls):
    import diffusers

    torch.manual_seed(0)
    if cls == "AutoencoderKL":
        return diffusers.AutoencoderKL(
            block_out_channels = (4, 8),
            down_block_types = ("DownEncoderBlock2D",) * 2,
            up_block_types = ("UpDecoderBlock2D",) * 2,
            latent_channels = 4,
            norm_num_groups = 1,
        )
    kwargs = dict(base_dim = 8, z_dim = 4, dim_mult = [1, 1], num_res_blocks = 1)
    return getattr(diffusers, cls)(temperal_downsample = [False], **kwargs)


@pytest.mark.parametrize(
    "family, pipeline, vae_cls",
    [
        ("flux.1", "FluxPipeline", "AutoencoderKL"),
        ("qwen-image", "QwenImagePipeline", "AutoencoderKLQwenImage"),
        ("wan2.2-ti2v-5b", "WanPipeline", "AutoencoderKLWan"),
    ],
)
def test_the_vae_alone_is_bit_for_bit_the_conditioners_vae(
    monkeypatch, tmp_path, family, pipeline, vae_cls
):
    import inspect

    diffusers = pytest.importorskip("diffusers")
    cls = getattr(diffusers, pipeline)
    parts = {
        name: None
        for name, p in inspect.signature(cls.__init__).parameters.items()
        if name != "self" and p.default is inspect.Parameter.empty
    }
    absent = {name: None for name in parts if name not in ("vae", "scheduler", "transformer")}
    monkeypatch.setattr(cls, "from_pretrained", partial(cls.from_pretrained, **absent))
    parts.update(vae = _tiny_vae(vae_cls), scheduler = diffusers.FlowMatchEulerDiscreteScheduler())
    cls(**parts).save_pretrained(str(tmp_path))
    cfg = SimpleNamespace(base_model = str(tmp_path), hf_token = None)
    spec = dit._SPECS[family]

    _pipe, whole = spec.load_conditioners(cfg, "cpu", torch.bfloat16)
    before = torch.get_rng_state()
    alone = spec.load_vae(cfg)
    assert torch.equal(before, torch.get_rng_state()), "the load must not move the training stream"
    assert type(alone) is type(whole) and alone.training == whole.training
    configs = [{**vae.config, "_name_or_path": None} for vae in (alone, whole)]
    assert configs[0] == configs[1]
    got, want = alone.state_dict(), whole.state_dict()
    assert got.keys() == want.keys()
    for name in want:
        assert got[name].dtype == want[name].dtype and torch.equal(got[name], want[name]), name


def test_every_family_but_moss_can_load_its_vae_alone():
    assert [name for name, spec in dit._SPECS.items() if spec.load_vae is None] == ["moss-image"]
