# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A full video model that this computer can never load is refused before its download and before the unload."""

from __future__ import annotations

import hashlib
import json
import struct
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

import core.inference.diffusion_component_sizes as sizes  # noqa: E402
import core.inference.diffusion_device as device_module  # noqa: E402
import core.inference.diffusion_memory as memory_module  # noqa: E402
import core.inference.diffusion_prequant_cache as quant_cache  # noqa: E402
import core.inference.gpu_arbiter as gpu_arbiter  # noqa: E402
import core.inference.video as V  # noqa: E402
import core.inference.video_families as video_families  # noqa: E402
from test_video_routes import (  # noqa: E402, F401
    _ample_cpu_host_ram,
    _FakeBackend,
    client as video_client,
)

A14B, WAN21 = "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "Wan-AI/Wan2.1-T2V-14B-Diffusers"
COMMIT = "b" * 40
GB = 1000**3
RAM_REFUSAL = "Not enough system RAM"


def _header(dtype, nbytes):
    entry = {"dtype": dtype, "shape": [nbytes // 4], "data_offsets": [0, nbytes]}
    raw = json.dumps({"blocks.0.weight": entry}).encode()
    return struct.pack("<Q", len(raw)) + raw


def _repo(experts):
    """The released Wan layout: float32 denoisers of 28.6 billion bytes each once in 16 bits, a bf16 encoder."""
    index = {
        "_class_name": "WanPipeline",
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    files = {}
    for name in experts:
        index[name] = ["diffusers", "WanTransformer3DModel"]
        files[f"{name}/config.json"] = b"{}"
        files[f"{name}/diffusion_pytorch_model.safetensors"] = _header("F32", 57_154_000_000)
    files["text_encoder/config.json"] = files["vae/config.json"] = b"{}"
    files["text_encoder/model.safetensors"] = _header("BF16", 11_400_000_000)
    files["vae/diffusion_pytorch_model.safetensors"] = _header("F32", 500_000_000)
    files["model_index.json"] = json.dumps(index).encode()
    return files


def _bytes(name, raw):
    if not name.endswith(".safetensors"):
        return len(raw)
    return len(raw) + json.loads(raw[8:])["blocks.0.weight"]["data_offsets"][1]


def _sha(name):
    return hashlib.sha256(name.encode()).hexdigest()


class _Pc:
    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.card, self.card_free, self.ram, self.ram_free = 12, 11, 24, 20
        self.dtype, self.schemes = torch.bfloat16, ("int8", "fp8")
        self.cards = 1
        self.read: list[str] = []

    def install(self):
        patch = self.monkeypatch.setattr
        target = lambda *a, **k: device_module.DiffusionDeviceTarget(  # noqa: E731
            "cuda", self.dtype, "cuda", "nvidia", True, True, True
        )
        memory = lambda *a, **k: memory_module.DeviceMemory(  # noqa: E731
            "cuda", "cuda", "discrete_vram", min(self.card, self.card_free) * 1024, self.card * 1024
        )
        for module in (V, device_module):
            patch(module, "resolve_diffusion_device_target", target)
        for module in (V, memory_module):
            for name in ("snapshot_device_memory", "settled_snapshot_device_memory"):
                patch(module, name, memory, raising = False)
        patch(memory_module, "_cgroup_memory_limit_mib", lambda: None)
        patch(memory_module, "_host_ram_capacity_mib", lambda: self.ram * 1024)
        patch(memory_module, "_available_system_memory_mib", lambda: self.ram_free * 1024)
        patch(memory_module, "_windows_commit_headroom_mib", lambda: self.ram_free * 1024)
        patch(memory_module, "torchao_scheme_streams", lambda *a, **k: True)
        patch(torch.cuda, "device_count", lambda: self.cards)
        patch(V, "refuse_card_without_torch_kernels", lambda *a, **k: None)
        patch(V, "dense_transformer_supported", lambda t: self.dtype is torch.bfloat16)
        patch(
            V,
            "select_transformer_quant_scheme",
            lambda t, scheme, **k: scheme if scheme in self.schemes else None,
        )
        patch(
            V,
            "native_quant_scheme",
            lambda t, scheme, family = None, offload = False: "int8"
            if scheme == "int8" and offload
            else None,
        )


@pytest.fixture
def pc(monkeypatch, tmp_path):
    for name in ("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "UNSLOTH_VIDEO_SMALL_HOST"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(quant_cache.ENV_DIR, str(tmp_path / "casts"))
    monkeypatch.setattr(V, "hub_cache_dir", lambda: str(tmp_path / "hub"))
    computer = _Pc(monkeypatch)
    computer.install()
    return computer


@pytest.fixture
def hub(pc, monkeypatch):
    """The Hub holds both models; only listings, small files and headers can be read from it."""
    import huggingface_hub

    repos = {A14B: _repo(["transformer", "transformer_2"]), WAN21: _repo(["transformer"])}

    def model_info(api, repo_id, *a, **k):
        return types.SimpleNamespace(
            id = repo_id,
            sha = COMMIT,
            siblings = [
                types.SimpleNamespace(
                    rfilename = name,
                    size = _bytes(name, raw),
                    lfs = types.SimpleNamespace(sha256 = _sha(name))
                    if name.endswith(".safetensors")
                    else None,
                )
                for name, raw in repos[repo_id].items()
            ],
        )

    def read(repo, name):
        pc.read.append(name)
        return repos[repo][name]

    def text(session, url, *a, **k):
        repo, rest = str(url).split("huggingface.co/")[-1].split("/resolve/")
        return read(repo, rest.split("/", 1)[1]).decode()

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", model_info)
    monkeypatch.setattr(sizes, "_fetch_capped_text", text)
    monkeypatch.setattr(
        sizes, "hub_header_bytes", lambda repo, name, *a: read(repo, name), raising = False
    )
    monkeypatch.setattr(V, "_video_listing_repo", lambda repo: repo)
    monkeypatch.setattr(V, "_video_fetch_repo", lambda repo, *a, **k: repo)
    if hasattr(V, "_host_ram_advice"):
        from core.inference import planned_weights
        planned_weights._READ.clear()
    return repos


def _plan(repo = A14B, **settings):
    settings = {"transformer_quant": "none", "text_encoder_quant": "none", **settings}
    return V.VideoBackend().download_plan(repo, model_kind = "pipeline", **settings)


def _plan_again(**settings):
    """These small configs have no stored floor: the first plan starts to measure them, the next one knows."""
    assert CARD_REFUSAL not in _plan(**settings).get("incompatible_reason", "")
    for thread in threading.enumerate():
        if thread.name == "video-card-floor":
            thread.join()
    return _plan(**settings)


@pytest.fixture
def int8_here(monkeypatch):
    import core.inference.video_denoiser_prequant as prequant
    monkeypatch.setattr(V, "_video_native_hosted_scheme", lambda *a: "int8")
    monkeypatch.setattr(
        prequant,
        "denoiser_prequant_sources",
        lambda fam, scheme, *a, **k: {"transformer": object()} if scheme == "int8" else None,
    )


def test_the_16_bit_pair_is_refused_with_its_reason_and_its_size(hub, int8_here):
    plan = _plan()
    reason = plan["incompatible_reason"]
    assert RAM_REFUSAL in reason and "this computer has 24.0 GB" in reason
    assert "Set Precision (Advanced settings) to Auto" in reason
    assert "Close other applications" not in reason
    assert plan["total_bytes"] == sum(_bytes(n, raw) for n, raw in hub[A14B].items())
    assert "incompatible_code" not in plan  # no "load anyway": the load would refuse it again


def test_the_advice_names_the_setting_that_asks_for_16_bits(hub, int8_here):
    reason = _plan(transformer_quant = None, speed_mode = "off")["incompatible_reason"]
    assert "Set Speed to Auto" in reason and "Precision" not in reason


@pytest.mark.parametrize(
    "repo, settings, ram, free",
    [
        (A14B, {}, 64, 60),
        (A14B, {}, 32, 6),  # The programs that use it now can be closed during the download.
        (WAN21, {}, 24, 20),  # One denoiser goes through the cast cache.
        (A14B, {"transformer_quant": None}, 24, 20),
        (A14B, {"transformer_quant": "int8"}, 24, 20),
    ],
)
def test_what_can_load_is_offered(hub, pc, repo, settings, ram, free):
    pc.ram, pc.ram_free = ram, free
    plan = _plan(repo, **settings)
    assert plan["total_bytes"] > 0 and "incompatible_reason" not in plan


def test_a_roomy_computer_reads_no_header(hub, pc):
    pc.ram = pc.ram_free = 192
    assert "incompatible_reason" not in _plan()
    assert not [name for name in pc.read if name.endswith(".safetensors")]


def test_headers_are_read_once(hub, pc):
    _plan()
    first = len(pc.read)
    assert _plan()["incompatible_reason"] and first
    assert len([n for n in pc.read[first:] if n.endswith(".safetensors")]) == 0


def test_a_header_that_cannot_be_read_leaves_it_to_the_load(hub, monkeypatch):
    monkeypatch.setattr(sizes, "hub_header_bytes", lambda *a: None, raising = False)
    assert "incompatible_reason" not in _plan()


@pytest.mark.parametrize("name", ["UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "UNSLOTH_VIDEO_SMALL_HOST"])
def test_the_switches_of_the_load_count(hub, monkeypatch, name):
    monkeypatch.setenv(name, "0")
    assert "incompatible_reason" not in _plan()


def _in_the_cache(root, repo, files):
    folder = root / "hub" / f"models--{repo.replace('/', '--')}"
    snapshot = folder / "snapshots" / COMMIT
    (folder / "blobs").mkdir(parents = True)
    for name, raw in files.items():
        (snapshot / name).parent.mkdir(parents = True, exist_ok = True)
        blob = folder / "blobs" / _sha(name)
        blob.write_bytes(raw)
        try:
            (snapshot / name).symlink_to(blob)
        except OSError:
            pytest.skip("no symlinks here")
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(COMMIT)
    return snapshot


def test_the_load_says_the_same(hub, pc, int8_here, tmp_path):
    from core.inference.video_small_host import HostRamRefusal

    _in_the_cache(tmp_path, A14B, hub[A14B])
    pc.ram_free = 24
    fam = V.detect_video_family(A14B)
    with pytest.raises(HostRamRefusal) as refused:
        V._read_cast_cache(
            {
                "torch_dtype": {"vae": torch.float32, "default": torch.bfloat16},
                "cache_dir": str(tmp_path / "hub"),
            },
            source = A14B,
            revision = COMMIT,
            base = A14B,
            device = "cuda",
            instead = V._host_ram_advice(
                fam,
                V.resolve_diffusion_device_target(),
                base = A14B,
                transformer_quant = "none",
                speed_mode = None,
                loras_active = False,
            ),
        )
    assert str(refused.value) == _plan()["incompatible_reason"]


def test_a_cast_that_outlived_its_weights_is_known_by_the_same_key(hub, tmp_path, monkeypatch):
    from core.inference import diffusion_cast_cache as casts, video_small_host

    snapshot = _in_the_cache(tmp_path, A14B, hub[A14B])
    found = casts.candidates(
        str(snapshot), torch_dtype = torch.bfloat16, base_repo = A14B, budget = False
    )
    expert = next(c for c in found if c.component == "transformer_2")
    for path in snapshot.rglob("*.safetensors"):
        path.unlink()
    keys = {}
    price = video_small_host.refusal_with_all_ram
    monkeypatch.setattr(
        video_small_host,
        "refusal_with_all_ram",
        lambda cands, **k: keys.update({c.component: c.key for c in cands}) or price(cands, **k),
    )
    monkeypatch.setenv(quant_cache.ENV_MAX_GB, "200")
    assert "incompatible_reason" not in _plan()  # A limit with room for both casts.
    assert keys["transformer_2"] == expert.key


def _refusal(
    repo,
    precision,
    family = None,
    **settings,
):
    fam = V.detect_video_family(family or repo)
    try:
        V.assert_video_precision_available(
            fam,
            model_kind = "pipeline",
            transformer_quant = precision,
            checkpoint_repo = repo,
            **settings,
        )
    except RuntimeError as exc:
        return str(exc)
    return None


EVERY_MODEL = [
    WAN21,
    "Lightricks/LTX-2",
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v",
    "nvidia/Cosmos3-Nano",
]


@pytest.mark.parametrize("repo", EVERY_MODEL)
def test_fp8_that_cannot_stay_on_the_card_is_refused_at_once(pc, repo):
    pc.card = 8
    pc.ram = pc.ram_free = 16
    reason = _refusal(repo, "fp8")
    assert "stay on the graphics card" in reason
    assert "to Auto" in reason and "Off" not in reason
    assert _refusal(repo, "int8") is None and _refusal(repo, None) is None


@pytest.mark.parametrize("repo", EVERY_MODEL)
def test_fp8_on_a_card_that_holds_it_is_not_refused_for_what_runs_there_now(pc, repo):
    pc.card, pc.card_free = 48, 3
    pc.ram, pc.ram_free = 64, 5
    assert _refusal(repo, "fp8") is None


def test_a_hosted_fp8_pair_streams_from_enough_ram(pc, monkeypatch):
    monkeypatch.setattr(V, "_video_auto_denoiser_scheme", lambda *a, **k: "fp8")
    pc.ram, pc.ram_free = 64, 8
    assert _refusal(A14B, "fp8") is None
    pc.ram, pc.ram_free = 24, 20
    assert "stay on the graphics card" in _refusal(A14B, "fp8")
    # A LoRA is merged into the 16-bit weights: the hosted pair is not read.
    pc.ram, pc.ram_free = 64, 60
    assert "stay on the graphics card" in _refusal(A14B, "fp8", loras_active = True)


CARD_REFUSAL = "GiB of VRAM on any setting that keeps part of it in RAM"


@pytest.mark.parametrize("ram", [16, 64])
def test_a_card_without_room_for_one_step_is_refused(hub, pc, ram):
    pc.card = pc.card_free = 4
    pc.ram = pc.ram_free = ram
    V._LEAST_CARD_MIB.clear()
    reason = _plan_again()["incompatible_reason"]
    assert CARD_REFUSAL in reason and "this graphics card has 4.0 GiB" in reason
    assert reason == _before_unload(lambda: _plan())


def test_what_uses_the_card_now_can_be_closed(hub, pc):
    pc.card_free = 1
    pc.ram = pc.ram_free = 64
    assert "incompatible_reason" not in _plan()


def test_the_load_is_left_the_cards_that_it_does_not_check(hub, pc):
    pc.card = pc.card_free = 4
    pc.ram = pc.ram_free = 64
    assert "incompatible_reason" not in _plan(memory_mode = "fast")
    pc.cards = 2
    assert "incompatible_reason" not in _plan()


def _a_smaller_denoiser(hub):
    """Few layers: what Auto holds on the card is then the rest, and Off holds more."""
    for name in ("transformer", "transformer_2"):
        hub[A14B][f"{name}/config.json"] = b'{"num_layers": 2}'


def test_auto_is_named_only_where_auto_fits(hub, pc, monkeypatch):
    floors = {True: 9 * 1024, False: 3 * 1024}
    monkeypatch.setattr(
        V,
        "_video_offload_vram_floor_mib",
        lambda pipe, *a, **k: floors[
            not any(
                hasattr(p, memory_module.CARD_BYTES_ATTR) for p in pipe.transformer.parameters()
            )
        ],
    )
    _a_smaller_denoiser(hub)
    monkeypatch.setattr(V, "_LEAST_CARD_MIB", {})
    pc.ram = pc.ram_free = 64
    pc.card = pc.card_free = 8
    reason = _plan_again()["incompatible_reason"]
    assert CARD_REFUSAL in reason
    assert reason.endswith("Set Precision (Advanced settings) to Auto, or pick a smaller model.")
    reason = _plan(transformer_quant = None, speed_mode = "off")["incompatible_reason"]
    assert reason.endswith("Set Speed to Auto, or pick a smaller model.")
    assert "incompatible_reason" not in _plan(transformer_quant = None)
    pc.card = pc.card_free = 4
    assert _plan()["incompatible_reason"].endswith("Pick a smaller model.")
    assert _plan(transformer_quant = None)["incompatible_reason"].endswith("Pick a smaller model.")
    # A card with neither bf16 nor 8-bit kernels runs Auto in full size too.
    pc.card = pc.card_free = 8
    pc.dtype = torch.float32
    monkeypatch.setattr(V, "native_quant_scheme", lambda *a, **k: None)
    monkeypatch.setattr(V, "_video_fp16_card_hosted_int8", lambda *a, **k: False)
    monkeypatch.setattr(V, "_video_rocm_hosted_scheme", lambda *a, **k: None)
    assert _plan_again(transformer_quant = None)["incompatible_reason"].endswith(
        "Pick a smaller model."
    )


def test_no_listed_name_leaves_the_folder(tmp_path, monkeypatch):
    from core.inference import planned_weights as planned

    monkeypatch.setattr(planned, "_read", lambda *a: b"{}")
    monkeypatch.setattr(planned.tempfile, "tempdir", str(tmp_path))
    good = [
        "model_index.json",
        "text_encoder_2/config.json",
        "vae/model-00001-of-00002.safetensors",
    ]
    bad = [
        f"{tmp_path}/config.json",
        "../config.json",
        "/config.json",
        "..\\up/config.json",
        "c:/config.json",
    ]
    bad.append("a/b/config.json")
    files = [planned.PlannedFile(name, 9, "../../blob") for name in good + bad]
    with planned.header_folder("org/names", COMMIT, files) as folder:
        written = {
            str(p.relative_to(folder).as_posix()) for p in tmp_path.rglob("*") if p.is_file()
        }
    assert written == set(good)


def test_diffusers_is_imported_in_turn(tmp_path, monkeypatch):
    """Page and plan are first in it at the same time: beside another importer it stays broken for the process."""
    from core.inference import diffusion_cast_cache, planned_card_floor
    from utils import torch_warmup

    owners = []
    monkeypatch.delenv(torch_warmup.DYNAMO_GATE_DISABLE_ENV_VAR, raising = False)
    monkeypatch.setattr(
        diffusion_cast_cache,
        "_load_class",
        lambda library, name: owners.append(torch_warmup._media_import_owner) or library,
    )
    index = {"_class_name": "P", "vae": ["diffusers", "A"], "text_encoder": ["transformers", "B"]}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    classes = planned_card_floor.part_classes(tmp_path)
    assert {name: library for name, (library, _) in classes.items()} == {
        "vae": "diffusers",
        "text_encoder": "transformers",
    }
    assert owners == [threading.get_ident()] * 2 and torch_warmup._media_import_owner is None


@pytest.mark.parametrize(
    "card, dtype, asked", [(12, "bfloat16", 0), (12, "float32", 1), (8, "bfloat16", 1)]
)
def test_a_card_with_room_is_not_kept_waiting(hub, pc, monkeypatch, card, dtype, asked):
    from core.inference import planned_card_floor

    builds = []
    real = planned_card_floor.least_pipeline
    monkeypatch.setattr(
        planned_card_floor, "least_pipeline", lambda *a, **k: builds.append(1) or real(*a, **k)
    )
    monkeypatch.setattr(V, "_LEAST_CARD_MIB", {})
    pc.card = pc.card_free = card
    pc.dtype = getattr(torch, dtype)
    pc.ram = pc.ram_free = 192
    _plan_again(transformer_quant = None)
    assert bool(builds) == bool(asked)


def test_the_least_never_exceeds_what_the_load_counts(tmp_path):
    from core.inference.planned_card_floor import least_pipeline

    diffusers = pytest.importorskip("diffusers")
    config = {"num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 16, "ffn_dim": 64}
    index = {
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "vae": ["diffusers", "ThisClassDoesNotExist"],
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
    }
    for name in index:
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(config))
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    loaded = diffusers.WanTransformer3DModel(**config).to(torch.bfloat16)
    plan = types.SimpleNamespace(
        offload_policy = V.OFFLOAD_MODEL, stream_transformer = True, estimates = {}
    )
    # A MiB is too coarse for a model this small: compare the bytes that the floor adds up.
    held = lambda model: sum(  # noqa: E731
        getattr(p, memory_module.CARD_BYTES_ATTR, 0) or p.numel() * p.element_size()
        for p in model.parameters()
    )
    settings = dict(torch_dtype = torch.bfloat16, unused = ())
    dense, eight_bit, gguf = (
        least_pipeline(tmp_path, kind = kind, dense_denoiser = full, **settings)
        for kind, full in (("pipeline", True), ("pipeline", False), ("gguf", False))
    )
    assert list(dense.components) == ["transformer"]  # What cannot be built is not counted.
    assert held(dense.transformer) == held(loaded)
    assert held(gguf.transformer) < held(eight_bit.transformer) < held(loaded) // 2
    assert V._video_offload_vram_floor_mib(dense, plan, without_weights = True) is not None


CONFIGS = json.loads(
    (Path(__file__).parent / "fixtures" / "video_pipeline_configs.json").read_text(encoding = "utf-8")
)


def _config_folder(root, family):
    for name, text in CONFIGS[family].items():
        (root / name).parent.mkdir(exist_ok = True)
        (root / name).write_bytes(text.encode())
    return root


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_the_stored_floors_are_the_measured_ones(tmp_path, family):
    from core.inference.planned_card_floor import configs_digest
    from core.inference.video_card_floors import stored_floor_mib

    folder = _config_folder(tmp_path, family)
    fam = next(f for f in video_families._FAMILIES if f.name == family)
    memory = memory_module.DeviceMemory("cuda", "cuda", "discrete_vram", 8192, 8192)
    for kind, dense in (("pipeline", True), ("pipeline", False), ("gguf", False)):
        asked = dict(kind = kind, dtype = torch.bfloat16, dense = dense)
        stored = stored_floor_mib(configs_digest(folder), **asked)
        # Another diffusers can hold a part a little differently.
        assert stored == pytest.approx(
            V._measured_floor_mib(fam, folder, memory = memory, **asked), rel = 0.01
        )


@pytest.mark.parametrize("kind", ["pipeline", "gguf"])
@pytest.mark.parametrize(
    "family, card, too_small",
    [
        ("wan2.2-ti2v-5b", 6, True),
        ("wan2.2-ti2v-5b", 8, False),
        ("wan2.2-t2v-a14b", 4, True),
        ("wan2.2-t2v-a14b", 6, False),
        # Needs 5.6 GiB as a GGUF: a 6 GB card that runs nothing else has them.
        ("ltx-2.5", 6, False),
    ],
)
def test_a_card_smaller_than_the_least_of_a_model_is_refused_also_for_its_gguf(
    pc, tmp_path, family, card, too_small, kind
):
    pc.card, pc.card_free = card, 1  # What else uses the card now can be closed.
    fam = next(f for f in video_families._FAMILIES if f.name == family)
    reason = V._card_never_holds(
        fam,
        _config_folder(tmp_path, family),
        kind = kind,
        transformer_quant = None,
        base = None,
        text_encoder_quant = None,
        speed_mode = None,
        memory_mode = None,
        loras_active = False,
        gpu_ordinal = None,
        wait = False,
    )
    assert (reason is not None) is too_small
    assert not too_small or CARD_REFUSAL in reason


def test_an_encoder_read_to_its_last_layer_counts_all_of_them(tmp_path):
    from core.inference.planned_card_floor import least_pipeline

    small = {"d_model": 32, "d_kv": 8, "d_ff": 64, "num_layers": 2, "num_heads": 4}
    index = {
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "text_encoder_2": ["transformers", "Qwen2Model"],
    }
    configs = {
        "text_encoder": {"model_type": "umt5", "vocab_size": 64, **small},
        "text_encoder_2": {
            "model_type": "qwen2",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
        },
    }
    for name, config in configs.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(config))
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    pipe = least_pipeline(
        tmp_path, kind = "pipeline", torch_dtype = torch.bfloat16, dense_denoiser = False, unused = ()
    )
    for name, per_value in {"text_encoder": 0.5, "text_encoder_2": 0}.items():
        linears = [m for m in pipe.components[name].modules() if isinstance(m, torch.nn.Linear)]
        assert linears
        for layer in linears:
            counted = getattr(layer.weight, memory_module.CARD_BYTES_ATTR)
            assert counted == max(1, int(layer.weight.numel() * per_value)), name


def test_every_class_of_a_released_model_reads_the_same_from_its_source():
    from core.inference.diffusion_cast_cache import _LIBRARIES, _load_class
    from core.inference.planned_classes import class_from_source

    read = 0
    for files in CONFIGS.values():
        for name, spec in json.loads(files["model_index.json"]).items():
            if (
                not isinstance(spec, list)
                or spec[0] not in _LIBRARIES
                or f"{name}/config.json" not in files
            ):
                continue
            real = _load_class(*spec)
            if real is not None:
                keep = class_from_source(*spec)._keep_in_fp32_modules
                assert (keep or None) == (real._keep_in_fp32_modules or None), spec
                read += 1
    assert read > 20


@pytest.mark.parametrize("card, ram, refusal", [(12, 24, RAM_REFUSAL), (4, 64, CARD_REFUSAL)])
def test_the_first_plan_of_a_released_model_imports_no_pipeline_library(
    hub, pc, monkeypatch, card, ram, refusal
):
    from core.inference import diffusion_cast_cache

    monkeypatch.setattr(diffusion_cast_cache, "_load_class", lambda *a: pytest.fail("imported"))
    monkeypatch.setattr(V, "_LEAST_CARD_MIB", {})
    for name, text in CONFIGS["wan2.2-t2v-a14b"].items():
        hub[A14B][name] = text.encode()
    pc.card = pc.card_free = card
    pc.ram = pc.ram_free = ram
    assert refusal in _plan()["incompatible_reason"]
    assert V._LEAST_CARD_MIB == {}


def test_a_class_its_source_does_not_tell_leaves_it_to_the_load(hub, monkeypatch):
    from core.inference import planned_classes

    planned_classes.class_from_source.cache_clear()
    monkeypatch.setattr(planned_classes, "_sources", lambda *a: iter(()))
    assert "incompatible_reason" not in _plan()


def test_nothing_is_built_with_real_weights(tmp_path, monkeypatch):
    from diffusers import AutoencoderKLWan

    from core.inference import planned_card_floor

    config = tmp_path / "config.json"
    config.write_text("{}")
    built = planned_card_floor._module("diffusers", AutoencoderKLWan, config)
    assert all(p.is_meta for p in built.parameters())
    real = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: real(*a, **{**k, "device": "cpu"}))
    monkeypatch.setattr(AutoencoderKLWan, "from_config", lambda *a: pytest.fail("built in RAM"))
    assert planned_card_floor._module("diffusers", AutoencoderKLWan, config) is None


def test_the_load_decides_where_the_plan_cannot(pc, monkeypatch):
    pc.card = 8
    assert _refusal(WAN21, "fp8")
    assert _refusal("nvidia/Cosmos3-Nano-FP8", "fp8", family = "nvidia/Cosmos3-Nano") is None
    pc.cards = 2
    assert _refusal(WAN21, "fp8") is None
    pc.cards = 1
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", "1")
    assert _refusal(WAN21, "fp8") is None


def test_the_load_route_refuses_before_anything_goes(video_client, monkeypatch):  # noqa: F811
    evicted: list = []
    asked: dict = {}
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda: evicted.append(True))

    class Backend(_FakeBackend):
        def lacks_denoiser_files(self, *a, **k):
            return False

        def memory_refusal_before_unload(self, fam, repo_id, **settings):
            asked.update(settings, repo_id = repo_id)
            return "Not enough system RAM to load this model"

    backend = Backend()
    monkeypatch.setattr(V, "get_video_backend", lambda: backend)
    answer = video_client.post(
        "/api/inference/video/load",
        json = {
            "model_path": "Lightricks/LTX-2",
            "model_kind": "pipeline",
            "transformer_quant": "none",
        },
    )
    assert answer.status_code == 409 and RAM_REFUSAL in answer.json()["detail"]
    assert evicted == [] and not backend.last_load_kwargs
    assert asked["transformer_quant"] == "none" and asked["repo_id"] == "Lightricks/LTX-2"


def _before_unload(plan, **settings):
    settings = {
        "kind": "pipeline",
        "gguf_filename": None,
        "transformer_quant": "none",
        "speed_mode": None,
        "memory_mode": None,
        "loras": None,
        **settings,
    }
    return V.VideoBackend().memory_refusal_before_unload(
        V.detect_video_family(A14B),
        A14B,
        base_repo = A14B,
        text_encoder_quant = "none",
        gpu_ordinal = None,
        hf_token = None,
        plan = plan,
        **settings,
    )


def test_a_load_with_its_files_here_asks_them_and_not_the_hub(hub, tmp_path):
    _in_the_cache(tmp_path, A14B, hub[A14B])
    assert RAM_REFUSAL in _before_unload(lambda: pytest.fail("planned"))


def test_a_load_without_its_files_asks_the_plan(hub):
    assert _before_unload(lambda: {"incompatible_reason": "too large"}) == "too large"
    assert _before_unload(lambda: {}) is None
    assert _before_unload(lambda: {}, transformer_quant = None) is None


def test_a_gguf_is_asked_with_the_parts_of_its_base(hub, pc, tmp_path):
    _in_the_cache(tmp_path, A14B, hub[A14B])
    pc.ram = pc.ram_free = 64
    gguf = dict(kind = "gguf", gguf_filename = "wan-Q4_K_M.gguf", transformer_quant = None)
    never = lambda: pytest.fail("planned")  # noqa: E731
    assert _before_unload(never, **gguf) is None
    pc.card = pc.card_free = 2
    assert CARD_REFUSAL in _before_unload(never, **gguf)


@pytest.mark.parametrize("length, reads", [(100, 1), (32760, 1), (32761, 2), (200_000, 2)])
def test_a_header_is_one_request_unless_it_is_long(monkeypatch, length, reads):
    import core.inference.prequant_header_probe as probe

    header = struct.pack("<Q", length) + b"h" * length
    stored = header + b"weights" * 9
    asked = []

    def reader(*a):
        return lambda first, last: asked.append(last) or stored[first : last + 1]

    monkeypatch.setattr(probe, "_hub_range_reader", reader)
    ask = lambda size: sizes.hub_header_bytes("org/m", "a.safetensors", COMMIT, None, size, 0.0)  # noqa: E731
    assert ask(len(stored)) == header and len(asked) == reads
    assert max(asked) < len(stored)
    assert ask(len(header) - 1) is None  # longer than the file
