# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on a Ryzen AI Max with 64 GB whose desktop uses a few GB of GPU memory: the text connectors (6 GB, read once
per prompt) stay in their file too, so the video model still fits on the GPU."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
connectors_mod = pytest.importorskip("diffusers.pipelines.ltx2.connectors")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_video_backend as tvb  # noqa: E402
import test_video_ltx25_te_unified_staged as unified  # noqa: E402
from test_video_backend import fake_runtime  # noqa: E402,F401
from test_video_ltx25_te_unified_staged import _clean_staged_env  # noqa: E402,F401

from core.inference import rocm_shared_mapping  # noqa: E402
from core.inference import video_ltx25 as v25  # noqa: E402

from . import test_video_apu_pool_offload as early  # noqa: E402
from .test_video_apu_pool_offload import sizes  # noqa: E402,F401

SWITCH = "UNSLOTH_LTX25_CONNECTORS_LINUX_STAGED"
CAPTION, LAYERS, SEQ = 8, 3, 32


def _connectors(folder = None):
    """Tiny LTX-2.5 connectors in bf16; with ``folder`` read back from a file, as a load does."""
    torch.manual_seed(0)
    module = connectors_mod.LTX2TextConnectors(
        caption_channels = CAPTION,
        text_proj_in_factor = LAYERS,
        video_connector_num_attention_heads = 2,
        video_connector_attention_head_dim = 4,
        video_connector_num_layers = 2,
        video_connector_num_learnable_registers = 16,
        audio_connector_num_attention_heads = 2,
        audio_connector_attention_head_dim = 4,
        audio_connector_num_layers = 1,
        audio_connector_num_learnable_registers = 16,
        per_modality_projections = True,
        video_hidden_dim = 8,
        audio_hidden_dim = 8,
    ).to(torch.bfloat16)
    if folder is not None:
        module.save_pretrained(folder)
        module = type(module).from_pretrained(folder, torch_dtype = torch.bfloat16)
    return module.eval()


# Built here: ``fake_runtime`` swaps torch for a stub.
_PLACED = _connectors()


def _inputs(device = "cpu"):
    g = torch.Generator().manual_seed(1)
    embeds = torch.randn(1, SEQ, CAPTION * LAYERS, generator = g).to(torch.bfloat16)
    mask = torch.zeros(1, SEQ, dtype = torch.long)
    mask[:, -20:] = 1
    return embeds.to(device), mask.to(device)


def _run(module, device = "cpu"):
    with torch.inference_mode():
        return [t.cpu() for t in module(*_inputs(device))]


def _tensors(module):
    return {k: t for k, t in (*module.named_parameters(), *module.named_buffers())}


def _pipeline(connectors):
    import diffusers
    from core.inference.ltx2_import_compat import ensure_ltx2_pipelines_importable

    # As a load does: the server's Transformers may lack an encoder that diffusers names.
    ensure_ltx2_pipelines_importable()
    return diffusers.LTX2Pipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = None,
        audio_vae = None,
        text_encoder = None,
        tokenizer = None,
        connectors = connectors,
        transformer = None,
        vocoder = _connectors(),
    )


@pytest.fixture
def pipe(monkeypatch):
    """The fake pipeline with real connectors; ``placed`` is what ``pipe.to`` was given to move."""

    class _Pipe(tvb._FakePipe):
        def to(self, device):
            self.placed = self.connectors
            return super().to(device)

    made = _Pipe()
    made.connectors = _PLACED
    for module in _PLACED.modules():
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
    monkeypatch.setattr(tvb._FakePipeline, "from_pretrained", classmethod(lambda *_a, **_k: made))
    return made


@pytest.fixture(autouse = True)
def _no_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


def _pc(
    monkeypatch,
    free_gib,
    backend = "rocm",
    vendor = "amd",
    ram_gib = 62.4,
):
    from core.inference import diffusion_memory as dm
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: int(ram_gib * 1024))
    unified._unified_linux_host(
        monkeypatch,
        backend = backend,
        vendor = vendor,
        pool_total_gib = 31.2,
        pool_free_gib = free_gib,
        avail_ram_gib = 55.0,
    )


@pytest.mark.parametrize(
    "free_gib, way",
    [
        (30.2, "encoder"),  # the desktop holds 1 GB: as before
        (28.4, "encoder and connectors"),  # 2.8 GB
        (24.4, "encoder and connectors"),  # 6.8 GB
        (23.8, "RAM"),  # 7.4 GB: every weight streams, as before
    ],
)
def test_what_stays_in_its_file(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
    pipe,
    free_gib,
    way,
):
    _pc(monkeypatch, free_gib)
    connectors = pipe.connectors
    backend, status, started = unified._load_gguf(monkeypatch, tmp_path)
    assert status["loaded"] is True and pipe.connectors is connectors
    assert [k["as_card"] for k in started] == [way == "RAM"]
    hooked = any(m._forward_pre_hooks for m in connectors.modules())
    assert hooked is (way == "encoder and connectors")
    from core.inference.video_vae_untiled import TIGHT_POOL_ATTR, TIGHT_TILES_ATTR

    assert getattr(pipe.vae, TIGHT_POOL_ATTR, False) is (way != "RAM")
    assert getattr(pipe.vae, TIGHT_TILES_ATTR, False) is hooked, "where it fitted before: its tiles"
    if way != "RAM":
        assert [k["resident"] for k in started] == [False]
        assert (pipe.placed is None) is hooked
        assert backend._state.clip_room_mib >= 7839, "the default clip was measured with this room"


@pytest.mark.parametrize("why", ["switch", "NVIDIA", "48 GB of RAM"])
def test_everywhere_else_as_before(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
    pipe,
    why,
):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_APU_POOL_OFFLOAD", "0")
    if why == "switch":
        monkeypatch.setenv(SWITCH, "0")
        _pc(monkeypatch, 28.4)
    elif why == "48 GB of RAM":
        # The GPU's share raised by hand: it is the RAM that is short.
        _pc(monkeypatch, 28.4, ram_gib = 46.6)
    else:
        _pc(monkeypatch, 28.4, backend = "cuda", vendor = "nvidia")
    with pytest.raises(RuntimeError, match = "unified memory"):
        unified._load_gguf(monkeypatch, tmp_path)


@pytest.mark.parametrize("baking_loras, second_run", [(False, False), (True, True)])
def test_the_check_before_the_download_agrees(monkeypatch, sizes, baking_loras, second_run):  # noqa: F811
    """A LoRA may be merged into the connectors, so they stay where they were."""
    from core.inference import diffusion_memory as dm
    from core.inference import video as V

    early._pc(monkeypatch, ram_gib = 64)
    early._desktop(monkeypatch, 64, 2.8)
    early._target(monkeypatch)
    real = V.VideoBackend._shortfall_before_download
    monkeypatch.setattr(
        V.VideoBackend,
        "_shortfall_before_download",
        lambda self, *a, **k: real(self, *a, **k, baking_loras = baking_loras),
    )
    ask = dm.replans_on_apu_pool(
        lambda: (
            early._early("ltx-2.5", early.LTX_25, kind = "gguf", file_gb = 14.0),
            dm.apu_pool_is_card(),
        )
    )
    assert ask() == (None, second_run)


@pytest.mark.parametrize("file_gb", [9.5, 14.0])
def test_a_48_gb_pc_is_refused_before_the_download_as_before(monkeypatch, sizes, file_gb):  # noqa: F811
    """The smallest file would fit with the connectors in theirs, but the second and third clip then push 2.7 GB into swap."""
    early._pc(monkeypatch, ram_gib = 48)
    early._desktop(monkeypatch, 48, 2)
    early._target(monkeypatch)
    ask = lambda: early._early("ltx-2.5", early.LTX_25, kind = "gguf", file_gb = file_gb)  # noqa: E731
    assert ask() is not None
    if file_gb == 9.5:
        monkeypatch.setattr(v25, "LTX25_CONNECTORS_MIN_RAM_MIB", 0)
        assert ask() is None


# 1280x704 at 121 frames on a Ryzen AI Max held to 64 GB, file UD-Q4_K_XL. Free before the decode: 12.8 GB beside a
# desktop of 2.8 GB, 9.3 beside 6.5 GB; 8.8 and 8.65: with the connectors on the GPU, 1.0 and 1.1 GB.
@pytest.mark.parametrize(
    "free_mib, tight_tiles, usual_tiles",
    [(12828, 2, 1), (9346, 3, 2), (8795, 3, 3), (8650, 3, 3)],
)
def test_the_decode_leaves_room_for_what_the_allocator_takes(free_mib, tight_tiles, usual_tiles):
    """Untiled with 12.8 GB free and two tiles with 9.3 ran out: the model went to RAM and back, 10 to 20 s per clip."""
    from core.inference import video_ltx2_vae_tiles as tiles
    from core.inference.video_vae_untiled import TIGHT_TILES_ATTR

    vae = SimpleNamespace(
        spatial_compression_ratio = 32,
        temporal_compression_ratio = 8,
        dtype = torch.bfloat16,
        decoder = torch.nn.Conv3d(1, 1, 1).to(torch.bfloat16),
    )

    def count():
        (th, tw), fits = tiles._plan_shape(vae, 1, 16, 22, 40, free_mib << 20)
        assert fits
        return len(tiles.tile_starts(22, th)) * len(tiles.tile_starts(40, tw))

    assert count() == usual_tiles
    setattr(vae, TIGHT_TILES_ATTR, True)
    assert count() == tight_tiles


@pytest.mark.parametrize(
    "tight, free_mib, way",
    [(True, 12828, "tiled"), (False, 12828, "untiled"), (True, 17000, "untiled")],
)
def test_a_decode_beside_a_desktop_is_whole_only_with_its_full_allowance(
    monkeypatch, tight, free_mib, way
):
    import test_video_vae_untiled as whole
    from core.inference import video_vae_untiled as U

    monkeypatch.setenv(U.PLAN_STORE_ENV, "0")
    monkeypatch.setattr(
        U, "_plan_budget", lambda *_a: 16884 << 20
    )  # the pool less the weights, the desktop not
    monkeypatch.setattr(U, "_plan_key", lambda *_a: "a card")
    monkeypatch.setattr(U, "_free_bytes", lambda _device: free_mib << 20)
    vae = whole.FakeVAE()
    setattr(vae, U.TIGHT_POOL_ATTR, tight)
    assert U.install_untiled_decode(whole._pipe(vae), "ltx-2.5")
    for _ in range(2):
        assert vae.decode(torch.zeros(1, 128, 16, 22, 40)) == (way,)


@pytest.mark.parametrize("restart", [False, True])
def test_one_decode_short_of_memory_does_not_keep_the_clip_size_tiled(
    monkeypatch, tmp_path, restart
):
    import test_video_vae_untiled as whole
    from core.inference import video_vae_untiled as U

    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    monkeypatch.setattr(U, "_plan_budget", lambda *_a: 18000 << 20)
    monkeypatch.setattr(U, "_plan_key", lambda *_a: "a card")
    free_mib = [12828]
    monkeypatch.setattr(U, "_free_bytes", lambda _device: free_mib[0] << 20)

    def load():
        vae = whole.FakeVAE()
        setattr(vae, U.TIGHT_POOL_ATTR, True)
        assert U.install_untiled_decode(whole._pipe(vae), "ltx-2.5")
        return vae

    vae, z = load(), torch.zeros(1, 128, 16, 22, 40)
    assert vae.decode(z) == ("tiled",)
    free_mib[0] = 17500  # the other program was closed
    assert (load() if restart else vae).decode(z) == ("untiled",)


def test_nvidia_with_its_encoder_in_the_file_decodes_as_before(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
    pipe,
):
    from core.inference.video_vae_untiled import TIGHT_POOL_ATTR, TIGHT_TILES_ATTR

    unified._unified_linux_host(
        monkeypatch,
        backend = "cuda",
        vendor = "nvidia",
        pool_total_gib = 48.0,
        pool_free_gib = 44.0,
        avail_ram_gib = 44.0,
    )
    _, status, started = unified._load_gguf(monkeypatch, tmp_path)
    assert status["loaded"] is True and [k["resident"] for k in started] == [False]
    assert not hasattr(pipe.vae, TIGHT_POOL_ATTR) and not hasattr(pipe.vae, TIGHT_TILES_ATTR)


def test_which_loads_may_leave_them_in_the_file(monkeypatch):
    from core.inference import diffusion_memory as dm

    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 63_900)
    pack = "Lightricks/LTX-2.5-Diffusers"
    amd, nvidia, mac = (SimpleNamespace(backend = b) for b in ("rocm", "cuda", "mps"))
    assert v25.connectors_stay_in_file(amd, pack)
    assert not v25.connectors_stay_in_file(nvidia, pack)
    assert not v25.connectors_stay_in_file(mac, pack)
    assert not v25.connectors_stay_in_file(amd, pack, ("a LoRA",))
    assert not v25.connectors_stay_in_file(amd, "Lightricks/LTX-2.5")
    for ram_mib in (47_700, None):
        monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda ram_mib = ram_mib: ram_mib)
        assert not v25.connectors_stay_in_file(amd, pack)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc/self/maps")
def test_rocm_copies_them_from_a_shared_mapping(monkeypatch, tmp_path):
    """A ROCm copy out of a private mapping turns its pages into private memory, which only swap can take back."""
    monkeypatch.setenv(rocm_shared_mapping.SHARED_MAPPING_ENV, "1")
    expected = _run(_connectors(tmp_path))
    connectors = _connectors(tmp_path)
    pipeline = _pipeline(connectors)
    with v25.connectors_off_the_card(pipeline, "cpu"):
        rocm_shared_mapping.share_pipeline_mapped_weights(pipeline)
    kinds = [
        (int(a, 16), int(b, 16), line.split()[1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.rstrip().endswith(".safetensors")
        for a, b in [line.split()[0].split("-")]
    ]
    for name, tensor in connectors.named_parameters():
        assert [k for a, b, k in kinds if a <= tensor.data_ptr() < b] == ["r--s"], name
    assert all(torch.equal(a, b) for a, b in zip(_run(connectors), expected))


def test_the_layer_copies_are_given_back_before_the_clip(monkeypatch, tmp_path):
    connectors = _connectors(tmp_path)
    with v25.connectors_off_the_card(_pipeline(connectors), "cuda:0"):
        pass
    monkeypatch.setattr(v25, "_upsampler_to_device", lambda tensor, _device: tensor.clone())
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    _run(connectors)
    assert emptied == [1]


@pytest.mark.parametrize("weight, second_run", [(0.0, False), (1.0, True)])
def test_a_lora_loads_as_before(monkeypatch, sizes, weight, second_run):  # noqa: F811
    """The page's load knows about the LoRA before it fetches anything."""
    from core.inference import diffusion_memory as dm
    from core.inference import video as V
    from core.inference import video_lora

    early._pc(monkeypatch, ram_gib = 64)
    early._desktop(monkeypatch, 64, 2.8)
    early._target(monkeypatch)
    name = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"
    fetched, loaded = [], []

    def estimate(self, *_a, planned_files, **_k):
        planned_files[V._FETCH_CHECKPOINT] = V._PlannedFetch(
            "unsloth/LTX-2.5-GGUF", None, ((name, "k", 14 * early.GB),)
        )
        return 36 * early.GB

    monkeypatch.setattr(video_lora, "refuse_other_model", lambda *_a, **_k: None)
    monkeypatch.setattr(V.VideoBackend, "_estimate_download_bytes", estimate)
    monkeypatch.setattr(V, "_assert_pick_is_not_speech", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "utils.hf_xet_fallback.hf_hub_download_with_xet_fallback",
        lambda _repo, file, *_a, **_k: fetched.append(file) or "/nowhere/" + file,
    )
    monkeypatch.setattr(V, "_reuse_video_snapshot_files", lambda *_a, **_k: None)
    monkeypatch.setattr(V.VideoBackend, "_plan_partials", lambda *_a, **_k: {})
    monkeypatch.setattr(V.VideoBackend, "_fetch_te_prequant", lambda *_a, **_k: ())
    monkeypatch.setattr(V.VideoBackend, "_predownload_base", lambda *_a, **_k: None)
    monkeypatch.setattr(
        V.VideoBackend, "load_pipeline", lambda _self, **_k: loaded.append(dm.apu_pool_is_card())
    )
    backend = V.VideoBackend()
    backend._load_token = 3
    backend._loading = types.SimpleNamespace(
        base_repo = None, asset_repos = (), expected_bytes = None, error = None, error_code = None
    )
    backend._run_load(
        repo_id = "unsloth/LTX-2.5-GGUF",
        gguf_filename = name,
        model_kind = "gguf",
        loras = [{"id": "someone/a-lora", "weight": weight}],
        _load_token = 3,
    )
    assert loaded == [second_run] and fetched == [name] and backend._loading is None


def test_the_placement_leaves_them_in_the_file_and_each_layer_borrows_the_card(tmp_path):
    expected = _run(_connectors(tmp_path))
    connectors = _connectors(tmp_path)
    pipe = _pipeline(connectors)
    before = {k: (id(t), t.data_ptr()) for k, t in _tensors(connectors).items()}
    config = dict(pipe.config)
    with v25.connectors_off_the_card(pipe, "cpu"):
        pipe.to("meta")
    assert next(pipe.vocoder.parameters()).is_meta, "the other parts moved"
    assert pipe.connectors is connectors and dict(pipe.config) == config

    borrowed, most = [0], [0]
    real = v25._upsampler_to_device

    def count(tensor, device):
        borrowed[0] += 1
        copy = real(tensor, device)
        held = sum(
            t.nbytes for k, t in _tensors(connectors).items() if t.data_ptr() != before[k][1]
        )
        most[0] = max(most[0], held + copy.nbytes)
        return copy

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(v25, "_upsampler_to_device", count)
        got = _run(connectors)
    assert all(torch.equal(a, b) for a, b in zip(got, expected))
    assert borrowed[0] == len(before), "every weight was copied once"
    # the registers of one connector stay for its whole call, everything else for one layer
    total = sum(t.nbytes for t in _tensors(connectors).values())
    assert most[0] < total / 3
    assert {k: (id(t), t.data_ptr()) for k, t in _tensors(connectors).items()} == before


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc/self/maps")
def test_the_weights_are_file_pages_before_and_after_a_run(tmp_path):
    """What makes them free: the kernel can drop these pages, private memory would go to swap."""
    connectors = _connectors(tmp_path)
    pipe = _pipeline(connectors)
    with v25.connectors_off_the_card(pipe, "cpu"):
        pipe.to("cpu")
    _run(connectors)
    ranges = [
        tuple(int(x, 16) for x in line.split()[0].split("-"))
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.rstrip().endswith(".safetensors")
    ]
    assert ranges
    for name, tensor in connectors.named_parameters():
        assert any(a <= tensor.data_ptr() < b for a, b in ranges), name


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc/self/maps")
@pytest.mark.parametrize("stay", [True, False])
def test_a_load_short_of_ram_still_maps_them(monkeypatch, tmp_path, stay):
    """Short of RAM, a Ryzen AI PC reads every shard into private memory. On a 64 GB PC that was 6 GB, 4 to 7 of it
    swapped out and read back for the next prompt."""
    from core.inference import safetensors_pread as reader

    monkeypatch.delenv(reader.PREAD_ENV, raising = False)
    monkeypatch.setattr(reader, "pressure_decision", lambda *_a: (True, "short of RAM"))
    folder = tmp_path / "connectors"
    with reader.pread_safetensors(integrated_rocm = True) as installed:
        if not installed:
            pytest.skip("safetensors before 0.8 has no pread reader")
        with reader.folders_stay_mapped(("connectors",) if stay else ()):
            connectors = _connectors(folder)
            other = _connectors(tmp_path / "vocoder")
    ranges = [
        tuple(int(x, 16) for x in line.split()[0].split("-"))
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.rstrip().endswith(".safetensors")
    ]

    def mapped(module):
        return {any(a <= t.data_ptr() < b for a, b in ranges) for t in module.parameters()}

    assert mapped(connectors) == {stay}
    assert mapped(other) == {False}, "the parts that go on to the GPU are read as before"
    assert not getattr(reader._local, "mapped", None)


def test_the_load_asks_for_mapped_connectors(
    fake_runtime,  # noqa: F811
    monkeypatch,
    tmp_path,
    pipe,
):
    from core.inference import safetensors_pread as reader

    seen = []
    monkeypatch.setattr(
        tvb._FakePipeline,
        "from_pretrained",
        classmethod(
            lambda *_a, **_k: seen.append(set(getattr(reader._local, "mapped", ()))) or pipe
        ),
    )
    for free_gib in (28.4, 30.2):
        _pc(monkeypatch, free_gib)
        unified._load_gguf(monkeypatch, tmp_path)
    assert seen == [{"connectors"}, set()]


def test_a_failed_run_gives_every_weight_back(tmp_path):
    connectors = _connectors(tmp_path)
    before = {k: t.data_ptr() for k, t in _tensors(connectors).items()}
    with v25.connectors_off_the_card(_pipeline(connectors), "cpu"):
        pass

    def stop(*_a):
        raise RuntimeError("stopped")

    connectors.audio_connector.transformer_blocks[0].register_forward_pre_hook(stop)
    with pytest.raises(RuntimeError, match = "stopped"):
        _run(connectors)
    assert {k: t.data_ptr() for k, t in _tensors(connectors).items()} == before
