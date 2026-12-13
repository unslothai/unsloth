# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wide Wan VAE tiles: the fewest tiles whose estimate fits free memory, used only when the untiled decode does not."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import video_vae_untiled as U  # noqa: E402

GiB = 2**30
FIVE_B = "wan2.2-ti2v-5b"
WAN21 = "wan2.1-t2v-1.3b"


def _tiles(height, width, ratio, plan):
    min_h, stride_h, min_w, stride_w = plan
    return (
        len(range(0, height, stride_h // ratio)),
        len(range(0, width, stride_w // ratio)),
        min_h // ratio,
        min_w // ratio,
    )


def test_plan_covers_the_frame_with_fewer_tiles_than_stock():
    plan = U.wide_tile_plan(FIVE_B, (1, 48, 11, 44, 80), 16, 10 * GiB)
    assert plan is not None
    rows, cols, tile_h, tile_w = _tiles(44, 80, 16, plan)
    assert rows * cols < 4 * 7  # stock 256 / 192 px tiles at 1280x704
    min_h, stride_h, min_w, stride_w = plan
    assert (rows - 1) * stride_h + min_h >= 704 and (cols - 1) * stride_w + min_w >= 1280
    if cols > 1:
        assert min_w - stride_w == 64
    if rows == 1:
        assert stride_h >= 704


def test_plan_shrinks_tiles_with_free_memory_and_gives_up_below_one_fit():
    big = U.wide_tile_plan(FIVE_B, (1, 48, 11, 44, 80), 16, 10 * GiB)
    small = U.wide_tile_plan(FIVE_B, (1, 48, 11, 44, 80), 16, 6 * GiB)
    assert big is not None and small is not None
    assert small[0] * small[2] < big[0] * big[2]
    assert U.wide_tile_plan(FIVE_B, (1, 48, 11, 44, 80), 16, int(2.5 * GiB)) is None
    assert U.wide_tile_plan("unknown-family", (1, 48, 11, 44, 80), 16, 10 * GiB) is None


def test_plan_respects_the_wan21_ratio():
    plan = U.wide_tile_plan(WAN21, (1, 16, 21, 60, 104), 8, 6 * GiB)
    assert plan is not None
    assert all(v % 8 == 0 for v in plan)


class _FakeVae(torch.nn.Module):
    def __init__(self, oom_wide = False):
        super().__init__()
        self.decoder = torch.nn.Linear(2, 2).half()
        self.use_tiling = True
        self.spatial_compression_ratio = 16
        self.tile_sample_min_height = self.tile_sample_min_width = 256
        self.tile_sample_stride_height = self.tile_sample_stride_width = 192
        self.seen = []
        self.oom_wide = oom_wide

    def decode(self, z, *args, **kwargs):
        sizes = (self.tile_sample_min_height, self.tile_sample_min_width, self.use_tiling)
        self.seen.append(sizes)
        if self.oom_wide and self.use_tiling and sizes[0] != 256:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return z


@pytest.mark.parametrize("oom", [False, True])
def test_gate_decodes_wide_when_untiled_does_not_fit(monkeypatch, oom):
    vae = _FakeVae(oom_wide = oom)
    pipe = types.SimpleNamespace(vae = vae)
    monkeypatch.setattr(U, "_free_bytes", lambda device: 10 * GiB)
    monkeypatch.setattr(
        "core.inference.diffusion_vae_oom.clear_partial_decode", lambda vae, z: None
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert U.install_untiled_decode(pipe, FIVE_B)
    z = torch.zeros(1, 48, 11, 44, 80)
    vae.decode(z)
    assert vae.seen[0][2] is True and vae.seen[0][0] == 704
    if oom:
        assert vae.seen[-1][:2] == (256, 256)  # the retry runs at the stock size
    assert (vae.tile_sample_min_height, vae.tile_sample_stride_height) == (
        256,
        192,
    )  # restored either way


def test_kill_switch_keeps_stock_tiles(monkeypatch):
    monkeypatch.setenv(U.WIDE_TILES_ENV, "0")
    vae = _FakeVae()
    monkeypatch.setattr(U, "_free_bytes", lambda device: 10 * GiB)
    assert U.install_untiled_decode(types.SimpleNamespace(vae = vae), FIVE_B)
    vae.decode(torch.zeros(1, 48, 11, 44, 80))
    assert vae.seen == [(256, 256, True)]


def _gate(
    monkeypatch,
    free_gib,
    vae = None,
):
    vae = vae or _FakeVae()
    monkeypatch.setattr(U, "_free_bytes", lambda device: int(free_gib[0] * GiB))
    monkeypatch.setattr(
        "core.inference.diffusion_vae_oom.clear_partial_decode", lambda vae, z: None
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert U.install_untiled_decode(types.SimpleNamespace(vae = vae), FIVE_B)
    return vae


def test_a_shape_keeps_its_first_decode_plan_when_free_memory_drops(monkeypatch):
    """T4: the first render's decode saw 11.5 GiB free (704x704 tiles); the second, with more of the denoiser kept
    resident, saw 7.4 GiB and picked 704x496 tiles, so the same seed gave other frames. The plan is kept now."""
    free = [10.0]
    vae = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    vae.decode(z)
    free[0] = 6.0
    vae.decode(z)
    assert vae.seen[0] == vae.seen[1] == (704, 704, True)
    # another shape picks its own plan from the free memory it sees
    vae.decode(torch.zeros(1, 48, 11, 44, 64))
    assert vae.seen[2] != (704, 704, True)


def test_a_kept_plan_carries_to_a_new_process(monkeypatch, tmp_path):
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    free = [10.0]
    first = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    first.decode(z)
    free[0] = 6.0
    second = _gate(monkeypatch, free)  # a fresh VAE wrapper, as after a restart
    second.decode(z)
    assert second.seen == [(704, 704, True)]
    monkeypatch.setenv(U.PLAN_STORE_ENV, "0")
    third = _gate(monkeypatch, free)
    third.decode(z)
    assert third.seen[0] != (704, 704, True)  # no store: picked from free memory


def test_a_kept_plan_that_runs_out_of_memory_falls_back_and_is_replaced(monkeypatch):
    free = [10.0]
    vae = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    vae.decode(z)
    vae.oom_wide = True
    vae.decode(z)
    assert vae.seen[1:] == [(704, 704, True), (256, 256, True)]
    vae.oom_wide = False
    vae.decode(z)
    assert vae.seen[3] == (256, 256, True)  # the stock tiles it fell back to are the kept plan now


def test_the_sticky_switch_picks_from_free_memory_every_decode(monkeypatch):
    monkeypatch.setenv(U.STICKY_PLAN_ENV, "0")
    free = [10.0]
    vae = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    vae.decode(z)
    free[0] = 6.0
    vae.decode(z)
    assert vae.seen[0] == (704, 704, True) and vae.seen[1] != vae.seen[0]


def test_more_free_memory_no_longer_upgrades_a_latched_plan(monkeypatch):
    """L4, Wan 2.2 TI2V-5B: a decode at 8.8 GiB free picked 704x496 tiles, one at 10.7 GiB 704x704, so the same seed
    gave other frames from one render (or process) to the next. The first plan is latched for the shape on the card."""
    free = [6.0]
    vae = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    for free[0] in (6.0, 10.0, 13.5, 6.0):
        vae.decode(z)
    assert vae.seen[0] != (704, 704, True)
    assert len(set(vae.seen)) == 1
    assert vae._unsloth_tile_latch_stats == {"latched": 3, "fallback": 0}


def test_the_latch_switch_restores_the_upgrade(monkeypatch):
    monkeypatch.setenv(U.TILE_LATCH_ENV, "0")
    free = [6.0]
    vae = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    vae.decode(z)
    free[0] = 10.0
    vae.decode(z)
    free[0] = 6.0
    vae.decode(z)
    assert vae.seen[0] != (704, 704, True) and vae.seen[1:] == [(704, 704, True)] * 2


@pytest.mark.parametrize("readings", [(13.5, 8.6, 10.5, 9.0, 12.0), (8.6, 13.5, 9.0, 10.5)])
def test_latched_tile_is_stable_across_free_memory_readings(monkeypatch, tmp_path, readings):
    """Fresh processes on one card (one plan store) see 8.6-13.5 GiB free at the decode: every one decodes the tiles
    the first decode of the shape picked, as long as that plan's unmargined estimate fits."""
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    z = torch.zeros(1, 48, 31, 44, 80)
    free = [readings[0]]
    seen = []
    for free[0] in readings:
        vae = _gate(monkeypatch, free)  # a fresh wrapper per reading, as in a new process
        vae.decode(z)
        vae.decode(z)
        seen += vae.seen
    assert len(set(seen)) == 1, seen


def test_a_different_shape_gets_its_own_latch(monkeypatch):
    free = [13.5]
    vae = _gate(monkeypatch, free)
    big, small = torch.zeros(1, 48, 31, 44, 80), torch.zeros(1, 48, 11, 30, 52)
    vae.decode(big)
    free[0] = 6.0
    vae.decode(small)
    free[0] = 13.5
    vae.decode(small)
    vae.decode(big)
    assert vae.seen[0] == vae.seen[3] == (704, 704, True)
    assert vae.seen[1] == vae.seen[2] != vae.seen[0]


def test_graph_pools_count_as_room_for_the_first_plan(monkeypatch):
    """The CUDA graph speed check keeps or drops the denoiser graph per process (0.07-1% timing gaps); its pool
    (~3 GiB on an L4) must not decide the tiles, so it counts as room for the latch."""
    z = torch.zeros(1, 48, 31, 44, 80)
    pool = int(3.1 * GiB)
    monkeypatch.setattr(U, "_graph_room", lambda pipe, device: pool if pipe.graphs else 0)
    seen = []
    for graphs, free_gib in ((False, 12.0), (True, 12.0 - 3.1)):
        monkeypatch.setenv(U.PLAN_STORE_ENV, "0")
        vae = _FakeVae()
        monkeypatch.setattr(U, "_free_bytes", lambda device, f = free_gib: int(f * GiB))
        monkeypatch.setattr(
            "core.inference.diffusion_vae_oom.clear_partial_decode", lambda vae, z: None
        )
        assert U.install_untiled_decode(types.SimpleNamespace(vae = vae, graphs = graphs), FIVE_B)
        vae.decode(z)
        seen.append(vae.seen[0])
    assert seen[0] == seen[1] == (704, 704, True)


def test_a_latched_plan_that_no_longer_fits_falls_back_for_that_decode_only(monkeypatch):
    free = [10.0]
    vae = _gate(monkeypatch, free)
    z = torch.zeros(1, 48, 11, 44, 80)
    vae.decode(z)
    need = U.wide_tile_bytes(FIVE_B, tuple(z.shape), 16, (704, 704, 704, 640))
    free[0] = (need - 1) / GiB
    vae.decode(z)
    free[0] = 10.0
    vae.decode(z)
    assert vae.seen[0] == vae.seen[2] == (704, 704, True)
    assert vae.seen[1] != vae.seen[0]  # smaller, never the plan that does not fit
    assert vae._unsloth_tile_latch_stats["fallback"] == 1


def test_two_fresh_stores_pick_the_same_first_plan_from_the_card_budget(monkeypatch, tmp_path):
    """The first plan comes from a budget fixed by the card and placement, so two fresh plan stores whose first
    decodes read 7.6 and 15.2 GiB free (graph kept vs dropped, another app holding memory) latch the same tiles."""
    z = torch.zeros(1, 48, 31, 44, 80)
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 12 * GiB)
    seen = []
    for n, first in enumerate((7.6, 15.2)):
        monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / f"plans{n}.json"))
        free = [first]
        vae = _gate(monkeypatch, free)
        vae.decode(z)
        free[0] = 10.0
        vae.decode(z)
        seen.append(tuple(vae.seen))
    assert seen[0] == seen[1] == ((704, 704, True), (704, 704, True))


def test_a_card_budget_plan_that_does_not_fit_the_first_decode_is_still_latched(
    monkeypatch, caplog
):
    z = torch.zeros(1, 48, 31, 44, 80)
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 12 * GiB)
    monkeypatch.setenv(U.PLAN_STORE_ENV, "0")
    need = U.wide_tile_bytes(FIVE_B, tuple(z.shape), 16, (704, 704, 704, 640))
    free = [(need - 1) / GiB]
    vae = _gate(monkeypatch, free)
    vae.decode(z)  # the 704x704 card plan does not fit: smaller tiles this decode, no OOM
    free[0] = 10.0
    vae.decode(z)
    assert vae.seen[0] != (704, 704, True) and vae.seen[1] == (704, 704, True)
    assert vae._unsloth_tile_latch_stats["fallback"] == 1


def test_card_budget_counts_resident_weights_not_free_memory(monkeypatch):
    class _Props:
        total_memory = 22 * GiB

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: _Props())
    monkeypatch.setattr(U, "_resident_weight_bytes", lambda pipe, device: 6 * GiB)
    monkeypatch.setattr(
        "core.inference.diffusion_memory.user_budget_reserve_bytes", lambda device, total: 0
    )
    device = torch.device("cuda", 0)
    assert U._plan_budget(types.SimpleNamespace(), device) == 22 * GiB - 6 * GiB - U._CONTEXT_BYTES
    assert U._plan_budget(types.SimpleNamespace(), torch.device("cpu")) is None


def test_resident_weights_skip_offload_hooked_modules_but_keep_the_vae(monkeypatch):
    """A non-VAE module under an accelerate / diffusers offload hook is room (model offload moves it off before the
    decode, group offload streams it); the VAE always counts."""

    class _Dev:
        type = "cuda"
        index = 0

    class _T:
        def __init__(self, n):
            self.device, self.n = _Dev(), n

        def untyped_storage(self):
            return types.SimpleNamespace(data_ptr = lambda: id(self), nbytes = lambda: self.n)

    class _M(torch.nn.Module):
        def __init__(
            self,
            n,
            hooked = False,
        ):
            super().__init__()
            self.n = n
            if hooked:
                self._hf_hook = object()

        def parameters(self, recurse = True):
            return iter([_T(self.n)])

        def buffers(self, recurse = True):
            return iter([])

    vae, transformer, te = _M(1 * GiB, hooked = True), _M(9 * GiB, hooked = True), _M(7 * GiB)
    pipe = types.SimpleNamespace(vae = vae, transformer = transformer, text_encoder = te)
    assert U._resident_weight_bytes(pipe, torch.device("cuda", 0)) == 8 * GiB


class _CudaDev:
    type = "cuda"
    index = 0


class _Leaf:
    """A plain device tensor: one storage of ``n`` bytes."""

    def __init__(self, n):
        self.device, self.n = _CudaDev(), n

    def untyped_storage(self):
        return types.SimpleNamespace(data_ptr = lambda: id(self), nbytes = lambda: self.n)


class _Int8Weight:
    """A torchao-style int8 weight: no storage of its own, a logical bf16 size, packed inner tensors."""

    def __init__(self, logical):
        self.device, self.logical = _CudaDev(), logical
        self.qdata, self.scale, self.zero_point = _Leaf(logical // 2), _Leaf(logical // 512), None

    def __tensor_flatten__(self):
        return ["qdata", "scale", "zero_point"], None

    def untyped_storage(self):
        raise RuntimeError("Attempted to access the data pointer on an invalid python storage.")

    def numel(self):
        return self.logical // 2

    def element_size(self):
        return 2


class _Mod(torch.nn.Module):
    def __init__(self, *tensors):
        super().__init__()
        self.ts = tensors

    def parameters(self, recurse = True):
        return iter(self.ts)

    def buffers(self, recurse = True):
        return iter([])


def test_resident_quantized_denoiser_counts_its_int8_bytes_not_its_bf16_size():
    """L4, offload_policy group with an int8 Wan 2.2 5B denoiser: the plan keeps the transformer resident and streams
    only the text encoder, so nothing is hooked. Its torchao weights report the bf16 size (9558 MiB), which put the card
    budget at 10351 MiB and latched 704x704 tiles where the int8 bytes (~4.8 GiB) leave room for the untiled decode."""
    vae = _Mod(_Leaf(1 * GiB))
    transformer = _Mod(_Int8Weight(8 * GiB), _Leaf(GiB // 4))
    pipe = types.SimpleNamespace(vae = vae, transformer = transformer)
    expected = 1 * GiB + 4 * GiB + 8 * GiB // 512 + GiB // 4
    assert U._resident_weight_bytes(pipe, torch.device("cuda", 0)) == expected


def test_shared_inner_storages_count_once():
    leaf = _Leaf(2 * GiB)
    a, b = _Int8Weight(4 * GiB), _Int8Weight(4 * GiB)
    a.qdata = b.qdata = leaf
    pipe = types.SimpleNamespace(transformer = _Mod(a, b))
    assert U._resident_weight_bytes(pipe, torch.device("cuda", 0)) == 2 * GiB + 2 * (4 * GiB // 512)


def test_real_torchao_int8_weight_counts_its_inner_tensors():
    torchao = pytest.importorskip("torchao.quantization")
    config = getattr(torchao, "Int8WeightOnlyConfig", None)
    if config is None:
        pytest.skip("no Int8WeightOnlyConfig in this torchao")
    m = torch.nn.Sequential(torch.nn.Linear(1024, 1024, bias = False)).to(torch.bfloat16)
    try:
        torchao.quantize_(m, config())
    except Exception as exc:  # noqa: BLE001 - a torchao this host cannot quantize with
        pytest.skip(f"torchao quantize_ failed: {exc}")
    w = m[0].weight
    if not hasattr(type(w), "__tensor_flatten__"):
        pytest.skip("not a traceable subclass in this torchao")
    counted = sum(n for _dev, _key, n in U._device_storages(w))
    assert 1024 * 1024 <= counted < 1024 * 1024 * 2  # int8 codes plus scales, not the bf16 size


def _fresh_decode(
    monkeypatch,
    z,
    free_gib,
    vae = None,
):
    vae = _gate(monkeypatch, [free_gib], vae)  # a fresh wrapper, as in a new process
    vae.decode(z)
    return vae.seen


def test_an_oom_fallback_is_not_stored_for_later_processes(monkeypatch, tmp_path):
    """Real bug: one transient out-of-memory inside the latched plan stored the stock fallback for every later
    process, after the pressure was gone."""
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    z = torch.zeros(1, 48, 11, 44, 80)
    assert _fresh_decode(monkeypatch, z, 10.0) == [(704, 704, True)]
    oom = _gate(monkeypatch, [10.0], _FakeVae(oom_wide = True))
    oom.decode(z)
    assert oom.seen == [(704, 704, True), (256, 256, True)]
    oom.oom_wide = False
    oom.decode(z)
    assert oom.seen[2] == (
        256,
        256,
        True,
    )  # this process keeps the plan that did not run out of memory
    assert _fresh_decode(monkeypatch, z, 10.0) == [(704, 704, True)]


def test_the_latch_switch_does_not_seed_the_latched_plan(monkeypatch, tmp_path):
    """Real bug: a decode with the latch off stored its free-memory plan under the latch's key."""
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: 12 * GiB)
    z = torch.zeros(1, 48, 31, 44, 80)
    monkeypatch.setenv(U.TILE_LATCH_ENV, "0")
    low = _fresh_decode(monkeypatch, z, 6.0)
    assert low != [(704, 704, True)]
    monkeypatch.delenv(U.TILE_LATCH_ENV)
    assert _fresh_decode(monkeypatch, z, 12.0) == [(704, 704, True)]
    monkeypatch.setenv(U.TILE_LATCH_ENV, "0")
    assert _fresh_decode(monkeypatch, z, 6.0) == low  # the switched-off policy keeps its own plans


def test_a_wide_tile_override_does_not_seed_the_default_plan(monkeypatch, tmp_path):
    """Real bug: a load with wide tiles off stored stock tiles that the default load then kept."""
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    z = torch.zeros(1, 48, 11, 44, 80)
    monkeypatch.setenv(U.WIDE_TILES_ENV, "0")
    assert _fresh_decode(monkeypatch, z, 10.0) == [(256, 256, True)]
    monkeypatch.delenv(U.WIDE_TILES_ENV)
    assert _fresh_decode(monkeypatch, z, 10.0) == [(704, 704, True)]


def test_a_new_card_budget_gets_its_own_plan(monkeypatch, tmp_path):
    """Real bug: a plan latched under one placement / VRAM Budget reserve was kept after the budget grew."""
    monkeypatch.setenv(U.PLAN_STORE_ENV, str(tmp_path / "plans.json"))
    z = torch.zeros(1, 48, 31, 44, 80)
    budget = [6 * GiB]
    monkeypatch.setattr(U, "_plan_budget", lambda pipe, device: budget[0])
    tight = _fresh_decode(monkeypatch, z, 12.0)
    assert tight != [(704, 704, True)]
    budget[0] = 12 * GiB
    assert _fresh_decode(monkeypatch, z, 12.0) == [(704, 704, True)]
    budget[0] = 6 * GiB
    assert _fresh_decode(monkeypatch, z, 12.0) == tight
