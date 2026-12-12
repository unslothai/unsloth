# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for core/inference/gpu_residency.py: pricing image and video loads that stay on a GPU beside chat."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import utils.hardware.hardware as _hw_module
from core.inference import gpu_arbiter as arb
from core.inference import gpu_residency as gr
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_memory import estimate_image_runtime_mib, estimate_video_runtime_mib
from utils.hardware import DeviceType

MIB = 1024 * 1024


class _GpuCacheResetMixin:
    """Reset module-level GPU caches between tests to prevent state leaks."""

    def tearDown(self):
        _hw_module._physical_gpu_count = None
        _hw_module._visible_gpu_count = None


def _parent_ids(ids):
    return patch("utils.hardware.hardware.get_parent_visible_gpu_ids", return_value = list(ids))


def _image_request(
    model_path,
    gguf_filename = "z-image-turbo-Q4_K_M.gguf",
    **kw,
):
    fields = dict(
        model_kind = None, base_repo = None, family_override = None, text_encoder_file = None, vae_file = None
    )
    fields.update(kw)
    return SimpleNamespace(model_path = str(model_path), gguf_filename = gguf_filename, **fields)


def _video_request(model_path, gguf_filename, **kw):
    fields = dict(model_kind = None, base_repo = None, family_override = None, display_repo_id = None)
    fields.update(kw)
    return SimpleNamespace(model_path = str(model_path), gguf_filename = gguf_filename, **fields)


def _sparse(path: Path, mib: int) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "wb") as f:
        f.truncate(mib * MIB)
    return path


class TestMediaLoadNeed(_GpuCacheResetMixin, unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "Z-Image-Turbo-GGUF"
        _sparse(self.root / "z-image-turbo-Q4_K_M.gguf", 4000)
        self._patches = [
            # Native engines are host-dependent; the diffusers path is what these tests price.
            patch(
                "core.inference.diffusion_engine_router.predict_engine", return_value = "diffusers"
            ),
            patch.object(
                DiffusionBackend,
                "_companion_cache_bytes",
                staticmethod(lambda base, *a, **k: 6000 * MIB),
            ),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()
        super().tearDown()

    def _image(
        self,
        ordinal,
        parent = (2, 3),
        request = None,
    ):
        with _parent_ids(parent):
            return gr.media_load_need_mib(
                arb.DIFFUSION, request or _image_request(self.root), ordinal
            )

    def test_gguf_image_prices_weights_plus_headroom_on_the_physical_gpu(self):
        need = self._image(1)
        self.assertIsNotNone(need)
        weights = int(4000 * 1.05) + 6000
        self.assertEqual(need.weights_mib, weights)
        self.assertEqual(need.kind, "image")
        self.assertEqual(list(need), [3])  # ordinal 1 of parent [2, 3]
        self.assertEqual(need[3], weights + need.headroom_mib)
        self.assertGreaterEqual(need.headroom_mib, 1024)
        self.assertLessEqual(need.headroom_mib, estimate_image_runtime_mib(width = None, height = None))

    def test_uncached_checkpoint_is_unknown(self):
        self.assertIsNone(
            self._image(0, request = _image_request(self.root, "z-image-turbo-Q8_0.gguf"))
        )

    def test_uncached_companions_are_unknown(self):
        with patch.object(
            DiffusionBackend, "_companion_cache_bytes", staticmethod(lambda *a, **k: 0)
        ):
            self.assertIsNone(self._image(0))

    def test_unknown_family_is_unknown(self):
        with patch("core.inference.diffusion_families.detect_family_for_pick", return_value = None):
            self.assertIsNone(self._image(0))

    def test_native_engine_is_unknown(self):
        with patch("core.inference.diffusion_engine_router.predict_engine", return_value = "sd_cpp"):
            self.assertIsNone(self._image(0))

    def test_automatic_gpu_with_several_visible_is_unknown(self):
        self.assertIsNone(self._image(None, parent = (0, 1)))

    def test_automatic_gpu_with_one_visible_uses_it(self):
        need = self._image(None, parent = (5,))
        self.assertEqual(list(need), [5])

    def test_masked_gpus_are_unknown(self):
        self.assertIsNone(self._image(0, parent = ()))
        self.assertIsNone(self._image(4, parent = (0, 1)))

    def test_internal_error_is_unknown(self):
        with patch("core.inference.diffusion.resolve_model_kind", side_effect = RuntimeError("boom")):
            self.assertIsNone(self._image(0))
        with patch(
            "utils.hardware.hardware.get_parent_visible_gpu_ids", side_effect = OSError("smi")
        ):
            self.assertIsNone(gr.media_load_need_mib(arb.DIFFUSION, _image_request(self.root), 0))

    def test_unknown_kind_is_unknown(self):
        with _parent_ids((0,)):
            self.assertIsNone(gr.media_load_need_mib("chat", _image_request(self.root), 0))

    def _video_family(self, name = "wan-2.1"):
        return SimpleNamespace(
            name = name,
            base_repo = "Wan-AI/Wan2.1-T2V-14B-Diffusers",
            is_moe = False,
            resolution_presets = ((832, 480),),
            default_num_frames = 81,
        )

    def test_video_gguf_prices_checkpoint_plus_companion_table(self):
        root = Path(self._tmp.name) / "Wan-GGUF"
        _sparse(root / "wan-Q4_K_M.gguf", 3000)
        fam = self._video_family()
        with (
            patch("core.inference.video._detect_load_family", return_value = fam),
            patch(
                "core.inference.diffusion_component_sizes.video_components_gb",
                return_value = (28.0, 10.0, 0.5),
            ),
            _parent_ids((2, 3)),
        ):
            need = gr.media_load_need_mib(arb.VIDEO, _video_request(root, "wan-Q4_K_M.gguf"), 0)
        companions = int(10.5 * 1000.0**3 / MIB)
        self.assertEqual(need.weights_mib, int(3000 * 1.05) + companions)
        self.assertEqual(
            need.headroom_mib, estimate_video_runtime_mib(width = 832, height = 480, num_frames = 81)
        )
        self.assertEqual(need.kind, "video")
        self.assertEqual(dict(need), {2: need.weights_mib + need.headroom_mib})

    def test_video_h3_native_is_unknown(self):
        root = Path(self._tmp.name) / "H3-GGUF"
        _sparse(root / "h3-Q4_K_M.gguf", 10)
        with (
            patch(
                "core.inference.video._detect_load_family",
                return_value = self._video_family("minimax-h3"),
            ),
            patch(
                "core.inference.diffusion_component_sizes.video_components_gb",
                return_value = (1.0, 1.0, 1.0),
            ),
            _parent_ids((0,)),
        ):
            self.assertIsNone(
                gr.media_load_need_mib(arb.VIDEO, _video_request(root, "h3-Q4_K_M.gguf"), 0)
            )


def _util(*devices, index_kind = "physical"):
    rows = [dict(index = i, vram_total_gb = t, vram_used_gb = u) for i, t, u in devices]
    return patch(
        "utils.hardware.get_visible_gpu_utilization",
        return_value = {"index_kind": index_kind, "devices": rows},
    )


def _cuda(device = DeviceType.CUDA):
    return patch("utils.hardware.get_device", return_value = device)


def _need(
    per_gpu,
    weights = 3000,
    headroom = 2000,
    kind = "video",
):
    return gr.MediaNeed(per_gpu, weights_mib = weights, headroom_mib = headroom, kind = kind)


class _ArbiterResetMixin:
    """Empty arbiter state for each test, restored afterwards."""

    _FIELDS = ("_owner", "_residents", "_media_needs", "_accounts")

    def setUp(self):
        super().setUp()
        self._saved = {name: getattr(arb, name) for name in self._FIELDS}
        arb._owner, arb._residents, arb._media_needs, arb._accounts = None, {}, {}, {}
        # Residents set by hand have no engine behind them; TestFailedLoadPrice covers the check.
        self._engine_patch = patch.object(gr, "_loaded_or_loading", return_value = True)
        self._engine_patch.start()
        self.addCleanup(self._engine_patch.stop)

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(arb, name, value)
        super().tearDown()

    def _resident(
        self,
        owner,
        gpus,
        need = None,
    ):
        arb._residents[owner] = frozenset(gpus)
        arb._owner = owner
        if need is not None:
            arb._media_needs[owner] = need


FREE_80_20 = 80 * 1024 - 20 * 1024  # free MiB on an 80 GB card with 20 GB used


class TestCanLoadAlongside(_ArbiterResetMixin, unittest.TestCase):
    def _check(
        self,
        need,
        owner = arb.VIDEO,
        device = DeviceType.CUDA,
        util = None,
    ):
        with _cuda(device), util or _util((0, 80.0, 20.0)):
            return gr.can_load_alongside(owner, need)

    def test_default_deny_reasons(self):
        need = _need({0: 1000})
        self.assertEqual(
            gr.can_load_alongside(arb.VIDEO, None), (False, {"reason": "estimate_unavailable"})
        )
        self.assertEqual(gr.can_load_alongside(arb.VIDEO, {})[1]["reason"], "estimate_unavailable")
        for device in (DeviceType.CPU, DeviceType.XPU):
            self.assertEqual(
                self._check(need, device = device), (False, {"reason": "non_accelerator"})
            )
        with (
            _cuda(),
            patch("utils.hardware.get_visible_gpu_utilization", side_effect = RuntimeError("smi")),
        ):
            self.assertEqual(
                gr.can_load_alongside(arb.VIDEO, need), (False, {"reason": "probe_error"})
            )
        for kind in ("relative", "unresolved"):
            self.assertEqual(
                self._check(need, util = _util((0, 80.0, 20.0), index_kind = kind))[1]["reason"],
                "unmapped_gpus",
            )
        self.assertEqual(self._check(_need({5: 1000}))[1], {"reason": "gpu_unknown", "gpu": 5})

    def test_unified_memory_is_denied(self):
        need = _need({0: 1000})
        for flag in ("unified_memory", "shared_memory"):
            util = {
                "index_kind": "physical",
                "devices": [{"index": 0, "vram_total_gb": 80.0, "vram_used_gb": 1.0, flag: True}],
            }
            with _cuda(), patch("utils.hardware.get_visible_gpu_utilization", return_value = util):
                self.assertEqual(
                    gr.can_load_alongside(arb.VIDEO, need),
                    (False, {"reason": "unified_memory", "gpu": 0}),
                )
        self.assertEqual(self._check(need, util = _util((0, 0, 0.0)))[1]["reason"], "unified_memory")

    def test_margin_boundary(self):
        fits, info = self._check(_need({0: FREE_80_20 - gr.FIT_MARGIN_MIB}))
        self.assertTrue(fits)
        self.assertEqual(info["reason"], "fits")
        fits, info = self._check(_need({0: FREE_80_20 - gr.FIT_MARGIN_MIB + 1}))
        self.assertFalse(fits)
        self.assertEqual((info["reason"], info["short_mib"]), ("short", {0: 1}))

    def test_one_short_gpu_fails_the_whole_load(self):
        util = _util((0, 80.0, 20.0), (1, 24.0, 20.0))
        fits, info = self._check(_need({0: 1000, 1: 4000}), util = util)
        self.assertFalse(fits)
        self.assertEqual(list(info["short_mib"]), [1])
        self.assertEqual(info["free_mib"], {0: FREE_80_20, 1: 4 * 1024})

    def test_other_resident_headroom_is_subtracted(self):
        self._resident(arb.VIDEO, {0}, _need({0: 5000}, weights = 3000, headroom = 2000))
        _, info = self._check(_need({0: 1000}, kind = "other"), owner = arb.DIFFUSION)
        self.assertEqual(info["free_mib"], {0: FREE_80_20 - 2000})

    def test_a_resident_still_loading_counts_in_full(self):
        # Its weights aren't in live free VRAM yet, so a second media load can't be admitted into that gap.
        self._resident(arb.VIDEO, {0}, _need({0: 5000}, weights = 3000, headroom = 2000))
        with patch.object(gr, "_media_busy", lambda owner: (owner == arb.VIDEO, False)):
            _, info = self._check(_need({0: 1000}, kind = "other"), owner = arb.DIFFUSION)
        self.assertEqual(info["free_mib"], {0: FREE_80_20 - 5000})

    def test_own_record_adds_back_its_weights(self):
        self._resident(arb.VIDEO, {0}, _need({0: 5000}, weights = 3000, headroom = 2000))
        _, info = self._check(_need({0: 1000}), owner = arb.VIDEO)
        self.assertEqual(info["free_mib"], {0: FREE_80_20 + 3000})

    def test_image_that_would_stream_is_denied(self):
        plan = MagicMock(return_value = "plan")
        with (
            _parent_ids((0,)),
            patch("core.inference.diffusion_memory.plan_diffusion_memory", plan),
            patch(
                "core.inference.diffusion_memory.plan_keeps_transformer_resident",
                return_value = False,
            ),
        ):
            fits, info = self._check(_need({0: 1000}, kind = "image"), owner = arb.DIFFUSION)
        self.assertFalse(fits)
        self.assertEqual(info["reason"], "would_stream")
        kw = plan.call_args.kwargs
        self.assertIsNone(kw["requested_mode"])
        self.assertEqual((kw["model_dense_mib"], kw["runtime_headroom_mib"]), (3000, 2000))
        self.assertEqual(
            (kw["device_memory"].device, kw["device_memory"].free_mib), ("cuda:0", FREE_80_20)
        )

    def test_image_kept_resident_fits_and_video_skips_the_planner(self):
        with (
            _parent_ids((0,)),
            patch(
                "core.inference.diffusion_memory.plan_keeps_transformer_resident", return_value = True
            ),
        ):
            self.assertTrue(self._check(_need({0: 1000}, kind = "image"), owner = arb.DIFFUSION)[0])
        with patch(
            "core.inference.diffusion_memory.plan_diffusion_memory",
            side_effect = AssertionError("planner"),
        ):
            self.assertTrue(self._check(_need({0: 1000}, kind = "video"))[0])

    def _metal(self, need, wired, available, *chat_growth):
        with (
            _cuda(DeviceType.MLX),
            patch.object(gr, "_mlx_chat_unallocated_mib", return_value = sum(chat_growth)),
            patch(
                "core.inference.llama_cpp._apple_wired_headroom_bytes",
                return_value = wired and wired * MIB,
            ),
            patch("psutil.virtual_memory", return_value = SimpleNamespace(available = available * MIB)),
        ):
            return gr.can_load_alongside(arb.VIDEO, need)

    def test_metal_is_one_pool_at_the_smaller_reading_less_idle_headroom(self):
        self._resident(arb.DIFFUSION, {0}, _need({0: 9000}, weights = 6000, headroom = 3000))
        free = 12288 - 3000
        for w, a in ((20480, 12288), (12288, 20480)):
            self.assertEqual(self._metal(_need({0: 1}, kind = "image"), w, a)[1]["free_mib"][0], free)
        self.assertTrue(self._metal(_need({0: free - gr.FIT_MARGIN_MIB}), 20480, 12288)[0])
        self.assertFalse(self._metal(_need({0: free - gr.FIT_MARGIN_MIB + 1}), 20480, 12288)[0])
        self.assertEqual(self._metal(_need({0: 1}), None, 12288)[1], {"reason": "probe_error"})
        self.assertEqual(self._metal(_need({0: 1}), w, a, 2500)[1]["free_mib"], {0: free - 2500})
        credited = gr.ChatNeed({0: 8192}, credit_mib = 12288)
        self.assertTrue(self._metal(credited, 6144, 6144, 4096)[0])
        self.assertFalse(self._metal(gr.ChatNeed({0: 8192}), 6144, 6144, 4096)[0])

    def test_mlx_chat_growth_adds_a_kv_cache_per_row_less_what_each_worker_grew(self):
        from core.inference import llama_cpp, model_slots, orchestrator

        def orch(growth, rows, pid):
            entry = {"is_mlx": True, "mlx_growth": growth} if growth else {"is_mlx": growth is None}
            proc = SimpleNamespace(pid = pid)
            return SimpleNamespace(models = {"m": entry}, effective_parallel_slots = rows, _proc = proc)

        def total(grown, primary, *kept):
            slots = [SimpleNamespace(orchestrator = o) for o in kept]
            with (
                patch.object(orchestrator, "_inference_backend", primary),
                patch.object(model_slots, "resident", lambda: slots),
                patch.object(gr, "mlx_worker_footprint_mib", lambda o: grown.get(o._proc.pid)),
            ):
                return gr._mlx_chat_unallocated_mib()

        g = {"mib": 512, "row_mib": 100, "footprint_mib": 2000}
        self.assertEqual(total({}, orch(g, 4, 7), orch({**g, "mib": 256}, 1, 8)), 1068)
        self.assertEqual(total({7: 2300}, orch(g, 4, 7), orch(False, 1, 9)), 512)
        self.assertEqual(total({7: 1900}, orch(g, 4, 7)), 812)
        self.assertEqual(total({7: 9000}, orch(g, 4, 7)), 0)
        self.assertEqual(total({}, orch({**g, "slots": 4}, 1, 7)), 812)
        with patch.object(llama_cpp.LlamaCppBackend, "_darwin_rusage", return_value = (1, 3 * MIB)):
            self.assertEqual(gr.mlx_worker_footprint_mib(orch(g, 1, 7)), 3)
        with patch.object(model_slots, "resident", side_effect = RuntimeError):
            self.assertIsNone(gr._mlx_chat_unallocated_mib())
        self.assertIsNone(total({}, orch(g, 1, 7), orch(None, 1, 8)))

    def test_a_replaced_mlx_model_credits_its_worker_and_reserved_growth(self):
        g = {"mib": 512, "row_mib": 100, "footprint_mib": 2000}

        def orch(entry, rows = 2):
            return SimpleNamespace(
                models = {"m": entry}, effective_parallel_slots = rows, _proc = SimpleNamespace(pid = 7)
            )

        with patch.object(gr, "mlx_worker_footprint_mib", lambda o: 2100):
            self.assertEqual(
                gr.mlx_replaced_credit_mib(orch({"is_mlx": True, "mlx_growth": g})), 2100 + 512
            )
            self.assertEqual(gr.mlx_replaced_credit_mib(orch({"is_mlx": True})), 2100)
            self.assertEqual(gr.mlx_replaced_credit_mib(orch({"is_mlx": False})), 0)

    def test_more_parallel_rows_beside_media_outgrow_the_admitted_price(self):
        o = SimpleNamespace(
            models = {"m": {"is_mlx": True}}, active_model_name = "m", effective_parallel_slots = 2
        )
        with (
            patch.object(gr, "_on_metal", return_value = True),
            patch.object(gr, "media_held_mib", return_value = {0: 9000}),
        ):
            self.assertTrue(gr.mlx_slots_outgrow_price(o, 4))
            self.assertFalse(gr.mlx_slots_outgrow_price(o, 2))
            with patch.object(gr, "media_held_mib", return_value = {}):
                self.assertFalse(gr.mlx_slots_outgrow_price(o, 4))
        with patch.object(gr, "_on_metal", return_value = False):
            self.assertFalse(gr.mlx_slots_outgrow_price(o, 4))


GIB = 1024 * MIB


def _amdgpu_card(root: Path, card: int, slot: str, vram, gtt):
    device = root / "class" / "drm" / f"card{card}" / "device"
    device.mkdir(parents = True)
    (device / "vendor").write_text("0x1002\n")
    (device / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={slot}\n")
    for pool, (total, used) in (("vram", vram), ("gtt", gtt)):
        (device / f"mem_info_{pool}_total").write_text(f"{total}\n")
        (device / f"mem_info_{pool}_used").write_text(f"{used}\n")


class TestLinuxAmdApuPool(_ArbiterResetMixin, unittest.TestCase):
    SLOT = "0000:c5:00.0"

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.available_mib = 100 * 1024

    def _card(
        self,
        vram = (1 * GIB, 0),
        gtt = (112 * GIB, 0),
    ):
        _amdgpu_card(self.root, 1, self.SLOT, vram, gtt)
        self.hip_memory = (gtt[0] - gtt[1], gtt[0])

    def _check(
        self,
        need,
        owner = arb.DIFFUSION,
        *,
        apus = (0,),
        row = None,
        pci = None,
        integrated = True,
    ):
        from core.inference.llama_cpp import LlamaCppBackend

        row = row or {"index": 0, "vram_total_gb": 1.0, "vram_used_gb": 0.5, "unified_memory": True}
        util = {"backend": "rocm", "index_kind": "physical", "devices": [row]}
        with (
            _cuda(),
            patch("utils.hardware.get_visible_gpu_utilization", return_value = util),
            patch(
                "torch.cuda.get_device_properties",
                return_value = SimpleNamespace(is_integrated = integrated),
            ),
            patch("core.inference.diffusion_memory._torch_is_rocm", return_value = True),
            patch(
                "utils.hardware.trusted_mem_get_info",
                return_value = getattr(self, "hip_memory", None),
            ),
            patch.object(gr, "_SYSFS_ROOT", str(self.root), create = True),
            patch.object(gr, "_linux_rocm_apu_ids", return_value = set(apus), create = True),
            patch(
                "utils.hardware.hardware._rocm_kfd_gpu_pci_ids",
                return_value = [self.SLOT] if pci is None else pci,
            ),
            patch.object(
                LlamaCppBackend,
                "_available_system_memory_mib",
                staticmethod(lambda: self.available_mib),
            ),
        ):
            return gr.can_load_alongside(owner, need)

    def test_an_apu_beside_a_resident_chat_model_is_priced_as_one_pool(self):
        self._card(vram = (1 * GIB, 512 * MIB), gtt = (112 * GIB, 18 * GIB))
        fits, info = self._check(_need({0: 20 * 1024}, 18 * 1024, 2 * 1024, kind = "image"))
        self.assertTrue(fits)
        self.assertEqual(info["free_mib"], {0: 512 + 94 * 1024})

    def test_gtt_is_capped_at_available_ram_and_the_carve_out_is_not(self):
        self._card(vram = (1 * GIB, 0), gtt = (112 * GIB, 0))
        self.available_mib = 10 * 1024
        _, info = self._check(_need({0: 1}))
        self.assertEqual(info["free_mib"], {0: 1024 + 10 * 1024})
        fits, info = self._check(_need({0: 11 * 1024 - gr.FIT_MARGIN_MIB + 1}, kind = "other"))
        self.assertFalse(fits)
        self.assertEqual((info["reason"], info["short_mib"]), ("short", {0: 1}))

    def test_a_full_pool_is_short_with_numbers(self):
        self._card(gtt = (112 * GIB, 110 * GIB))
        fits, info = self._check(_need({0: 4096}, kind = "other"))
        self.assertFalse(fits)
        self.assertEqual(info["reason"], "short")
        self.assertEqual(info["free_mib"], {0: 1024 + 2 * 1024})

    def test_idle_headroom_of_other_residents_is_still_subtracted(self):
        self._card()
        self._resident(arb.VIDEO, {0}, _need({0: 5000}, weights = 3000, headroom = 2000))
        _, info = self._check(_need({0: 1}, kind = "other"))
        self.assertEqual(info["free_mib"], {0: 1024 + 100 * 1024 - 2000})

    def test_the_apu_reading_wins_over_whatever_the_telemetry_row_says(self):
        self._card()
        row = {"index": 0, "vram_total_gb": 113.0, "vram_used_gb": 112.0}
        _, info = self._check(_need({0: 1}), row = row)
        self.assertEqual(info["free_mib"], {0: 1024 + 100 * 1024})

    def test_media_admission_leaves_the_unified_planner_reserve(self):
        from core.inference import diffusion_memory

        self._card(gtt = (112 * GIB, 64 * GIB))
        self.available_mib = 48 * 1024
        weights, headroom = 45 * 1024, 2 * 1024
        for kind, owner in (("image", arb.DIFFUSION), ("video", arb.VIDEO)):
            need = _need({0: weights + headroom}, weights, headroom, kind = kind)
            with (
                self.subTest(kind = kind),
                _parent_ids((0,)),
                patch.object(diffusion_memory, "_vram_budget_fraction", return_value = 1.0),
            ):
                fits, info = self._check(need, owner)
                self.assertFalse(fits, info)
                self.assertEqual(info["reason"], "short")
                self.assertEqual(
                    info["short_mib"][0], int(112 * 1024 * 0.20) + weights + 2048 - 48 * 1024
                )

    def test_hip_budget_uses_its_own_scope(self):
        from core.inference import diffusion_memory

        self._card(vram = (GIB, GIB // 2), gtt = (64 * GIB, 29 * GIB))
        self.available_mib = 48 * 1024
        with (
            patch.object(diffusion_memory.sys, "platform", "linux"),
            patch.object(diffusion_memory, "_torch_is_rocm", return_value = True),
            patch.object(diffusion_memory, "_vram_budget_fraction", return_value = 1.0),
        ):
            fits, info = self._check(_need({0: 29 * 1024}, 25 * 1024, 4 * 1024, kind = "image"))
        self.assertTrue(fits, info)

    def test_unreadable_readings_keep_the_default_deny(self):
        denied = (False, {"reason": "unified_memory", "gpu": 0})
        self.assertEqual(self._check(_need({0: 1})), denied)
        self._card()
        self.assertEqual(self._check(_need({0: 1}), pci = []), denied)
        self.available_mib = None
        self.assertEqual(self._check(_need({0: 1})), denied)
        self.available_mib = 100 * 1024
        (self.root / "class/drm/card1/device/mem_info_gtt_used").unlink()
        self.assertEqual(self._check(_need({0: 1})), denied)

    def test_a_discrete_amd_card_keeps_its_vram_row(self):
        self._card()
        row = {"index": 0, "vram_total_gb": 24.0, "vram_used_gb": 4.0}
        _, info = self._check(_need({0: 1}), apus = (), row = row)
        self.assertEqual(info["free_mib"], {0: 20 * 1024})

    def test_unavailable_apu_sysfs_keeps_usable_driver_telemetry(self):
        row = {"index": 0, "vram_total_gb": 100.0, "vram_used_gb": 17.0}
        fits, info = self._check(_need({0: 5 * 1024}), row = row)
        self.assertTrue(fits, info)
        self.assertEqual(info["free_mib"], {0: 83 * 1024})

    def test_image_uses_the_runtime_placement_when_hip_reports_discrete(self):
        self._card(gtt = (64 * GIB, 16 * GIB))
        fits, info = self._check(
            _need({0: 39 * 1024}, 31 * 1024, 8 * 1024, kind = "image"), integrated = False
        )
        self.assertFalse(fits, info)
        self.assertEqual(info["reason"], "would_stream")

    def test_shared_headroom_does_not_shrink_the_hip_reserve(self):
        from core.inference import diffusion_memory

        self._card(gtt = (64 * GIB, 16 * GIB))
        self.available_mib = 60 * 1024
        self._resident(arb.VIDEO, {0}, _need({0: 8192}, 4096, 4096))
        with (
            patch.object(diffusion_memory.sys, "platform", "linux"),
            patch.object(gr, "idle_cache_credit_mib", return_value = 0),
            patch.object(diffusion_memory, "_vram_budget_fraction", return_value = 1.0),
        ):
            fits, info = self._check(_need({0: 37 * 1024}, 35 * 1024, 2 * 1024, kind = "image"))
        self.assertFalse(fits, info)
        self.assertEqual(info["free_mib"], {0: 44 * 1024 - int(64 * 1024 * 0.20)})

    def test_shortfall_for_eviction_includes_the_hip_reserve(self):
        from core.inference import diffusion_memory

        self._card(gtt = (112 * GIB, 66 * GIB))
        self.available_mib = 50 * 1024
        self._resident(arb.VIDEO, {0}, _need({0: 20 * 1024}, 16 * 1024, 4 * 1024))
        with (
            patch.object(gr, "idle_cache_credit_mib", return_value = 0),
            patch.object(diffusion_memory, "_vram_budget_fraction", return_value = 1.0),
        ):
            fits, info = self._check(_need({0: 43 * 1024}, 39 * 1024, 4 * 1024, kind = "image"))
        self.assertFalse(fits, info)
        self.assertGreater(info["short_mib"][0], 20 * 1024)

    def test_replacing_a_resident_does_not_inflate_the_hip_reserve(self):
        from core.inference import diffusion_memory

        self._card(gtt = (64 * GIB, 34 * GIB))
        self.available_mib = 50 * 1024
        self._resident(arb.DIFFUSION, {0}, _need({0: 22 * 1024}, 20 * 1024, 2 * 1024, kind = "image"))
        with (
            patch.object(diffusion_memory.sys, "platform", "linux"),
            patch.object(diffusion_memory, "_vram_budget_fraction", return_value = 1.0),
        ):
            fits, info = self._check(_need({0: 42 * 1024}, 40 * 1024, 2 * 1024, kind = "image"))
        self.assertTrue(fits, info)

    def test_off_linux_no_device_is_an_apu_here(self):
        with patch.object(gr.sys, "platform", "win32"):
            self.assertEqual(gr._linux_rocm_apu_ids(), set())

    def test_stacked_rocm_masks_do_not_guess_a_physical_apu(self):
        from core.inference.llama_cpp import LlamaCppBackend
        with (
            patch.object(gr.sys, "platform", "linux"),
            patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "0"}),
            patch.object(
                LlamaCppBackend, "_rocm_unified_memory_gpu_ids", return_value = {0}
            ) as classify,
        ):
            self.assertEqual(gr._linux_rocm_apu_ids(), set())
        classify.assert_not_called()

    def test_repeated_rocm_mask_ids_do_not_select_an_apu_row(self):
        from core.inference.llama_cpp import LlamaCppBackend
        with (
            patch.object(gr.sys, "platform", "linux"),
            patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1,1,0"}, clear = True),
            patch.object(LlamaCppBackend, "_active_gpu_visibility_mask", return_value = "1,1,0"),
            patch.object(
                LlamaCppBackend, "_rocm_unified_memory_gpu_ids", return_value = {1}
            ) as classify,
        ):
            self.assertEqual(gr._linux_rocm_apu_ids(), set())
        classify.assert_not_called()


class TestPipelineNeed(_GpuCacheResetMixin, unittest.TestCase):
    def setUp(self):
        import json

        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "Z-Image-Turbo"
        self.root.mkdir()
        (self.root / "model_index.json").write_text(
            json.dumps(
                {
                    "_class_name": "ZImagePipeline",
                    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                    "text_encoder": ["transformers", "Qwen3Model"],
                    "tokenizer": ["transformers", "Qwen2Tokenizer"],
                    "transformer": ["diffusers", "ZImageTransformer2DModel"],
                    "vae": ["diffusers", "AutoencoderKL"],
                }
            )
        )
        (self.root / "vae").mkdir()
        (self.root / "vae" / "config.json").write_text("{}")
        _sparse(self.root / "vae" / "diffusion_pytorch_model.safetensors", 100)
        self._patches = [
            patch(
                "core.inference.diffusion_engine_router.predict_engine", return_value = "diffusers"
            ),
            patch(
                "core.inference.diffusion_families.detect_family_for_pick",
                return_value = SimpleNamespace(name = "z-image"),
            ),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()
        super().tearDown()

    def _need(self, **kw):
        request = _image_request(self.root, None, model_kind = "pipeline", **kw)
        with _parent_ids((0,)):
            return gr.media_load_need_mib(arb.DIFFUSION, request, 0)

    def test_a_partly_downloaded_pipeline_is_unknown(self):
        self.assertIsNone(self._need())

    def test_a_complete_pipeline_is_priced_from_every_component(self):
        (self.root / "scheduler").mkdir()
        (self.root / "scheduler" / "scheduler_config.json").write_text("{}")
        (self.root / "tokenizer").mkdir()
        (self.root / "tokenizer" / "tokenizer_config.json").write_text("{}")
        (self.root / "tokenizer" / "tokenizer.json").write_text("{}")
        for name, stem, mib in (
            ("text_encoder", "model", 8000),
            ("transformer", "diffusion_pytorch_model", 12000),
        ):
            (self.root / name).mkdir()
            (self.root / name / "config.json").write_text("{}")
            _sparse(self.root / name / f"{stem}.safetensors", mib)
        need = self._need()
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 20000)

    def test_a_base_without_its_transformer_adds_the_cached_prequant_file_at_its_own_size(self):
        (self.root / "scheduler").mkdir()
        (self.root / "scheduler" / "scheduler_config.json").write_text("{}")
        (self.root / "tokenizer").mkdir()
        (self.root / "tokenizer" / "tokenizer_config.json").write_text("{}")
        (self.root / "tokenizer" / "tokenizer.json").write_text("{}")
        (self.root / "text_encoder").mkdir()
        (self.root / "text_encoder" / "config.json").write_text("{}")
        _sparse(self.root / "text_encoder" / "model.safetensors", 8000)
        self.assertIsNone(self._need())
        quant = Path(self._tmp.name) / "z-int8"
        _sparse(quant / "transformer_int8.pt", 6000)
        # An older checkpoint beside its successor: the loader reads one.
        _sparse(quant / "transformer_int8.safetensors", 5000)
        source = SimpleNamespace(
            kind = "repo",
            location = str(quant),
            candidate_filenames = ("transformer_int8.safetensors", "transformer_int8.pt"),
        )
        fam = SimpleNamespace(name = "z-image", prequant_repos = (("int8", str(quant)),))
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = True,
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = True),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
            patch(
                "core.inference.diffusion_auto_policy._base_key",
                return_value = "tongyi-mai/z-image-turbo",
            ),
        ):
            need = self._need()
        self.assertIsNotNone(need)
        # The fp32 base's halving applies to base files only, never to the int8 checkpoint.
        self.assertGreaterEqual(need.weights_mib, 6000 + 8000)
        self.assertLess(need.weights_mib, 6000 + 5000 + 8000)

    def test_a_flux3_pipeline_is_checked_against_its_modular_manifest(self):
        from core.inference.diffusion_flux3 import (
            FLUX3_COMPONENT_FOLDERS,
            FLUX3_FAMILY_NAMES,
            FLUX3_INDEX,
        )

        seen = []

        def complete(root, name, **kw):
            seen.append((name, kw.get("fixed_component_folders")))
            return False

        fam = SimpleNamespace(name = next(iter(FLUX3_FAMILY_NAMES)), prequant_repos = ())
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_families.local_pipeline_components_are_complete",
                side_effect = complete,
            ),
        ):
            self._need()
        self.assertTrue(seen)
        self.assertTrue(all(entry == (FLUX3_INDEX, FLUX3_COMPONENT_FOLDERS) for entry in seen))

    def _flux3_snapshot(self, text_encoder_weights):
        import json

        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "modular_model_index.json").parent.mkdir(parents = True)
        (root / "modular_model_index.json").write_text(
            json.dumps({"_class_name": "Flux3DistilledModularPipeline"})
        )
        for name, stem, mib in (
            ("transformer", "diffusion_pytorch_model", 6000),
            ("vae", "diffusion_pytorch_model", 100),
        ):
            (root / name).mkdir()
            (root / name / "config.json").write_text("{}")
            _sparse(root / name / f"{stem}.safetensors", mib)
        # The download keeps text_encoder/ configs and tokenizer but skips its dense shards.
        (root / "text_encoder").mkdir()
        for asset in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "preprocessor_config.json",
        ):
            (root / "text_encoder" / asset).write_text("{}")
        if text_encoder_weights:
            _sparse(root / "text_encoder" / "model.safetensors", 8000)
        _sparse(root / "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors", 4000)
        self.root = root
        return SimpleNamespace(
            name = "flux.3-klein",
            prequant_repos = (),
            te_prequant_repos = (("fp8", "text_encoder", "unsloth/flux-3-image-klein-FP8"),),
        )

    def test_a_flux3_fp8_repo_with_a_root_text_encoder_is_priced(self):
        fam = self._flux3_snapshot(text_encoder_weights = False)
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
        ):
            need = self._need(text_encoder_quant = "int8")
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 6000 + 100 + 4000)
        self.assertLess(need.weights_mib, 6000 + 100 + 4000 + 8000)

    def test_a_flux3_partial_folder_shard_does_not_widen_the_root_encoder_price(self):
        # A stray incomplete text_encoder/ shard beside the cached root checkpoint prices at the
        # root file own size, not through the declared-size factors that would double it (the
        # ideogram-4 fp8 base halves companion bytes, so a declared root file counts twice).
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        _sparse(root / "text_encoder" / "model.safetensors", 128)
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_auto_policy._base_key",
                return_value = "ideogram-ai/ideogram-4-fp8",
            ),
        ):
            need = self._need(text_encoder_quant = "int8")
        self.assertIsNotNone(need)
        # Transformer at load width through the base factor, VAE doubled as a companion, root
        # checkpoint once at its own size: 12000 + 200 + 4000, with no stray-shard widening.
        self.assertGreaterEqual(need.weights_mib, 16000)
        self.assertLess(need.weights_mib, 18000, need.weights_mib)

    def test_a_flux3_partial_transformer_shard_does_not_stand_in_for_the_root_transformer(self):
        import json

        # A leftover transformer/ shard beside the cached root transformer checkpoint must not
        # price the denoiser at the shard size while the root checkpoint is discarded.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        # One of two indexed shards: the folder transformer is incomplete, by the loader check.
        (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors",
                    }
                }
            )
        )
        _sparse(root / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors", 128)
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            need = self._need(text_encoder_quant = "int8", transformer_quant = "int8")
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 6000 + 4000 + 100)
        self.assertLess(need.weights_mib, 6000 + 4000 + 100 + 2000, need.weights_mib)

    def test_a_flux3_partial_transformer_without_a_root_checkpoint_is_unpriced(self):
        import json

        # With the root text encoder cached but no root transformer checkpoint, an interrupted
        # transformer/ download prices at nothing: the partial folder total must not stand in.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors",
                    }
                }
            )
        )
        _sparse(root / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors", 128)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "int8"))

    def test_a_flux3_root_transformer_is_not_priced_when_speed_off_declines_the_seed(self):
        # With both root checkpoints cached but no transformer/ weights, an automatic
        # transformer pick at speed=off is declined by the loader (it reads the dense base
        # denoiser), so the root checkpoint must not price the load.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(
                self._need(text_encoder_quant = "int8", transformer_quant = "auto", speed_mode = "off")
            )

    def test_a_flux3_root_transformer_is_not_priced_for_an_auto_pick_on_rocm(self):
        # ROCm seeds only an explicit int8 pick; an automatic pick there reads the dense
        # denoiser, so the root checkpoint must not price the load on that target either.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch("core.inference.diffusion_transformer_quant.torch_is_rocm", return_value = True),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "auto"))

    def test_a_flux3_root_transformer_is_not_priced_for_an_auto_pick_at_eager_speed(self):
        # At eager speed the loader rejects an uncompiled quantised transformer and reads the
        # dense denoiser, so an automatic pick there must not price the root checkpoint either.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(
                self._need(text_encoder_quant = "int8", transformer_quant = "auto", speed_mode = "eager")
            )

    def test_a_flux3_root_transformer_is_not_priced_when_compile_is_ineligible(self):
        # A bf16 CUDA target that cannot compile also declines the automatic seed (the loader
        # keeps dense weights), so the root checkpoint must not price that request either.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = False),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "auto"))

    def test_a_flux3_root_transformer_is_not_priced_for_an_auto_pick_on_mps(self):
        # An MPS target cannot seed the dense torchao scheme, so the loader reads the dense
        # denoiser there; an automatic pick must not price the root checkpoint on MPS.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "mps"),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "auto"))

    def test_an_automatic_encoder_pick_budgets_for_its_dense_fallback(self):
        # An automatic int8 encoder pick falls back to cached dense weights when the root
        # checkpoint cannot load, so the budget retains the larger dense encoder.
        fam = self._flux3_snapshot(text_encoder_weights = True)
        fam.te_quant_auto = "int8"
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
        ):
            need = self._need()
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 6000 + 100 + 8000)
        self.assertLess(need.weights_mib, 6000 + 100 + 8000 + 4000, need.weights_mib)

    def test_an_automatic_encoder_pick_ignores_the_shadowed_fp16_twin(self):
        # The dense fallback reads one copy of the encoder weights; a shadowed .fp16
        # twin beside the default file must not widen the fallback budget.
        fam = self._flux3_snapshot(text_encoder_weights = True)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        _sparse(root / "text_encoder" / "model.fp16.safetensors", 8000)
        fam.te_quant_auto = "int8"
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
        ):
            need = self._need()
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 6000 + 100 + 8000)
        self.assertLess(need.weights_mib, 6000 + 100 + 8000 + 4000, need.weights_mib)

    def test_a_flux3_root_transformer_is_not_priced_for_an_explicit_fp8_pick_on_rocm(self):
        # ROCm seeds only an explicit int8 pick through the hosted route; an explicit
        # fp8 pick reads the dense denoiser, so its root checkpoint must not price it.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-FP8.safetensors", 6000)
        fam.prequant_repos = (("fp8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-FP8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch("core.inference.diffusion_transformer_quant.torch_is_rocm", return_value = True),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "fp8"))

    def test_a_flux3_root_transformer_is_not_priced_in_balanced_memory_mode(self):
        # Balanced group-offload hooks refuse torchao weights, so the loader declines
        # every seed there; a root-only cache must stay unpriced in balanced mode.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ):
            self.assertIsNone(
                self._need(
                    text_encoder_quant = "int8",
                    transformer_quant = "int8",
                    memory_mode = "balanced",
                )
            )

    def test_a_flux3_root_fp8_is_not_priced_when_fast_accum_conflicts(self):
        # A hosted fp8 checkpoint bakes the auto accumulation; a forced value that
        # conflicts rejects that source, so the dense denoiser is required instead.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-FP8.safetensors", 6000)
        fam.prequant_repos = (("fp8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-FP8.safetensors",),
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
            patch(
                "core.inference.diffusion_prequant.hosted_fast_accum_conflict",
                return_value = True,
            ),
        ):
            self.assertIsNone(
                self._need(
                    text_encoder_quant = "int8",
                    transformer_quant = "fp8",
                    transformer_quant_fast_accum = False,
                )
            )

    def _flux3_root_only_int8(self):
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        patches = [
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = True,
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = True),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        ]
        return patches

    def test_a_flux3_root_int8_is_not_priced_when_native_offload_takes_the_rung(self):
        # Under forced offload an explicit int8 pick yields to the native torchao-free
        # rung built from dense shards, so a root-only cache must stay unpriced.
        patches = self._flux3_root_only_int8()
        patches.append(
            patch(
                "core.inference.diffusion_transformer_quant.native_quant_scheme",
                return_value = "int8",
            )
        )
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNone(
            self._need(
                text_encoder_quant = "int8",
                transformer_quant = "int8",
                memory_mode = "low_vram",
            )
        )

    def test_a_flux3_root_int8_is_not_priced_when_the_cached_probe_failed(self):
        # An automatic pick whose only rung already failed its smoke probe declines
        # the seed, so root bytes must not price the dense denoiser load.
        patches = self._flux3_root_only_int8()
        patches.append(
            patch(
                "core.inference.diffusion_transformer_quant._probed_unusable",
                return_value = True,
            )
        )
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNone(self._need(text_encoder_quant = "int8"))

    def test_an_explicit_flux3_root_int8_is_not_priced_when_the_cached_probe_failed(self):
        patches = self._flux3_root_only_int8()
        patches.append(
            patch(
                "core.inference.diffusion_transformer_quant.explicit_scheme_cached_ok",
                return_value = False,
            )
        )
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "int8"))

    def test_an_explicit_probe_is_read_on_the_selected_gpu(self):
        # The cached smoke verdict is keyed by the current CUDA device, so a pick priced
        # for GPU 1 must be read inside GPU 1's scope, not the worker's current device.
        patches = self._flux3_root_only_int8()
        seen = []
        from contextlib import contextmanager

        @contextmanager
        def scope(ordinal):
            seen.append(ordinal)
            yield

        def cached_ok(
            target,
            scheme,
            family = None,
        ):
            return bool(seen) and seen[-1] == 1

        patches.append(patch("core.inference.diffusion_device.diffusion_device_scope", scope))
        patches.append(
            patch(
                "core.inference.diffusion_transformer_quant.explicit_scheme_cached_ok",
                side_effect = cached_ok,
            )
        )
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        request = _image_request(
            self.root,
            None,
            model_kind = "pipeline",
            text_encoder_quant = "int8",
            transformer_quant = "int8",
        )
        with _parent_ids((0, 1)):
            need = gr.media_load_need_mib(arb.DIFFUSION, request, 1)
        self.assertIsNotNone(need)
        self.assertIn(1, seen)

    def test_an_auto_root_int8_is_not_priced_when_bf16_is_kept(self):
        # AUTO keeps bf16 on an SM100-class target when the full-card plan fits and the
        # released shards are cached to assemble, so the loader reads the dense denoiser
        # there; the root checkpoint must not price it.
        patches = self._flux3_root_only_int8()
        patches.append(
            patch(
                "core.inference.diffusion._auto_keeps_bf16_reason",
                return_value = "bf16 fits",
            )
        )
        patches.append(
            patch(
                "core.inference.diffusion.DiffusionBackend._released_transformer_cached",
                return_value = True,
            )
        )
        patches.append(
            patch(
                "core.inference.diffusion_memory.snapshot_device_memory",
                return_value = SimpleNamespace(total_mib = 200000),
            )
        )
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNone(self._need(text_encoder_quant = "int8"))

    def test_an_auto_root_int8_is_priced_when_no_released_shards_are_cached(self):
        # Offline without the released bf16 shards, bf16 cannot assemble and the loader
        # still seeds the cached INT8 checkpoint, so the root file prices the load.
        patches = self._flux3_root_only_int8()
        patches.append(
            patch(
                "core.inference.diffusion._auto_keeps_bf16_reason",
                return_value = "bf16 fits",
            )
        )
        patches.append(
            patch(
                "core.inference.diffusion_memory.snapshot_device_memory",
                return_value = SimpleNamespace(total_mib = 200000),
            )
        )
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNotNone(self._need(text_encoder_quant = "int8"))

    def test_a_root_encoder_file_beside_the_base_is_not_the_hosted_artifact(self):
        # An explicit pick resolves the hosted FP8 repo's encoder, read from that repo's
        # cache or a mirror; a same-named file in a local base folder is not that artifact.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        kind = "repo",
                        location = "unsloth/flux-3-image-klein-FP8",
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch("core.inference.gpu_residency._cached_pick", return_value = None),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8"))

    def test_an_auto_root_fp8_is_priced_when_the_int8_probe_failed(self):
        # AUTO walks past a failed INT8 smoke rung to FP8, so the FP8 seed prices the
        # load instead of the whole cache reading as unpriced.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        _sparse(root / "flux-3-image-klein-transformer-FP8.safetensors", 5000)
        fam.prequant_repos = (("int8", str(root)), ("fp8", str(root)))
        sources = {
            "int8": SimpleNamespace(
                kind = "repo",
                location = str(root),
                candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
            ),
            "fp8": SimpleNamespace(
                kind = "repo",
                location = str(root),
                candidate_filenames = ("flux-3-image-klein-transformer-FP8.safetensors",),
            ),
        }
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = True,
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = True),
            patch(
                "core.inference.diffusion_transformer_quant._probed_unusable",
                side_effect = lambda scheme, key: scheme == "int8",
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                side_effect = lambda fam_, scheme_, base_repo = None: sources[scheme_],
            ),
        ):
            need = self._need(text_encoder_quant = "int8")
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 5000 + 100 + 4000)
        self.assertLess(need.weights_mib, 6000 + 100 + 4000)

    def test_an_auto_root_fp8_is_not_priced_on_ampere_after_a_failed_int8_probe(self):
        # The auto ladder offers only INT8 on Ampere, so a failed INT8 probe leaves
        # no scheme to seed from and the loader needs the dense weights instead.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        _sparse(root / "flux-3-image-klein-transformer-FP8.safetensors", 5000)
        fam.prequant_repos = (("int8", str(root)), ("fp8", str(root)))
        sources = {
            "int8": SimpleNamespace(
                kind = "repo",
                location = str(root),
                candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
            ),
            "fp8": SimpleNamespace(
                kind = "repo",
                location = str(root),
                candidate_filenames = ("flux-3-image-klein-transformer-FP8.safetensors",),
            ),
        }
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda", ordinal = 0),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = True,
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = True),
            patch(
                "core.inference.diffusion_transformer_quant._capability",
                return_value = (8, 6),
            ),
            patch(
                "core.inference.diffusion_transformer_quant._probed_unusable",
                side_effect = lambda scheme, key: scheme == "int8",
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                side_effect = lambda fam_, scheme_, base_repo = None: sources[scheme_],
            ),
        ):
            need = self._need(text_encoder_quant = "int8")
        self.assertIsNone(need)

    def test_an_auto_pick_opening_with_fp8_is_not_priced_from_int8_roots(self):
        # A ladder that opens with FP8 selects FP8 first, so cached INT8 roots
        # alone cannot seed the load and it stays unpriced.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)), ("fp8", str(root)))
        sources = {
            "int8": SimpleNamespace(
                kind = "repo",
                location = str(root),
                candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
            ),
            "fp8": SimpleNamespace(
                kind = "repo",
                location = str(root),
                candidate_filenames = ("flux-3-image-klein-transformer-FP8.safetensors",),
            ),
        }
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda", ordinal = 0),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = True,
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = True),
            patch(
                "core.inference.diffusion_transformer_quant._capability",
                return_value = (10, 3),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                side_effect = lambda fam_, scheme_, base_repo = None: sources[scheme_],
            ),
        ):
            need = self._need(text_encoder_quant = "int8")
        self.assertIsNone(need)

    def test_an_auto_encoder_pick_ignores_partial_dense_shards(self):
        # The dense fallback loads only from a complete snapshot; one shard of a
        # two-shard index beside the root checkpoint must not widen its budget.
        import json

        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "text_encoder" / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    }
                }
            )
        )
        _sparse(root / "text_encoder" / "model-00001-of-00002.safetensors", 8000)
        fam.te_quant_auto = "int8"
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
        ):
            need = self._need()
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 6000 + 100 + 4000)
        self.assertLess(need.weights_mib, 6000 + 100 + 8000, need.weights_mib)

    def test_a_root_checkpoint_the_loader_header_refuses_is_unpriced(self):
        # A cached checkpoint baked under a finer linear filter than the runtime one
        # seeds nothing at load, so its bytes must not price the load here either.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / "flux-3-image-klein-transformer-INT8.safetensors", 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = ("flux-3-image-klein-transformer-INT8.safetensors",),
        )
        asked = {}

        def refuse(*args, **kwargs):
            asked.update(kwargs)
            return "baked below the runtime min_features"

        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = True,
            ),
            patch("core.inference.diffusion_speed.compile_eligible", return_value = True),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
            patch(
                "core.inference.diffusion_prequant.hosted_prequant_refusal",
                side_effect = refuse,
            ),
        ):
            need = self._need(text_encoder_quant = "int8", transformer_quant = "int8")
        self.assertIsNone(need)
        self.assertTrue(asked.get("local_files_only"))
        self.assertEqual(asked.get("min_features"), 512)

    def _rocm_root_int8(self, filename):
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "transformer" / "diffusion_pytorch_model.safetensors").unlink()
        _sparse(root / filename, 6000)
        fam.prequant_repos = (("int8", str(root)),)
        source = SimpleNamespace(
            kind = "repo",
            location = str(root),
            candidate_filenames = (filename,),
        )
        return (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = SimpleNamespace(device = "cuda"),
            ),
            patch(
                "core.inference.diffusion_transformer_quant.dense_transformer_supported",
                return_value = False,
            ),
            patch(
                "core.inference.diffusion._rocm_hosted_int8_route_reason",
                return_value = "hosted convrot",
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
            patch(
                "core.inference.diffusion_prequant.resolve_prequant_source",
                return_value = source,
            ),
        )

    def test_an_explicit_rocm_root_int8_is_not_priced_for_a_plain_checkpoint(self):
        # The ROCm hosted route reads only the ConvRot checkpoint, so a plain int8 file
        # in the same cache must not stand in for the denoiser.
        patches = self._rocm_root_int8("flux-3-image-klein-transformer-INT8.safetensors")
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "int8"))

    def test_an_explicit_rocm_root_int8_is_priced_for_a_convrot_checkpoint(self):
        patches = self._rocm_root_int8("flux-3-image-klein-transformer-INT8-ConvRot.safetensors")
        for patcher in patches:
            patcher.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        self.assertIsNotNone(self._need(text_encoder_quant = "int8", transformer_quant = "int8"))

    def test_a_standard_pipeline_root_encoder_without_its_config_is_unpriced(self):
        # A cached root encoder substitutes the weights, not the config the loader
        # still reads from text_encoder/: without it the cache cannot assemble.
        (self.root / "scheduler").mkdir()
        (self.root / "scheduler" / "scheduler_config.json").write_text("{}")
        (self.root / "tokenizer").mkdir()
        (self.root / "tokenizer" / "tokenizer_config.json").write_text("{}")
        (self.root / "tokenizer" / "tokenizer.json").write_text("{}")
        (self.root / "transformer").mkdir()
        (self.root / "transformer" / "config.json").write_text("{}")
        _sparse(self.root / "transformer" / "diffusion_pytorch_model.safetensors", 6000)
        (self.root / "text_encoder").mkdir()
        _sparse(self.root / "text_encoder" / "model.safetensors", 8000)
        _sparse(self.root / "z-text_encoder-INT8.safetensors", 4000)
        fam = SimpleNamespace(name = "z-image", prequant_repos = ())
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "z-text_encoder-INT8.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8", transformer_quant = "auto"))

    def test_a_flux3_fp8_only_root_cache_does_not_price_an_int8_source(self):
        # An automatic int8 pick resolves to the int8 file alone (the fp8 fallbacks are dropped), so a
        # cache holding only the fp8 root checkpoint is not the encoder this request loads.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        root = Path(self._tmp.name) / "flux-3-image-klein-FP8"
        (root / "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors").rename(
            root / "flux-3-image-klein-text_encoder-FP8.safetensors"
        )
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                return_value = {
                    "text_encoder": SimpleNamespace(
                        filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                        fallback_filenames = (),
                    )
                },
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8"))

    def test_a_flux3_root_text_encoder_does_not_price_when_the_target_cannot_load_it(self):
        fam = self._flux3_snapshot(text_encoder_weights = False)
        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base", return_value = {}
            ),
        ):
            self.assertIsNone(self._need(text_encoder_quant = "int8"))

    def test_a_flux3_root_text_encoder_does_not_price_a_dense_request(self):
        fam = self._flux3_snapshot(text_encoder_weights = False)
        with patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam):
            self.assertIsNone(self._need(text_encoder_quant = "none"))

    def test_root_encoder_resolution_stays_cache_only_while_pricing(self):
        # Admission pricing reads only what is cached; resolving root encoder sources inside
        # its scope must not confirm a pending hosted file against the Hub.
        fam = self._flux3_snapshot(text_encoder_weights = False)
        seen = []

        def resolve(
            fam_arg,
            base,
            te_quant_mode = None,
            target = None,
        ):
            from core.inference.diffusion_prequant import _LOCAL_FILES_ONLY
            seen.append(bool(_LOCAL_FILES_ONLY.get()))
            return {
                "text_encoder": SimpleNamespace(
                    filename = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors",
                    fallback_filenames = (),
                )
            }

        with (
            patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam),
            patch(
                "core.inference.diffusion_device.resolve_diffusion_device_target",
                return_value = object(),
            ),
            patch(
                "core.inference.diffusion_te_prequant.te_prequant_sources_for_base",
                side_effect = resolve,
            ),
        ):
            self._need(text_encoder_quant = "int8")
        self.assertTrue(seen)
        self.assertTrue(all(seen), seen)

    def test_a_flux3_folder_text_encoder_is_still_priced_from_its_folder(self):
        fam = self._flux3_snapshot(text_encoder_weights = True)
        with patch("core.inference.diffusion_families.detect_family_for_pick", return_value = fam):
            need = self._need()
        self.assertIsNotNone(need)
        self.assertGreaterEqual(need.weights_mib, 6000 + 100 + 8000)


class TestFailedLoadPrice(_ArbiterResetMixin, unittest.TestCase):
    def test_a_price_counts_only_while_its_model_is_loaded_or_loading(self):
        self._engine_patch.stop()
        self._resident(arb.VIDEO, {0}, _need({0: 5000}))
        for state, loading, counted in (
            (None, (), False),
            ("s", (), True),
            (None, ("org/v",), True),
        ):
            engine = SimpleNamespace(_state = state, loading_repo_ids = lambda loading = loading: loading)
            with patch.object(gr, "_media_engine", return_value = engine):
                self.assertEqual(gr.media_held_mib(), {0: 5000} if counted else {})
        with patch.object(gr, "_media_engine", return_value = None):
            self.assertEqual(gr.media_held_mib(), {0: 5000})


class TestMediaHeldMib(_ArbiterResetMixin, unittest.TestCase):
    def test_nothing_resident_is_empty(self):
        self.assertEqual(gr.media_held_mib(), {})
        arb._media_needs[arb.VIDEO] = _need({0: 5000})  # a record with no resident
        self.assertEqual(gr.media_held_mib(), {})

    def test_weights_plus_headroom_summed_per_gpu(self):
        self._resident(arb.CHAT, {0, 1})
        self._resident(arb.VIDEO, {0}, _need({0: 5000}))
        self._resident(arb.DIFFUSION, {0, 1}, _need({0: 7000, 1: 1000}, kind = "image"))
        self.assertEqual(gr.media_held_mib(), {0: 12000, 1: 1000})

    def test_non_resident_record_is_ignored(self):
        self._resident(arb.DIFFUSION, {0}, _need({0: 7000}, kind = "image"))
        arb._media_needs[arb.VIDEO] = _need({0: 5000})
        self.assertEqual(gr.media_held_mib(), {0: 7000})

    def test_corrupt_record_never_raises(self):
        self._resident(arb.VIDEO, {0})
        arb._media_needs[arb.VIDEO] = {0: "lots"}
        self.assertEqual(gr.media_held_mib(), {})


class TestFreeForOrder(_ArbiterResetMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.log, self.evicted = [], []
        self.loading, self.generating, self.foreign, self.fits = (
            set(),
            set(),
            {},
            MagicMock(return_value = (False, {})),
        )
        recorder = lambda name: (lambda: self.log.append(name))
        self.dropped = list
        self.monitor = MagicMock()
        self._patches = [
            patch.dict(
                arb._EVICTORS,
                {
                    arb.CHAT: recorder("chat"),
                    arb.DIFFUSION: recorder("image"),
                    arb.VIDEO: recorder("video"),
                },
            ),
            patch.object(
                arb,
                "resident_slots",
                side_effect = lambda n: [
                    {"kind": gr._MEDIA_KIND.get(n, "chat"), "model": f"{n}-model"}
                ],
            ),
            patch.object(
                gr, "_media_busy", side_effect = lambda n: (n in self.loading, n in self.generating)
            ),
            patch.object(gr, "chat_load_in_flight", side_effect = lambda: arb.CHAT in self.loading),
            patch.object(gr, "foreign_on", side_effect = lambda n, a: self.foreign.get(n, 0)),
            patch.object(gr, "can_load_alongside", self.fits),
            patch.object(
                gr, "_kept_slot_report", return_value = {"kind": "chat", "model": "kept-model"}
            ),
            patch(
                "core.inference.video_minimax_h3.release_h3_native_servers",
                side_effect = lambda reason: self.log.append("h3") or 1,
            ),
            patch(
                "core.inference.model_slots.eviction_victims",
                side_effect = lambda *a: self.log.append("kept") or ["slot"],
            ),
            patch(
                "core.inference.model_slots.evict_these",
                side_effect = lambda v: self.log.append("evict_these") or self.dropped(v),
            ),
            patch("core.inference.api_monitor.api_monitor", self.monitor),
            patch("utils.account_context.current_account_id", return_value = "me"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        super().tearDown()

    def _free(
        self,
        owner = arb.DIFFUSION,
        gpus = (0,),
    ):
        return gr.free_for(
            owner, gpus, "test", self.evicted, need_mib = _need({0: 1000}, kind = "image")
        )

    def test_an_h3_server_beside_video_on_another_gpu_stays(self):
        self._resident(arb.VIDEO, {1})
        self._resident(arb.CHAT, {0})
        self._free()
        self.assertNotIn("h3", self.log)

    def test_a_kept_slot_a_request_reached_is_not_reported(self):
        self._resident(arb.CHAT, {0})
        self.dropped = lambda victims: []
        self._free()
        self.assertNotIn({"kind": "chat", "model": "kept-model"}, self.evicted)

    def test_idle_media_before_kept_then_active_chat(self):
        self._resident(arb.VIDEO, {0})
        self._resident(arb.CHAT, {0})
        freed = self._free()
        self.assertEqual(self.log, ["h3", "video", "kept", "evict_these", "chat"])
        self.assertEqual(freed, ["video-server", "video-model", "kept-model", "chat-model"])
        self.assertEqual(arb._view(), {})
        self.assertEqual(
            self.evicted,
            [
                {"kind": "video", "model": "video-model"},
                {"kind": "chat", "model": "kept-model"},
                {"kind": "chat", "model": "chat-model"},
            ],
        )
        self.monitor.record_lifecycle.assert_any_call(
            event = "unload", model = "video-model", reason = "evicted"
        )
        self.assertEqual(self.monitor.record_lifecycle.call_count, 3)

    def test_loading_resident_goes_first(self):
        self._resident(arb.VIDEO, {0})
        self._resident(arb.CHAT, {0})
        self.loading = {arb.VIDEO, arb.CHAT}
        self._free()
        self.assertEqual(self.log[:3], ["video", "chat", "h3"])
        self.assertNotIn("kept", self.log)  # CHAT is gone, so no kept slots overlap

    def test_stops_once_it_fits(self):
        self._resident(arb.VIDEO, {0})
        self._resident(arb.CHAT, {0})
        self.fits.side_effect = [(False, {}), (True, {})]
        self.assertEqual(self._free(), ["video-server", "video-model"])
        self.assertEqual(self.log, ["h3", "video"])
        self.assertIn(arb.CHAT, arb._view())

    def test_disjoint_gpus_and_busy_media_are_untouched(self):
        self._resident(arb.VIDEO, {1})
        self._resident(arb.CHAT, {0})
        self._free()
        self.assertNotIn("video", self.log)
        self._resident(arb.VIDEO, {0})
        self.generating = {arb.VIDEO}
        self.log.clear()
        self._resident(arb.CHAT, {0})
        self._free()
        self.assertEqual(self.log, ["h3", "kept", "evict_these", "chat"])
        self.assertIn(arb.VIDEO, arb._view())

    def test_foreign_generation_blocks_the_eviction(self):
        self._resident(arb.CHAT, {0})
        self.foreign = {arb.CHAT: 2}
        with self.assertRaises(arb.GpuBusyForAnotherAccountError) as ctx:
            self._free()
        self.assertEqual((ctx.exception.owner, ctx.exception.active), (arb.CHAT, 2))
        self.assertNotIn("chat", self.log)
        self.assertIn(arb.CHAT, arb._view())


class TestOtherPlannedIncludesMedia(_ArbiterResetMixin, unittest.TestCase):
    def test_media_held_is_added_for_a_registered_backend(self):
        from core.inference import llama_cpp
        from core.inference.llama_cpp import LlamaCppBackend

        mine, other, stray = (LlamaCppBackend(manages_processes = False) for _ in range(3))
        other._process = object()
        other._planned_vram_mib = {0: 4000}
        self._resident(arb.DIFFUSION, {0, 1}, _need({0: 7000, 1: 500}, kind = "image"))
        for backend in (mine, other):
            llama_cpp.register_serving_backend(backend)
        try:
            self.assertEqual(mine._other_planned_vram_mib(), {0: 11000, 1: 500})
            self.assertEqual(stray._other_planned_vram_mib(), {})
        finally:
            for backend in (mine, other):
                llama_cpp.unregister_serving_backend(backend)


class TestChatLoadingRefusal(unittest.TestCase):
    def test_api_shape(self):
        exc = gr.chat_loading_http_exception("/api/inference/images/load")
        self.assertEqual(exc.status_code, 409)
        self.assertEqual(exc.headers, {"Retry-After": "15"})
        self.assertEqual(set(exc.detail), {"error", "message", "retry_after"})
        self.assertEqual((exc.detail["error"], exc.detail["retry_after"]), ("gpu_busy", 15))
        self.assertEqual(gr.ChatLoadInFlightRefusal().as_http_exception().detail, exc.detail)

    def test_openai_shape(self):
        for exc in (
            gr.chat_loading_http_exception("/v1/images/generations"),
            gr.chat_loading_http_exception("/api/x", openai_errors = True),
        ):
            self.assertEqual(exc.headers, {"Retry-After": "15"})
            self.assertEqual(exc.detail["error"]["code"], "gpu_busy")
            message = exc.detail["error"]["message"]
            self.assertNotIn("is set to Always", message)
            self.assertNotIn("is set to keep loaded", message)


class TestKeptSlotReport(unittest.TestCase):
    """An evicted kept slot reports the public id the status code shows, never a host path."""

    def test_loaded_gguf_slot_reports_public_id(self):
        llama = SimpleNamespace(
            is_loaded = True,
            model_identifier = "/srv/models/Qwen3-4B-Q4_K_M.gguf",
            _openai_advertised_id = None,
        )
        orchestrator = SimpleNamespace(active_model_name = None)
        slot = SimpleNamespace(
            llama = llama,
            orchestrator = orchestrator,
            account = "me",
            request = SimpleNamespace(model_path = "/srv/models/Qwen3-4B-Q4_K_M.gguf"),
        )
        report = gr._kept_slot_report(slot)
        self.assertEqual(report["model"], "Qwen3-4B-Q4_K_M")
        self.assertEqual(report["kind"], "chat")
        self.assertEqual(report["account"], "me")

    def test_fallback_never_reports_a_path(self):
        slot = SimpleNamespace(
            llama = None,
            orchestrator = None,
            account = None,
            request = SimpleNamespace(model_path = "/srv/models/Qwen3-4B-Q4_K_M.gguf"),
        )
        with patch("routes.inference._kept_slot_reports", side_effect = RuntimeError("x")):
            report = gr._kept_slot_report(slot)
        self.assertEqual(report["model"], "Qwen3-4B-Q4_K_M")


if __name__ == "__main__":
    unittest.main()


def test_single_file_image_need_reads_fp8_from_the_header(tmp_path, monkeypatch):
    """Residency reads fp8 from the header, not the name: bf16 named 'fp8' does not widen."""
    import types

    import torch
    from safetensors.torch import save_file

    import core.inference.diffusion as dmod
    import core.inference.diffusion_engine_router as router
    import core.inference.diffusion_families as dfam
    import core.inference.gpu_residency as gr
    from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS

    fam = types.SimpleNamespace(name = "krea-2", single_file_is_pipeline = False)
    monkeypatch.setattr(dfam, "detect_family_for_pick", lambda *a, **k: fam)
    monkeypatch.setattr(dfam, "resolve_base_repo", lambda f, b: b)
    monkeypatch.setattr(dfam, "prefer_ungated_mirror", lambda r: r)
    monkeypatch.setattr(router, "predict_engine", lambda *a, **k: ENGINE_DIFFUSERS)
    monkeypatch.setattr(dmod, "_image_variant_hint", lambda *a, **k: None)
    monkeypatch.setattr(
        dmod.DiffusionBackend, "_companion_cache_bytes", staticmethod(lambda *a, **k: 1 << 20)
    )

    def need(path):
        monkeypatch.setattr(gr, "_cached_pick", lambda repo, name: str(path))
        request = types.SimpleNamespace(
            model_path = "org/krea",
            gguf_filename = path.name,
            text_encoder_file = None,
            vae_file = None,
            model_kind = "single_file",
            family_override = None,
            base_repo = "org/base",
        )
        return gr._image_need(request, 0)[0]

    plain = tmp_path / "krea2.safetensors"
    save_file({"blocks.0.weight": torch.zeros(2048, 2048, dtype = torch.float8_e4m3fn)}, str(plain))
    dense = tmp_path / "krea2_fp8.safetensors"
    save_file({"blocks.0.weight": torch.zeros(1024, 2048, dtype = torch.bfloat16)}, str(dense))
    # Both files are 4 MiB on disk: only the one that stores fp8 widens on load.
    assert need(plain) > need(dense)


def test_an_mlx_routed_image_load_is_priced_from_its_quantization_plan(monkeypatch):
    import types

    import core.inference.diffusion_engine_router as router
    import core.inference.diffusion_families as dfam
    import core.inference.gpu_residency as gr
    import core.inference.mlx_diffusion_backend as mdb
    from core.inference.sd_cpp_engine import ENGINE_MLX

    picks = []
    monkeypatch.setattr(
        dfam, "detect_family_for_pick", lambda *a, **k: types.SimpleNamespace(name = "z")
    )
    monkeypatch.setattr(dfam, "resolve_base_repo", lambda f, b: b)
    monkeypatch.setattr(
        router, "predict_engine", lambda *a, **k: picks.append(k["engine"]) or ENGINE_MLX
    )
    monkeypatch.setattr(gr, "_cached_pick", lambda repo, name: "/m.gguf")
    fetched = []
    monkeypatch.setattr(
        mdb, "fetch_base_snapshot", lambda base, *a, **k: fetched.append(base) or "/base"
    )
    monkeypatch.setattr(
        mdb,
        "resolve_variant_base",
        lambda repo, f, tok, name, *, fallback, local_files_only: "org/variant",
    )
    monkeypatch.setattr(
        mdb, "get_mlx_diffusion_backend", lambda: types.SimpleNamespace(_rt = lambda: None)
    )
    monkeypatch.setattr(mdb, "decode_headroom_bytes", lambda rt: 3 * MIB + 1)
    plan = types.SimpleNamespace(source = "plan", planned_bytes = 4099 * MIB + 1)
    monkeypatch.setattr(mdb, "plan_for_load", lambda *a, **k: plan)
    request = types.SimpleNamespace(
        model_path = "org/z",
        gguf_filename = "z.gguf",
        text_encoder_file = None,
        vae_file = None,
        model_kind = "gguf",
        family_override = None,
        base_repo = "org/base",
        engine = "auto",
    )
    assert gr._image_need(request, 0) == (4096, 4)
    assert picks == ["auto"] and fetched == ["org/base"]
    request.base_repo = None
    assert gr._image_need(request, 0) == (4096, 4) and fetched[-1] == "org/variant"
    plan.source = "ram_rule"
    assert gr._image_need(request, 0) is None
