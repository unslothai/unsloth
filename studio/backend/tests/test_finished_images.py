# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.diffusion as diffusion_module  # noqa: E402
import core.inference.image_gallery as gallery_module  # noqa: E402
from core.inference import finished_images as fi  # noqa: E402
from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG  # noqa: E402
from core.inference.sd_cpp_engine import SdCppCancelled  # noqa: E402
from test_diffusion_backend import (  # noqa: E402,F401  (fixture)
    _CountingPipe,
    _load_zimage_backend,
    fake_runtime,
)
from test_diffusion_routes import _post_load, client  # noqa: E402,F401  (fixture)
from test_mlx_diffusion_backend import _load, env  # noqa: E402,F401  (fixture)
from test_sd_cpp_backend import _run_server_load  # noqa: E402

GENERATE = "/api/inference/images/generate"
PROGRESS = "/api/inference/images/generate-progress"
GALLERY = "/api/inference/images/gallery"


class _Run:
    def __init__(
        self,
        client,
        monkeypatch,
        count = 4,
    ):
        self.client = client
        self.count = count
        self.step = threading.Semaphore(0)
        self.stopped = False
        self.response = None
        backend = diffusion_module.get_diffusion_backend()
        monkeypatch.setattr(backend, "generate", self._generate)
        _post_load(
            client,
            model_path = "unsloth/Z-Image-Turbo-GGUF",
            gguf_filename = "z-image-turbo-Q4_K_S.gguf",
            base_repo = "unsloth/Z-Image-base",
        )
        self.saves = []
        save = gallery_module.save

        def _save(image, meta):
            self.saves.append(meta["batch_index"])
            return save(image, meta)

        monkeypatch.setattr(gallery_module, "save", _save)

    def _generate(
        self,
        *,
        seed = None,
        batch_size = 1,
        **_kwargs,
    ):
        images: list = []

        def result():
            return {
                "images": list(images),
                "seed": seed,
                "seeds": [seed + i for i in range(len(images))],
                "repo_id": "x/z-image",
                "workflow": "txt2img",
            }

        for index in range(batch_size):
            assert self.step.acquire(timeout = 20)
            if self.stopped:
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            images.append(object())
            if index + 1 < batch_size:
                fi.current().offer(images, result)
        return result()

    def start(self):
        def post():
            body = {"prompt": "a sloth", "seed": 7, "batch_size": self.count}
            self.response = self.client.post(GENERATE, json = body)

        self.thread = threading.Thread(target = post, daemon = True)
        self.thread.start()
        return self

    def finish_image(self):
        self.step.release()

    def finished(self, count):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            ids = self.client.get(PROGRESS).json()["finished"]
            if len(ids) >= count:
                return ids
            time.sleep(0.01)
        raise AssertionError(f"never saw {count} finished images")

    def gallery(self):
        return {image["id"]: image for image in self.client.get(GALLERY).json()["images"]}

    def join(self):
        self.thread.join(20)
        assert self.response is not None
        return self.response


def test_each_image_is_in_the_gallery_while_the_rest_still_render(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch).start()
    for count in (1, 2, 3):
        run.finish_image()
        ids = run.finished(count)
        shown = run.gallery()
        assert len(ids) == count and set(ids) == set(shown)
        assert run.response is None
        assert [shown[i]["batch_index"] for i in ids] == list(range(count))
        assert [shown[i]["seed"] for i in ids] == [7 + k for k in range(count)]
    run.finish_image()
    response = run.join()

    images = response.json()["images"]
    assert response.status_code == 200
    assert [image["seed"] for image in images] == [7, 8, 9, 10]
    assert [image["id"] for image in images][:3] == ids
    assert run.saves == [0, 1, 2, 3]
    assert len(run.gallery()) == 4
    assert {(image["batch_seed"], image["batch_size"]) for image in images} == {(7, 4)}
    assert len({image["created_at"] for image in images}) == 1
    assert client.get(PROGRESS).json()["finished"] == []


def test_a_stop_keeps_the_images_that_were_done(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch).start()
    run.finish_image()
    run.finish_image()
    run.finished(2)
    run.stopped = True
    run.finish_image()
    assert run.join().status_code == 409
    assert sorted(image["seed"] for image in run.gallery().values()) == [7, 8]
    assert client.get(PROGRESS).json()["finished"] == []


def test_progress_stays_active_while_an_early_save_is_still_writing(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch, count = 2)
    save, writing, release = gallery_module.save, threading.Event(), threading.Event()

    def _slow_first(image, meta):
        if meta["batch_index"] == 0:
            writing.set()
            assert release.wait(20)
        return save(image, meta)

    monkeypatch.setattr(gallery_module, "save", _slow_first)
    run.start()
    run.finish_image()
    assert writing.wait(20)
    run.finish_image()
    # The fake engine reports idle, so only the route's own marker can say active.
    deadline = time.monotonic() + 5
    active = False
    while not active and time.monotonic() < deadline:
        active = client.get(PROGRESS).json()["active"]
        time.sleep(0.01)
    release.set()
    assert run.join().status_code == 200
    assert active
    assert client.get(PROGRESS).json()["active"] is False


def test_an_early_save_that_fails_is_saved_with_the_last_image(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch, count = 3)
    save, failed = gallery_module.save, []

    def _full_disk_once(image, meta):
        if not failed:
            failed.append(True)
            raise OSError("no space left on device")
        return save(image, meta)

    monkeypatch.setattr(gallery_module, "save", _full_disk_once)
    run.start()
    for _ in range(3):
        run.finish_image()
    response = run.join()
    assert response.status_code == 200
    assert [image["seed"] for image in response.json()["images"]] == [7, 8, 9]
    assert sorted(run.saves) == [0, 1, 2]


def _fail_first_save(monkeypatch):
    save, failed = gallery_module.save, []

    def _full_disk_once(image, meta):
        if not failed:
            failed.append(True)
            raise OSError("no space left on device")
        return save(image, meta)

    monkeypatch.setattr(gallery_module, "save", _full_disk_once)
    return failed


@pytest.mark.parametrize("done", [1, 2])
def test_a_stop_keeps_an_image_whose_first_save_failed(done, client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch, count = 4)
    failed = _fail_first_save(monkeypatch)
    run.start()
    run.finish_image()
    deadline = time.monotonic() + 20
    while not failed and time.monotonic() < deadline:
        time.sleep(0.01)
    if done == 2:
        run.finish_image()
        run.finished(2)
    run.stopped = True
    run.finish_image()
    assert run.join().status_code == 409
    assert sorted(image["seed"] for image in run.gallery().values()) == [7, 8][:done]


def test_a_repeated_save_keeps_the_order_of_the_batch():
    saved, failed = [], []

    def save(_result, indices, _seconds):
        for index in indices:
            if index == 0 and not failed:
                failed.append(True)
                raise OSError("no space left on device")
            saved.append(index)
            yield {"id": str(index)}

    finished = fi.FinishedImages(save, None)
    finished.offer(["a"], lambda: {})
    finished.offer(["a", "b"], lambda: {})
    finished.wait()
    assert saved == [0, 1] and sorted(finished.records) == [0, 1]


def test_a_disk_that_stays_full_costs_two_tries_per_image_and_one_last_round():
    tries, full = [], [True]

    def save(_result, indices, _seconds):
        for index in indices:
            tries.append(index)
            if full[0]:
                raise OSError("no space left on device")
            yield {"id": str(index)}

    finished = fi.FinishedImages(save, None)
    for count in range(1, 9):
        finished.offer(["x"] * count, lambda: {})
    finished.wait()
    assert len(tries) == 1 + 2 * 7 + 8 and finished.records == {}
    full[0], tries[:] = False, []
    finished.wait()
    assert tries == list(range(8)) and sorted(finished.records) == tries


def test_an_image_deleted_during_the_run_stays_deleted(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch, count = 3).start()
    run.finish_image()
    first = run.finished(1)[0]
    assert client.delete(f"{GALLERY}/{first}").status_code == 200
    run.finish_image()
    run.finish_image()
    images = run.join().json()["images"]
    assert [image["seed"] for image in images] == [8, 9]
    assert run.saves == [0, 1, 2]
    assert {image["id"] for image in images} == set(run.gallery())


def test_a_pair_whose_second_save_fails_is_not_saved_twice(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch)
    save, failed = gallery_module.save, []

    def _second_fails_once(image, meta):
        if meta["batch_index"] == 1 and not failed:
            failed.append(True)
            raise OSError("no space left on device")
        return save(image, meta)

    def _in_pairs(
        *,
        seed = None,
        batch_size = 1,
        **_kwargs,
    ):
        def result(count):
            return {
                "images": [object() for _ in range(count)],
                "seed": seed,
                "seeds": [seed + i for i in range(count)],
                "repo_id": "x/flux.3-klein",
            }

        fi.current().offer([object(), object()], lambda: result(2))
        return result(batch_size)

    monkeypatch.setattr(gallery_module, "save", _second_fails_once)
    monkeypatch.setattr(diffusion_module.get_diffusion_backend(), "generate", _in_pairs)
    images = client.post(GENERATE, json = {"prompt": "p", "seed": 7, "batch_size": 4}).json()[
        "images"
    ]
    assert [image["seed"] for image in images] == [7, 8, 9, 10]
    assert sorted(run.saves) == [0, 1, 2, 3]
    assert len(run.gallery()) == 4


def test_a_slow_save_does_not_hold_up_another_request():
    release = threading.Event()

    def slow(_result, indices, _seconds):
        release.wait(20)
        return [{"id": "slow"} for _ in indices]

    alice = fi.FinishedImages(slow, "alice")
    bob = fi.FinishedImages(lambda r, idx, s: [{"id": "bob"} for _ in idx], "bob")
    alice.offer(["a"], lambda: {})
    bob.offer(["b"], lambda: {})
    waiter = threading.Thread(target = bob.wait, daemon = True)
    waiter.start()
    waiter.join(5)
    done = not waiter.is_alive()
    release.set()
    alice.wait()
    assert done and bob.records == {0: {"id": "bob"}}


def test_one_image_and_a_real_batch_are_saved_once_at_the_end(client, monkeypatch):  # noqa: F811
    run = _Run(client, monkeypatch, count = 1).start()
    run.finish_image()
    assert len(run.join().json()["images"]) == 1

    def _together(
        *,
        seed = None,
        batch_size = 1,
        **_kwargs,
    ):
        return {
            "images": [object() for _ in range(batch_size)],
            "seed": seed,
            "seeds": [seed + i for i in range(batch_size)],
            "repo_id": "x/z-image",
        }

    monkeypatch.setattr(diffusion_module.get_diffusion_backend(), "generate", _together)
    run.saves.clear()
    images = client.post(GENERATE, json = {"prompt": "p", "seed": 1, "batch_size": 4}).json()[
        "images"
    ]
    assert run.saves == [0, 1, 2, 3]
    assert {image["generation_count"] for image in images} == {4}


def test_an_account_sees_only_its_own_finished_images():
    alice, bob = (
        fi.FinishedImages(lambda r, idx, s, n = name: [{"id": f"{n}{i}"} for i in idx], name)
        for name in ("alice", "bob")
    )
    with fi.collecting(alice), fi.collecting(bob):
        alice.offer(["a"], lambda: {})
        bob.offer(["b", "b"], lambda: {})
        alice.wait()
        bob.wait()
        assert fi.running_ids("alice") == ["alice0"]
        assert fi.running_ids("bob") == ["bob0", "bob1"]
        assert fi.running_ids("carol") == []
    assert fi.running_ids("alice") == []
    assert fi.current() is None


def _collect(render):
    """Returns render's result, the (indices, seeds) offers and each offer's engine."""
    offers, engines = [], []

    def save(result, indices, _seconds):
        assert len(result["images"]) == len(result["seeds"]) == indices[-1] + 1
        offers.append((list(indices), result["seeds"]))
        engines.append(result.get("engine"))
        return [{"id": str(i)} for i in indices]

    finished = fi.FinishedImages(save, None)
    with fi.collecting(finished):
        result = render()
    finished.wait()
    return result, offers, engines


@pytest.mark.parametrize(
    "fits, offers",
    [
        (1, [([0], [1]), ([1], [1, 2]), ([2], [1, 2, 3])]),
        (2, [([0, 1], [1, 2])]),
        (4, []),
    ],
)
def test_the_engine_offers_what_is_done_while_more_is_left(
    fake_runtime,  # noqa: F811
    tmp_path,
    fits,
    offers,
):
    backend = _load_zimage_backend(tmp_path)
    object.__setattr__(backend._state, "pipe", _CountingPipe(max_images = fits))
    result, seen, engines = _collect(lambda: backend.generate(prompt = "p", seeds = [1, 2, 3, 4]))
    assert seen == offers
    # Not left to the active engine, which is MLX when this runs as its fallback.
    assert engines == ["diffusers"] * len(offers)
    assert result["seeds"] == [1, 2, 3, 4]


def test_a_stop_keeps_an_image_drawn_before_an_earlier_prompt(
    fake_runtime,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    backend = _load_zimage_backend(tmp_path)

    class _StopInTheSecondCall(_CountingPipe):
        calls = 0

        def __call__(self, **kwargs):
            type(self).calls += 1
            if self.calls == 2:
                backend.cancel_generate()
            return super().__call__(**kwargs)

    object.__setattr__(backend._state, "pipe", _StopInTheSecondCall(max_images = 2))

    def reordered(
        _family,
        jobs,
        _batch_size,
        *,
        row_order = None,
        **_kwargs,
    ):
        row_order.extend([0, 2, 1])
        return [[jobs[0], jobs[2]], [jobs[1]]]

    monkeypatch.setattr(diffusion_module, "_generation_chunks", reordered)
    for name in ("_flux3_rows_alone", "_flux3_rows_pairs"):
        monkeypatch.setattr(backend, name, lambda *_a: True)
    offers = []

    def save(result, indices, _seconds):
        offers.extend((index, result["seeds"][index]) for index in indices)
        return [{"id": str(index)} for index in indices]

    finished = fi.FinishedImages(save, None)
    with fi.collecting(finished), pytest.raises(RuntimeError, match = DIFFUSION_CANCELLED_MSG):
        backend.generate(prompt = "p", seeds = [41, 42, 43])
    finished.wait()
    assert offers == [(0, 41), (2, 43)]


def test_the_mlx_engine_offers_every_image_but_the_last(env):  # noqa: F811
    backend, _runtime, _calls = env
    _load(backend)
    result, seen, _engines = _collect(
        lambda: backend.generate(
            prompt = "a fox", width = 256, height = 256, steps = 1, seed = 7, batch_size = 3
        )
    )
    assert seen == [([0], [7]), ([1], [7, 8])]
    assert result["seeds"] == [7, 8, 9]


def _native_backend(monkeypatch):
    import core.inference.sd_cpp_backend as native

    backend, servers = native.SdCppDiffusionBackend(), []
    _run_server_load(monkeypatch, backend, servers)
    return backend, servers[0]


def _generate_native(backend, finished, **kwargs):
    with fi.collecting(finished):
        result = backend.generate(prompt = "a fox", width = 256, height = 256, steps = 4, seed = 7, **kwargs)
    return result


def _saver(saved):
    def save(result, indices, seconds):
        for index in indices:
            saved.append((index, result["seeds"][index], result["gguf_filename"]))
            yield {"id": f"image-{index}"}

    return save


def test_the_native_engine_hands_over_each_image_while_the_rest_still_render(monkeypatch):
    backend, server = _native_backend(monkeypatch)
    saved, saved_before = [], []
    finished = fi.FinishedImages(_saver(saved), None)
    render = server.img_gen

    def img_gen(payload, **kwargs):
        finished.wait()
        saved_before.append(len(saved))
        return render(payload, **kwargs)

    server.img_gen = img_gen
    result = _generate_native(backend, finished, batch_size = 4)
    finished.wait()
    assert saved_before == [0, 1, 2, 3]
    assert [seed for _, seed, _ in saved] == [7, 8, 9]  # the request itself saves the last one
    assert result["seeds"] == [7, 8, 9, 10] and len(result["images"]) == 4
    assert [(p["seed"], p["batch_count"]) for p in server.payloads] == [
        (7, 1),
        (8, 1),
        (9, 1),
        (10, 1),
    ]
    assert {name for _, _, name in saved} == {result["gguf_filename"]}


def test_the_native_engine_records_the_chosen_sampler_on_each_image_it_hands_over(monkeypatch):
    backend, server = _native_backend(monkeypatch)
    saved = []

    def save(result, indices, _seconds):
        saved.extend((result["sampler"], result["schedule_type"]) for _ in indices)
        return [{"id": f"image-{index}"} for index in indices]

    finished = fi.FinishedImages(save, None)
    result = _generate_native(
        backend, finished, batch_size = 3, sampler = "euler_a", schedule_type = "karras"
    )
    finished.wait()
    assert saved == [("euler_a", "karras")] * 2
    assert (result["sampler"], result["schedule_type"]) == ("euler_a", "karras")
    sampled = [p["sample_params"] for p in server.payloads]
    assert [(p["sample_method"], p["scheduler"]) for p in sampled] == [("euler_a", "karras")] * 3


def test_a_stop_on_the_native_engine_keeps_the_images_that_were_done(monkeypatch):
    backend, server = _native_backend(monkeypatch)
    saved = []
    finished = fi.FinishedImages(_saver(saved), None)
    render = server.img_gen

    def img_gen(payload, **kwargs):
        if len(server.payloads) == 2:  # Stop during the third image: the real client raises this
            backend.cancel_generate()
            raise SdCppCancelled("sd-server generation was cancelled.")
        return render(payload, **kwargs)

    server.img_gen = img_gen
    with pytest.raises(RuntimeError, match = DIFFUSION_CANCELLED_MSG):
        _generate_native(backend, finished, batch_size = 4)
    finished.wait()
    assert [seed for _, seed, _ in saved] == [7, 8]


def test_an_engine_that_dies_in_the_third_image_leaves_the_first_two(monkeypatch):
    backend, server = _native_backend(monkeypatch)
    saved = []
    finished = fi.FinishedImages(_saver(saved), None)
    render = server.img_gen

    def img_gen(payload, **kwargs):
        if len(server.payloads) == 2:
            raise RuntimeError("sd-server exited unexpectedly")
        return render(payload, **kwargs)

    server.img_gen = img_gen
    with pytest.raises(RuntimeError, match = "exited unexpectedly"):
        _generate_native(backend, finished, batch_size = 4)
    finished.wait()
    assert [seed for _, seed, _ in saved] == [7, 8]
    assert not backend.generate_progress()["active"]


def test_progress_runs_once_from_start_to_end_over_the_single_requests(monkeypatch):
    backend, server = _native_backend(monkeypatch)
    render, seen = server.img_gen, []

    def img_gen(payload, **kwargs):
        for step in range(1, 5):
            kwargs["on_step"](f"  |====>     | {step}/4 - 1.00s/it")
            progress = backend.generate_progress()
            seen.append((progress["step"], progress["total_steps"]))
        return render(payload, **kwargs)

    server.img_gen = img_gen
    _generate_native(backend, fi.FinishedImages(_saver([]), None), batch_size = 3)
    assert seen == [(step, 12) for step in range(1, 13)]


def test_an_edit_keeps_one_request_so_its_input_images_are_encoded_once(monkeypatch):
    import core.inference.sd_cpp_backend as native

    backend, server = _native_backend(monkeypatch)
    monkeypatch.setattr(native, "native_variant_reference_refusal", lambda _state: None)
    monkeypatch.setattr(backend, "_native_edit_ready", lambda _state: True)
    monkeypatch.setattr(
        native, "_native_condition_images", lambda *_a, **_k: (256, 256, [b"a picture"])
    )
    monkeypatch.setattr(
        "core.inference.diffusion_conditioning.check_conditioned_fields", lambda *_a, **_k: None
    )
    finished = fi.FinishedImages(_saver([]), None)
    _generate_native(backend, finished, batch_size = 4, workflow = "edit", init_image = "a picture")
    assert [p["batch_count"] for p in server.payloads] == [4]


@pytest.mark.parametrize("device", ["mps", "cuda", "vulkan"])
def test_a_card_or_mac_that_keeps_the_weights_gets_one_request_per_image(monkeypatch, device):
    import dataclasses

    backend, server = _native_backend(monkeypatch)
    backend._state = dataclasses.replace(backend._state, device = device)
    server.weights_on_device = True
    _generate_native(backend, fi.FinishedImages(_saver([]), None), batch_size = 3)
    assert [p["batch_count"] for p in server.payloads] == [1, 1, 1]


TILES = ("--diffusion-fa", "--vae-tiling", "--vae-tile-size", "1024")
ENCODER_IN_RAM = ("--params-backend", "te=cpu")


@pytest.mark.parametrize(
    ("device", "flags", "placed", "requests"),
    [
        ("vulkan", ("--clip-on-cpu", *ENCODER_IN_RAM, *TILES), None, [1, 1, 1, 1]),
        ("vulkan", (*ENCODER_IN_RAM, *TILES), None, [1, 1, 1, 1]),
        ("vulkan", ("--clip-on-cpu", *ENCODER_IN_RAM, "--mmap", *TILES), None, [1, 1, 1, 1]),
        ("vulkan", ("--clip-on-cpu", *ENCODER_IN_RAM, *TILES, "--vae-on-cpu"), None, [1, 1, 1, 1]),
        ("cuda", ("--clip-on-cpu", *ENCODER_IN_RAM, *TILES), None, [1, 1, 1, 1]),
        ("cuda", TILES, True, [1, 1, 1, 1]),
        ("cuda", TILES, False, [4]),
        ("cuda", TILES, None, [4]),
        ("vulkan", ("--offload-to-cpu", "--clip-on-cpu", *TILES), None, [4]),
        ("cuda", ("--offload-to-cpu", *TILES), None, [4]),
    ],
)
def test_a_card_that_holds_the_picture_model_shows_each_image_and_keeps_it_on_stop(
    monkeypatch, device, flags, placed, requests
):
    import dataclasses

    backend, server = _native_backend(monkeypatch)
    backend._state = dataclasses.replace(backend._state, device = device, offload_flags = flags)
    server.weights_on_device = placed
    saved, render = [], server.img_gen

    def img_gen(payload, **kwargs):
        images = render(payload, **kwargs)
        if payload["seed"] + payload["batch_count"] == 11:  # Stop while the fourth image renders
            backend.cancel_generate()
            raise SdCppCancelled("sd-server generation was cancelled.")
        return images

    server.img_gen = img_gen
    finished = fi.FinishedImages(_saver(saved), None)
    with pytest.raises(RuntimeError, match = DIFFUSION_CANCELLED_MSG):
        _generate_native(backend, finished, batch_size = 4)
    finished.wait()
    assert [p["batch_count"] for p in server.payloads] == requests
    assert [seed for _, seed, _ in saved] == ([7, 8, 9] if len(requests) == 4 else [])


CHIP, CARD = "AMD Radeon(TM) 8060S Graphics | uma: 1", "AMD Radeon RX 7600 | uma: 0"
OFFLOAD = ("--offload-to-cpu", "--clip-on-cpu", *TILES)


@pytest.mark.parametrize(
    ("devices", "device", "flags", "split"),
    [
        ((CHIP,), "vulkan", OFFLOAD, True),
        ((CHIP, CHIP), "vulkan", OFFLOAD, True),
        ((CHIP,), "vulkan", (*OFFLOAD, "--mmap"), False),
        ((CARD,), "vulkan", OFFLOAD, False),
        ((CHIP, CARD), "vulkan", OFFLOAD, False),
        ((), "vulkan", OFFLOAD, False),
        ((CHIP,), "cuda", OFFLOAD, False),
    ],
)
def test_a_chip_that_shares_the_ram_shows_each_image_although_the_plan_offloads(
    monkeypatch, devices, device, flags, split
):
    import dataclasses

    import core.inference.sd_cpp_backend as native

    backend, server = _native_backend(monkeypatch)
    server.binary = "/engines/sd-server"
    listing = "".join(f"ggml_vulkan: {i} = {name} | fp16: 1 |\n" for i, name in enumerate(devices))
    monkeypatch.setattr(native, "_cached_device_listing", lambda *_args, **_kwargs: listing or None)
    backend._state = dataclasses.replace(backend._state, device = device, offload_flags = flags)
    result = _generate_native(backend, fi.FinishedImages(_saver([]), None), batch_size = 4)
    assert [p["batch_count"] for p in server.payloads] == ([1, 1, 1, 1] if split else [4])
    assert result["seeds"] == [7, 8, 9, 10]


def test_a_model_moved_back_to_ram_gets_the_rest_as_one_request(monkeypatch):
    import dataclasses

    backend, server = _native_backend(monkeypatch)
    held = ("--clip-on-cpu", *ENCODER_IN_RAM, *TILES)
    backend._state = dataclasses.replace(backend._state, device = "vulkan", offload_flags = held)
    render, refused = server.img_gen, []

    def img_gen(payload, **kwargs):
        if len(server.payloads) == 1 and not refused:
            refused.append(payload["seed"])
            raise RuntimeError("ErrorOutOfDeviceMemory")
        return render(payload, **kwargs)

    server.img_gen = img_gen
    in_ram = ("--offload-to-cpu", "--clip-on-cpu", *TILES)
    monkeypatch.setattr(backend, "_restart_server_off_card", lambda *_args: (server, in_ram))
    monkeypatch.setattr(backend, "_hand_over_replacement", lambda *_args, **_kwargs: None)
    result = _generate_native(backend, fi.FinishedImages(_saver([]), None), batch_size = 4)
    assert [(p["seed"], p["batch_count"]) for p in server.payloads] == [(7, 1), (8, 1), (9, 2)]
    assert result["seeds"] == [7, 8, 9, 10]


def test_a_batch_with_a_lora_hands_over_each_image_and_stages_the_file_once(monkeypatch, tmp_path):
    import types

    from core.inference import diffusion_lora

    backend, server = _native_backend(monkeypatch)
    server.lora_dir, stages, saved = str(tmp_path), [], []

    def stage(_resolved, dest, **_kwargs):
        stages.append(dest)
        return [types.SimpleNamespace(path = str(dest / "a.safetensors"), weight = 0.8)]

    monkeypatch.setattr(diffusion_lora, "supports_lora", lambda **_k: True)
    monkeypatch.setattr(diffusion_lora, "resolve_specs", lambda *_a, **_k: ["an adapter"])
    monkeypatch.setattr(diffusion_lora, "materialize_native_dir", stage)
    finished = fi.FinishedImages(_saver(saved), None)
    result = _generate_native(backend, finished, batch_size = 3, loras = [("an adapter", 0.8)])
    finished.wait()
    assert [p["batch_count"] for p in server.payloads] == [1, 1, 1]
    assert result["seeds"] == [7, 8, 9] and [seed for _, seed, _ in saved] == [7, 8]
    # The same path each time: the server keeps the LoRA and the encoded prompt.
    paths = [p["lora"][0]["path"] for p in server.payloads]
    assert len(stages) == 1 and set(paths) == {f"{stages[0].name}/a.safetensors"}


@pytest.mark.parametrize(
    "change",
    ["offload", "budget", "small card", "small mac", "no plan", "switch", "one image"],
)
def test_the_native_engine_keeps_one_request_where_a_split_costs_or_brings_nothing(
    monkeypatch, change
):
    import dataclasses

    backend, server = _native_backend(monkeypatch)
    if change == "offload":
        backend._state = dataclasses.replace(backend._state, offload_flags = ("--offload-to-cpu",))
    elif change in ("small card", "small mac", "no plan"):
        device = "mps" if change == "small mac" else "cuda"
        backend._state = dataclasses.replace(backend._state, device = device)
        server.weights_on_device = None if change == "no plan" else False
    elif change == "budget":
        backend._state = dataclasses.replace(backend._state, vram_budget = "4")
    elif change == "switch":
        monkeypatch.setenv("UNSLOTH_SD_CPP_BATCH_ONE_BY_ONE", "0")
    count = 1 if change == "one image" else 4
    saved = []
    finished = fi.FinishedImages(_saver(saved), None)
    result = _generate_native(backend, finished, batch_size = count)
    finished.wait()
    assert not saved and len(result["images"]) == count
    assert [p["batch_count"] for p in server.payloads] == [count]


@pytest.mark.parametrize(
    ("dropped_before", "requests", "early"), [(False, [1, 3], [7]), (True, [4], [])]
)
def test_a_pc_short_of_memory_reads_the_model_again_once_and_not_per_image(
    monkeypatch, dropped_before, requests, early
):
    backend, server = _native_backend(monkeypatch)
    saved, render = [], server.img_gen
    server.model_dropped = dropped_before

    def img_gen(payload, **kwargs):
        server.model_dropped = True
        return render(payload, **kwargs)

    server.img_gen = img_gen
    finished = fi.FinishedImages(_saver(saved), None)
    result = _generate_native(backend, finished, batch_size = 4)
    finished.wait()
    assert [p["batch_count"] for p in server.payloads] == requests
    assert result["seeds"] == [7, 8, 9, 10] and len(result["images"]) == 4
    assert [seed for _, seed, _ in saved] == early


def test_a_card_restarted_with_less_memory_gets_the_rest_as_one_request(monkeypatch):
    import dataclasses

    backend, server = _native_backend(monkeypatch)
    backend._state = dataclasses.replace(backend._state, device = "cuda")
    server.weights_on_device = True
    render, refused = server.img_gen, []

    def img_gen(payload, **kwargs):
        if len(server.payloads) == 1 and not refused:
            refused.append(payload["seed"])
            raise RuntimeError("the card has no room for this picture")
        return render(payload, **kwargs)

    server.img_gen = img_gen
    monkeypatch.setattr(backend, "_restart_server_with_vram_headroom", lambda *_args: (server, "4"))
    monkeypatch.setattr(backend, "_hand_over_replacement", lambda *_args, **_kwargs: None)
    result = _generate_native(backend, fi.FinishedImages(_saver([]), None), batch_size = 4)
    assert refused == [8]
    assert [(p["seed"], p["batch_count"]) for p in server.payloads] == [(7, 1), (8, 1), (9, 2)]
    assert result["seeds"] == [7, 8, 9, 10]


def test_the_one_picture_program_hands_over_what_it_has(monkeypatch):
    """Without sd-server, sd-cli runs once per picture."""
    from test_sd_cpp_backend import _loaded_backend

    backend, saved, saved_before = _loaded_backend(), [], []
    finished = fi.FinishedImages(_saver(saved), None)
    render = backend._engine.generate

    def generate(*args, **kwargs):
        finished.wait()
        saved_before.append(len(saved))
        return render(*args, **kwargs)

    monkeypatch.setattr(backend._engine, "generate", generate)
    result = _generate_native(backend, finished, batch_size = 3)
    finished.wait()
    assert saved_before == [0, 1, 2]
    assert [seed for _, seed, _ in saved] == [7, 8] and result["seeds"] == [7, 8, 9]


class _TooLargeOnce(_CountingPipe):
    """The third picture runs out of memory until the chat model is gone."""

    def __init__(self):
        super().__init__(max_images = 1)
        self.seeds = []
        self.chat_loaded = True

    def __call__(self, **kwargs):
        generator = kwargs["generator"]
        if isinstance(generator, list) and len(generator) > 1:
            return super().__call__(**kwargs)
        self.seeds.append((generator[0] if isinstance(generator, list) else generator).manual)
        if self.chat_loaded and len(self.seeds) == 3:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().__call__(**kwargs)


@pytest.fixture
def beside_a_chat(fake_runtime, tmp_path, monkeypatch):  # noqa: F811
    from core.inference import gpu_residency

    backend = _load_zimage_backend(tmp_path)
    pipe = _TooLargeOnce()
    object.__setattr__(backend._state, "pipe", pipe)
    asked = []

    def unload(owner, stop):
        asked.append(owner)
        pipe.chat_loaded = False
        return True

    monkeypatch.setattr(gpu_residency, "unload_chat_for_media", unload)
    return backend, pipe, asked


@pytest.mark.parametrize("seed", [7, None])
def test_pictures_saved_before_the_chat_model_made_room_are_not_saved_again(
    beside_a_chat, monkeypatch, seed
):
    backend, pipe, asked = beside_a_chat
    resolve, drawn = diffusion_module.resolve_batch_jobs, iter((500, 900))
    monkeypatch.setattr(
        diffusion_module,
        "resolve_batch_jobs",
        lambda **kwargs: resolve(**{**kwargs, "draw_seed": lambda: next(drawn)}),
    )
    result, offers, _ = _collect(lambda: backend.generate(prompt = "p", seed = seed, batch_size = 4))
    assert asked == ["diffusion"]
    first = pipe.seeds[0]
    assert seed in (None, first)
    seeds = [first + i for i in range(4)]
    # The second try draws every picture again, each from the seed it had.
    assert pipe.seeds == seeds[:3] + seeds
    assert [index for indices, _seeds in offers for index in indices] == [0, 1, 2]
    assert all(seen == seeds[: len(seen)] for _indices, seen in offers)
    assert len(result["images"]) == 4 and result["seeds"] == seeds
    assert backend._active_generate_cancel is None


def test_the_gallery_and_the_answer_hold_each_picture_once_after_a_restart(client, monkeypatch):  # noqa: F811
    from core.inference import gpu_residency

    run = _Run(client, monkeypatch)
    draw, tries = run._generate, []

    def once_too_large(_engine, **kwargs):
        tries.append(1)
        if len(tries) > 1:
            return draw(**kwargs)
        offer = fi.FinishedImages.offer

        def then_fail(finished, images, describe):
            offer(finished, images, describe)
            if len(images) == 2:
                raise RuntimeError("CUDA out of memory")

        with monkeypatch.context() as patched:
            patched.setattr(fi.FinishedImages, "offer", then_fail)
            return draw(**kwargs)

    backend = diffusion_module.get_diffusion_backend()
    render = gpu_residency.chat_makes_room("diffusion")(once_too_large)
    backend.hear_stop_between_tries = lambda _stop: lambda: None
    monkeypatch.setattr(backend, "generate", lambda **kwargs: render(backend, **kwargs))
    monkeypatch.setattr(gpu_residency, "unload_chat_for_media", lambda *_a: True)
    for _ in range(6):
        run.finish_image()
    response = run.start().join()

    assert response.status_code == 200 and len(tries) == 2
    images = response.json()["images"]
    assert [image["batch_index"] for image in images] == [0, 1, 2, 3]
    assert [image["seed"] for image in images] == [7, 8, 9, 10]
    assert sorted(run.saves) == [0, 1, 2, 3]
    assert set(run.gallery()) == {image["id"] for image in images}


@pytest.mark.parametrize("own_ticket", [True, False])
@pytest.mark.parametrize("unloaded", [True, False])
def test_a_stop_while_the_chat_model_makes_room_ends_the_pictures(
    beside_a_chat, monkeypatch, own_ticket, unloaded
):
    from core.inference import gpu_residency
    from core.inference.generation_ticket import GenerationTicket, generation_ticket

    backend, pipe, _asked = beside_a_chat
    ticket = GenerationTicket()
    heard = []

    def unload(_owner, stop):
        heard.append(ticket.stop() if own_ticket else backend.cancel_generate())
        assert stop.is_set()
        pipe.chat_loaded = False
        return unloaded

    monkeypatch.setattr(gpu_residency, "unload_chat_for_media", unload)

    def render():
        if not own_ticket:
            return backend.generate(prompt = "p", seeds = [1, 2, 3, 4])
        with generation_ticket(ticket):
            return backend.generate(prompt = "p", seeds = [1, 2, 3, 4])

    with pytest.raises(RuntimeError, match = DIFFUSION_CANCELLED_MSG):
        render()
    assert heard == [True]
    assert pipe.seeds == [1, 2, 3]
    assert backend._active_generate_cancel is None
