# SPDX-License-Identifier: AGPL-3.0-only
from types import SimpleNamespace
import pytest


def test_gpu_history_opt_in(monkeypatch):
    import main
    from utils import gpu_power

    gpu = {"available": True, "backend": "cuda", "devices": [{"index": 0}]}
    seen = []
    monkeypatch.setattr(main, "_get_cached_system_gpu_info", lambda *a, **k: (gpu, {}))
    monkeypatch.setattr(gpu_power, "history", lambda device: seen.append(device) or [[1200, 320]])
    assert "gpu_power_history" not in main.get_system_info(current_subject = "test")
    assert not seen
    response = main.get_system_info(current_subject = "test", gpu_power_history = True)
    assert response["gpu_power_history"] == [[1200, 320]]
    assert seen == [gpu]
    assert "gpu_power_history" not in gpu


@pytest.mark.parametrize("backend,count", [("rocm", 1), ("vulkan", 1), ("cuda", 0), ("cuda", 2)])
def test_never_mix_devices(monkeypatch, backend, count):
    from utils import gpu_power
    monkeypatch.setattr(gpu_power._reader, "snapshot", lambda: pytest.fail("unexpected probe"))
    assert not gpu_power.history({"backend": backend, "available": True, "devices": [{}] * count})


class Driver:
    def __init__(
        self,
        count = 1,
        code = 0,
    ):
        self.count = count
        self.code = code
        self.closed = 0

    def nvmlInit_v2(self):
        return 0

    def nvmlShutdown(self):
        self.closed += 1

    def nvmlDeviceGetCount_v2(self, out):
        out._obj.value = self.count
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, out):
        assert index == 0
        return 0

    def nvmlDeviceGetSamples(self, handle, field, after, kind, count, batch):
        assert field == 0
        kind._obj.value = 1
        count._obj.value = 4
        for row, stamp in zip(batch, [1000000, 9800000, 9800000, 9900000]):
            row.timestamp = stamp
            row.milliwatts = 345125
        return self.code


@pytest.mark.parametrize("count,code", [(2, 0), (1, 3)])
def test_driver_failure_or_masked_card_releases_driver(monkeypatch, count, code):
    from utils import gpu_power

    reader = gpu_power._Reader()
    driver = Driver(count, code)
    monkeypatch.setattr(gpu_power, "_open_driver", lambda: driver)
    reader.expires = float("inf")
    reader.running = True
    reader._run()
    assert driver.closed == 1
    assert not reader.running
    assert reader.snapshot() == []
    assert reader.retry > 0


def test_one_reader_deduplicates_points_expires_and_restarts(monkeypatch):
    from utils import gpu_power

    driver = Driver()
    tasks = []
    reader = gpu_power._Reader()
    monkeypatch.setattr(gpu_power, "_open_driver", lambda: driver)
    monkeypatch.setattr(
        gpu_power,
        "threading",
        SimpleNamespace(
            Thread = lambda **kw: SimpleNamespace(start = lambda: tasks.append(kw["target"]))
        ),
    )
    now = [1]

    def sleep(seconds):
        assert list(reader.samples) == [(9800, 345.125), (9900, 345.125)]
        now[0] += 12

    monkeypatch.setattr(
        gpu_power,
        "time",
        SimpleNamespace(
            monotonic = lambda: now[0],
            time_ns = lambda: 10_000_000_000,
            sleep = sleep,
        ),
    )
    assert reader.snapshot() == reader.snapshot() == []
    assert len(tasks) == 1
    tasks[0]()
    assert not reader.running and not reader.samples
    assert driver.closed == 1
    assert reader.snapshot() == []
    assert len(tasks) == 2


def test_missing_nvml_backs_off(monkeypatch):
    from utils import gpu_power

    def unavailable():
        raise OSError("no driver")

    reader = gpu_power._Reader()
    monkeypatch.setattr(gpu_power, "_open_driver", unavailable)
    reader._run()
    assert reader.snapshot() == []
    assert not reader.running
