from __future__ import annotations

import ast
import functools
import os
import re
import struct
import sys
import time
import threading
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

# Exercise route helpers without importing the GPU runtime.
module = ast.parse(
    (
        Path(os.environ.get("CPU_REPO", Path(__file__).parents[2]))
        / "studio/backend/routes/system_live.py"
    ).read_bytes()
)
names = {
    "_mapping_api",
    "_read_cpu_map",
    "_lhm_sample",
    "cpu_telemetry",
    "_cached_cpu_temperature",
    "cpu_temperature_c",
    "cpu_name",
}
exec(
    compile(
        ast.Module([node for node in module.body if getattr(node, "name", "") in names], []),
        "system_live.py",
        "exec",
    )
)


_temperature_lock = threading.RLock()
_temperature = _windows_snapshot = None


class Samples(unittest.TestCase):
    def setUp(self):
        self.cache = patch.dict(globals(), _temperature = None, _windows_snapshot = None)
        self.cache.start()
        self.addCleanup(self.cache.stop)

    def test_missing_mapping(self):
        api = Mock()
        api.OpenFileMappingW.return_value = None
        with patch.dict(globals(), _mapping_api = lambda: api):
            self.assertIsNone(_lhm_sample())
            api.MapViewOfFile.assert_not_called()
            api.CreateFileMappingW.assert_not_called()

    def test_invalid(self):
        for read in (Mock(side_effect = OSError), Mock(return_value = b"short")):
            with patch.dict(globals(), _read_cpu_map = read):
                self.assertIsNone(_lhm_sample())

    def test_legacy(self):
        with patch.dict(
            globals(),
            _read_cpu_map = lambda v, n: None
            if v == 4
            else struct.pack("<qddd", int(time.time()), 44.31, 72.31, 0),
        ):
            self.assertEqual(_lhm_sample(), (44.3, 72.3))

    @patch.object(sys, "platform", "win32")
    @patch.object(time, "time", return_value = 100)
    def test_windows_freshness(self, clock):
        with (
            patch.dict(globals(), _read_cpu_map = lambda v, n: data),
            patch.object(time, "monotonic") as timer,
        ):
            for index, (age, expected) in enumerate([(0, 47), (8, 47), (8.001, None), (-1, None)]):
                data = struct.pack("<qddddii", round((100 - age) * 1000), 47, 100, 142, 105, 1, 1)
                timer.return_value = index * 2
                self.assertEqual(_cached_cpu_temperature(), expected)
                self.assertEqual(cpu_telemetry()["power_draw_w"], 100 if expected else None)

    @patch.object(sys, "platform", "win32")
    def test_ignore_legacy_ratings(self):
        data = struct.pack("<qddddii", int(time.time() * 1000), 45, 80, 142, 105, 1, 1)
        with patch.dict(globals(), _read_cpu_map = lambda v, n: data):
            result = cpu_telemetry()
            self.assertEqual(result.pop("sampled_at_ms", None), struct.unpack_from("<q", data)[0])
            self.assertGreaterEqual(result.pop("sample_age_ms"), 0)
            self.assertEqual(result, {"temperature_c": 45, "power_draw_w": 80})

    def test_independent_sensors(self):
        with patch.dict(globals(), _read_cpu_map = lambda v, n: data):
            for bad in [-1, float("inf"), float("nan"), 10000]:
                data = struct.pack("<qddddii", int(time.time() * 1000), 43.5, bad, 142, 0, 1, 0)
                self.assertEqual(_lhm_sample(), (43.5, None))
            for bad in [0, float("nan"), 222]:
                data = struct.pack("<qddddii", int(time.time() * 1000), bad, 0, 0, 0, 1, 0)
                self.assertEqual(_lhm_sample(), (None, 0))


if __name__ == "__main__":
    unittest.main()
