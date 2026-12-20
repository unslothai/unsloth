from __future__ import annotations

import ast
import functools
import os
import re
import struct
import sys
import time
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
    "_cpu_rating",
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


class Samples(unittest.TestCase):
    def test_exact_model_only(self):
        for name, result in [
            ("AMD Ryzen 9 5900X 12-Core Processor   ", (105, "TDP")),
            ("Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz", (65, "TDP")),
            ("12th Gen Intel(R) Core(TM) i5-12400", (65, "PBP")),
            ("13th Gen Intel(R) Core(TM) i7-13700K", (125, "PBP")),
            ("Intel Core i9-14900K", (125, "PBP")),
        ]:
            self.assertEqual(_cpu_rating(name), result)
        for name in (
            None,
            "",
            "AMD Ryzen 9 5900",
            "AMD Ryzen 9 5900XT",
            "Intel Core i7-10700K",
            "Intel Core i5-12400F",
            "Intel Core i9-14900KS",
        ):
            self.assertEqual(_cpu_rating(name), (None, None))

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
            self.assertEqual(_lhm_sample()[:3], (44.3, 72.3, None))

    @patch.object(sys, "platform", "win32")
    @patch.object(time, "time", return_value = 100)
    def test_windows_freshness(self, clock):
        with patch.dict(globals(), _read_cpu_map = lambda v, n: data):
            for age, expected in [(0, 47), (8, 47), (8.001, None), (-1, None)]:
                data = struct.pack("<qddddii", round((100 - age) * 1000), 47, 100, 142, 105, 1, 1)
                self.assertEqual(_cached_cpu_temperature(), expected)
                self.assertEqual(cpu_telemetry()["power_draw_w"], 100 if expected else None)

    @patch.object(sys, "platform", "win32")
    def test_rating_priority(self):
        with patch.dict(
            globals(), _read_cpu_map = lambda v, n: data, cpu_name = lambda: "Intel Core i5-12400"
        ):
            for count, kind, value, tdp, pbp in [
                (1, 1, 90, 90, None),
                (1, 2, 70, None, 70),
                (1, 0, 0, None, 65),
                (2, 0, 0, None, None),
            ]:
                data = struct.pack(
                    "<qddddii", int(time.time() * 1000), 45, 80, 0, value, count, kind
                )
                result = cpu_telemetry()
                self.assertEqual((result["tdp_w"], result["pbp_w"]), (tdp, pbp))
                self.assertIsNone(result["ppt_w"])

    def test_independent_sensors(self):
        with patch.dict(globals(), _read_cpu_map = lambda v, n: data):
            for bad in [-1, float("inf"), float("nan"), 10000]:
                data = struct.pack("<qddddii", int(time.time() * 1000), 43.5, bad, 142, 0, 1, 0)
                self.assertEqual(_lhm_sample()[:3], (43.5, None, 142))
            for bad in [0, float("nan"), 222]:
                data = struct.pack("<qddddii", int(time.time() * 1000), bad, 0, 0, 0, 1, 0)
                self.assertEqual(_lhm_sample()[:3], (None, 0, None))


if __name__ == "__main__":
    unittest.main()
