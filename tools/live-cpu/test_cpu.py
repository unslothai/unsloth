from __future__ import annotations
import sys
import re
import ast
import struct
import time
import mmap
import unittest
from unittest.mock import patch
from pathlib import Path

module = ast.parse(
    (Path(__file__).parents[2] / "studio/backend/routes/system_live.py").read_bytes()
)
exec(
    compile(
        ast.Module(
            [
                node
                for node in module.body
                if getattr(node, "name", "") in ("_lhm_sample", "cpu_telemetry", "default_tdp_w")
            ],
            [],
        ),
        "system_live.py",
        "exec",
    )
)


class Samples(unittest.TestCase):
    def test_samples(self):
        with patch.object(mmap, "mmap") as m:
            for age, v, want in [
                (0, 44.31, 44.3),
                (15, 45, None),
                (-9, 55, None),
                (1, 0, None),
                (0, float("nan"), None),
                (0, 222, None),
                (1, 47, 47),
            ]:
                with self.subTest(age = age, v = v):
                    m.return_value.__enter__.return_value = struct.pack(
                        "<qddd", int(time.time()) - age, v, 72.31, 0
                    )
                    self.assertEqual(_lhm_sample(), (want, 72.3 if 0 <= age < 8 else None, None))

    def test_bad_power_does_not_hide_temperature(self):
        with patch.object(mmap, "mmap") as m:
            for watts in [-1, float("inf"), float("nan"), 10000]:
                m.return_value.__enter__.return_value = struct.pack(
                    "<qddd", int(time.time()), 43.5, watts, 142
                )
                self.assertEqual(_lhm_sample(), (43.5, None, 142))

    def test_platform_selection(self):
        with (
            patch.object(sys, "platform", "win32"),
            patch.dict(globals(), {"_lhm_sample": lambda: (51.0, 94.0, 142.0)}),
        ):
            self.assertEqual(cpu_telemetry(), (51.0, 94.0, 142.0))
        with (
            patch.object(sys, "platform", "linux"),
            patch.dict(globals(), {"_cached_cpu_temperature": lambda: 47.0}),
        ):
            self.assertEqual(cpu_telemetry(), (47.0, None, None))

    def test_unavailable(self):
        with patch.object(mmap, "mmap", side_effect = OSError):
            self.assertEqual(_lhm_sample(), (None, None, None))

    def test_exact_model_only(self):
        self.assertEqual(default_tdp_w("AMD Ryzen 9 5900X 12-Core Processor   "), 105)
        for name in (None, "", "AMD Ryzen 9 5900", "AMD Ryzen 9 5900XT"):
            self.assertIsNone(default_tdp_w(name))


if __name__ == "__main__":
    unittest.main()
