"""ToF 新帧判定：PYTHONPATH=sensors:sensors/test python -m unittest sensors.test_tof_due"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SENSORS = Path(__file__).resolve().parent
sys.path.insert(0, str(SENSORS))
sys.path.insert(0, str(SENSORS / "test"))

from live_tof import tof_frames_updated, tof_update_due  # noqa: E402
from vl53l5cx_model import VL53L5CXConfig, VL53L5CXSimulator  # noqa: E402


class _Frame:
    def __init__(self, frame_id: int) -> None:
        self.frame_id = frame_id


class TofDueTest(unittest.TestCase):
    def test_update_due_waits_for_period(self):
        sim = VL53L5CXSimulator(VL53L5CXConfig(frame_hz=15.0, enable_quality_fails=False))
        self.assertFalse(sim.update_due(0.03))
        raw = np.full((8, 8), 0.4, dtype=float)
        frame = sim.update(raw, 0.03)
        self.assertEqual(frame.frame_id, -1)
        self.assertTrue(sim.update_due(0.04))
        frame = sim.update(raw, 0.04)
        self.assertGreaterEqual(frame.frame_id, 0)
        self.assertFalse(sim.update_due(0.03))

    def test_tof_update_due_any_sensor(self):
        a = VL53L5CXSimulator(VL53L5CXConfig(frame_hz=15.0))
        b = VL53L5CXSimulator(VL53L5CXConfig(frame_hz=15.0))
        self.assertFalse(tof_update_due([a, b], 0.03))
        self.assertTrue(tof_update_due([a, b], 1.0 / 15.0))

    def test_frames_updated_by_id(self):
        self.assertTrue(tof_frames_updated([_Frame(0), _Frame(0)], None))
        self.assertFalse(tof_frames_updated([_Frame(0), _Frame(0)], [0, 0]))
        self.assertTrue(tof_frames_updated([_Frame(1), _Frame(1)], [0, 0]))


if __name__ == "__main__":
    unittest.main()
