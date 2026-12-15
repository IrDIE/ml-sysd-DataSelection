import unittest

import numpy as np

from scripts.prepare_hw3 import project
from scripts.run_hw3 import ROUNDSIZE, adaptive_order, split_rows


class ExperimentTests(unittest.TestCase):
    def test_future_changes_do_not_change_model_inputs(self):
        x = np.arange(60, dtype=float)
        row = dict(frame_dt_s=0.1, ego_x=x.copy(), ego_y=x * 0, ego_yaw=x * 0)
        original = project(row)
        row["ego_x"][21:] += 30.0
        modified = project(row)
        np.testing.assert_array_equal(original[:4], modified[:4])
        np.testing.assert_allclose(modified[4:, 0] - original[4:, 0], 30.0)

    def test_allocation_uses_pilot_gain_and_handles_no_gain(self):
        queues = [list(range(g * 1000, g * 1000 + 500)) for g in range(3)]
        order = adaptive_order(queues, np.array([0, 0.1, 0]))
        self.assertEqual(order[:ROUNDSIZE], queues[1][:ROUNDSIZE])
        fallback = adaptive_order(queues, np.zeros(3))
        groups = [i // 1000 for i in fallback[: 3 * ROUNDSIZE]]
        self.assertEqual([groups.count(g) for g in range(3)], [ROUNDSIZE] * 3)

    def test_train_test_ride_collision_is_rejected(self):
        data = dict(
            ride=np.array(["00000000", "00000001", "00000001"]),
            split=np.array(["train", "train", "test"]),
        )
        with self.assertRaisesRegex(ValueError, "ride split"):
            split_rows(data)
