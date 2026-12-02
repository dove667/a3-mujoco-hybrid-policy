"""Check meaningful target-label failures before training a new visual head."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
from target_scene_labels import offline_target_labels

ROOT = Path(__file__).resolve().parents[1]


class TargetLabelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in (
            ROOT / "experiments/2026-11-25-capacity-reset-data-r1/episodes.jsonl"
        ).read_text().splitlines()]

    def test_two_instances_and_default_published_quotas(self):
        row = next(r for r in self.rows if r["task"] == "two-boxes")
        label = offline_target_labels(row)
        self.assertEqual(int(label["count"]), 1)
        np.testing.assert_array_equal(label["present"], [1, 1])
        np.testing.assert_array_equal(label["quota"], [0, 0])
        self.assertEqual(int(label["occupied"].sum()), 0)

    def test_variable_prefill_preserves_actual_slot_ids(self):
        row = next(r for r in self.rows if r["task"] == "variable-prefill")
        label = offline_target_labels(row)
        actual = row["reset_metadata"]["scenario"]["prefilled_slot_ids"]
        self.assertEqual(set(np.flatnonzero(label["occupied"][0])), set(actual))

    def test_inconsistent_nonempty_slots_rejected(self):
        row = copy.deepcopy(next(r for r in self.rows if r["task"] == "prefilled"))
        row["reset_metadata"]["scenario"]["prefilled_slot_ids"] = []
        with self.assertRaises(ValueError):
            offline_target_labels(row)

    def test_every_saved_world_has_valid_labels(self):
        for row in self.rows:
            label = offline_target_labels(row)
            self.assertTrue(np.isfinite(label["center"]).all())
            self.assertEqual(int(label["present"].sum()), int(label["count"]) + 1)


if __name__ == "__main__":
    unittest.main()
