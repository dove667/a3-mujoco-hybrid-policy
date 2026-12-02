"""Regression guards for public placement-ledger continuity."""

import unittest

import numpy as np

import placement_ledger_continuity_policy as policy


class Stub:
    def __init__(self):
        self._obs = {}
        self._scene = {}
        self.ledger = {"planned_indices": [41, 42, 43, 44, 45]}
        self.current_report = {"count_verified": True}
        self._expected_local_center = np.array([0.1, 0.2, 0.75])
        self.count = 5
        self.half_size = np.array([0.01, 0.012, 0.005])
        self.completed_indices = []
        self.batch_index = 2
        self.release = ("valid", True, True)
        self.calls = []

    def _release_state(self, obs, scene):
        return self.release

    def _commit(self, placement, verified=True):
        self.calls.append((placement, verified))
        self.current_report = None
        self.batch_index += 1


def run(control, placement=None, verified=False):
    emitted = []
    original = control._commit
    policy.ledger_patch(control, placement if placement is not None else {},
                        verified, original, emitted.append)
    return emitted


class LedgerContinuityTest(unittest.TestCase):
    def test_public_bounds_shape_and_finite(self):
        b = policy.public_bounds([0.1, 0.2, 0.75], 5, 0.012)
        self.assertEqual(b.shape, (3, 2))
        self.assertTrue(np.isfinite(b).all())
        self.assertLess(b[1, 0], b[1, 1])

    def test_public_bounds_rejects_bad_input(self):
        self.assertIsNone(policy.public_bounds(None, 5, 0.012))
        self.assertIsNone(policy.public_bounds([0.1, 0.2], 5, 0.012))
        self.assertIsNone(policy.public_bounds([0.1, 0.2, 0.75], 0, 0.012))
        self.assertIsNone(policy.public_bounds([0.1, 0.2, 0.75], 5, 0.0))

    def test_admissible_requires_public_evidence(self):
        c = Stub()
        self.assertTrue(policy.admissible(c, c.current_report))
        c.release = ("unknown", True, True)
        self.assertFalse(policy.admissible(c, c.current_report))
        c.release = ("valid", False, True)
        self.assertFalse(policy.admissible(c, c.current_report))
        c.release = ("valid", True, False)
        self.assertFalse(policy.admissible(c, c.current_report))
        c.release = ("valid", True, True)
        self.assertFalse(policy.admissible(c, {"count_verified": False}))
        c.ledger["planned_indices"] = []
        self.assertFalse(policy.admissible(c, {"count_verified": True}))

    def test_verified_commit_is_untouched(self):
        c = Stub()
        emitted = run(c, verified=True)
        self.assertEqual(emitted, [])
        self.assertNotIn("target_local_bounds", c.ledger)
        self.assertEqual(c.completed_indices, [])
        self.assertEqual(c.calls[0][1], True)

    def test_unverified_public_evidence_fills_ledger(self):
        c = Stub()
        emitted = run(c)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["event"], "public_placement_ledger_continuity")
        self.assertEqual(emitted[0]["bounds_source"], "nominal_grid")
        self.assertIn("target_local_bounds", c.ledger)
        self.assertEqual(np.asarray(c.ledger["target_local_bounds"]).shape, (3, 2))
        self.assertEqual(c.completed_indices, [41, 42, 43, 44, 45])
        self.assertEqual(c.calls[0][1], False)

    def test_visual_bounds_are_reused(self):
        c = Stub()
        supplied = [[0.0, 0.2], [0.1, 0.3], [0.7, 0.8]]
        emitted = run(c, placement={"target_local_bounds": supplied})
        self.assertEqual(emitted[0]["bounds_source"], "visual")
        self.assertEqual(c.ledger["target_local_bounds"], supplied)

    def test_bad_release_does_not_fill(self):
        c = Stub()
        c.release = ("invalid", False, False)
        self.assertEqual(run(c), [])
        self.assertNotIn("target_local_bounds", c.ledger)

    def test_missing_count_verification_does_not_fill(self):
        c = Stub()
        c.current_report = {"count_verified": None}
        self.assertEqual(run(c), [])

    def test_missing_expected_center_does_not_fill(self):
        c = Stub()
        c._expected_local_center = None
        self.assertEqual(run(c), [])

    def test_no_duplicate_completed_indices(self):
        c = Stub()
        c.completed_indices = [41]
        run(c)
        self.assertEqual(c.completed_indices, [41, 42, 43, 44, 45])


if __name__ == "__main__":
    unittest.main()
