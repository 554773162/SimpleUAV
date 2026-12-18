"""参考图测得的水平半径必须改变实际可选航点，并保留控制安全检查。"""
import unittest

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import segment_clear
from lightning_vln.core.image_goal.framing import framing_options
from lightning_vln.core.image_goal.marks import render_marks
from test_image_replay import StationaryWorld


class ScaleOrbitTests(unittest.TestCase):
    def setUp(self):
        world = StationaryWorld()
        world.prepare(np.array([7., -2., -8.]), None)
        self.obs = world.observe()
        self.start = self.obs.position
        self.limits = Limits()
        for view in self.obs.views.values():
            view.depth.fill(36.)

    def visible(self, target, axis=(1., 0.), *, relation="partial", fragmented=False, failed=()):
        anchor = self.start + np.array([12 * axis[0], 12 * axis[1], 4.])
        opts = framing_options(self.obs, anchor, self.limits, failed, relation, fragmented,
                               target_radius_m=target)
        marks = [dict(opt, waypoint_id=f"W{i+112}") for i, opt in enumerate(opts)]
        _, visible = render_marks(self.obs, marks)
        result = []
        for mark in visible:
            xyz = np.array(mark["xyz"])
            delta = xyz - self.start
            self.assertEqual(mark["action"], "match_view")
            self.assertLessEqual(np.linalg.norm(delta), self.limits.max_step_len + 1e-6)
            self.assertGreater(np.linalg.norm(delta), self.limits.arrival)
            self.assertTrue(segment_clear(self.obs, xyz, self.limits.radius, self.limits.clearance)[0])
            if mark["kind"] == "orbit":
                self.assertEqual(delta[2], 0.)
                self.assertNotAlmostEqual(delta[0]*axis[1] - delta[1]*axis[0], 0.)
            result.append((mark["kind"], np.linalg.norm((xyz-anchor)[:2]), delta))
        return result

    def test_outward_orbits_and_reframe_marks_visible_without_rear_camera(self):
        for axis in ((1., 0.), (0., 1.), (0., -1.)):
            with self.subTest(axis=axis):
                moves = self.visible(30., axis)
                self.assertTrue(any(kind == "orbit" for kind, _, _ in moves))
                self.assertTrue(any(kind == "reframe" and delta[2] < 0 for kind, _, delta in moves))
                for _, radius, _ in moves:
                    self.assertTrue(12 < radius <= 30)

    def test_closer_and_orbit_use_same_horizontal_reference_at_different_height(self):
        for axis in ((1., 0.), (0., 1.), (0., -1.)):
            with self.subTest(axis=axis):
                moves = self.visible(5., axis)
                self.assertEqual({k for k, _, _ in moves}, {"closer", "orbit"})
                for _, radius, delta in moves:
                    self.assertEqual(delta[2], 0.)
                    self.assertTrue(5 <= radius < 12)

    def test_reachable_target_is_not_overshot_and_arrival_preserves_radius(self):
        for radius in (11., 14., 12., 11.999):
            with self.subTest(radius=radius):
                moves = self.visible(radius)
                self.assertTrue(moves)
                for kind, reached, _ in moves:
                    expected = 12. if abs(radius-12) <= self.limits.arrival else radius
                    self.assertAlmostEqual(reached, expected)
                    if expected == 12.:
                        self.assertEqual(kind, "orbit")

    def test_conflict_never_generates_inward_motion(self):
        for relation, fragmented in (("too_close", False), ("too_far", True)):
            with self.subTest(relation=relation):
                moves = self.visible(6., relation=relation, fragmented=fragmented)
                self.assertIn("reframe", [k for k, _, _ in moves])
                self.assertTrue(all(r >= 12 - 1e-6 for _, r, _ in moves))

    def test_invalid_radius_and_missing_depth_keep_existing_fallback(self):
        for bad in (None, float("nan"), -1., float("inf")):
            moves = self.visible(bad, relation="side_or_above")
            self.assertIn("orbit", [kind for kind, _, _ in moves])
            for kind, radius, _ in moves:
                if kind == "orbit":
                    self.assertAlmostEqual(radius, 12.)
        opts = framing_options(self.obs, None, self.limits, [], "partial", False, target_radius_m=30.)
        self.assertEqual({o["kind"] for o in opts}, {"parallax"})

    def test_failed_direction_and_depth_still_block_moves(self):
        failed = [(self.start, np.array([1., 0., 0.]))]
        self.assertEqual({k for k, _, _ in self.visible(5., failed=failed)}, {"orbit"})
        self.obs.views["right"].depth.fill(1.8)
        self.assertTrue(all(delta[1] <= 0 for _, _, delta in self.visible(30.)))
        for view in self.obs.views.values():
            view.depth.fill(.4)
        self.assertFalse(self.visible(30.))
