"""脱困受视场、真实深度和原飞行保护约束，转向不能自动变成平移。"""
from io import StringIO
import json
import unittest
from unittest.mock import Mock

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import segment_clear
from lightning_vln.core.image_goal.marks import render_marks
from lightning_vln.core.image_goal.recovery import recovery_options, turn_for_visibility
from test_image_replay import StationaryWorld


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits(max_step_len=6.)
        self.world = StationaryWorld()
        self.world.prepare(np.array([2., -3., -8.]), None)
        self.pose = self.world.position()
        self.obs = self.world.observe()
        for view in self.obs.views.values():
            view.depth[:] = 18.
        self.world.face = Mock(return_value=True)
        self.world.hold = Mock()
        self.trace = StringIO()

    def test_backtrack_and_upward_fan_are_visible_and_bounded(self):
        trail = [self.pose + [3, 0, 0], self.pose + [0, -10, 0], self.pose]
        choices = recovery_options(self.obs, trail, self.limits, "match_view")
        self.assertEqual(choices[0]["kind"], "backtrack")
        np.testing.assert_allclose(choices[0]["xyz"], self.pose + [0, -6, 0])
        rays = set()
        for i, item in enumerate(choices):
            item["waypoint_id"] = f"W{i}"
            self.assertTrue(item["effect"])
            self.assertEqual(item["action"], "match_view")
            delta = item["xyz"] - self.pose
            length = np.linalg.norm(delta)
            self.assertGreater(length, self.limits.arrival)
            self.assertLessEqual(length, self.limits.max_step_len + 1e-6)
            self.assertTrue(segment_clear(self.obs, item["xyz"], self.limits.radius, self.limits.clearance)[0])
            rays.add(tuple(np.round(delta / length, 10)))
            if item["kind"] == "ascent":
                self.assertLess(delta[2], 0)
                self.assertGreater(np.linalg.norm(delta[:2]), 0)
        self.assertEqual(len(choices), len(rays))
        _, visible = render_marks(self.obs, choices)
        self.assertIn(choices[0], visible)
        self.assertGreaterEqual(sum(c["kind"] == "ascent" for c in visible), 3)

    def test_hidden_trail_needs_new_view_and_obstructed_trail_is_not_trusted(self):
        trail = [self.pose + [-4, 0, 0]]
        options = recovery_options(self.obs, trail, self.limits, "explore")
        self.assertTrue(options)
        self.assertTrue(all(c["kind"] == "ascent" and c["action"] == "explore" for c in options))
        for depth in (np.nan, .4):
            with self.subTest(depth=depth):
                for view in self.obs.views.values():
                    view.depth[:] = depth
                self.assertEqual(recovery_options(self.obs, [self.pose + [4, 0, 0]], self.limits, "explore"), [])

    def test_turn_toward_hidden_arrival_without_translation(self):
        trail = [self.pose + [-5, 1, 0], self.pose + [0, 0, -2], self.pose]
        result = turn_for_visibility(self.world, self.obs, trail, self.trace)
        self.assertEqual(result["status"], "recovery_turned")
        self.assertEqual(result["turn_toward"], "trail")
        self.assertEqual(result["travel_m"], 0.)
        np.testing.assert_allclose(self.world.face.call_args.args[0] - self.pose,
                                   np.array([-5, 1, 0]) / np.sqrt(26))
        self.world.hold.assert_called_once()
        rows = [json.loads(line) for line in self.trace.getvalue().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["after_yaw", "after_braking"])
        self.assertTrue(all(r["position_ned_m"] == self.pose.tolist() for r in rows))

    def test_visible_trail_looks_rear_and_counts_brake_drift(self):
        def face(goal):
            np.testing.assert_allclose(goal, self.pose - [1, 0, 0])
            self.world.xyz[2] += .2
            return False

        def brake():
            self.world.xyz[2] = self.pose[2]

        self.world.face.side_effect = face
        self.world.hold.side_effect = brake
        result = turn_for_visibility(self.world, self.obs, [self.pose + [2, 0, 0]], self.trace)
        self.assertEqual(result["status"], "yaw_not_reached")
        self.assertEqual(result["turn_toward"], "rear")
        self.assertAlmostEqual(result["travel_m"], .4)

    def test_lateral_blind_gap_can_be_brought_into_view(self):
        for view in self.obs.views.values():
            view.fov = 70.
        result = turn_for_visibility(self.world, self.obs, [self.pose + [3, 3, 0]], None)
        self.assertEqual(result["turn_toward"], "trail")
        np.testing.assert_allclose(self.world.face.call_args.args[0] - self.pose,
                                   np.array([1., 1., 0.]) / np.sqrt(2))

    def test_collision_preempts_yaw_and_overrides_success_after_turn(self):
        self.world.collided = Mock(return_value=True)
        self.assertEqual(turn_for_visibility(self.world, self.obs, [], None)["status"], "collision")
        self.world.face.assert_not_called()
        self.world.hold.assert_called_once()
        self.world.collided.side_effect = [False, True]
        self.assertEqual(turn_for_visibility(self.world, self.obs, [], None)["status"], "collision")
        self.world.face.assert_called_once()
        self.assertEqual(self.world.hold.call_count, 2)

    def test_controller_error_still_brakes(self):
        self.world.face.side_effect = RuntimeError("failure")
        with self.assertRaisesRegex(RuntimeError, "failure"):
            turn_for_visibility(self.world, self.obs, [], self.trace)
        self.world.hold.assert_called_once()
