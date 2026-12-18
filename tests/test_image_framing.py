"""共视后的航点需改变取景，且能在真实相机投影中被选择。"""
import unittest

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import segment_clear
from lightning_vln.core.image_goal.framing import framing_options, landmark_point
from lightning_vln.core.image_goal.marks import render_marks
from test_image_replay import StationaryWorld


class FramingTests(unittest.TestCase):
    def setUp(self):
        world = StationaryWorld()
        world.prepare(np.array([7., 2., -4.]), None)
        self.obs = world.observe()
        self.start = self.obs.position
        self.limits = Limits()
        self.bbox = [450, 450, 550, 550]
        for view in self.obs.views.values():
            view.depth.fill(30.)

    def visible(self, anchor, relation, fragmented=False, failed=()):
        options = framing_options(self.obs, anchor, self.limits, failed, relation, fragmented)
        marked = [dict(o, waypoint_id=f"W{i+120}") for i, o in enumerate(options)]
        _, visible = render_marks(self.obs, marked)
        for opt in visible:
            self.assertEqual(opt["action"], "match_view")
            self.assertTrue(opt["effect"])
            travel = np.linalg.norm(opt["xyz"] - self.start)
            self.assertTrue(self.limits.arrival < travel <= self.limits.max_step_len + 1e-6)
            self.assertTrue(segment_clear(self.obs, opt["xyz"], self.limits.radius, self.limits.clearance)[0])
        return visible

    def test_landmark_uses_selected_camera_range_and_world_pose(self):
        view = self.obs.views["right"]
        view.position = self.start + [1., -.2, .1]
        view.depth[24:40, 24:40] = 3.
        point = landmark_point(self.obs, "right", self.bbox)
        self.assertAlmostEqual(np.linalg.norm(point - view.position), 3.)
        self.assertGreater((point - view.position)[1], 2.99)
        self.assertIsNone(landmark_point(self.obs, "other", self.bbox))
        self.assertIsNone(landmark_point(self.obs, "right", [0, 0, 0, 0]))
        view.depth[24:40, 24:40] = np.nan
        self.assertIsNone(landmark_point(self.obs, "right", self.bbox))

    def test_reframing_and_orbit_marks_visible_at_front_and_sides(self):
        for name in ("front", "left", "right"):
            with self.subTest(camera=name):
                self.obs.views[name].depth[24:40, 24:40] = 3.
                anchor = landmark_point(self.obs, name, self.bbox)
                options = self.visible(anchor, "too_close")
                self.assertEqual(options[0]["kind"], "reframe")
                radius = np.linalg.norm((anchor - self.start)[:2])
                arcs = [o for o in options if o["kind"] == "orbit"]
                self.assertTrue(arcs)
                for item in arcs:
                    self.assertAlmostEqual(np.linalg.norm((anchor - item["xyz"])[:2]), radius)
                    self.assertEqual(item["xyz"][2], self.start[2])
                outward = [o for o in options if o["kind"] == "reframe"]
                self.assertTrue(any(item["xyz"][2] < self.start[2] for item in outward))
                for item in outward:
                    self.assertGreater(np.linalg.norm((anchor - item["xyz"])[:2]), radius)
                self.obs.views[name].depth.fill(30.)

    def test_close_only_when_far_with_unsplit_layout(self):
        anchor = self.start + [28., 0., 0.]
        options = self.visible(anchor, "too_far")
        near, = [o for o in options if o["kind"] == "closer"]
        self.assertLess(np.linalg.norm(anchor - near["xyz"]), 28.)
        split = self.visible(anchor, "too_far", fragmented=True)
        self.assertEqual(split[0]["kind"], "reframe")
        self.assertFalse(any(o["kind"] == "closer" for o in split))
        side = self.visible(anchor, "side_or_above")
        arcs = [o for o in side if o["kind"] == "orbit"]
        self.assertEqual(len(arcs), 2)
        self.assertEqual({np.sign(o["xyz"][1] - self.start[1]) for o in arcs}, {-1., 1.})

    def test_missing_anchor_uses_observed_parallax_only(self):
        self.obs.views["front"].depth.fill(np.nan)
        anchor = landmark_point(self.obs, "front", self.bbox)
        self.assertIsNone(anchor)
        marks = self.visible(anchor, "partial")
        self.assertEqual({o["kind"] for o in marks}, {"parallax"})
        for view in self.obs.views.values():
            view.depth.fill(np.nan)
        self.assertEqual(self.visible(None, "partial"), [])
        self.assertEqual(self.visible(self.start + [30., 0., 0.], "too_close"), [])

    def test_failed_directions_and_obstructions_are_excluded(self):
        anchor = self.start + [25., 0., 0.]
        failed = [(self.start, np.array([1., 0., 0.]))]
        options = self.visible(anchor, "too_far", failed=failed)
        self.assertEqual({o["kind"] for o in options}, {"orbit"})
        self.obs.views["right"].depth.fill(3.)
        options = self.visible(anchor, "side_or_above")
        self.assertFalse(any(o["xyz"][1] > self.start[1] for o in options))
        self.assertTrue(any(o["xyz"][1] < self.start[1] for o in options))
