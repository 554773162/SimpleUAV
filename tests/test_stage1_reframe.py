"""无深度锚点时，沿历史光轴退让的候选仍须通过当前画面的通行和投影检查。"""
import unittest

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import segment_clear
from lightning_vln.core.image_goal.framing import landmark_center
from lightning_vln.core.image_goal.marks import render_marks
from lightning_vln.core.image_goal.stage1_marks import stage_options
from lightning_vln.core.motion_options import repeated_direction
from test_image_replay import StationaryWorld


class ReframeTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits()
        world = StationaryWorld()
        world.prepare(np.array([3., 1., -4.]), None)
        self.obs = world.observe()
        self.obs.views["front"].depth.fill(25.)
        self.local = self.obs.views["left"]
        self.local.depth[32, 32] = 285.

    def options(self, **kwargs):
        return stage_options("global", self.obs, None, [], self.limits, **kwargs)

    def test_distant_left_center_retreats_right_without_synthesizing_depth(self):
        self.assertIsNone(landmark_center(self.local, [0, 0, 1000, 1000]))
        self.assertFalse(any(x["kind"] == "reframe" for x in self.options(failed=[])))
        options = self.options(failed=[], fallback_view=self.local)
        for i, item in enumerate(options):
            item["waypoint_id"] = f"W{i}"
        _, visible = render_marks(self.obs, options)
        rays = {}
        for opt in visible:
            delta = opt["xyz"] - self.obs.position
            distance = np.linalg.norm(delta)
            ray = tuple(np.round(delta / distance, 10))
            self.assertNotIn(ray, rays)
            rays[ray] = opt["kind"]
            if opt["kind"] == "reframe":
                self.assertGreater(delta[1], 0.)
                self.assertLessEqual(distance, self.limits.max_step_len + 1e-6)
                self.assertTrue(segment_clear(self.obs, opt["xyz"], self.limits.radius, self.limits.clearance)[0])
        self.assertEqual(rays[(0., 1., 0.)], "reframe")
        self.assertTrue(any(x > 0 and kind == "reframe" for (x, _, _), kind in rays.items()))

    def test_hidden_rear_and_failed_directions_stay_excluded(self):
        options = self.options(failed=[], fallback_view=self.obs.views["front"])
        retreats = [x["xyz"] - self.obs.position for x in options if x["kind"] == "reframe"]
        self.assertTrue(retreats)
        for x, y, _ in retreats:
            self.assertLess(x, 0.)
            self.assertGreater(abs(y), abs(x))  # 正后方不可见，仅可选侧相机覆盖的斜后方。
        failed = [(self.obs.position, np.array([0., 1., 0.]))]
        options = self.options(failed=failed, fallback_view=self.local)
        self.assertFalse(any(repeated_direction(self.obs.position, np.array(x["xyz"]), failed) for x in options))

    def test_invalid_and_blocked_live_depth_never_use_history_as_clearance(self):
        history = self.local
        world = StationaryWorld()
        world.prepare(self.obs.position, None)
        self.obs = world.observe()
        for depth in (np.nan, 1.):
            with self.subTest(depth=depth):
                for view in self.obs.views.values():
                    view.depth.fill(depth)
                self.assertEqual(self.options(failed=[], fallback_view=history), [])

    def test_no_horizontal_axis_and_valid_anchor_keep_existing_choices(self):
        self.assertEqual(self.options(failed=[], fallback_view=self.obs.views["down"]), self.options(failed=[]))
        for phase in ("global", "review", "local", "orbit"):
            args = (phase, self.obs, self.obs.position + [15., 0., 0.], [], self.limits, [])
            self.assertEqual(stage_options(*args, fallback_view=self.local), stage_options(*args))
