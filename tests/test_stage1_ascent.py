"""复现全航段可见、首个控制步前瞻截面部分出界的情况。"""
import unittest

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import rotation, segment_clear
from lightning_vln.core.image_goal.recovery import recovery_options
from lightning_vln.core.image_goal.stage1_ascent import prepare_ascents
from test_image_replay import StationaryWorld


class AscentTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits()
        self.start = np.array([2., -1., -8.])
        world = StationaryWorld()
        world.prepare(self.start, None)
        self.obs = world.observe()
        for name, view in self.obs.views.items():
            view.depth = np.full((256, 256), 285., dtype=np.float32)
            if name != "down":
                view.position = self.start + .5 * rotation(view.quaternion)[:, 0]
        self.ascent = recovery_options(self.obs, [], self.limits, "move")[0]
        self.delta = self.ascent["xyz"] - self.start

    def pitch_down(self):
        # 同时旋转机上四路相机和安装偏移，模拟机身向下俯仰 4°。
        angle = np.deg2rad(-4.) / 2
        s, c = np.sin(angle), np.cos(angle)
        matrix = rotation([0, s, 0, c])
        for view in self.obs.views.values():
            x, y, z, w = view.quaternion
            view.quaternion = np.array([c*x+s*z, c*y+s*w, c*z-s*x, c*w-s*y])
            view.position = self.start + matrix @ (view.position - self.start)

    def clear(self, delta, first=False):
        if first:
            delta = delta / np.linalg.norm(delta) * self.limits.speed * self.limits.control_dt
        return segment_clear(self.obs, self.start + delta, self.limits.radius, self.limits.clearance)[0]

    def test_keep_original_if_both_checks_pass(self):
        self.assertTrue(self.clear(self.delta))
        self.assertTrue(self.clear(self.delta, first=True))
        result = prepare_ascents(self.obs, [self.ascent], self.limits, [])
        self.assertEqual(result, [self.ascent])
        np.testing.assert_allclose(result[0]["xyz"], self.start + self.delta)

    def test_interrupted_climb_changes_next_offer_not_execution(self):
        self.assertTrue(self.clear(self.delta, first=True))
        adjusted, = prepare_ascents(self.obs, [self.ascent], self.limits, [], interrupted=True)
        self.assertTrue(adjusted["reduced_slope"])
        actual = adjusted["xyz"] - self.start
        self.assertLess(self.delta[2], actual[2])
        self.assertLess(actual[2], 0.)
        self.assertTrue(self.clear(actual))
        self.assertTrue(self.clear(actual, first=True))
        for view in self.obs.views.values():
            view.depth.fill(np.nan)
        self.assertEqual(prepare_ascents(self.obs, [self.ascent], self.limits, [], interrupted=True), [])

    def test_shallower_alternative_keeps_length_and_bearing(self):
        self.pitch_down()
        self.assertTrue(self.clear(self.delta))
        self.assertFalse(self.clear(self.delta, first=True))
        for kind in ("ascent", "reframe"):
            original = dict(self.ascent, kind=kind)
            adjusted, = prepare_ascents(self.obs, [original], self.limits, [])
            self.assertEqual(adjusted["kind"], kind)
            np.testing.assert_allclose(original["xyz"], self.start + self.delta)
            actual = adjusted["xyz"] - self.start
            expected = self.delta * [1., 1., .5]
            expected *= np.linalg.norm(self.delta) / np.linalg.norm(expected)
            np.testing.assert_allclose(actual, expected)
            self.assertTrue(self.clear(actual))
            self.assertTrue(self.clear(actual, first=True))
            failed = [(self.start, actual / np.linalg.norm(actual))]
            self.assertEqual(prepare_ascents(self.obs, [original], self.limits, failed), [])

    def test_first_step_alone_insufficient_and_no_blind_ascent(self):
        for view in self.obs.views.values():
            view.depth.fill(5.5)
        self.assertTrue(self.clear(self.delta, first=True))
        self.assertFalse(self.clear(self.delta))
        self.assertEqual(prepare_ascents(self.obs, [self.ascent], self.limits, []), [])
        for view in self.obs.views.values():
            view.depth.fill(np.nan)
        self.assertEqual(prepare_ascents(self.obs, [self.ascent], self.limits, []), [])

    def test_ignore_other_moves_and_reject_oversized_or_vertical_ascents(self):
        other = [dict(self.ascent, kind="backtrack"),
                 dict(self.ascent, kind="reframe", xyz=(self.start + [2., 0., 0.]).tolist())]
        vertical = dict(self.ascent, xyz=(self.start + [0., 0., -3.]).tolist())
        oversized = dict(self.ascent, xyz=(self.start + 2 * self.delta).tolist())
        self.assertEqual(prepare_ascents(self.obs, [vertical, *other, oversized], self.limits, []), other)
