"""原地扫描应处理跨镜头接缝、视场与实际执行失败。"""
from io import StringIO
import json
import unittest
from unittest.mock import Mock

import numpy as np

from lightning_vln.core.image_goal.marks import _pixel
from lightning_vln.core.image_goal.recovery import scan_heading, turn_for_scan
from test_image_replay import StationaryWorld, layout


def yaw(degrees):
    angle = np.deg2rad(degrees / 2)
    return np.array([0., 0., np.sin(angle), np.cos(angle)])


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.world = StationaryWorld()
        self.start = np.array([1., 2., -4.])
        self.world.prepare(self.start, None)
        self.world.face = Mock(return_value=True)
        self.world.hold = Mock()
        self.obs = self.world.observe()
        self.report = layout("match_view")
        self.a, self.b = self.report["observed_element_camera_map"]
        self.a.update(cameras=["front"], bbox=[750, 400, 850, 600])
        self.b.update(cameras=["right"], bbox=[150, 400, 250, 600])

    def test_joint_heading_from_adjacent_views_and_world_yaw(self):
        for origin in [0., 135., -155.]:
            with self.subTest(origin=origin):
                self.obs.views["front"].quaternion = yaw(origin)
                self.obs.views["right"].quaternion = yaw(origin + 90.)
                direction, purpose = scan_heading(self.obs, self.report)
                self.assertEqual(purpose, "joint_frame")
                expected = np.deg2rad(origin + 45.)
                np.testing.assert_allclose(direction, [np.cos(expected), np.sin(expected), 0.], atol=1e-9)

    def test_two_fixed_landmarks_move_into_front_fov_after_selected_yaw(self):
        # 两个固定位置分别投影到前视图的 x=800 和右视图的 x=200（归一化坐标）。
        first, second = self.start + [10., 6., 0.], self.start + [6., 10., 0.]
        front, right = self.obs.views["front"], self.obs.views["right"]
        front.depth.fill(18.)  # 移除固定测试图中央的近处遮挡块。
        size = (1000, 1000)
        self.assertEqual(_pixel(front, first, size), (800, 500))
        self.assertIsNone(_pixel(front, second, size))
        self.assertEqual(_pixel(right, second, size), (200, 500))
        self.assertIsNone(_pixel(right, first, size))
        heading, purpose = scan_heading(self.obs, self.report)
        turn_for_scan(self.world, self.obs, heading, purpose, None)
        direction = self.world.face.call_args.args[0] - self.start
        after = self.world.observe().views["front"]
        after.quaternion = yaw(np.rad2deg(np.arctan2(direction[1], direction[0])))
        np.testing.assert_array_equal(after.position, front.position)
        self.assertEqual(_pixel(after, first, size), (375, 500))
        self.assertEqual(_pixel(after, second, size), (625, 500))

    def test_front_fov_must_include_outer_edges_not_only_centers(self):
        self.a["bbox"] = [420, 400, 940, 600]
        self.b["bbox"] = [60, 400, 580, 600]
        heading, purpose = scan_heading(self.obs, self.report)
        self.assertEqual(purpose, "rear")
        np.testing.assert_allclose(heading, [-1., 0., 0.])

    def test_missing_observations_and_centered_views_look_rear(self):
        self.b["cameras"] = ["front"]
        self.assertEqual(scan_heading(self.obs, self.report)[1], "rear")
        self.b.update(cameras=["right"], bbox=[])
        self.assertEqual(scan_heading(self.obs, self.report)[1], "rear")
        self.assertEqual(scan_heading(self.obs, layout(shared=False))[1], "rear")
        self.b.update(cameras=["down"], bbox=[150, 400, 250, 600])
        self.assertEqual(scan_heading(self.obs, self.report)[1], "rear")

    def test_turn_requests_exactly_one_yaw_and_brakes(self):
        heading, purpose = scan_heading(self.obs, self.report)
        trace = StringIO()
        result = turn_for_scan(self.world, self.obs, heading, purpose, trace)
        self.assertEqual(result["status"], "scan_turned")
        self.assertEqual(result["turn_toward"], "joint_frame")
        self.assertEqual(result["travel_m"], 0.)
        self.world.face.assert_called_once()
        np.testing.assert_allclose(self.world.face.call_args.args[0], self.start + heading)
        self.world.hold.assert_called_once()
        rows = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["after_yaw", "after_braking"])

    def test_failed_yaw_or_collision_never_count_as_success(self):
        heading, purpose = scan_heading(self.obs, self.report)
        self.world.face.return_value = False
        self.assertEqual(turn_for_scan(self.world, self.obs, heading, purpose, None)["status"], "yaw_not_reached")
        self.world.face.reset_mock()
        self.world.face.return_value = True
        self.world.collided = Mock(return_value=True)
        self.assertEqual(turn_for_scan(self.world, self.obs, heading, purpose, None)["status"], "collision")
        self.world.face.assert_not_called()
        self.world.collided.side_effect = [False, True]
        self.assertEqual(turn_for_scan(self.world, self.obs, heading, purpose, None)["status"], "collision")
        self.world.face.assert_called_once()
        self.assertEqual(self.world.hold.call_count, 3)
