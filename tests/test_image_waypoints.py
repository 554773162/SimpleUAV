"""合成 NED 场景的观察航点检查。"""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from lightning_vln.core.image_goal.waypoints import _projection, coverage_span, observation_waypoints
from lightning_vln.core.types import Observation, View


def camera_rig(depth=60.):
    q = 2 ** -0.5
    quaternions = {"front": [0, 0, 0, 1], "left": [0, 0, -q, q],
                   "right": [0, 0, q, q], "down": [0, -q, 0, q]}
    return Observation(np.zeros(3), {
        name: View(b"", np.full((32, 32), depth), np.zeros(3), np.array(rot), 90., 1)
        for name, rot in quaternions.items()})


def instance(identifier, center):
    return SimpleNamespace(id=identifier, points=np.array([center], float),
                           center=np.array(center, float), coverage=[])


def propose(obs, need, *objects):
    return observation_waypoints(obs, {obj.id: obj for obj in objects}, objects[0].id, need,
                                 max_step=4., radius=.25, clearance=.15, max_depth=100.)


class WaypointTests(unittest.TestCase):
    def test_circular_baseline(self):
        self.assertEqual(coverage_span([]), 0)
        self.assertEqual(coverage_span([179, -179]), 2)
        self.assertEqual(coverage_span([0, 119, -119]), 122)
        self.assertEqual(coverage_span([359, 179, 90]), 180)

    def test_front_requires_novel_lateral_view_and_scale_prefers_approach(self):
        obs, obj = camera_rig(), instance(1, [6, 0, 0])
        obj.coverage = [180, 180 - np.degrees(np.arctan2(4, 6))]
        options = propose(obs, "front", obj)
        json.dumps(options, allow_nan=False)
        self.assertTrue(options)
        self.assertTrue(all(r["angle_increment_deg"] > 0 and abs(r["xyz"][1]) > 0
                            and 0 < r["path_m"] <= 4.00001 for r in options))
        self.assertNotIn("obs-1-right", [r["waypoint_id"] for r in options])
        self.assertEqual(propose(obs, "scale", obj)[0]["xyz"], [4., 0., 0.])

    def test_front_rejects_repeat_after_map_rounding(self):
        obj = instance(1, [6, 0, 0])
        obj.coverage = [180., 146.31]  # 从 [0, 4, 0] 观察时地图保存的方位角
        ids = [r["waypoint_id"] for r in propose(camera_rig(), "front", obj)]
        self.assertNotIn("obs-1-right", ids)
        self.assertIn("obs-1-left", ids)

    def test_parallax_from_camera_center_with_offset(self):
        obs = camera_rig()
        obs.views["front"].position = np.array([0., .5, 0.])
        obj = instance(1, [6, 0, 0])
        option = next(r for r in propose(obs, "depth", obj) if r["waypoint_id"] == "obs-1-right")
        self.assertEqual(option["camera"], "front")
        yaw = np.deg2rad(option["yaw_deg"])
        end = np.array(option["xyz"]) + .5 * np.array([-np.sin(yaw), np.cos(yaw), 0.])
        before = obs.views["front"].position - obj.center
        after = end - obj.center
        angle = np.degrees(np.arccos(before @ after / np.linalg.norm(before) / np.linalg.norm(after)))
        self.assertAlmostEqual(option["parallax_deg"], angle)
        self.assertAlmostEqual(option["angle_increment_deg"], angle)

    def test_raster_rounding_does_not_change_vertical_fov(self):
        view = camera_rig().views["front"]
        for h in (17, 19):  # 48 列栅格的高度分别向上、向下取整
            view.depth = np.full((h, 32), 8.)
            for margin in (-.001, .001):
                point = np.array([[8., 0., 8 * (h / 32 + margin)]])
                result = _projection(point, np.array([1]), 1, np.zeros(3), np.eye(3), view)
                self.assertEqual(result is not None, margin < 0)

    def test_occluder_and_background_reprojection(self):
        obs, obj = camera_rig(), instance(1, [8, 0, 0])
        occluder, background = instance(2, [4, 0, 0]), instance(3, [12, 0, 0])
        result = propose(obs, "occlusion", obj, occluder, background)
        self.assertEqual(result[0]["cleared_occluder_ids"], [2])
        self.assertGreater(result[0]["visible_area_fraction"], 0)
        self.assertTrue(all(0 <= n <= 1000 for n in result[0]["visible_bbox"]))
        self.assertFalse(any(r["xyz"] == [4., 0., 0.] for r in result))
        result = propose(obs, "overlap", obj, background)
        self.assertGreater(result[0]["separation_fraction"], result[-1]["separation_fraction"])

    def test_invalid_depth_and_obstacles_block_flight(self):
        for d in (0., .2, np.nan):
            self.assertEqual(propose(camera_rig(d), "verify", instance(1, [5, 0, 0])), [])

    def test_down_view_and_nominal_depth(self):
        obj = instance(3, [0, 0, 9])
        self.assertEqual(propose(camera_rig(), "top", obj)[0]["camera"], "down")
        obs = camera_rig()
        del obs.views["down"]
        self.assertEqual(propose(obs, "top", obj), [])
        result = propose(camera_rig(), "depth", instance(-1, [10, 0, 0]))
        self.assertTrue(result[0]["nominal"])
        self.assertGreater(result[0]["angle_increment_deg"], 0)
        self.assertGreater(result[0]["parallax_deg"], 0)

    def test_side_camera_produces_body_yaw(self):
        obs = camera_rig()
        obs.views = {k: obs.views[k] for k in ("right", "front")}
        option = propose(obs, "scale", instance(1, [0, 8, 0]))[0]
        self.assertEqual(option["camera"], "right")
        self.assertAlmostEqual(option["yaw_deg"], 0.)


if __name__ == "__main__":
    unittest.main()
