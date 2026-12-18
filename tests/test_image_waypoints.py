"""观察航点只做位移采样和实际通行检查。"""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from lightning_vln.core.image_goal.waypoints import observation_waypoints
from lightning_vln.core.types import Observation, View


def camera_rig(depth=60., position=(0., 0., 0.)):
    q = 2 ** -0.5
    quaternions = {"front": [0, 0, 0, 1], "left": [0, 0, -q, q],
                   "right": [0, 0, q, q], "down": [0, -q, 0, q]}
    pos = np.array(position, float)
    return Observation(pos, {
        name: View(b"", np.full((32, 32), depth), pos.copy(), np.array(rot), 90., 1)
        for name, rot in quaternions.items()})


def instance(identifier, center):
    return SimpleNamespace(id=identifier, points=np.array([center], float),
                           center=np.array(center, float))


def propose(obs, *objects):
    return observation_waypoints(obs, {obj.id: obj for obj in objects}, objects[0].id,
                                 max_step=4., radius=.25, clearance=.15, max_depth=100.)


class WaypointTests(unittest.TestCase):
    def test_one_endpoint_per_ray_without_predictions_or_straight_approach(self):
        obs = camera_rig(position=(9., 5., -8.))
        options = propose(obs, instance(1, [15, 5, -8]))
        json.dumps(options, allow_nan=False)
        self.assertTrue(options)
        directions = set()
        for item in options:
            self.assertEqual(set(item), {"xyz", "path_m"})
            move = item["xyz"] - obs.position
            self.assertAlmostEqual(np.linalg.norm(move), item["path_m"])
            self.assertTrue(0 < item["path_m"] <= 4.)
            self.assertNotEqual(move[1], 0.)
            directions.add(tuple(np.round(move / item["path_m"], 6)))
        self.assertEqual(len(directions), len(options))
        self.assertIn((0., -1., 0.), directions)
        self.assertIn((0., 1., 0.), directions)
        self.assertTrue(any(x > 0 for x, _, _ in directions))

    def test_observed_obstacle_shortens_one_side_without_duplicate_marks(self):
        target = instance(1, [6, 0, 0])
        for obstacle, wanted in [(6., [4.]), (3., [2.]), (1., [])]:
            with self.subTest(obstacle=obstacle):
                items = propose(camera_rig(), target, instance(2, [0, obstacle, 0]))
                lateral = [y for x, y, z in (r["xyz"] for r in items) if x == z == 0]
                self.assertEqual(lateral, [-4., *wanted])

    def test_live_depth_limits_sideways_travel(self):
        obs = camera_rig()
        obs.views["right"].depth.fill(3.)
        items = propose(obs, instance(1, [6, 0, 0]))
        lateral = [y for x, y, z in (r["xyz"] for r in items) if x == z == 0]
        self.assertEqual(lateral, [-4., 2.])

    def test_invalid_depth_and_obstacles_block_flight(self):
        for d in (0., .2, np.nan):
            self.assertEqual(propose(camera_rig(d), instance(1, [5, 0, 0])), [])

    def test_descent_only_if_view_changes_and_downward_path_is_observed(self):
        def descents(obs, target):
            return [z for x, y, z in (r["xyz"] for r in propose(obs, target)) if x == y == 0]
        obs = camera_rig()
        target = instance(1, [6, 0, 9])
        self.assertEqual(descents(obs, target), [4.])
        self.assertEqual(descents(obs, instance(1, [0, 0, 9])), [])
        del obs.views["down"]
        self.assertEqual(descents(obs, target), [])

    def test_nominal_region_is_not_a_measured_obstacle(self):
        self.assertTrue(propose(camera_rig(), instance(-1, [.1, 0, 0])))
        self.assertEqual(propose(camera_rig(), instance(1, [.1, 0, 0])), [])

    def test_no_offset_from_missing_or_invalid_target(self):
        for center in ([0, 0, 0], [np.nan, 0, 0]):
            self.assertEqual(propose(camera_rig(), instance(1, center)), [])
        self.assertEqual(observation_waypoints(camera_rig(), {}, 12, max_step=4., radius=.25,
                                                clearance=.15, max_depth=100.), [])


if __name__ == "__main__":
    unittest.main()
