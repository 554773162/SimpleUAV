import math
import unittest
from dataclasses import replace

import numpy as np

from lightning_vln.core.sopan.grid import Grid
from lightning_vln.core.sopan.planner import face_yaw, local_goal, measure, menu
from lightning_vln.core.sopan.types import Source, Support
from lightning_vln.core.types import Observation, View


def observe(pos=(0., 0., 0.), yaw=0., right=False):
    def camera(heading):
        rad = math.radians(heading) / 2
        q = np.array([0., 0., math.sin(rad), math.cos(rad)])
        return View(b"", np.full((100, 100), 10.), np.array(pos), q, 90., 0)

    views = {"front": camera(yaw)}
    if right:
        views["right"] = camera(yaw + 90.)
    return Observation(np.array(pos), views)


def support(x=(10., 0., 0.), uid="s", score=.8):
    src = Source(1, "front", (0., 0., 0.), 0., (50, 50), (100, 100), 90., 10.)
    return Support(uid, "target", x, x, x, (src,), score, ((10, 0, 0),))


class Free:
    def __init__(self):
        self.sights = 0

    def clear(self, a, b):
        return True

    def sight(self, a, b):
        self.sights += 1
        return "unknown_cells_remaining"

    def clearance(self, p):
        return None

    def frontiers(self, start):
        return [(9., 1., 0.), (8.5, 1., 0.), (6., 1., 0.), (30., 1., 0.)]

    def path(self, start, end):
        return [start, end]


class TestSopanPlanner(unittest.TestCase):
    def test_real_grid_routes_pass_continuous_guard(self):
        obs = observe(right=True)
        grid = Grid(obs.position)
        grid.update(1, obs)
        goals = menu(grid, obs, {"road": [support()]}, [support()], set())
        self.assertEqual({g.purpose for g in goals}, {"region", "scale", "view"})
        for goal in goals:
            for a, b in zip(goal.path, goal.path[1:]):
                self.assertTrue(grid.clear(a, b))

    def test_scale_search_and_measure(self):
        grid = Free()
        start = (.1, .2, .3)
        goal = local_goal(grid, observe(start), support(), "scale")
        self.assertTrue(goal.complete)
        self.assertEqual(goal.path[0], start)
        self.assertGreaterEqual(goal.conditions["scale_ratio"], 1.2)
        self.assertEqual(goal.conditions["sight"], "unknown_cells_remaining")
        self.assertEqual(goal.conditions["translations"], 1)
        self.assertAlmostEqual(goal.cost, goal.conditions["length_m"] + 3.)
        for a, b in zip(goal.path, goal.path[1:]):
            self.assertAlmostEqual(math.dist(a, b), .5)
            self.assertEqual(b[2], start[2])
        achieved = measure(observe(goal.path[-1], goal.yaw), goal)
        self.assertAlmostEqual(achieved["scale_ratio"], goal.conditions["scale_ratio"])
        self.assertEqual(achieved["pixel_depth_m"], 10.)
        self.assertNotIn("sight", achieved)
        self.assertEqual(measure(observe(goal.path[-1], goal.yaw+180), goal), {})
        self.assertAlmostEqual(measure(observe(), goal)["scale_ratio"], 1.)

    def test_view_reference_and_deficit(self):
        goal = local_goal(Free(), observe(), support(), "view")
        self.assertTrue(goal.complete)
        self.assertGreaterEqual(goal.conditions["angle_deg"], 25.)
        self.assertTrue(7. <= goal.conditions["range_m"] <= 13.)
        self.assertAlmostEqual(measure(observe(), goal)["deficit"], math.radians(25)*10.)
        source = replace(goal.source, position=(10., 0., -2.))
        self.assertIsNone(local_goal(Free(), observe(), goal.support, "view", source))

    def test_actual_camera_origin_and_rig_rotation(self):
        obs = observe(right=True)
        obs.views["right"].position += [0., 1., 0.]
        goal = local_goal(Free(), obs, support((0., 11., 0.)), "scale")
        self.assertEqual(goal.camera, "right")
        self.assertEqual(goal.yaw, 0.)
        self.assertAlmostEqual(measure(obs, goal)["scale_ratio"], 1.)
        self.assertAlmostEqual(face_yaw(obs, (0., 0., 0.), (-3., 0., 0.), "right"), 90.)

    def test_incomplete_progress_and_segment_guard(self):
        grid = Free()
        grid.clear = lambda a, b: b[1] == 0. and 0 <= b[0] <= 1.
        goal = local_goal(grid, observe(), support(), "scale")
        self.assertFalse(goal.complete)
        self.assertEqual(goal.path[-1], (1., 0., 0.))
        self.assertAlmostEqual(goal.deficit, 10 * (1.2 - 10/9))
        grid.clear = lambda a, b: a == b or b == (.5, 0., 0.)
        self.assertIsNone(local_goal(grid, observe(), support(), "scale"))

    def test_known_blocker_and_no_free_progress(self):
        grid = Free()
        grid.clear = lambda a, b: b[1] == 0. and 0 <= b[0] <= 3.
        grid.sight = lambda a, b: "known_blocked" if a[0] else "unknown_cells_remaining"
        self.assertIsNone(local_goal(grid, observe(), support(), "scale"))

    def test_search_bounded_when_only_progress_exists(self):
        grid = Free()
        original = grid.sight

        def blocked(a, b):
            original(a, b)
            return "known_blocked"

        grid.sight = blocked
        goal = local_goal(grid, observe(), support(), "scale")
        self.assertFalse(goal.complete)
        self.assertAlmostEqual(goal.deficit, 10.)
        self.assertEqual(grid.sights, 4095)  # 支撑点与机身重合时无有效投影

    def test_semantic_search_holds_height_but_object_inspection_can_descend(self):
        grid = Free()
        grid.clear = lambda a, b: b[0] == b[1] == 0.
        s = support((7., 0., 8.))
        self.assertIsNone(local_goal(grid, observe(), s, "scale"))
        target = replace(s, query="object")
        goal = local_goal(grid, observe(), target, "scale", vertical=True)
        self.assertGreaterEqual(goal.conditions["scale_ratio"], 1.25)
        self.assertEqual(goal.path[-1], (0., 0., 1.5))
        self.assertEqual(goal.conditions["angle_deg"], 0.)
        inflated = replace(target, high=(7., 8., 8.))
        self.assertIsNone(local_goal(grid, observe(), inflated, "scale", vertical=True))

    def test_clearance_penalty_selects_longer_guarded_route(self):
        grid = Free()
        grid.clearance = lambda p: 3. if p == (3., 0., 0.) else 0.
        goal = local_goal(grid, observe(), support(), "scale")
        self.assertEqual(goal.path[-1], (3., 0., 0.))
        self.assertEqual(goal.cost, 3.)

    def test_menu_bounds_cost_and_exclusion(self):
        s = support()
        local = [s, s, support((7., 3., 0.), "t", .79), support((8., -2., 0.), "u", .78)]
        regions = {"road": [s], "water": [s]}
        goals = menu(Free(), observe(), regions, local, {("s", "view")})
        self.assertEqual(len(goals), 5)
        self.assertEqual(len({g.id for g in goals}), 5)
        self.assertEqual(goals, menu(Free(), observe(), regions, local, {("s", "view")}))
        regional = [g for g in goals if g.purpose == "region"]
        self.assertEqual({g.path[-1][0] for g in regional}, {6., 9.})
        self.assertIn("scale-s", [g.id for g in goals])
        self.assertNotIn("view-s", [g.id for g in goals])
        self.assertEqual(menu(Free(), observe(), regions, [], {("s", "region")}), [])


if __name__ == "__main__":
    unittest.main()
