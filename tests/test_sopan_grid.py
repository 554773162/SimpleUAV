"""SOPAN 观测几何层。所有输入由解析深度和外参构造，无需模型或模拟器。"""

import math
import unittest

import numpy as np

from lightning_vln.core.sopan.grid import Grid
from lightning_vln.core.types import Observation, View


ORIGIN = (0., 0., 0.)


def camera(depth, p=ORIGIN, yaw=0.):
    a = math.radians(yaw) / 2
    return View(b"", np.atleast_2d(np.asarray(depth, dtype=float)), np.asarray(p),
                np.array((0., 0., math.sin(a), math.cos(a))), 90., 0)


def obs(*views):
    return Observation(np.asarray(ORIGIN), dict(enumerate(views)))


class TestSopanGrid(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(ORIGIN)

    def test_per_capture_votes_and_repeated_hits(self):
        g = self.grid
        near, far = camera(3.), camera(7.)
        g.update(0, obs(near, far))
        self.assertEqual(g.stats()["occupied"], 2)
        self.assertEqual(g.sight(ORIGIN, (3., 0., 0.)), "no_known_blocker_unverified")
        self.assertEqual(g.sight(ORIGIN, (7., 0., 0.)), "known_blocked")
        g.update(1, obs(far, far, far))
        g.update(1, obs(far))
        g.update(2, obs(far))
        self.assertEqual(g.stats()["occupied"], 2)
        g.update(3, obs(far, near))
        g.update(4, obs(far))
        g.update(5, obs(far))
        self.assertEqual(g.stats()["occupied"], 2)
        g.update(6, obs(far))
        self.assertEqual(g.stats()["occupied"], 1)
        self.assertTrue(g.clear(ORIGIN, (4., 0., 0.)))

    def test_unknown_not_free_frontier_and_domain(self):
        g = self.grid
        g.update(0, obs(camera([[math.nan, math.inf, 0, -1]])))
        self.assertFalse(g.clear(ORIGIN, ORIGIN))
        self.assertEqual(g.frontiers(ORIGIN), [])
        self.assertEqual(g.sight(ORIGIN, (5., 0., 0.)), "unknown_cells_remaining")
        g.update(1, obs(camera(16448.)))
        self.assertEqual(g.stats()["occupied"], 0)
        self.assertTrue(g.clear(ORIGIN, (50., 0., 0.)))
        self.assertFalse(g.clear(ORIGIN, (50.01, 0., 0.)))
        self.assertFalse(g.clear(ORIGIN, (0., 2., 0.)))
        self.assertFalse(g.clear(ORIGIN, (0., 0., -2.)))
        self.assertIn((50., 0., 0.), g.frontiers(ORIGIN))
        self.assertEqual(g.path(ORIGIN, (50.5, 0., 0.)), [])
        self.assertEqual(g.path((999., 0., 0.), (1., 0., 0.)), [])

    def test_radial_depth_camera_translation_and_yaw(self):
        # 2 像素宽，右像素射线 (1, 0.5, 0)，旋转后深度命中 (-1, 5, 0)。
        g = self.grid
        g.update(0, obs(camera([[0., math.sqrt(20)]], (1., 1., 0.), 90.)))
        self.assertEqual(g.stats()["occupied"], 1)
        self.assertEqual(g.clearance((-1., 5., 0.)), 0.)
        self.assertEqual(g.sight((1., 1., 0.), (-1., 5., 0.)), "no_known_blocker_unverified")
        self.assertEqual(g.sight((1., 1., 0.), (-2., 7., 0.)), "known_blocked")

    def test_swept_body_and_clearance(self):
        g = self.grid
        g.update(0, obs(camera(8.), camera(3., (0., 1., 0.))))
        self.assertAlmostEqual(g.clearance(ORIGIN), 1.6)
        self.assertTrue(g.clear(ORIGIN, (1.5, 0., 0.)))
        self.assertTrue(g.clear((5., 0., 0.), (5., 0., 0.)))
        self.assertFalse(g.clear(ORIGIN, (5., 0., 0.)))
        self.assertFalse(g.clear(ORIGIN, (1.6, 0., 0.)))
        self.assertEqual(g.path(ORIGIN, (5., 0., 0.)), [])

    def test_vertical_guard_and_unknown_gap(self):
        g = self.grid
        g.update(0, obs(camera(8.), camera(3., (0., 0., -1.5))))
        self.assertTrue(g.clear(ORIGIN, (5., 0., 0.)))
        self.assertAlmostEqual(g.clearance((3., 0., 0.)), 0.5)
        g.update(1, obs(camera(3., (0., 0., -1.))))
        self.assertFalse(g.clear(ORIGIN, (5., 0., 0.)))
        g.update(2, obs(camera(9., (0., 0., 5.))))
        self.assertTrue(g.clear((0., 0., 5.), (0., 0., 5.)))
        self.assertFalse(g.clear(ORIGIN, (0., 0., 5.)))

    def test_offset_lattice_path_and_cache_refresh(self):
        g = self.grid
        g.update(0, obs(camera(9.)))
        p = (.09, .03, .15)
        end = (4.09, .03, .15)
        route = g.path(p, end)
        self.assertEqual((route[0], route[-1]), (p, end))
        self.assertEqual(len(route), 9)
        for i, q in enumerate(route):
            self.assertTrue(g.can_step(p, i, 0))
            self.assertTrue(g.clear(q, q))
        g.update(1, obs(camera(2.5)))
        self.assertFalse(g.can_step(p, 5, 0))
        self.assertFalse(g.path(p, end))
