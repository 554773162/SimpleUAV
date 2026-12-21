"""CPU checks with calibrated planar depth and supplied foreground masks."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from lightning_vln.core.geometry import rays
from lightning_vln.core.sopan.objects import Objects, height_delta
from lightning_vln.core.types import Observation, View


def observation(distance=10.1, position=(0., 0., 0.), yaw=0.):
    pos = np.asarray(position, dtype=float)
    a = math.radians(yaw)/2
    view = View(b"", np.ones((64, 64)), pos,
                np.array([0., 0., math.sin(a), math.cos(a)]), 90., 0)
    view.depth = distance / rays(view)[..., 0]
    return Observation(pos, {"front": view})


def box_mask(view, box):
    x, y, r, b = map(int, box)
    mask = np.zeros_like(view.depth, dtype=bool)
    mask[y:b, x:r] = True
    return mask


def proposal(box=(29, 29, 35, 35)):
    return dict(camera_id="front", id="front:0", bbox_xyxy=list(box))


def verdict(decision="accept", key="c0"):
    return dict(id=key, decision=decision,
                visible_matches=["detail"] if decision == "accept" else [],
                visible_conflicts=["wrong detail"] if decision == "reject" else [],
                unobserved_attributes=[])


class OpenGrid:
    def path(self, start, end):
        return [start, end]

    def clear(self, start, end):
        return True

    def sight(self, start, end):
        return "known_clear"

    def clearance(self, p):
        return None


class TestObjects(unittest.TestCase):
    def setUp(self):
        self.obj = Objects(box_mask)
        self.obs = observation()

    def review(self, capture=0, obs=None, decision="accept"):
        obs = obs or self.obs
        self.obj.update(capture, obs, [proposal()])
        self.assertEqual(self.obj.reviewable(capture, obs), [{**proposal(), "id": "c0"}])
        self.obj.verify(capture, [verdict(decision)])

    def test_radial_depth_original_box_and_margin(self):
        self.obj = Objects(box_mask, public_extent_m=2.)
        self.obj.update(0, self.obs, [proposal((29.1, 29.1, 35.1, 35.1))])
        m = self.obj.tracks["c0"].measured
        np.testing.assert_allclose(m.support.center, [10.1, 0., 0.])
        self.assertAlmostEqual(m.source.depth, 10.1)
        self.assertAlmostEqual(m.box[0], 29.1)
        ranges = self.obs.views["front"].depth[29:35, 29:35]
        r = np.median(ranges)
        self.assertAlmostEqual(m.margin, math.sqrt(3)/4 + .02*r +
                               .5*np.median(abs(ranges-r)) + 2.)
        self.assertFalse(self.obj.can_stop(self.obs))

    def test_sparse_box_layer_is_only_for_inspection(self):
        obj = Objects(lambda view, box: np.zeros_like(view.depth, bool))
        obj.update(0, self.obs, [proposal()])
        self.assertEqual(obj.tracks["c0"].measured.issues, ("box_depth",))
        self.assertEqual(obj.reviewable(0, self.obs), [])
        with self.assertRaises(ValueError):
            obj.verify(0, [verdict()])
        goal = obj.goal(OpenGrid(), self.obs)
        self.assertIn(goal.purpose, ("view", "scale"))
        self.assertFalse(obj.can_stop(self.obs))
        obj = Objects(box_mask)
        self.obs.views["front"].depth[:] = np.nan
        obj.update(0, self.obs, [proposal()])
        self.assertFalse(obj.tracks)

    def test_minimum_points_and_review_distance(self):
        self.obj.update(0, self.obs, [proposal((31, 31, 33, 34))])
        self.assertFalse(self.obj.tracks)
        self.obj.update(1, self.obs, [proposal((31, 30, 33, 34))])
        self.assertEqual(len(self.obj.reviewable(1, self.obs)), 1)
        far = observation(22.1)
        self.obj.update(2, far, [proposal()])
        self.assertFalse(self.obj.reviewable(2, far))

    def test_original_rgb_different_resolution(self):
        def mask(view, box):
            mask = np.zeros((128, 128), dtype=bool)
            mask[58:70, 58:70] = True
            return mask

        obj = Objects(mask)
        obj.update(0, self.obs, [proposal((58, 58, 70, 70))])
        m = obj.tracks["c0"].measured
        self.assertEqual(m.source.size, (64, 64))
        self.assertEqual(m.box, (58, 58, 70, 70))
        np.testing.assert_allclose(m.support.center, (10.1, 0., 0.))

    def test_qualification_issues_are_not_confirmations(self):
        def disconnected(view, box):
            mask = box_mask(view, box)
            mask[31:33] = False
            return mask

        for issue in ("trim", "invalid_depth", "edge", "multilayer", "disconnected"):
            with self.subTest(issue=issue):
                obs = observation()
                depth = obs.views["front"].depth
                box = proposal()
                if issue == "trim":
                    depth[29:31, 29:35] += 10
                elif issue == "invalid_depth":
                    depth[29, 29] = 0.
                elif issue == "edge":
                    box = proposal((0, 29, 6, 35))
                elif issue == "multilayer":
                    depth[29:32, 29:35] += 4
                obj = Objects(disconnected if issue == "disconnected" else box_mask)
                obj.update(0, obs, [box])
                self.assertIn(issue, obj.tracks["c0"].measured.issues)
                self.assertEqual(obj.reviewable(0, obs), [])

    def test_close_proposals_with_disjoint_voxels_do_not_merge(self):
        self.obj.update(0, self.obs, [proposal((27, 30, 30, 34)), proposal((32, 30, 35, 34))])
        self.assertEqual(len(self.obj.tracks), 2)
        self.obj.update(1, self.obs, [proposal((27, 30, 35, 34))])
        self.assertEqual(len(self.obj.tracks), 3)  # Ambiguous match.

    def test_limit_and_transactional_evidence(self):
        boxes = [proposal((x, 30, x+4, 34)) for x in range(8, 57, 10)]
        self.obj.update(0, self.obs, boxes)
        rows = self.obj.reviewable(0, self.obs)
        self.assertEqual(len(rows), 4)
        results = [verdict(key=row["id"]) for row in rows]
        results[-1]["visible_matches"].clear()
        with self.assertRaises(ValueError):
            self.obj.verify(0, results)
        self.assertFalse(self.obj.can_stop(self.obs))
        with self.assertRaises(ValueError):
            self.obj.verify(1, results)

    def test_review_novelty_and_accepted_identity(self):
        self.review()
        side = observation(10.1, (10.1, -10.1, 0.), 90)
        self.obj.update(1, side, [proposal()])
        self.assertFalse(self.obj.reviewable(1, side))
        self.review(2, side, "uncertain")
        self.assertTrue(self.obj.can_stop(side))
        self.obj.update(3, self.obs, [])
        self.assertFalse(self.obj.reviewable(3, self.obs))
        self.assertTrue(self.obj.can_stop(self.obs))
        self.review(4, self.obs, "reject")
        self.assertTrue(self.obj.tracks["c0"].disputed)
        self.assertFalse(self.obj.can_stop(self.obs))

    def test_scale_gain_review_and_rejection(self):
        self.review(decision="uncertain")
        closer = observation(7.1, (3., 0., 0.))
        self.obj.update(4, closer, [proposal()])
        self.assertFalse(self.obj.reviewable(4, closer))
        self.review(5, closer, "reject")
        self.assertIsNone(self.obj.goal(OpenGrid(), closer))

    def test_inspection_budget_and_freshness(self):
        self.obj.update(0, self.obs, [proposal()])
        t = self.obj.tracks["c0"]
        self.assertTrue(t.active(30))
        self.assertFalse(t.active(31))
        for i in range(18):
            self.obj.update(i, self.obs, [proposal()])
            self.obj.record_action(SimpleNamespace(support=t.measured.support))
        self.assertFalse(t.active(37))
        self.assertTrue(t.active(38))

    def test_guarded_approach_is_not_an_automatic_stop(self):
        obs = observation(19.)
        self.review(obs=obs)
        self.assertFalse(self.obj.can_stop(obs))
        blocked = SimpleNamespace(path=lambda a, b: [])
        self.assertIsNone(self.obj.goal(blocked, obs))
        goal = self.obj.goal(OpenGrid(), obs)
        self.assertEqual(goal.purpose, "approach")
        self.assertTrue(goal.complete)
        self.assertFalse(self.obj.can_stop(obs))
        self.assertTrue(self.obj.can_stop(observation(position=np.array(goal.path[-1])-[.24, 0, 0])))
        self.obj.update(1, obs, [])
        self.assertTrue(self.obj.can_stop(observation(position=goal.path[-1])))

    def test_height(self):
        self.assertEqual(height_delta(6., .65), 3.)
        self.assertEqual(height_delta(17., .7), -2.)
        self.assertEqual(height_delta(8.5, .7), 0.)
        self.assertEqual(height_delta(16.5, .7), 0.)
        self.assertEqual(height_delta(20., .649), 0.)
        self.assertEqual(height_delta(20., .8, binding=False), 0.)
        self.assertEqual(height_delta(20., .8, ground=False), 0.)
        self.assertEqual(height_delta(float("nan"), .8), 0.)
