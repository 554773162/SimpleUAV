"""Exercise the investigation state machine with deterministic endpoint proposals."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from lightning_vln.core.sopan import planner
from lightning_vln.core.sopan.search import Search, key
from lightning_vln.core.sopan.types import Goal, Primitive, Source, Support
from lightning_vln.core.types import Observation, View


def observation(x=0.):
    p = np.array([x, 0., 0.])
    image = View(b"", np.full((20, 20), 10. - x), p, np.array([0., 0., 0., 1.]), 90., 0)
    return Observation(p, {"front": image})


def option(purpose="scale", uid="S", complete=True):
    s = Source(0, "front", (0., 0., 0.), 0., (10, 10), (20, 20), 90., 10.)
    x = (10., 0., 0.)
    support = Support(uid, "q", x, x, x, (s,), .8, ((10, 0, 0),))
    conditions = dict(length_m=5., translations=1, turn_deg=0., turns=0,
                      scale_ratio=2., sight="unknown_cells_remaining")
    return Goal(uid, support, s, purpose, ((0., 0., 0.), (5., 0., 0.)),
                0., "front", complete, 0. if complete else 1., 5., conditions)


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.search = Search()
        self.grid = Mock()
        self.grid.sight.return_value = "known_blocked"
        self.motion = Mock()
        self.motion.primitive.return_value = Primitive("move_forward", 2.)
        self.motion.arrived.return_value = False
        self.vlm = Mock()
        self.vlm.describe.return_value = [dict(
            view_id="0:front", summary="context",
            scene_cues=[dict(scope="support_local", support_refs=[ref]) for ref in ("S", "T")])]
        self.vlm.select.side_effect = lambda packet: {
            "option_id": packet["observation_options"][0]["option_id"]}
        self.audit = {}

    def choose(self, capture, *goals):
        with patch.object(planner, "menu", return_value=list(goals)):
            return self.search.choose(self.grid, observation(), capture, self.motion, {}, [],
                                      {0: observation().views}, {}, self.vlm, self.audit)

    def act(self, goal, capture, status="executed", x=0.):
        self.search.record_action(goal)
        self.search.observe(self.grid, observation(x), capture, self.motion, goal,
                            dict(status=status, travel_m=x))

    def test_persistent_local_and_regional_action_limits(self):
        for purpose, limit in (("scale", 5), ("region", 6)):
            proposed = option(purpose)
            current, _ = self.choose(0, proposed)
            for i in range(1, limit + 1):
                self.act(current, i)
                next_goal, _ = self.choose(i, proposed)
                if i < limit:
                    self.assertIs(next_goal, current)
                else:
                    self.assertIsNone(next_goal)
            self.assertEqual(self.search.budgets[key(current)].actions, limit)
        self.assertEqual(self.vlm.select.call_count, 2)

    def test_progress_legs_pin_original_source_and_use_fresh_pose(self):
        goal, _ = self.choose(0, option("view", complete=False))
        self.motion.arrived.return_value = True
        with patch.object(planner, "local_goal", return_value=goal) as replan:
            for i in range(1, 4):
                self.act(goal, i, x=i)
                if i < 3:
                    grid, obs, support, purpose, source = replan.call_args.args
                    self.assertIs(grid, self.grid)
                    self.assertEqual(obs.position[0], i)
                    self.assertIs(support, goal.support)
                    self.assertEqual(purpose, "view")
                    self.assertIs(source, goal.source)
                    self.assertIs(self.choose(i)[0], goal)
            self.assertEqual(replan.call_count, 2)
        self.assertIsNone(self.search.active)
        self.assertIsNone(self.choose(4, goal)[0])
        self.assertEqual(self.search.budgets[key(goal)].progress, 3)

    def test_arriving_at_obscured_region_does_not_start_local_search(self):
        goal, _ = self.choose(0, option("region", complete=False))
        self.motion.arrived.return_value = True
        self.act(goal, 1, x=5.)
        self.assertIsNone(self.search.active)
        self.assertEqual(self.search.feedback[-1]["achieved_projection"]["sight"], "known_blocked")
        self.assertEqual(self.search.budgets[key(goal)].progress, 0)

    def test_interruption_separates_achieved_from_predicted(self):
        goal, _ = self.choose(0, option())
        predicted = dict(goal.conditions)
        self.act(goal, 1, "blocked", x=2.)
        self.assertIsNone(self.search.active)
        actual = self.search.feedback[0]["achieved_projection"]
        self.assertAlmostEqual(actual["scale_ratio"], 10/8)
        self.assertEqual(actual["sight"], "known_blocked")
        self.assertEqual(goal.conditions, predicted)
        self.assertFalse(self.search.budgets[key(goal)].completed)
        self.choose(1, option())
        packet = self.audit["packet"]
        self.assertEqual(packet["working_memory"][0]["actions"], 1)
        self.assertEqual(packet["observation_feedback"][0]["travel_m"], 2.)
        self.assertEqual(packet["observation_options"][0]["predicted"], predicted)

    def test_unprojectable_capture_does_not_inherit_expected_view(self):
        goal, _ = self.choose(0, option())
        self.act(goal, 1, "blocked", x=11.)
        self.assertEqual(self.search.feedback[-1]["achieved_projection"], {})
        self.grid.sight.assert_not_called()

    def test_same_support_different_source_pixels_are_described_separately(self):
        local, region = option(), option("region")
        other = replace(region.source, pixel=(14, 10))
        region = replace(region, source=other, support=replace(region.support, sources=(other,)))
        self.choose(0, local, region)
        self.assertEqual(self.vlm.describe.call_count, 2)
        self.assertEqual(len(self.search.descriptions), 2)

    def test_contract_binds_feedback_to_exact_support_and_scope(self):
        goal, _ = self.choose(0, option())
        self.act(goal, 1, "blocked")
        region, _ = self.choose(1, option("region"))
        self.act(region, 2, "blocked")
        self.choose(2, option("view"), option(uid="T"))
        packet = self.audit["packet"]
        a, b = packet["support_relations"]["assessment_contracts"]
        self.assertEqual(a["local_feedback_refs"], ["F1"])
        self.assertEqual(a["context_feedback_refs"], ["F2"])
        self.assertEqual(b["local_feedback_refs"], [])
        self.assertEqual(b["context_feedback_refs"], [])
        for fact in packet["facts"]:
            refs = [cue["support_refs"] for cue in fact["scene"]["scene_cues"]]
            self.assertEqual(refs, [[fact["support_ref"]]])

    def test_reject_stale_id_or_abstain_without_consuming_budget(self):
        self.vlm.select.side_effect = None
        self.vlm.select.return_value = {"option_id": "C0G0"}
        with self.assertRaises(ValueError):
            self.choose(2, option())
        self.vlm.select.return_value = {"option_id": None}
        self.assertEqual(self.choose(3, option()), (None, None))
        self.assertFalse(self.search.budgets)
        self.assertIsNone(self.search.active)

    def test_unexecutable_leg_interrupts_without_reoffering_same_task(self):
        goal, _ = self.choose(0, option())
        self.act(goal, 1)
        self.motion.primitive.side_effect = [None, Primitive("turn_left", 30.)]
        alternative, _ = self.choose(1, option(), option("view"))
        self.assertEqual(alternative.purpose, "view")
        self.assertEqual(len(self.audit["packet"]["observation_options"]), 1)
        self.assertEqual(self.search.budgets[key(goal)].actions, 1)

    def test_reached_blocked_projection_cannot_certify_completion(self):
        goal, _ = self.choose(0, option())
        self.motion.arrived.return_value = True
        with patch.object(planner, "local_goal", return_value=None):
            self.act(goal, 1, x=5.)
        self.assertFalse(self.search.budgets[key(goal)].completed)

    def test_completed_local_support_does_not_reopen_on_new_endpoint(self):
        self.grid.sight.return_value = "no_known_blocker_unverified"
        goal, _ = self.choose(0, option())
        self.motion.arrived.return_value = True
        self.act(goal, 1, x=5.)
        updated = replace(goal, id="other", path=((5., 0., 0.), (6., 0., 0.)))
        self.assertEqual(self.choose(1, updated), (None, None))
        self.assertEqual(self.choose(2, option("view"))[0].purpose, "view")
