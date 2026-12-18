"""从模型接口检查证据查询、观察选择和跨航段建图事件。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy
from test_image_policy import Script, SideWorld, binding, nav, scene, observe


class EvidenceToolTests(unittest.TestCase):
    def setUp(self):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        self.output = Path(out.name)
        self.world = SideWorld()
        self.history = History("", 2)

    def policy(self, *replies, budget=3):
        self.model = Script(scene(), *replies)
        return ImageGoalPolicy(self.model, self.world.frames["front"][0], self.output,
                               Limits(decisions=4, stop_distance=5.), verification_budget=budget)

    def test_inspection_does_not_bind_unexamined_id_or_copy_stop_authority(self):
        policy = self.policy(binding(1), nav("inspect_evidence", 2), observe)
        policy.decide(self.history, self.world.observe(), 0)
        result = self.model.calls[-1][1]["previous_result"]
        self.assertEqual(result["id"], 2)
        self.assertFalse(result["bound"])
        self.assertNotIn("stop_blockers", result)
        self.assertEqual(result["evidence"]["gaps"], ["appearance", "ownership"])
        self.assertEqual(result["evidence"]["recent"], [])
        self.assertEqual(result["evidence"]["status"], "unexamined")
        self.assertEqual(set(policy.hypotheses), {1})
        self.assertEqual(policy.target, 1)
        self.assertEqual(policy.frames, 1)

    def test_inspection_requires_an_existing_nonzero_id(self):
        for key in (0, 999, True):
            policy = self.policy(binding(1), nav("inspect_evidence", key))
            with self.subTest(key=key), self.assertRaises(ValueError):
                policy.decide(self.history, self.world.observe(), 0)

    def test_no_handwritten_advice_or_implicit_choice(self):
        def plan(state):
            result = state["previous_result"]
            self.assertTrue(result["observed_now"] and result["bound"])
            self.assertIn("identity_incomplete_or_conflicting", result["stop_blockers"])
            self.assertEqual(result["evidence"]["recent"][-1]["ownership"], "unknown")
            self.assertNotIn("suggested_need", result)
            self.assertNotIn("stop", state["allowed_actions"])
            return nav("plan_observation", 1)

        policy = self.policy(dict(binding(1), ownership="unknown"), nav("inspect_evidence", 1), plan, observe)
        action = policy.decide(self.history, self.world.observe(), 0)
        self.assertEqual(action.action, "observe")
        self.assertEqual(policy.rounds, 0)
        self.assertEqual(policy.hypotheses[1].gaps, ["ownership"])

    def test_visible_conflict_stays_rejected(self):
        rejection = dict(binding(1), action="reject", appearance="contradicted", conflict="different outline")
        policy = self.policy(rejection, nav("inspect_evidence", 1), observe)
        policy.decide(self.history, self.world.observe(), 0)
        result = self.model.calls[-1][1]["previous_result"]
        self.assertEqual(result["evidence"]["conflict"], rejection["conflict"])
        self.assertEqual(result["evidence"]["appearance"], "contradicted")
        self.assertNotIn("suggested_need", result)
        self.assertIsNone(policy.target)

    def test_budget_does_not_authorize_stop(self):
        # 用尽预算后，即使模型继续请求观察也不能绕过上限或改为自动 STOP。
        policy = self.policy(dict(binding(1), appearance="unknown"), nav("observe", waypoint_id="W1"), budget=0)
        with self.assertRaisesRegex(ValueError, "非法动作"):
            policy.decide(self.history, self.world.observe(), 0)
        state = self.model.calls[-1][1]
        self.assertNotIn("observe", state["allowed_actions"])
        self.assertNotIn("plan_observation", state["allowed_actions"])
        self.assertNotIn("stop", state["allowed_actions"])

    def test_map_changes_retains_midflight_split_after_calibration(self):
        def rebind(state):
            split = next(e for e in state["changes"] if e["kind"] == "split" and e["id"] == 1)
            return binding(split["children"][0])

        policy = self.policy(binding(1), observe, rebind, nav("map_changes"),
                             nav("map_changes"), observe)
        policy.decide(self.history, self.world.observe(), 0)
        self.world.xyz[1] = 1.
        policy.integrate(self.world.observe())  # 中途融合一帧，不调用模型
        policy.decide(self.history, self.world.observe(), 1)
        result = self.model.calls[-1][1]["previous_result"]
        self.assertEqual(result, self.model.calls[-2][1]["previous_result"])
        self.assertEqual(result["mapped_frames"], 3)
        self.assertNotIn(1, result["map_ids"])
        self.assertIn(policy.target, result["map_ids"])
        self.assertTrue(any(e["frame"] == 2 and e["kind"] == "split" and e["id"] == 1
                            for e in result["changes"]))
        self.assertFalse(policy.changes)

    def test_map_window_reports_truncation(self):
        policy = self.policy(binding(1), observe, binding(1), nav("map_changes"), observe)
        policy.decide(self.history, self.world.observe(), 0)
        initial = policy.change_count
        removals = [dict(kind="removed", id=i) for i in range(100, 200)]
        with patch.object(policy.map, "update", return_value=removals):
            policy.integrate(self.world.observe())
        policy.decide(self.history, self.world.observe(), 1)
        result = self.model.calls[-1][1]["previous_result"]
        self.assertEqual(len(result["changes"]), 64)
        self.assertEqual(result["omitted_events"], initial + 36)
        self.assertEqual(result["changes"][-1]["id"], 199)
