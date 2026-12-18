"""共视、尺度调节和无安全航点的完整策略回放。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lightning_vln.adapters.uavon.image_goal_metrics import episode_diagnostics
from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy, run_image_goal
from lightning_vln.core.image_goal.execution import Action
from test_image_policy import Script, SideWorld, binding, layout, nav, scene


def choose(action):
    def decision(state):
        return dict(action=action, waypoint_id=state["marks"][action][0], reason="repeated-guess")
    return decision


class ProgressTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.world = SideWorld()
        self.photo = self.world.frames["front"][0]
        self.limits = Limits(decisions=12, stop_distance=5.)
        self.history = History("", 4)

    def policy(self, model, **kw):
        return ImageGoalPolicy(model, self.photo, self.folder, self.limits, **kw)

    def events(self, name):
        return [e for line in (self.folder / "tools.jsonl").read_text().splitlines()
                if (e := json.loads(line))["event"] == name]

    def test_single_correspondence_activates_map_before_alignment_and_flushes_bounded_window(self):
        partial = layout("match_view")
        partial["observed_element_camera_map"][1].update(cameras=[], bbox=[], evidence="")
        partial["relative_azimuth_and_scale"] = "unseen"  # 不能让整体取景的否定覆盖局部证据
        unseen = layout("explore", shared=False)
        model = Script(unseen, choose("explore"), unseen, choose("explore"),
                       partial, choose("match_view"), unseen, choose("match_view"))
        policy = self.policy(model, scene_window=2)
        integrated = []
        original = policy.map.update

        def update(frame):
            integrated.append((frame.views["front"].timestamp, frame.position.copy()))
            return original(frame)

        with patch.object(policy.map, "update", side_effect=update):
            for i in range(4):
                self.world.xyz[1] = .03 * i
                move = policy.decide(self.history, self.world.observe(), i)
                self.assertEqual(move.action, "explore" if i < 2 else "match_view")
                self.assertEqual(policy.mapping, i >= 2)
                self.assertIsNone(policy.aligned)
                self.assertIsNone(policy.target)
                self.assertEqual(policy.revisions, 0)
                state = model.calls[-1][1]
                self.assertEqual(list(state["marks"]), [move.action])
                self.assertEqual(set(state["marks"][move.action]), set(state["mark_effects"]))
                self.assertNotIn("xyz", json.dumps(state["mark_effects"]))
        self.assertEqual([t for t, pos in integrated], [2, 3, 4])
        np.testing.assert_allclose([pos[1] for t, pos in integrated], [.03, .06, .09])
        self.assertEqual(self.events("mapping_started")[0]["replayed_steps"], [1])
        self.assertEqual(len(self.events("mapping_started")), 1)
        self.assertFalse(self.events("scene_evidence")[2]["can_align"])

    def test_history_keeps_raw_views_and_measured_motion_before_any_landmark(self):
        prompts = []

        class Capture(Script):
            def _query(self, messages, *args):
                prompts.append(messages)
                return super()._query(messages, *args)

        unseen = layout("explore", shared=False)
        model = Capture(unseen, choose("explore"), unseen, choose("explore"))
        policy = self.policy(model)
        first = self.world.observe()
        move = policy.decide(self.history, first, 0)
        self.world.xyz[:] = [.75, .5, -.25]
        self.history.record(first, move, dict(status="blocked", position_ned_m=self.world.xyz.tolist()))
        policy.decide(self.history, self.world.observe(), 1)
        self.assertFalse(policy.mapping)
        self.assertNotIn("repeated-guess", json.dumps(prompts[2:]))
        self.assertEqual(model.calls[2][1]["recent"], [
            dict(action="explore", status="blocked", displacement_ned_m=[.75, .5, -.25], height_change_m=.25)])
        self.assertEqual(sum(x["type"] == "image_url" for x in prompts[2][1]["content"]), 9)
        self.assertIn("历史实拍", json.dumps(prompts[2], ensure_ascii=False))
        self.assertIn("repeated-guess", self.events("scene")[0]["call"]["reason"])

    def test_search_budget_replans_while_unseen_without_authorizing_gate_two(self):
        unseen = layout("explore", shared=False)
        model = Script(unseen, choose("explore"), unseen, choose("explore"))
        policy = self.policy(model, search_budget=1)
        for step in range(2):
            policy.decide(self.history, self.world.observe(), step)
        self.assertFalse(policy.mapping)
        self.assertIsNone(policy.aligned)
        self.assertEqual(self.events("recovery")[0]["trigger"], "search_budget")
        self.assertIn("ascent", {m["kind"] for m in model.calls[-1][1]["mark_effects"].values()})

    def test_blocked_directions_expire_and_no_progress_replans_with_fresh_checks(self):
        model = Script(scene("explore", False), scene("explore", False))
        policy = self.policy(model)
        for step in range(2):
            obs = self.world.observe()
            move = Action("explore", "blocked", [1., 0., 0.])
            self.history.record(obs, move, dict(status="blocked", position_ned_m=obs.position.tolist()))
            policy.decide(self.history, obs, step)
        self.assertEqual(self.events("recovery")[-1]["trigger"], "no_progress")
        policy.failures.append((1, np.zeros(3), np.array([1., 0., 0.])))
        policy.step = 4
        self.assertEqual(len(policy.failed), 1)
        policy.step = 5
        self.assertFalse(policy.failed)

    def test_fragmented_then_reframed_then_bound_with_real_controller_and_metrics(self):
        split = layout("match_view")
        split["observed_element_camera_map"][1]["cameras"] = ["right"]
        split["relative_azimuth_and_scale"] = "too_close"

        def reframe(state):
            self.assertTrue(state["fragmented"])
            self.assertFalse(state["can_align"])
            key = next(k for k, v in state["mark_effects"].items() if v["kind"] == "reframe")
            return dict(action="match_view", waypoint_id=key, reason="include both structures")

        def identify(state):
            key = next(r["id"] for r in state["entities"] if r["extent"][1] < 4
                       and 3 < r["center"][0] < 4)
            return binding(key)

        model = Script(split, reframe, scene(), identify, nav("stop"), identify, nav("stop"))
        self.limits.max_step_len = 1.5
        result = run_image_goal(self.world, model, self.photo, self.folder, self.limits)
        self.assertEqual(result["status"], "stop")
        diag = episode_diagnostics(self.folder)["scene_diagnostics"]
        self.assertEqual(diag["fragmented_frames"], 1)
        self.assertEqual(diag["first_shared_iteration"], 0)
        self.assertEqual(diag["mapping_start_iteration"], 0)
        self.assertEqual(diag["alignment_iteration"], 1)
        self.assertEqual(diag["choices"]["explore"], 0)
        self.assertEqual(diag["arrivals"]["match_view"], 1)
        self.assertEqual(diag["selected_mark_kinds"], {"reframe": 1})
        self.assertEqual(diag["reached_mark_kinds"], {"reframe": 1})
        self.assertEqual(diag["calibration_count"], 2)
        self.assertGreater(diag["mapped_frames"], result["decisions"])

    def test_no_mark_rotates_then_terminates_failed_instead_of_forever_hovering(self):
        class Enclosed(SideWorld):
            def observe(self, with_rgb=True):
                obs = super().observe(with_rgb)
                for v in obs.views.values():
                    v.depth[:] = .5
                return obs

        world = Enclosed()
        model = Script(*[layout("explore", shared=False) for _ in range(self.limits.decisions)])
        result = run_image_goal(world, model, self.photo, self.folder, self.limits)
        self.assertEqual(result["status"], "scene_stalled")
        self.assertEqual(len(world.headings), 2)
        self.assertLess(result["decisions"], self.limits.decisions)
        self.assertEqual(result["travel_m"], 0.)
        self.assertEqual(result["mapped_frames"], 0)
        self.assertFalse(self.events("alignment"))
        self.assertFalse(self.events("stop_request"))

    def test_turn_restores_translation_despite_previous_blocked_steps(self):
        unseen = layout("explore", False)
        model = Script(unseen, unseen, choose("explore"))
        policy = self.policy(model)
        policy.memory.stalled = 3
        self.history.feedback = dict(status="blocked")
        turn = policy.decide(self.history, self.world.observe(), 3)
        self.assertEqual(turn.action, "recovery_turn")
        self.history.feedback = dict(status="recovery_turned")
        move = policy.decide(self.history, self.world.observe(), 4)
        self.assertEqual(move.action, "explore")
        self.assertIsNotNone(move.waypoint_id)
        self.assertFalse(policy.mapping)

    def test_invalid_layout_does_not_spin_or_open_gates(self):
        model = Script(*[{} for _ in range(self.limits.decisions)])
        result = run_image_goal(self.world, model, self.photo, self.folder, self.limits)
        self.assertEqual(result["status"], "scene_stalled")
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(result["mapped_frames"], 0)
        self.assertFalse(self.world.headings)
        self.assertFalse(self.events("alignment"))

    def test_aligned_at_limit_cannot_offer_an_unexecutable_movement(self):
        model = Script(scene("match_view"), scene("align"), binding(1), nav("stop"))
        policy = self.policy(model, alignment_budget=1)
        policy.decide(self.history, self.world.observe(), 0)
        policy.decide(self.history, self.world.observe(), 1)
        _, last = [s for phase, s in model.calls if phase == "image_goal_scene"]
        self.assertEqual(last["marks"], {})
        self.assertFalse(policy.fallback)
