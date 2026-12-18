"""使用相同四路回放验证主实验和各项消融实际开放的动作与证据。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy, run_image_goal
from lightning_vln.core.vlm import VLM
from test_image_functions import answer
from test_image_policy import Script, SideWorld, binding, layout, nav, observe, scene


class Trace(Script):
    def __init__(self, *replies):
        super().__init__(*replies)
        self.captions = []
        self.identify_ids = []

    def _query(self, messages, schema, parser, iteration, phase, version):
        self.captions.extend(p["text"] for p in messages[1]["content"][1:] if p["type"] == "text")
        if phase == "image_goal_identify":
            self.identify_ids.append(set(schema["properties"]["id"]["enum"]))
        return super()._query(messages, schema, parser, iteration, phase, version)

    @property
    def navigation(self):
        return [state for phase, state in self.calls if phase == "image_goal_navigate"]


class VariantTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.world = SideWorld()
        self.photo = self.world.frames["front"][0]
        self.limits = Limits(decisions=4, stop_distance=5.)

    def play(self, variant, model, **kwargs):
        output = self.root / variant
        output.mkdir()
        result = run_image_goal(self.world, model, self.photo, output, self.limits,
                                variant=variant, **kwargs)
        self.assertEqual(result["status"], "stop")
        return result

    def assert_no_observation(self, state):
        self.assertNotIn("observe", state["marks"])
        self.assertNotIn("observe", state["allowed_actions"])
        self.assertNotIn("plan_observation", state["allowed_actions"])

    def test_mapping_comparisons_start_immediately_and_stop_once(self):
        for variant in ("mapping_only", "mapping_calibration"):
            with self.subTest(variant=variant):
                model = Trace(binding(1), nav("stop"))
                result = self.play(variant, model)
                self.assertEqual([name for name, _ in model.calls], ["image_goal_identify", "image_goal_navigate"])
                self.assertEqual(result["mapped_frames"], 1)
                self.assertEqual(result["decisions"], 1)
                self.assert_no_observation(model.navigation[0])
                calibration = variant == "mapping_calibration"
                self.assertEqual("recalibrate" in model.navigation[0]["allowed_actions"], calibration)
                self.assertEqual(bool(list((self.root / variant).glob("calibration-*.jpg"))), calibration)

    def test_mapping_comparisons_can_explore_before_binding(self):
        model = VLM("http://localhost/v1", "fake", self.root / "model.jsonl",
                    image_goal_tool_mode="function_calling")

        def respond(request):
            body = json.loads(request.data)
            specs = {t["function"]["name"]: t["function"]["parameters"] for t in body["tools"]}
            if "bind" in specs:
                return answer("unresolved", dict(reason="no subject"))
            state = json.loads(body["messages"][1]["content"][0]["text"])
            self.assert_no_observation(state)
            self.assertFalse({"approach", "observe", "plan_observation", "stop"}.intersection(specs))
            self.assertEqual(specs["explore"]["properties"]["waypoint_id"]["enum"], state["marks"]["explore"])
            return answer("explore", dict(waypoint_id=state["marks"]["explore"][0], reason="search"))

        for variant in ("mapping_only", "mapping_calibration"):
            with self.subTest(variant=variant), patch.object(model, "_http_json", side_effect=respond):
                policy = ImageGoalPolicy(model, self.photo, self.root, self.limits, variant=variant)
                decision = policy.decide(History("", 0), self.world.observe(), 0)
                self.assertEqual(decision.action, "explore")
                self.assertIsNone(decision.target_id)

    def test_no_viewpoint_retains_observation_and_provisional_stop(self):
        model = Trace(binding(1), nav("stop"), binding(1), nav("stop"))
        result = self.play("no_viewpoint", model)
        self.assertFalse({"image_goal_layout", "image_goal_scene"}.intersection(name for name, _ in model.calls))
        self.assertEqual(result["mapped_frames"], 2)
        self.assertEqual([s["audit"]["stage"] for s in model.navigation], ["propose", "confirm"])
        self.assertIn("plan_observation", model.navigation[0]["allowed_actions"])
        self.assertIn("observe", model.navigation[0]["marks"])
        self.assertIn("recalibrate", model.navigation[0]["allowed_actions"])

    def test_late_mapping_starts_only_after_alignment_or_fallback(self):
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                model = Trace(scene("match_view"), layout("match_view") if fallback else scene(),
                              binding(1), nav("stop"))
                policy = ImageGoalPolicy(model, self.photo, self.root, self.limits,
                                         variant="late_mapping", alignment_budget=1)
                policy.decide(History("", 0), self.world.observe(), 0)
                self.assertFalse(policy.mapping)
                self.assertEqual(policy.frames, 0)
                self.assertFalse(policy.map.instances)
                policy.decide(History("", 0), self.world.observe(), 1)
                self.assertTrue(policy.mapping)
                self.assertEqual(policy.frames, 1)
                self.assertEqual(policy.fallback, fallback)
                self.assertEqual(len(model.identify_ids), 1)

    def test_no_calibration_uses_live_evidence_without_registration_or_overlay(self):
        model = Trace(scene(), binding(1), nav("stop"), binding(1), nav("stop"))
        with patch("lightning_vln.core.image_goal.agent.calibrate", side_effect=AssertionError("校准应关闭")):
            result = self.play("no_calibration", model)
        self.assertEqual(result["calibration_revisions"], 0)
        self.assertEqual(len(model.navigation), 2)
        for state in model.navigation:
            self.assertNotIn("recalibrate", state["allowed_actions"])
            self.assertIn("plan_observation", state["allowed_actions"])
        self.assertFalse(any("叠加图" in caption for caption in model.captions))
        self.assertFalse(list(self.root.rglob("calibration-*.jpg")))

    def test_fixed_binding_limits_id_choices_after_first_bind(self):
        model = Trace(scene(), binding(1), nav("stop"), binding(1), nav("stop"))
        self.play("fixed_binding", model)
        self.assertTrue({1, 2} <= model.identify_ids[0])
        self.assertEqual(model.identify_ids[1], {0, 1})
        self.assertIn(2, model.navigation[-1]["map_ids"])

    def test_fixed_binding_never_transfers_id_to_split_children(self):
        model = Trace(scene(), binding(1), observe, observe)
        policy = ImageGoalPolicy(model, self.photo, self.root, self.limits, variant="fixed_binding")
        policy.decide(History("", 0), self.world.observe(), 0)
        self.assertEqual(policy.target, 1)
        self.world.xyz[1] = .2
        policy.decide(History("", 0), self.world.observe(), 1)
        self.assertNotIn(1, policy.map.instances)
        self.assertIsNone(policy.target)
        self.assertNotIn("stop", model.navigation[-1]["allowed_actions"])

    def test_distant_target_allows_approach_and_disallows_stop(self):
        for variant in ("no_active_observation", "direct_stop"):
            with self.subTest(variant=variant):
                model = Trace(scene(), binding(2), lambda s: nav("approach", waypoint_id=s["marks"]["approach"][0]))
                policy = ImageGoalPolicy(model, self.photo, self.root, self.limits, variant=variant)
                decision = policy.decide(History("", 0), self.world.observe(), 0)
                state = model.navigation[0]
                self.assertEqual(decision.action, "approach")
                self.assertGreater(state["audit"]["grounded_distance_m"], 5.)
                self.assertNotIn("stop", state["allowed_actions"])
                if variant == "no_active_observation":
                    self.assert_no_observation(state)

    def test_no_active_observation_retains_provisional_stop(self):
        model = Trace(scene(), binding(1), nav("stop"), binding(1), nav("stop"))
        self.play("no_active_observation", model)
        self.assertEqual([s["audit"]["stage"] for s in model.navigation], ["propose", "confirm"])
        for state in model.navigation:
            self.assert_no_observation(state)

    def test_direct_stop_keeps_both_gates_and_observation(self):
        model = Trace(scene(), binding(1), nav("stop"))
        result = self.play("direct_stop", model)
        self.assertEqual([name for name, _ in model.calls[:2]], ["image_goal_layout", "image_goal_scene"])
        self.assertEqual(result["decisions"], 1)
        self.assertEqual(result["mapped_frames"], 1)
        self.assertIn("observe", model.navigation[0]["marks"])
        self.assertIn("recalibrate", model.navigation[0]["allowed_actions"])
        log = (self.root / "direct_stop/decisions.jsonl").read_text()
        self.assertEqual(json.loads(log)["execution"]["status"], "stop")

    def test_full_spends_one_observation_then_stops_on_new_child(self):
        def child(state):
            children = next(event["children"] for event in state["changes"]
                            if event["kind"] == "split" and event["id"] == 1)
            return binding(min((e for e in state["entities"] if e["id"] in children),
                               key=lambda e: e["extent"][1])["id"])

        model = Trace(scene(), binding(1), nav("plan_observation", 1), observe, child, nav("stop"),
                      lambda s: binding(s["previous_id"]), nav("stop"))
        result = self.play("full", model, verification_budget=1)
        self.assertEqual(result["observation_arrivals"], 1)
        self.assertNotEqual(result["bound_instance_id"], 1)
        for state in model.navigation[-2:]:
            self.assertEqual(state["remaining_verifications"], 0)
            self.assert_no_observation(state)
