"""用实际 SimpleUAV 决策和控制链回放纯图对照组。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lightning_vln.core.agent import Limits
from lightning_vln.core.context import image_content
from lightning_vln.core.image_goal.agent import run_image_goal
from lightning_vln.core.vlm import VLM
from test_image_policy import SideWorld, layout, scene


class ImageBaselineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.world = SideWorld()
        self.photo = self.world.frames["front"][0]
        self.world.frames["right"][1].fill(7.)
        self.model = VLM("http://example.invalid", "test", None)

    def replay(self, replies, *, viewpoint=False, budget=2, views=("front",)):
        limits = Limits(decisions=budget)
        phases = []
        seen = []

        def respond(request):
            body = json.loads(request.data)
            name = body["response_format"]["json_schema"]["name"]
            messages = body["messages"]
            phases.append(name)
            if name in ("image_goal_layout", "image_goal_scene"):
                self.assertNotIn("目标参考图", str(messages))
                state = json.loads(messages[1]["content"][0]["text"])
                action = replies[phases.count("image_goal_layout")-1]
                reply = layout(action) if name == "image_goal_layout" else scene(action)(state)
            else:
                self.assertEqual(name, "navigation_decision")
                self.assertEqual(messages[1]["content"][1], image_content(self.photo))
                self.assertNotIn("waypoint_id", str(messages))
                state = json.loads(messages[-1]["content"][0]["text"])
                self.assertEqual(state["last_execution"]["motion_policy"]["stop_distance_m"], 5.)
                seen.append(state)
                reply = dict(action="stop", view=views[len(seen)-1], vertical_direction=None,
                             bbox=[425, 425, 575, 575], reason="visible", memory="candidate")
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(reply)}}]}

        variant = "viewpoint_only" if viewpoint else "baseline"
        with patch.object(self.model, "_http_json", side_effect=respond):
            result = run_image_goal(self.world, self.model, self.photo, self.output, limits, variant=variant)
        self.assertEqual(result["variant"], variant)
        self.assertEqual(result["mapped_frames"], 0)
        self.assertIsNone(self.model.goal_image)
        self.assertFalse((self.output / "instance-map.json").exists())
        records = [json.loads(line) for line in (self.output / "decisions.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), result["decisions"])
        return result, phases, seen, records

    def test_direct_baseline_uses_original_bbox_stop(self):
        result, phases, _, records = self.replay([])
        self.assertEqual(phases, ["navigation_decision"])
        self.assertEqual(result["status"], "stop")
        self.assertIn("bbox", records[0]["decision"])
        self.assertAlmostEqual(records[0]["execution"]["grounded_distance_m"], 3.6, delta=.03)
        self.assertFalse((self.output / "tools.jsonl").exists())

    def test_baseline_rejects_distant_surface_and_retains_feedback(self):
        result, _, seen, records = self.replay([], views=("right", "front"))
        self.assertEqual(result["status"], "stop")
        self.assertEqual(records[0]["execution"]["status"], "stop_rejected_too_far")
        self.assertEqual(seen[1]["last_execution"]["status"], "stop_rejected_too_far")
        self.assertEqual(seen[1]["search_memory_unverified"], "candidate")

    def test_viewpoint_and_baseline_share_one_budget_and_flight_log(self):
        result, phases, seen, records = self.replay(["match_view", "align"], viewpoint=True)
        self.assertEqual(phases, ["image_goal_layout", "image_goal_scene"] * 2 + ["navigation_decision"])
        self.assertEqual([s["decision"]["action"] for s in records], ["match_view", "stop"])
        self.assertEqual(result["decisions"], 2)
        self.assertEqual(result["mapped_frames"], 0)
        self.assertEqual(result["status"], "stop")
        self.assertGreater(result["travel_m"], 0.)
        self.assertEqual(seen[0]["last_execution"]["status"], records[0]["execution"]["status"])

    def test_alignment_hands_off_once_even_if_native_stop_is_rejected(self):
        result, phases, seen, _ = self.replay(["align"], viewpoint=True, views=("right", "front"))
        self.assertEqual(phases, ["image_goal_layout", "image_goal_scene", "navigation_decision", "navigation_decision"])
        self.assertEqual(seen[1]["last_execution"]["status"], "stop_rejected_too_far")
        self.assertEqual(seen[1]["search_memory_unverified"], "candidate")
        self.assertEqual(result["status"], "stop")

    def test_no_free_native_step_when_alignment_consumes_budget(self):
        result, phases, _, _ = self.replay(["match_view"], viewpoint=True, budget=1)
        self.assertEqual(phases, ["image_goal_layout", "image_goal_scene"])
        self.assertEqual(result["status"], "decision_limit")
        self.assertEqual(result["mapped_frames"], 0)
