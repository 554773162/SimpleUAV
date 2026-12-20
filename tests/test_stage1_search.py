"""同一套闭环使用真实请求构造、航点和执行器。仅替代仿真与模型服务。"""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.stage1 import run_stage1
from lightning_vln.core.vlm import VLM
from stage1_review import _alignment_options
from test_stage1_policy import World


class SearchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.world = World()
        self.ref = self.world.frames["front"][0]

    def play(self, mode, steps, *answers, transport="function_calling", **flags):
        self.calls = []
        out = self.root / (mode + transport)
        out.mkdir()
        self.path = out
        client = VLM("http://localhost/v1", "test", out / "model.jsonl", image_goal_tool_mode=transport)
        plan = iter(answers)

        def http(request):
            body = json.loads(request.data)
            content = body["messages"][1]["content"]
            state = json.loads(content[0]["text"])
            images = [base64.b64decode(item["image_url"]["url"].split(",")[1])
                      for item in content if item["type"] == "image_url"]
            self.calls.append((state, images))
            choice = next(plan)
            if "marks" in state:
                name = choice
                args = dict(scene_shared=name in ("align", "match_view"), view="left",
                            prefer_current=True, waypoint_id="", reason="local-only-text")
                if name in ("explore", "match_view"):
                    args["waypoint_id"] = state["marks"][name][0]
            else:
                self.assertNotIn("local-only-text", json.dumps(body))
                name = "choose_view"
                if choice == "MOVE":
                    choice = next(v for v in state["options"] if v.startswith("MOVE("))
                if choice == "ascent":
                    key = next(k for k, kind in state["mark_types"].items() if kind == "ascent")
                    choice = f"MOVE({key})"
                self.assertIn(choice, state["options"])
                args = dict(choice=choice)
            if "tools" in body:
                schema = next(t["function"]["parameters"] for t in body["tools"] if t["function"]["name"] == name)
                payload = {key: args[key] for key in schema["required"]}
                call = dict(id="1", type="function", function=dict(name=name, arguments=json.dumps(payload)))
                return dict(choices=[dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))])
            if name != "choose_view":
                args["action"] = name
            return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(args)))])
        with patch.object(client, "_http_json", side_effect=http):
            result = run_stage1(self.world, client, self.ref, out, Limits(decisions=steps), search=mode, **flags)
        self.assertEqual(next(plan, None), None)
        self.log = [json.loads(x) for x in (out / "stage1.jsonl").read_text().splitlines()]
        self.assertEqual(result["stage1_requests"], len(self.log))
        self.assertEqual(result["mapped_frames"], 0)
        self.assertFalse((out / "instance-map.json").exists())
        return result

    def test_equal_search_requests_until_handoff(self):
        result = self.play("v1", 2, "explore", "explore")
        requests = self.calls
        full = self.world.position()
        self.assertEqual(result["status"], "decision_limit")
        self.assertEqual(requests[1][0]["recent"], [
            dict(action="explore", reason="local-only-text", status=requests[1][0]["last_status"])])
        self.world = World()
        result = self.play("v1_then_observe", 2, "explore", "CONTINUE", "explore", "CONTINUE")
        self.assertEqual(requests, self.calls[::2])
        self.assertEqual(self.world.position().tolist(), full.tolist())
        self.assertEqual(result["stage1_handoffs"], 0)
        for state, images in self.calls[1::2]:
            self.assertEqual(set(state), {"phase", "options"})
            self.assertFalse(any(v.startswith("MOVE") for v in state["options"]))
            self.assertEqual(images, [self.ref, *(frame[0] for frame in self.world.frames.values())])

    def test_handoff_without_shared_and_live_review(self):
        result = self.play("v1_then_observe", 2, "explore", "KEEP(right)", "KEEP(front)", "MOVE",
                           "KEEP(left)", "ALIGN(right)", transport="json_schema")
        self.assertEqual([x["phase"] for x in self.log],
                         ["local", "handoff", "global", "orbit", "orbit", "review"])
        self.assertFalse(self.log[0]["v1_response"]["scene_shared"])
        self.assertEqual(result["representatives"]["local"], dict(iteration=0, camera="right"))
        self.assertEqual(result["alignment"], dict(iteration=1, camera="right"))
        self.assertEqual(result["stage1_handoffs"], 1)
        self.assertEqual(result["status"], "aligned")
        self.assertEqual([json.loads(x)["decision"]["action"] for x in
                          (self.path / "decisions.jsonl").read_text().splitlines()], ["move", "align"])
        self.assertEqual(_alignment_options(self.path, result), {(1, k) for k in self.world.frames})

    def test_shared_v1_alignment_is_only_nomination_in_hybrid(self):
        result = self.play("v1_then_observe", 1, "align", "SCAN(right)")
        self.assertEqual(result["status"], "decision_limit")
        self.assertIsNone(result["alignment"])
        self.assertEqual([x["phase"] for x in self.log], ["local", "global"])
        self.assertEqual(_alignment_options(self.path, result), set())
        self.assertEqual(result["representatives"]["local"]["camera"], "left")

    def test_control_alignment_and_budget_fallback_are_disjoint(self):
        result = self.play("v1", 1, "align")
        self.assertEqual(result["alignment"], dict(iteration=0, camera="left"))
        self.assertFalse(result["alignment_fallback"])
        result = self.play("v1", 8, *(["match_view"] * 7), transport="json_schema")
        self.assertIsNone(result["alignment"])
        self.assertEqual(result["status"], "viewpoint_fallback")
        self.assertEqual([x[0]["match_steps"] for x in self.calls], list(range(7)))
        self.assertEqual([len(x[1]) for x in self.calls], [5] + [6] * 6)
        self.assertTrue(result["alignment_fallback"])

    def test_no_marks_recovery_and_revisit_clear_search(self):
        with patch("lightning_vln.core.image_goal.stage1_search.travel_options", return_value=[]), \
                patch("lightning_vln.core.image_goal.stage1.stage_options", return_value=[]):
            result = self.play("v1_then_observe", 1, "unresolved", "CONTINUE", "SCAN(back)")
        self.assertEqual(result["stage1_phase"], "local")
        result = self.play("v1_then_observe", 3, "explore", "CONTINUE", "explore", "KEEP(front)",
                           "REVISIT(local)", "SCAN(left)", "explore", "CONTINUE", transport="json_schema")
        self.assertEqual(self.calls[-2][0]["recent"], [])
        self.assertEqual(result["representatives"], {})

    def test_no_synthetic_movement_after_guard(self):
        self.world.blocked = True
        result = self.play("v1_then_observe", 2, "explore", "CONTINUE", "explore", "CONTINUE")
        self.assertEqual(result["travel_m"], 0.)
        self.assertEqual(self.calls[2][0]["recent"][0]["status"], "unobserved_or_near_obstacle")
        self.assertEqual(self.calls[2][0]["last_status"], "unobserved_or_near_obstacle")

    def test_raw_observation_then_flight_and_live_alignment(self):
        for mode in ("json_schema", "function_calling"):
            with self.subTest(transport=mode):
                self.world = World()
                result = self.play("v1_then_observe", 3, "explore", "KEEP(left)",
                                   "CONTINUE", "SCAN(back)", "REUSE(front)",
                                   "MOVE", "KEEP(right)", "ALIGN(front)",
                                   transport=mode, split_observation=True)
                self.assertEqual(result["alignment"], dict(iteration=2, camera="front"))
                self.assertEqual(result["representatives"]["global"], dict(iteration=0, camera="front"))
                self.assertEqual(_alignment_options(self.path, result), {(2, k) for k in self.world.frames})
                self.assertEqual([r["purpose"] for r in self.log[2:]],
                                 ["observation", "flight", "observation", "flight", "observation", "observation"])
                for (state, images), event in zip(self.calls[2:], self.log[2:]):
                    self.assertEqual(state["options"], event["options"])
                    if state["purpose"] == "observation":
                        self.assertEqual(set(state), {"phase", "purpose", "options"})
                        self.assertEqual(images[-4:], [v[0] for v in self.world.frames.values()])
                        self.assertFalse(any(t.startswith(("MOVE", "SCAN")) for t in state["options"]))
                        self.assertEqual(event["visible"], [])
                    else:
                        self.assertTrue(all(t.startswith(("MOVE", "SCAN")) for t in state["options"]))
                        self.assertTrue(state["mark_types"])
                        self.assertNotEqual(images[-4:], [v[0] for v in self.world.frames.values()])
                self.assertFalse(any(t.startswith("KEEP(") for t in self.log[5]["options"]))
                self.assertEqual(len((self.path / "decisions.jsonl").read_text().splitlines()), 3)

    def test_revisit_generates_only_one_set_of_marks(self):
        result = self.play("v3", 1, "KEEP(left)", "REVISIT(local)", "SCAN(back)",
                           transport="json_schema", split_observation=True)
        self.assertEqual(result["representatives"], {})
        self.assertEqual([(r["phase"], r["purpose"]) for r in self.log],
                         [("local", "observation"), ("global", "observation"), ("local", "flight")])
        self.assertEqual(self.log[-1]["visible"][0]["waypoint_id"], "W1")

    def test_scale_only_and_split_scale_survive_invalid_anchor_and_live_guard(self):
        for split, mode in [(False, "function_calling"), (True, "json_schema")]:
            with self.subTest(split=split):
                self.world = World()
                self.world.frames["left"][1].fill(285.)
                self.world.blocked = True
                moves = ["CONTINUE", "ascent"] if split else ["ascent"]
                result = self.play("v1_then_observe", 2, "explore", "KEEP(left)", *moves, *moves,
                                   scale_motion=True, split_observation=split, transport=mode)
                self.assertEqual(result["travel_m"], 0.)
                one, two = [r for r in self.log if r["phase"] == "global" and r["visible"]]
                self.assertFalse(one["has_depth_anchor"])
                self.assertTrue(one["uses_view_direction"])
                self.assertIn("reframe", {m["kind"] for m in one["visible"]})
                self.assertTrue(any(m.get("reduced_slope") for m in two["visible"]))
                for line in (self.path / "decisions.jsonl").read_text().splitlines():
                    execution = json.loads(line)["execution"]
                    self.assertGreater(execution["planned_climb_m"], 0)
                    self.assertEqual(execution["actual_climb_m"], 0)
                    self.assertEqual(execution["status"], "unobserved_or_near_obstacle")
