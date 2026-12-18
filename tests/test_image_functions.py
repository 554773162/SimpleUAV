"""走正式 VLM 请求和策略，只替换 HTTP 与仿真器。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lightning_vln.adapters.uavon import image_goal as adapter
from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal import tools
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy
from lightning_vln.core.vlm import VLM
from portable_experiments import core, image_goal as launcher
from test_image_replay import StationaryWorld


def answer(name, args, key="call_1"):
    call = dict(id=key, type="function", function=dict(name=name, arguments=json.dumps(args)))
    return dict(choices=[dict(finish_reason="tool_calls", message=dict(content=None, tool_calls=[call]))])


class FunctionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = VLM("http://localhost/v1", "fake", self.root / "model.jsonl",
                         image_goal_tool_mode="function_calling")
        self.state = dict(position_ned_m=[0., 0., -2.], binding=1, observation_id=1)

    def invoke(self, allowed, replies, marks=None):
        marks = marks or {}
        with patch.object(self.model, "_http_json", side_effect=replies) as http:
            output = tools.invoke(self.model, "navigate", 0, tools.NAVIGATE,
                                  tools.action_args(allowed, [1, 2], marks), dict(self.state, marks=marks), [])
            return output, [json.loads(c.args[0].data) for c in http.call_args_list]

    def test_bad_function_parameters_never_dispatch(self):
        valid = dict(id=1, reason="ask")
        multiple = answer("localize", valid)
        multiple["choices"][0]["message"]["tool_calls"] *= 2
        duplicate = answer("localize", valid)
        duplicate["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            '{"id":1,"id":2,"reason":"ask"}')
        text = dict(choices=[dict(finish_reason="stop", message=dict(content='{"action":"stop"}'))])
        for bad in (multiple, duplicate, text, answer("localize", valid, key=""),
                    answer("localize", dict(valid, id=True)), answer("localize", dict(valid, id=3)),
                    answer("localize", dict(valid, xyz=[1, 2, 3])), answer("localize", dict(reason="ask")),
                    answer("stop", dict(reason="premature")), answer("run_command", {})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.invoke(["localize"], [bad, bad])

    def test_one_repair_and_strict_waypoint_whitelist(self):
        stale = answer("observe", dict(waypoint_id="stale", reason="retry"))
        fresh = answer("observe", dict(waypoint_id="W2", reason="inspect"))
        result, bodies = self.invoke(["observe"], [stale, fresh], {"observe": ["W2"]})
        self.assertEqual(result["waypoint_id"], "W2")
        self.assertEqual(len(bodies), 2)
        params = bodies[0]["tools"][0]["function"]["parameters"]
        self.assertEqual(set(params["required"]), {"waypoint_id", "reason"})
        self.assertEqual(params["properties"]["waypoint_id"]["enum"], ["W2"])
        self.assertNotIn("stale", str(bodies[1]["messages"]))
        self.assertEqual(len(self.model.log_path.read_text().splitlines()), 2)

    def test_motion_marks_are_action_specific_and_coordinates_cannot_override_them(self):
        marks = {"approach": ["W1"], "observe": ["W2"]}
        for action, (own,) in marks.items():
            args = dict(waypoint_id=own, reason="inspect")
            result, bodies = self.invoke(list(marks), [answer(action, args)], marks)
            self.assertEqual((result["action"], result["waypoint_id"]), (action, own))
            for tool in bodies[0]["tools"]:
                fn = tool["function"]
                fields = fn["parameters"]["properties"]
                self.assertEqual(set(fields), {"waypoint_id", "reason"})
                self.assertEqual(fields["waypoint_id"]["enum"], marks[fn["name"]])
            other = next(ids[0] for key, ids in marks.items() if key != action)
            for invalid in (dict(args, waypoint_id=other), dict(args, need="scale"),
                            dict(args, xyz=[1., 0., 0.]), dict(args, yaw_deg=45.)):
                with self.subTest(action=action, invalid=invalid), self.assertRaises(ValueError):
                    self.invoke(list(marks), [answer(action, invalid)] * 2, marks)

    def test_json_uses_the_same_marks_and_action_names(self):
        self.model.image_goal_tool_mode = "json_schema"
        marks = {"approach": ["W1"], "observe": ["W2"]}
        good = dict(action="approach", id=1, waypoint_id="W1", reason="too small")

        def response(obj):
            return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(obj)))])

        result, _ = self.invoke([*marks, "stop"], [response(good)], marks)
        self.assertEqual(result, good)
        for invalid in (dict(good, action="scale"), dict(good, need="scale"), dict(good, action="reposition"),
                        dict(good, action="observe"), dict(good, action="stop"),
                        dict(good, action="propose_stop", waypoint_id="")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.invoke([*marks, "stop"], [response(invalid)] * 2, marks)

    def test_identification_requires_real_conflict_and_nonzero_id(self):
        fields = tools.identify_args([1])
        args = dict(id=1, appearance="unknown", ownership="unknown", conflict="unsure",
                    label="tree", description="leaves", reason="unclear")
        for bad in (answer("reject", args), answer("bind", {k: v for k, v in dict(args, id=0).items()
                                                          if k != "conflict"})):
            with patch.object(self.model, "_http_json", return_value=bad), self.assertRaises(ValueError):
                tools.invoke(self.model, "identify", 0, tools.IDENTIFY, fields, {}, [])
        with patch.object(self.model, "_http_json", return_value=answer("unresolved", dict(reason="unclear"))):
            reply = tools.invoke(self.model, "identify", 0, tools.IDENTIFY, fields, {}, [])
        self.assertEqual((reply["id"], reply["appearance"], reply["ownership"]), (0, "unknown", "unknown"))

    def test_model_can_choose_approach_for_distant_uncertain_appearance(self):
        world = StationaryWorld()
        world.prepare(np.zeros(3), None)
        world.frames["front"][1][24:40, 24:40] = 8.
        policy = ImageGoalPolicy(self.model, world.frames["front"][0], self.root, Limits(stop_distance=5.))
        chosen = []

        def respond(request):
            body = json.loads(request.data)
            specs = {t["function"]["name"]: t["function"] for t in body["tools"]}
            state = json.loads(body["messages"][1]["content"][0]["text"])
            if "align" in specs:
                return answer("align", dict(view="front", scene_shared=True, reason="layout"))
            if "bind" in specs:
                key, = [r["id"] for r in state["regions"] if r.get("depth_m", 100.) < 9.]
                return answer("bind", dict(id=key, label="red region", description="too small",
                                           appearance="unknown", ownership="supported", reason="foreground"))
            self.assertFalse({"scale", "reposition", "propose_stop"}.intersection(specs))
            self.assertNotIn("stop", specs)
            self.assertEqual(set(specs["plan_observation"]["parameters"]["required"]), {"id", "reason"})
            self.assertEqual(specs["approach"]["parameters"]["properties"]["waypoint_id"]["enum"],
                             state["marks"]["approach"])
            mark = state["marks"]["approach"][0]
            self.assertRegex(mark, r"^W[0-9]+$")
            chosen.append(mark)
            return answer("approach", dict(waypoint_id=mark, reason="look closer"))

        with patch.object(self.model, "_http_json", side_effect=respond):
            decision = policy.decide(History("", 2), world.observe(), 0)
        self.assertEqual(decision.action, "approach")
        self.assertEqual(chosen, [decision.waypoint_id])
        self.assertGreater(decision.xyz[0], 0)
        self.assertEqual(policy.hypotheses[policy.target].gaps, ["appearance"])

    def test_native_tool_loop_and_guarded_stop(self):
        world = StationaryWorld()
        (self.root / "private.jpg").write_bytes(world.frames["front"][0])
        xyz = self.state["position_ned_m"]
        row = dict(episode_id="private_id", map_name="private_map", goal_image="private.jpg",
                   true_name="private_label", pose=[5., 0., -2.],
                   start_pose=dict(start_position=xyz, start_quaternionr=[0, 0, 0, 1]))
        cfg = dict(schema=1, benchmark=launcher.BENCHMARK, scene=row["map_name"], model="fake",
                   dataset="tasks.json", decisions=2, tool_mode="function_calling")
        core.save(self.root / "tasks.json", [row])
        core.save(self.root / "cfg.json", cfg)
        config = launcher.configure(self.root / "cfg.json")
        events = ["align", "bind", "map_changes", "inspect_evidence", "describe", "report_description",
                  "localize", "stop", "bind", "stop"]
        calls = []
        target = None

        def respond(request):
            nonlocal target
            body = json.loads(request.data)
            self.assertNotIn("response_format", body)
            self.assertEqual(body["tool_choice"], "required")
            self.assertFalse(body["parallel_tool_calls"])
            specs = {t["function"]["name"]: t["function"] for t in body["tools"]}
            messages = body["messages"]
            self.assertNotIn("private", json.dumps(messages))
            state = json.loads(messages[1]["content"][0]["text"])
            name = events[len(calls)]
            params = specs[name]["parameters"]
            self.assertTrue(specs[name]["strict"])
            self.assertFalse(params["additionalProperties"])
            self.assertEqual(set(params["properties"]), set(params["required"]))
            self.assertEqual("stop" in specs, "audit" in state)
            self.assertFalse({"reposition", "propose_stop"}.intersection(specs))
            args = dict(reason="visible")
            if name == "align":
                self.assertEqual(set(specs), {"explore", "match_view", "align"})
                self.assertNotIn("目标", messages[0]["content"])
                args.update(scene_shared=True, view="front")
            elif name == "bind":
                target, = [r["id"] for r in state["regions"] if r.get("depth_m", 100.) < 4.]
                args.update(id=target, label="red", description="foreground",
                            appearance="supported", ownership="supported")
            elif name == "report_description":
                self.assertEqual(state, {"id": target})
                self.assertEqual(len(messages), 2)
                args = dict(label="red", description="red square")
            elif name == "stop":
                if "stop" not in calls:
                    self.assertEqual(state["audit"]["stage"], "propose")
                    self.assertNotIn("query_map", specs)  # 四次查询已经用完
                else:
                    self.assertEqual(state["audit"]["stage"], "confirm")
                    self.assertEqual(state["last_status"], "stop_proposed")
            elif name in ("inspect_evidence", "describe", "localize"):
                self.assertNotIn(0, params["properties"]["id"]["enum"])
                args.update(id=target)
            if name in ("inspect_evidence", "describe", "localize") or (name == "stop" and "stop" not in calls):
                previous = {"inspect_evidence": "map_changes", "describe": "inspect_evidence",
                            "localize": "describe", "stop": "localize"}[name]
                self.assertEqual(messages[-1]["role"], "tool")
                call, = messages[-2]["tool_calls"]
                self.assertEqual(call["function"]["name"], previous)
                self.assertEqual(messages[-1]["tool_call_id"], call["id"])
                self.assertEqual(call["id"], "call_" + str(events.index(previous)))
                result = json.loads(messages[-1]["content"])
                if previous == "map_changes":
                    self.assertEqual(result["mapped_frames"], 1)
                    self.assertIn(target, result["map_ids"])
                elif previous == "inspect_evidence":
                    self.assertEqual(result["stop_blockers"], [])
                    self.assertEqual(result["stop_stage"], "propose")
                    self.assertNotIn("suggested_need", result)
                elif previous == "describe":
                    self.assertEqual(result["description"], "red square")
                else:
                    self.assertLess(result["distance_m"], 5.)
            else:
                self.assertEqual(len(messages), 2)
            self.assertEqual(set(args), set(params["required"]))
            calls.append(name)
            return answer(name, args, key="call_" + str(len(calls) - 1))

        with patch.object(adapter, "AirSimWorld", return_value=world), \
                patch.object(VLM, "_http_json", side_effect=respond):
            metrics = adapter.run(config, self.root / "run")
        self.assertEqual(calls, events)
        self.assertEqual(metrics["sr"], 1.)
        summary = core.read(self.root / "run/episode_0000/summary.json")
        self.assertEqual(summary["tool_mode"], "function_calling")
        self.assertEqual((summary["mapped_frames"], summary["decisions"]), (2, 2))
