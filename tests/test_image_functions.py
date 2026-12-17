"""走正式 VLM 请求和策略，只替换 HTTP 与仿真器。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lightning_vln.adapters.uavon import image_goal as adapter
from lightning_vln.core.image_goal import tools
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

    def invoke(self, allowed, replies, options=()):
        with patch.object(self.model, "_http_json", side_effect=replies) as http:
            output = tools.invoke(self.model, "navigate", 0, tools.NAVIGATE,
                                  tools.action_args(allowed, [1, 2], options), self.state, [])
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
        fresh = answer("observe", dict(waypoint_id="side", reason="inspect"))
        result, bodies = self.invoke(["observe"], [stale, fresh], [dict(waypoint_id="side")])
        self.assertEqual(result["waypoint_id"], "side")
        self.assertEqual(len(bodies), 2)
        params = bodies[0]["tools"][0]["function"]["parameters"]
        self.assertEqual(set(params["required"]), {"waypoint_id", "reason"})
        self.assertEqual(params["properties"]["waypoint_id"]["enum"], ["side"])
        self.assertNotIn("stale", str(bodies[1]["messages"]))
        self.assertEqual(len(self.model.log_path.read_text().splitlines()), 2)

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
                  "localize", "propose_stop", "bind", "stop"]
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
            self.assertEqual("stop" in specs, name == "stop")
            args = dict(reason="visible")
            if name == "align":
                self.assertEqual(set(specs), {"explore", "match_view", "align"})
                self.assertNotIn("目标", messages[0]["content"])
                args.update(scene_shared=True, view="front", azimuth_error_deg=0.)
            elif name == "bind":
                target, = [r["id"] for r in state["regions"] if r.get("depth_m", 100.) < 4.]
                args.update(id=target, label="red", description="foreground",
                            appearance="supported", ownership="supported")
            elif name == "report_description":
                self.assertEqual(state, {"id": target})
                self.assertEqual(len(messages), 2)
                args = dict(label="red", description="red square")
            elif name == "propose_stop":
                self.assertNotIn("query_map", specs)  # 四次查询已经用完
                args.update(xyz=xyz, yaw_deg=0.)
            elif name in ("inspect_evidence", "describe", "localize"):
                self.assertNotIn(0, params["properties"]["id"]["enum"])
                args.update(id=target)
            if name in ("inspect_evidence", "describe", "localize", "propose_stop"):
                previous = {"inspect_evidence": "map_changes", "describe": "inspect_evidence",
                            "localize": "describe", "propose_stop": "localize"}[name]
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
                    self.assertIn("need_proposed_arrival_and_fresh_frame", result["stop_blockers"])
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
