"""独立取景协议的闭环回放。使用实际模型封装和飞控，仅模拟 HTTP 与 AirSim。"""
import base64
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lightning_vln.adapters.uavon import image_goal
from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.stage1 import History, Stage1Policy, scan_direction
from lightning_vln.core.vlm import VLM
from portable_experiments import core, image_goal as launcher
from stage1_review import export, score
from test_image_replay import StationaryWorld


class World(StationaryWorld):
    def __init__(self):
        super().__init__()
        for _, depth, _ in self.frames.values():
            depth.fill(25.)
        self.prepare(np.array([0., 0., -5.]), None)
        self.blocked = False

    def observe(self, with_rgb=True):
        obs = super().observe(with_rgb)
        if not with_rgb and self.blocked:
            for view in obs.views.values():
                view.depth = np.zeros_like(view.depth)
        return obs

    def advance(self, velocity, seconds):
        self.xyz += velocity * seconds


def first_move(state):
    return next(choice for choice in state["options"] if choice.startswith("MOVE("))


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.world = World()
        self.ref = self.world.frames["front"][0]
        self.calls = []

    def answers(self, *plan):
        replies = iter(plan)

        def http(request):
            body = json.loads(request.data)
            content = body["messages"][1]["content"]
            state = json.loads(content[0]["text"])
            self.calls.append((state, content))
            for forbidden in ("ref_elements", "scene_shared", "reason", "xyz", "bbox", "private-episode"):
                self.assertNotIn(forbidden, json.dumps(body["messages"], ensure_ascii=False))
            answer = next(replies)
            choice = answer(state) if callable(answer) else answer
            payload = json.dumps({"choice": choice})
            if "tools" in body:
                fn, = body["tools"]
                self.assertEqual(fn["function"]["name"], "choose_view")
                fields = fn["function"]["parameters"]
                call = dict(id="q", type="function", function=dict(name="choose_view", arguments=payload))
                response = dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))
            else:
                fields = body["response_format"]["json_schema"]["schema"]
                response = dict(finish_reason="stop", message=dict(content=payload))
            self.assertEqual(fields["properties"]["choice"]["enum"], state["options"])
            return dict(choices=[response])
        return http

    def test_runner_both_transports_and_blind_export(self):
        (self.root / "ref.jpg").write_bytes(self.ref)
        for mode in ("json_schema", "function_calling"):
            with self.subTest(mode=mode):
                self.calls.clear()
                config = core.read(core.REPO / "configs/experiments/image-stage1.example.json")
                core.save(self.root / "tasks.json", [dict(
                    goal_image="ref.jpg", map_name=config["scene"], episode_id="private-episode",
                    start_pose=dict(start_position=[0., 0., -5.], start_quaternionr=[0, 0, 0, 1]))])
                core.save(self.root / "config.json", dict(config, tool_mode=mode, decisions=3))
                cfg = launcher.configure(self.root / "config.json")
                output = self.root / mode
                http = self.answers("KEEP(left)", "KEEP(front)", first_move, "KEEP(right)",
                                    "SCAN(back)", "ALIGN(left)")
                with (patch.object(image_goal, "AirSimWorld", return_value=self.world),
                      patch.object(VLM, "_http_json", side_effect=http)):
                    summary = image_goal.run(cfg, output)
                core.save(output / "summary.json", summary)
                self.assertEqual(summary["declared_alignments"], 1)
                episode = output / "episode_0000"
                self.assertFalse((episode / "instance-map.json").exists())
                result = core.read(episode / "summary.json")
                self.assertEqual(result["mapped_frames"], 0)
                self.assertEqual(result["alignment"], dict(iteration=2, camera="left"))
                self.assertEqual(result["representatives"]["orbit"], dict(iteration=1, camera="right"))
                self.assertEqual(result["stage1_requests"], 6)
                phases = [state["phase"] for state, _ in self.calls]
                self.assertEqual(phases, ["local", "global", "orbit", "orbit", "review", "review"])
                for state, _ in self.calls:
                    self.assertEqual(any(o.startswith("ALIGN(") for o in state["options"]),
                                     state["phase"] == "review")
                review = self.calls[-1][1]
                photos = [base64.b64decode(v["image_url"]["url"].split(",")[1]) for v in review
                          if v["type"] == "image_url"]
                self.assertEqual(len(photos), 8)
                self.assertEqual(photos[1:4], [self.world.frames[k][0] for k in ("left", "front", "right")])
                package = self.root / ("blind-" + mode)
                export(output, package)
                private, = core.read(package / "private.json")
                with (package / "blind/labels.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id", "label"])
                    for key in private["views"]:
                        writer.writerow([key, "yes" if key == private["selected"] else "no"])
                self.assertEqual(score(package)["selection_given_eligible"]["rate"], 1.)

    def play(self, decisions, *actions):
        from lightning_vln.core.image_goal.stage1 import run_stage1
        model = VLM("http://localhost/v1", "test", self.root / "model.jsonl")
        with patch.object(model, "_http_json", side_effect=self.answers(*actions)):
            return run_stage1(self.world, model, self.ref, self.root, Limits(decisions=decisions))

    def test_no_translation_no_orbit_including_rejected_move(self):
        self.world.blocked = True
        summary = self.play(3, "KEEP(front)", "KEEP(front)", "SCAN(left)", first_move, "SCAN(right)")
        self.assertEqual(summary["status"], "decision_limit")
        self.assertIsNone(summary["alignment"])
        self.assertEqual(summary["stage1_phase"], "orbit")
        for state, _ in self.calls[2:]:
            self.assertFalse(any(x.startswith(("KEEP", "ALIGN")) for x in state["options"]))
        self.assertEqual(self.calls[-1][0]["recent"][-1]["status"], "unobserved_or_near_obstacle")

    def test_reuse_previous_and_restart_only_requested_phases(self):
        summary = self.play(3, "SCAN(left)", "KEEP(right)", "REUSE(front)", first_move,
                            "KEEP(left)", "REVISIT(global)", "SCAN(back)")
        logs = [json.loads(line) for line in (self.root / "stage1.jsonl").read_text().splitlines()]
        self.assertEqual(logs[3]["sources"]["global"], dict(iteration=0, camera="front"))
        self.assertEqual(logs[3]["sources"]["local"], dict(iteration=1, camera="right"))
        self.assertEqual(set(summary["representatives"]), {"local"})
        self.assertEqual(summary["stage1_phase"], "global")
        self.assertTrue(all(s.startswith(("MOVE", "SCAN")) for s in logs[-1]["options"]))

    def test_early_alignment_invalid_mark_and_global_reuse_after_invalid(self):
        summary = self.play(3, "SCAN(right)", "ALIGN(left)", "MOVE(W99999)",
                            "KEEP(left)", "REUSE(front)", "SCAN(back)")
        self.assertIsNone(summary["alignment"])
        self.assertEqual(summary["representatives"]["global"]["iteration"], 1)
        self.assertEqual(self.calls[-1][0]["recent"][-1]["status"], "invalid_decision_or_depth")

    def test_orbit_requires_sideways_net_motion_and_fresh_request(self):
        model = VLM("http://localhost/v1", "test", self.root / "model.jsonl")
        policy = Stage1Policy(model, self.ref, self.root, Limits())
        obs = self.world.observe()
        with patch.object(model, "_http_json", side_effect=self.answers("KEEP(front)", "KEEP(front)", "SCAN(back)")):
            policy.decide(History("", 4), obs, 0)
        policy.orbit_motion[:] = [3., 0., -2.]
        self.world.xyz += policy.orbit_motion
        self.assertFalse(policy._orbit_ready(self.world.observe()))
        policy.orbit_motion[1] += 2.
        self.assertFalse(policy._orbit_ready(obs))
        self.world.xyz[1] += 2.
        self.assertTrue(policy._orbit_ready(self.world.observe()))
        with patch.object(model, "_http_json", side_effect=self.answers("KEEP(right)", "REVISIT(orbit)", "SCAN(left)")):
            policy.decide(History("", 4), self.world.observe(), 1)
        self.assertFalse(policy._orbit_ready(self.world.observe()))

    def test_scan_directions_use_measured_heading(self):
        obs = self.world.observe()
        obs.views["front"].quaternion = obs.views["right"].quaternion
        for name, expected in (("left", [1, 0, 0]), ("right", [-1, 0, 0]), ("back", [0, -1, 0])):
            np.testing.assert_allclose(scan_direction(obs, name), expected, atol=1e-10)
