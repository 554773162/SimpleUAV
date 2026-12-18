"""同一套实测位姿和图像下改变参考尺度，验证实际 Mark 与转向执行。"""
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy
from lightning_vln.core.image_goal.scene import compare_layout
from lightning_vln.core.vlm import VLM
from test_image_functions import answer
from test_image_mapping import wall
from test_image_policy import Script
from test_image_replay import StationaryWorld, layout
from test_image_scale_projection import frame


def geometry_report(size=300, relation="partial"):
    report = layout("match_view")
    report["relative_azimuth_and_scale"] = relation
    report["ref_elements"][0]["ref_bbox"] = [250, 500 - size // 2, 750, 500 + size // 2]
    report["observed_element_camera_map"][0].update(bbox=[250, 125, 750, 875], scale_axis="height")
    return report


def orbit(state):
    key = next(k for k, effect in state["mark_effects"].items() if effect["kind"] == "orbit")
    return dict(action="match_view", reason="change bearing", waypoint_id=key)


class ReferenceScaleTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.world = StationaryWorld()
        self.world.prepare(np.zeros(3), None)
        self.obs = self.world.observe()
        self.obs.views["front"].depth = wall(12., 65)
        self.reference = self.world.frames["front"][0]
        self.limits = Limits()
        self.history = History("", 4)

    def compare(self, report, size=(128, 128), fov=None):
        return compare_layout(report, self.obs, size, fov)

    def test_estimate_uses_depth_axis_and_fov_with_aspect_ratio(self):
        report = geometry_report()
        _, anchor, scale = self.compare(report)
        np.testing.assert_allclose(anchor, [12, 0, 0], atol=1e-6)
        self.assertAlmostEqual(scale.current_z_m, 12)
        self.assertAlmostEqual(scale.reference_z_m, 30)
        self.assertAlmostEqual(scale.target_radius_m, 30)
        lo, hi = scale.radius_interval_m
        self.assertTrue(lo < 30 < hi)
        self.assertEqual(scale.ref_fov_source, "live_prior")
        # 参考图高度不变，宽度加倍，水平 FOV 不变时像素焦距也会加倍。
        self.assertAlmostEqual(self.compare(report, (256, 128))[2].reference_z_m, 60)
        fov = float(np.degrees(2 * np.arctan(2)))
        calibrated = self.compare(report, (256, 128), fov)[2]
        self.assertAlmostEqual(calibrated.reference_z_m, 30)
        self.assertEqual(calibrated.ref_fov_source, "configured")
        report["observed_element_camera_map"][0]["scale_axis"] = "width"
        self.assertEqual(self.compare(report, (256, 128))[2].direction, "hold")

    def test_off_axis_radial_depth_and_camera_offset_are_not_the_orbit_radius(self):
        report = geometry_report()
        report["observed_element_camera_map"][0]["bbox"] = [690, 125, 810, 875]
        self.obs.views["front"].position = np.array([1., 0., 0.])
        _, anchor, scale = self.compare(report)
        radius = float(np.linalg.norm(anchor[:2]))
        self.assertGreater(radius, 13)
        self.assertAlmostEqual(scale.reference_z_m, 30)
        self.assertAlmostEqual(scale.target_radius_m, radius + 18 * radius / 13)
        self.assertNotAlmostEqual(scale.target_radius_m, scale.reference_z_m)

    def test_noncomparable_measurements_keep_first_gate_and_no_fake_distance(self):
        for why in ("clipped", "empty", "no_depth", "few_pixels", "unconfirmed", "side", "fragmented"):
            report = geometry_report()
            first = report["observed_element_camera_map"][0]
            second = report["observed_element_camera_map"][1]
            if why == "clipped":
                first["bbox"][1] = 0
            if why == "empty":
                report["ref_elements"][0]["ref_bbox"] = []
            if why == "few_pixels":
                report["ref_elements"][0]["ref_bbox"] = [450, 500, 550, 501]
            if why == "no_depth":
                self.obs.views["front"].depth.fill(np.nan)
            if why == "unconfirmed":
                first["scale_axis"] = "none"
            if why == "side":
                report["relative_azimuth_and_scale"] = "side_or_above"
            if why == "fragmented":
                first["bbox"] = [400, 425, 600, 575]
                second["cameras"] = ["right"]
            with self.subTest(why=why):
                evidence, _, scale = self.compare(report)
                self.assertTrue(evidence["scene_shared"])
                self.assertIsNone(scale)
                self.assertIn("scale_fallback", evidence)
            self.obs.views["front"].depth = wall(12., 65)

    def test_missing_center_does_not_borrow_depth_from_a_different_ray(self):
        self.obs.views["front"].depth[32, 32] = np.nan
        evidence, anchor, scale = self.compare(geometry_report())
        self.assertTrue(evidence["scene_shared"])
        self.assertEqual(evidence["scale_fallback"], "missing_center_depth")
        self.assertIsNotNone(anchor)
        self.assertIsNone(scale)

    def test_named_correspondence_selects_measurable_landmark_in_another_camera(self):
        report = geometry_report()
        row = report["observed_element_camera_map"][0]
        row["cameras"] = ["right"]
        report["ref_elements"].reverse()
        self.obs.views["right"].depth = wall(12., 65)
        evidence, point, measured = self.compare(report)
        self.assertTrue(evidence["fragmented"])
        self.assertEqual(measured.landmark, row["name"])
        self.assertEqual(measured.camera, "right")
        np.testing.assert_allclose(point, [0, 12, 0], atol=1e-6)
        self.assertAlmostEqual(measured.target_radius_m, 30)

    def test_reference_alone_changes_the_selected_orbit_mark_and_not_the_binding(self):
        for size, direction in [(300, "widen"), (750, "hold"), (900, "closer")]:
            model = Script(geometry_report(size), orbit)
            policy = ImageGoalPolicy(model, self.reference, self.root, self.limits)
            decision = policy.decide(self.history, self.obs, 0)
            state = model.calls[1][1]
            self.assertEqual(state["scale_hint"]["direction"], direction)
            self.assertNotIn("radius_m", json.dumps(state))
            self.assertNotIn("reference_z_m", json.dumps(state))
            self.assertTrue(policy.mapping)
            self.assertIsNone(policy.target)
            self.assertIsNone(policy.aligned)
            self.assertIn(decision.waypoint_id, state["marks"]["match_view"])
            radius = np.linalg.norm((policy.memory.anchor - decision.xyz)[:2])
            if direction == "hold":
                self.assertAlmostEqual(radius, 12.)
            else:
                self.assertEqual(radius > 12, direction == "widen")
        reports = [e for line in (self.root / "tools.jsonl").read_text().splitlines()
                   if (e := json.loads(line))["event"] == "reference_scale"]
        self.assertAlmostEqual(reports[0]["target_radius_m"], 30)
        self.assertEqual([e["direction"] for e in reports], ["widen", "hold", "closer"])

    def test_multiview_projection_uses_the_actual_visible_marks_only(self):
        report = geometry_report(500)
        report["observed_element_camera_map"][0]["bbox"] = [375, 375, 625, 625]
        model = Script(report, lambda state: dict(action="match_view", reason="closer",
                                                  waypoint_id=state["marks"]["match_view"][0]))
        policy = ImageGoalPolicy(model, self.reference, self.root, self.limits)
        # 复用共视前缓存中的一帧，随后从新位置看到同一平面。
        policy.memory.remember(0, frame(1, 1), "initial")
        current = frame(0, 2)
        for name in ("left", "right", "down"):
            current.views[name] = self.obs.views[name]
        policy.decide(self.history, current, 1)
        state = model.calls[1][1]
        self.assertEqual(state["scale_hint"]["direction"], "closer")
        self.assertTrue(any("projected_size" in effect for effect in state["mark_effects"].values()))
        self.assertEqual(set(state["mark_effects"]), set(state["marks"]["match_view"]))

    def test_scanning_blind_spot_before_first_gate_does_not_start_mapping(self):
        model = Script(layout(shared=False), dict(action="scan", waypoint_id="", reason="check rear"))
        policy = ImageGoalPolicy(model, self.reference, self.root, self.limits)
        turn = policy.decide(self.history, self.obs, 0)
        self.assertEqual(turn.action, "scan")
        self.assertEqual(model.calls[1][1]["scan_purpose"], "rear")
        self.assertEqual(policy.memory.search_steps, 1)
        self.assertEqual(policy.align_steps, 0)
        self.assertFalse(policy.mapping)
        self.assertIsNone(policy.aligned)

    def test_voluntary_scan_then_reobserve_in_both_transports(self):
        split = geometry_report(relation="too_close")
        a, b = split["observed_element_camera_map"]
        a.update(bbox=[750, 125, 850, 875])
        b.update(cameras=["right"], bbox=[150, 400, 250, 600])
        for mode in ("json_schema", "function_calling"):
            model = VLM("http://local.invalid", "test", None, image_goal_tool_mode=mode)
            policy = ImageGoalPolicy(model, self.reference, self.root, self.limits)
            history = History("", 3)
            sent = []

            def respond(request):
                body = json.loads(request.data)
                state = json.loads(body["messages"][1]["content"][0]["text"])
                sent.append(state)
                if "marks" not in state:
                    name = "report_layout"
                    payload = split if len(sent) == 1 else geometry_report(relation="too_close")
                else:
                    actions = ([f["function"]["name"] for f in body["tools"]] if "tools" in body
                               else body["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"])
                    if len(sent) == 2:
                        self.assertEqual(state["scan_purpose"], "joint_frame")
                        self.assertIn("scan", actions)
                        name, payload = "scan", dict(reason="look between views")
                    else:
                        self.assertNotIn("scan", actions)
                        self.assertEqual(state["last_status"], "scan_turned")
                        self.assertEqual(state["scale_hint"]["direction"], "widen")
                        name = "match_view"
                        payload = orbit(state)
                        payload.pop("action")
                if mode == "function_calling":
                    return answer(name, payload)
                if name != "report_layout":
                    payload = dict({"waypoint_id": ""}, **payload, action=name)
                return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(payload)))])

            with self.subTest(mode=mode), patch.object(model, "_http_json", side_effect=respond):
                turn = policy.decide(history, self.obs, 0)
                self.assertEqual(turn.action, "scan")
                self.assertIsNone(turn.xyz)
                feedback = policy.execute(self.world, self.obs, turn, self.limits, StringIO(), StringIO())
                self.assertEqual(feedback["travel_m"], 0.)
                history.record(self.obs, turn, feedback)
                new = self.world.observe()
                new.views["front"].depth = wall(12., 65)
                move = policy.decide(history, new, 1)
                self.assertEqual(move.action, "match_view")
                self.assertIsNone(policy.aligned)
                self.assertEqual(len(sent), 4)
