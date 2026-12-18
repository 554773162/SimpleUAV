"""贯穿配置、决策、结算、复核的离线回放，仅替换模型服务与仿真器。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from lightning_vln.adapters.uavon import image_goal as adapter
from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy
from lightning_vln.core.image_goal.calibration import Calibration
from lightning_vln.core.image_goal.variants import VARIANTS
from portable_experiments import cli, core, image_goal as launcher
from test_image_policy import Script, SideWorld, binding, layout, nav, observe, scene
from test_image_replay import StationaryWorld


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.photo = StationaryWorld().frames["front"][0]

    def command(self, *args):
        output = StringIO()
        with patch.object(sys, "argv", ["experiment.py", *map(str, args)]), redirect_stdout(output):
            cli.main()
        return json.loads(output.getvalue())

    def answer(self, request):
        body = json.loads(request.data)
        phase = body["response_format"]["json_schema"]["name"]
        self.assertNotIn("secret-instance", str(body))
        if phase == "navigation_decision":
            reply = dict(action="stop", view="front", vertical_direction=None, bbox=[425, 425, 575, 575],
                         reason="near", memory="candidate")
        elif phase == "image_goal_layout":
            reply = layout()
        elif phase == "image_goal_scene":
            reply = scene()(json.loads(body["messages"][1]["content"][0]["text"]))
        elif phase == "image_goal_identify":
            state = json.loads(body["messages"][1]["content"][0]["text"])
            target, = [r["id"] for r in state["entities"] if r["center"][0] < 4 and r["center"][0] > 2
                       and r["extent"][1] < 2]
            reply = binding(target)
        else:
            self.assertEqual(phase, "image_goal_navigate")
            reply = nav("stop")
        return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(reply)))])

    def test_prepare_replay_and_compare_every_profile(self):
        config, suite = self.root / "config.json", self.root / "suite"
        (self.root / "secret-instance.jpg").write_bytes(self.photo)
        core.save(self.root / "tasks.json", [
            dict(episode_id="secret-instance", map_name="test", goal_image="secret-instance.jpg",
                 start_pose=dict(start_position=[0, 0, -2], start_quaternionr=[0, 0, 0, 1]), pose=[3, 0, -2])])
        core.save(config, dict(schema=1, benchmark=launcher.BENCHMARK, dataset="tasks.json", model="test",
                               scene="test", mapping_backend="rgbd", decisions=2))
        groups = self.command("image-suite", "--config", config, "--output", suite)["experiments"]
        self.assertEqual(set(groups), set(VARIANTS))
        for name, group in groups.items():
            run = Path(group["output"])
            with self.subTest(name=name):
                self.command("image-prepare", "--config", group["config"], "--output", run)
                frozen = launcher.verified_snapshot(run)
                with patch.object(launcher, "REPO", frozen), patch.object(adapter, "AirSimWorld", return_value=StationaryWorld()), \
                        patch.object(adapter.VLM, "_http_json", side_effect=self.answer), redirect_stdout(StringIO()):
                    stats = launcher.command("image-run", None, run)
                self.assertEqual(stats["sr"], 1.)
                self.assertEqual(stats["variant"], name)
                self.assertEqual(stats["observation_frequency"], 0.)
                review = self.command("image-review", "--output", run)
                self.assertEqual(review["rows"][0]["decisions_logged"], 2 if VARIANTS[name].provisional_stop else 1)
                self.assertIsNone(review["metrics"]["final_id_accuracy"])
        full = groups["full"]["output"]
        paired = self.command("image-compare", "--baseline", groups["baseline"]["output"], "--output", full)
        self.assertEqual(paired["mean_additional_flight_m"], 0)
        labels = self.root / "labels.json"
        self.command("image-review", "--output", full, "--template", labels)
        data = core.read(labels)
        for item in data["episodes"][0]["bindings"]:
            item["correct"] = True
        core.save(labels, data)
        metrics = self.command("image-review", "--output", full, "--labels", labels)["metrics"]
        self.assertEqual(metrics["final_id_accuracy"], 1.)
        self.assertIsNone(metrics["correction_rate"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.command("image-review", "--output", full, "--template", labels)
        self.assertEqual(core.read(labels), data)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.command("image-run", "--output", full, "--labels", labels)

    def test_transient_entity_survives_alignment_and_successful_registration(self):
        world, history = SideWorld(), History("", 2)
        saved = []

        class Inspect(Script):
            def _query(self, messages, schema, parser, iteration, phase, version):
                if phase == "image_goal_identify":
                    parts = messages[1]["content"]
                    saved.append([p["text"] for p in parts[1:] if p["type"] == "text"])
                    self_test.assertLessEqual(sum(p["type"] == "image_url" for p in parts), 13)
                return super()._query(messages, schema, parser, iteration, phase, version)

        self_test = self
        model = Inspect(scene("match_view"), scene("match_view"), scene(), binding(1),
                        nav("recalibrate"), binding(1), observe)
        policy = ImageGoalPolicy(model, self.photo, self.root, Limits())
        policy.decide(history, world.observe(), 0)
        # 实体 1 只在绕飞时出现，随后前相机失去深度。其他相机仍然有可执行的观察标记。
        def hidden():
            frame = world.observe()
            frame.views["front"].depth[:] = 0.
            return frame

        policy.decide(history, hidden(), 1)
        def projected(*_args):
            return Calibration("pnp", [], self.photo, dict(overlay_frame="reference"))

        with patch("lightning_vln.core.image_goal.agent.calibrate", side_effect=projected):
            decision = policy.decide(history, hidden(), 2)
        self.assertEqual(decision.action, "observe")
        self.assertEqual(policy.target, 1)
        self.assertEqual(len(saved), 2)
        for captions in saved:
            self.assertTrue(any("裁剪 ID 1" in s for s in captions))
        for phase, state in model.calls:
            if phase == "image_goal_identify":
                regions = {r["id"]: r for r in state["regions"]}
                self.assertEqual(regions[1]["status"], "history_only")
                self.assertIsNone(regions[1]["bbox"])
                self.assertTrue(any(r["status"] == "live_only" for r in state["regions"]))
            elif phase == "image_goal_navigate":
                self.assertNotIn("stop", state["allowed_actions"])
