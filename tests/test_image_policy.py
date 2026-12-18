"""覆盖门控先后、主动核验、飞行中分裂、重绑定和程序化停止保护。"""
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from lightning_vln.core.agent import Limits
from lightning_vln.core.geometry import camera_rays
from lightning_vln.core.image_goal.agent import History, ImageGoalPolicy, run_image_goal
from lightning_vln.core.image_goal.evidence import Hypothesis, Proposal, audit
from lightning_vln.core.image_goal.execution import Action, flight
from test_image_replay import StationaryWorld, layout


class SideWorld(StationaryWorld):
    """起初为同色平面，横移时显出独立颜色区域。相机方向固定，只模拟平移。"""
    def __init__(self):
        super().__init__()
        self.prepare(np.zeros(3), None)
        self.headings = []
        self.with_rgb = []
        self.hit = False

    def collided(self):
        return self.hit

    def face(self, goal):
        self.headings.append(np.array(goal) - self.xyz)
        return True

    def advance(self, velocity, seconds):
        self.xyz += velocity * seconds

    def observe(self, with_rgb=True):
        self.with_rgb.append(with_rgb)
        obs = super().observe(with_rgb)
        view = obs.views["front"]
        rays = camera_rays(64, 64, 90.)
        view.depth = 3.6/rays[..., 0]
        xyz = obs.position + rays*view.depth[..., None]
        visible = (np.abs(xyz[..., 1]) < 1.4) & (np.abs(xyz[..., 2]) < 1.4)
        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        if abs(self.xyz[1]) > .15:
            image[visible] = [255, 0, 0]
        jpg = BytesIO()
        Image.fromarray(image).save(jpg, "JPEG", quality=100, subsampling=0)
        view.rgb = jpg.getvalue()
        return obs


def scene(action="align", shared=True, prefer=True):
    def reply(state):
        assert "position_ned_m" not in state
        mark = "" if action == "align" else state["marks"][action][0]
        return dict(action=action, waypoint_id=mark, reason="layout")
    reply.layout = layout(action, shared, prefer)
    return reply


def binding(key):
    return dict(action="bind", id=key, label="region", description="appearance",
                appearance="supported", ownership="supported", conflict="", reason="visible")


def nav(action, key=0, **fields):
    return dict(dict(action=action, id=key, waypoint_id="", reason="check"), **fields)


def observe(state):
    return nav("observe", waypoint_id=state["marks"]["observe"][0])


class Script:
    def __init__(self, *replies):
        # scene() 依次产生整图报告与标记选择。兜底及无航点时可以单独提供 layout()。
        sequence = []
        for reply in replies:
            if hasattr(reply, "layout"):
                sequence.append(reply.layout)
            sequence.append(reply)
        self.replies = iter(sequence)
        self.calls = []

    def _query(self, messages, schema, parser, iteration, phase, version):
        state = json.loads(messages[1]["content"][0]["text"])
        self.calls.append((phase, state))
        reply = next(self.replies)
        return parser(json.dumps(reply(state) if callable(reply) else reply))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        self.output = Path(out.name)
        self.world = SideWorld()
        self.limits = Limits(decisions=4, stop_distance=5.)
        self.photo = self.world.frames["front"][0]

    def policy(self, model, **kwargs):
        return ImageGoalPolicy(model, self.photo, self.output, self.limits, **kwargs)

    def test_no_mark_does_not_force_alignment(self):
        obs = self.world.observe()
        for v in obs.views.values():
            v.depth[:] = .5
        model = Script(layout("explore", shared=False, prefer=False))
        policy = self.policy(model)
        decision = policy.decide(History("", 0), obs, 0)
        self.assertEqual(decision.action, "recovery_turn")
        self.assertIsNone(decision.xyz)
        self.assertEqual([phase for phase, _ in model.calls], ["image_goal_layout"])
        self.assertIsNone(policy.aligned)
        self.assertFalse(policy.mapping)

    def test_sam_masks_and_stop_share_current_instance_surface(self):
        def masks(rgb):
            full = np.ones(rgb.shape[:2], dtype=bool)
            if rgb[..., 0].max() < 200:
                return [full]
            inner = np.zeros_like(full)
            inner[48:80, 48:80] = True
            return [full, inner]

        world = StationaryWorld()
        world.prepare(np.zeros(3), None)
        def foreground(state):
            key, = [r["id"] for r in state["regions"] if r.get("depth_m", 100.) < 4.]
            return binding(key)
        model = Script(scene(), foreground, nav("stop"), foreground, nav("stop"))
        result = run_image_goal(world, model, world.frames["front"][0], self.output,
                                self.limits, segmenter=masks)
        self.assertEqual(result["status"], "stop")
        checks = [v["audit"] for phase, v in model.calls if phase == "image_goal_navigate"]
        self.assertEqual([c["stage"] for c in checks], ["propose", "confirm"])
        self.assertAlmostEqual(checks[0]["grounded_distance_m"], 3.)
        self.assertEqual(checks[0]["id"], checks[1]["id"])

    def test_separate_gates_and_best_reached_frame_at_alignment_budget(self):
        model = Script(scene("explore", shared=False), scene("match_view"),
                       scene("match_view"), layout("match_view", prefer=False), binding(1), observe)
        policy = self.policy(model, alignment_budget=2)
        for i in range(4):
            policy.decide(History("", 2), self.world.observe(), i)
            self.assertEqual(policy.mapping, i > 0)
            self.assertEqual(policy.revisions, int(i == 3))
        self.assertTrue(policy.fallback)
        self.assertEqual(policy.aligned.timestamp, 3)
        self.assertEqual(policy.frames, 4)  # 首轮未共视的实拍帧在首次门控开启时补入。
        choices = [s["marks"] for phase, s in model.calls if phase == "image_goal_scene"]
        self.assertEqual([set(m) for m in choices], [{"explore"}, {"match_view"}, {"match_view"}])

    def test_model_chooses_side_view_and_split_revokes_pending_stop(self):
        def side(state):
            self.assertEqual(state["audit"]["stage"], "confirm")
            self.assertIn("stop", state["allowed_actions"])
            self.assertIn("observe", state["allowed_actions"])
            return observe(state)

        def new_binding(state):
            self.assertNotIn(1, [item["id"] for item in state["entities"]])
            children = next(e["children"] for e in state["changes"] if e["kind"] == "split" and e["id"] == 1)
            item = min((i for i in state["entities"] if i["id"] in children), key=lambda i: i["extent"][1])
            return binding(item["id"])

        def renew(state):
            self.assertEqual(state["audit"]["stage"], "propose")
            return nav("stop", state["binding"])

        model = Script(scene(), binding(1), nav("stop", 1), binding(1), nav("plan_observation", 1), side,
                       new_binding, renew, lambda s: binding(s["previous_id"]),
                       lambda s: nav("stop", s["binding"]))
        stats = run_image_goal(self.world, model, self.photo, self.output, self.limits, verification_budget=1)
        self.assertEqual(stats["status"], "stop")
        self.assertNotEqual(stats["bound_instance_id"], 1)
        self.assertEqual(stats["observation_arrivals"], 1)
        self.assertGreater(stats["mapped_frames"], stats["decisions"])
        self.assertTrue(all(self.world.with_rgb))
        stored = json.loads((self.output / "instance-map.json").read_text())
        self.assertNotIn(1, [item["id"] for item in stored["instances"]])
        with np.load(self.output / "instance-map.npz", allow_pickle=False) as clouds:
            self.assertEqual(clouds[f"points_{stats['bound_instance_id']}"].shape[1], 3)
        self.assertEqual(len(self.world.headings), 1)  # 只有一次飞行，停位不单独转向。
        logs = [json.loads(row) for row in (self.output / "tools.jsonl").read_text().splitlines()]
        self.assertTrue(any(r["event"] == "binding" and r["previous_id"] == 1 and r["current_id"] != 1
                            for r in logs))
        self.assertTrue(any(r["event"] == "map_update" and r["iteration"] == 1
                            and any(e["kind"] == "split" for e in r["changes"]) for r in logs))

    def test_queries_return_grounded_choices_and_reject_fake_id(self):
        model = Script(scene(), binding(1), nav("query_map"), nav("localize", 1),
                       nav("plan_observation", 1), nav("observe", 1, waypoint_id="invented"))
        with self.assertRaises(ValueError):
            self.policy(model).decide(History("", 1), self.world.observe(), 0)
        self.assertEqual(model.calls[-3][1]["previous_result"][0]["id"], 1)
        self.assertAlmostEqual(model.calls[-2][1]["previous_result"]["distance_m"], 3.6)
        self.assertTrue(model.calls[-1][1]["marks"]["observe"])

    def test_invalid_stop_id_and_empty_conflict_are_rejected(self):
        for reply in [nav("stop", 2), nav("propose_stop", 2), nav("approach", 1, xyz=[30., 0., 0.]),
                      nav("approach", 1, xyz=[0., np.nan, 0.])]:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                self.policy(Script(scene(), binding(1), reply)).decide(History("", 0), self.world.observe(), 0)
        reject = dict(binding(1), action="reject", appearance="contradicted", conflict="")
        with self.assertRaises(ValueError):
            self.policy(Script(scene(), reject)).decide(History("", 0), self.world.observe(), 0)

    def test_describe_updates_only_selected_map_entity(self):
        model = Script(scene(), binding(1), nav("describe", 2), dict(label="wall", description="flat"),
                       observe)
        policy = self.policy(model)
        policy.decide(History("", 0), self.world.observe(), 0)
        self.assertEqual(model.calls[-2], ("image_goal_describe", {"id": 2}))
        self.assertEqual(policy.map.instances[2].label, "wall")
        self.assertEqual(policy.target, 1)
        self.assertNotIn(2, policy.hypotheses)

    def test_unresolved_region_can_be_observed_without_a_fictitious_point(self):
        model = Script(scene(), dict(binding(0), action="unresolved", appearance="unknown", ownership="unknown"),
                       observe)
        policy = self.policy(model)
        action = policy.decide(History("", 0), self.world.observe(), 0)
        self.assertEqual(action.action, "observe")
        self.assertIsNone(policy.target)
        self.assertNotIn(-1, policy.map.instances)
        self.assertNotIn("stop", model.calls[-1][1]["allowed_actions"])

    def test_recalibration_invalidates_previous_marks(self):
        old = []
        def remember(state):
            old.append(state["marks"]["observe"][0])
            return nav("recalibrate")
        model = Script(scene(), binding(1), remember, binding(1),
                       lambda _: nav("observe", waypoint_id=old[0]))
        with self.assertRaises(ValueError):
            self.policy(model).decide(History("", 2), self.world.observe(), 0)
        self.assertNotIn(old[0], model.calls[-1][1]["marks"]["observe"])

    def test_unknown_retains_prior_appearance_but_rejection_cannot_be_overwritten(self):
        h = Hypothesis()
        h.record(binding(1), 1)
        h.record(dict(binding(1), appearance="unknown", ownership="unknown"), 2)
        self.assertEqual(h.gaps, ["ownership"])
        h.record(dict(binding(1), action="reject", appearance="contradicted", conflict="wrong shape"), 3)
        self.assertTrue(h.conflict)
        with self.assertRaises(ValueError):
            h.record(binding(1), 4)

    def test_single_view_can_confirm_stop_without_any_motion(self):
        model = Script(scene(), binding(1), nav("stop", 1), binding(1), nav("stop", 1))
        stats = run_image_goal(self.world, model, self.photo, self.output, self.limits)
        self.assertEqual(stats["status"], "stop")
        self.assertEqual(stats["observation_attempts"], 0)
        self.assertFalse(self.world.headings)
        self.assertEqual(stats["travel_m"], 0)
        self.assertEqual([s["audit"]["stage"] for name, s in model.calls if name == "image_goal_navigate"],
                         ["propose", "confirm"])

    def test_no_stale_frame_or_unobserved_or_far_stop(self):
        policy = self.policy(Script(scene(), binding(1), nav("stop", 1)))
        obs = self.world.observe()
        policy.decide(History("", 0), obs, 0)
        item, h = policy.map.instances[1], policy.hypotheses[1]
        prop = Proposal(1, obs.position, {k: v.timestamp for k, v in obs.views.items()}, 0)

        def check(frame, surface):
            return audit(item, h, frame, prop, 1, surface=surface, limits=self.limits)["stop_allowed"]

        self.assertFalse(check(obs, policy.surface))
        current = self.world.observe()
        self.assertFalse(check(current, None))
        self.assertTrue(check(current, policy.surface))
        self.assertFalse(check(current, current.position + [6., 0., 0.]))
        current.views["right"].timestamp = obs.views["right"].timestamp
        self.assertFalse(check(current, policy.surface))

    def test_collision_prevents_motion_and_stop(self):
        self.world.hit = True
        stats = run_image_goal(self.world, Script(), self.photo, self.output, self.limits)
        self.assertEqual(stats["status"], "collision")
        self.assertEqual(stats["decisions"], 0)
        self.assertEqual(self.world.headings, [])

    def test_obstructed_leg_never_counts_as_new_view(self):
        obs = self.world.observe()
        policy = self.policy(Script())
        action = Action("observe", "test", [3.6, 0, 0], 1, "W1")
        result = policy.execute(self.world, obs, action, self.limits, StringIO(), StringIO())
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(policy.rounds, 0)
        self.assertEqual(policy.observation_arrivals, 0)
        self.assertEqual(policy.observation_attempts, 1)
        self.assertEqual(self.world.headings, [])

    def test_control_depth_without_mapping_before_first_gate(self):
        obs = self.world.observe()
        action = Action("explore", "test", [0, 1, 0], 0)
        flight(self.world, obs, action, self.limits, StringIO(), StringIO(), None)
        self.assertGreater(len(self.world.with_rgb), 1)
        self.assertFalse(any(self.world.with_rgb[1:]))
