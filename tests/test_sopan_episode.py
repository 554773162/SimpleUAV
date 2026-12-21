"""End-to-end CPU contracts using deliberately scripted model and execution doubles."""
from argparse import Namespace
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import sopan as cli
from lightning_vln.adapters.uavon import sopan, sopan_motion
from lightning_vln.core.sopan.policy import Policy
from lightning_vln.core.sopan.types import Primitive
from lightning_vln.core.types import Observation, View


def frame():
    rgb = BytesIO()
    Image.new("RGB", (64, 64)).save(rgb, "PNG")
    return Observation(np.zeros(3), {"front": View(
        rgb.getvalue(), np.full((64, 64), 8.), np.zeros(3),
        np.array([0., 0., 0., 1.]), 90., 0)})


def task():
    return dict(episode_id="0", map_name="Barnyard_test", true_name="sign", size="small",
                description="rectangular sign", pose=[20., 0., 0.], info=dict(geodesic_distance=10.),
                start_pose=dict(start_position=[0., 0., 0.], start_quaternionr=[0., 0., 0., 1.]))


def models():
    encoder, vlm = Mock(), Mock()
    encoder.texts.return_value = np.ones((7, 2))
    encoder.images.return_value = {"front": np.ones((32, 32, 2))}
    mask = np.zeros((64, 64), bool)
    mask[28:36, 28:36] = True
    vlm.propose.return_value = [dict(camera_id="front", id="box", bbox_xyxy=[28, 28, 36, 36])]
    vlm.verify.side_effect = lambda target, obs, candidates: [
        dict(id=c["id"], decision="accept", visible_matches=["mark"],
             visible_conflicts=[], unobserved_attributes=[]) for c in candidates]
    return encoder, Mock(return_value=mask), vlm


def world():
    simulator = Mock()
    simulator.position.return_value = np.zeros(3)
    simulator.collided.return_value = False
    simulator.observe.return_value = frame()
    simulator.collision_record.return_value = {"spawn_collision": False}
    return simulator


class EpisodeTests(unittest.TestCase):
    def test_public_only_verification_and_independent_scoring(self):
        encoder, masker, vlm = models()
        simulator = world()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/"episode"
            row = task()
            with patch.object(sopan_motion, "execute", return_value=dict(
                    trajectory=[[0., 0., 0.]], status="stop", travel_m=0.)):
                result = sopan.run_episode(row, simulator, encoder, masker, vlm, d)
            self.assertEqual(result["actions"], 1)
            self.assertTrue(result["success"])
            self.assertFalse(result["oracle_success"])
            self.assertEqual(result["spl"], 0)
            self.assertEqual(vlm.propose.call_args.args[0], sopan.public_target(row))
            self.assertEqual(vlm.verify.call_args.args[0], sopan.public_target(row))
            self.assertTrue(simulator.lossless_rgb)
            self.assertEqual(json.loads((d/"trace.jsonl").read_text().splitlines()[0])["mode"], "arrival")
            vlm.select.assert_not_called()
        with self.assertRaises(ValueError):
            Policy(task(), encoder, masker, vlm, sopan_motion)

    def test_collision_overrides_stop_and_intermediate_oracle(self):
        samples = [[0, 0, 0], [5, 0, 0], [0, 0, 0]]
        self.assertEqual(sopan.score(task(), "stop", samples)["spl"], 1)
        self.assertTrue(sopan.score(task(), "decision_limit", samples)["oracle_success"])
        result = sopan.score(task(), "collision", samples)
        self.assertFalse(result["oracle_success"] or result["success"])
        self.assertEqual(result["path_length_m"], 10)

    def test_budget_and_spawn_collision(self):
        simulator, policy = world(), Mock()
        policy.decide.return_value = Primitive("turn_left", 90), {}
        with patch.object(sopan_motion, "execute", return_value=dict(
                trajectory=[[0., 0., 0.]], status="executed", travel_m=0.)):
            self.assertEqual(sopan.fly(simulator, policy, StringIO())[:2], ("decision_limit", 150))
            self.assertEqual(policy.record.call_count, 150)
            simulator.collided.return_value = True
            self.assertEqual(sopan.fly(simulator, policy, StringIO())[:2], ("collision", 0))

    def test_menu_feedback_real_geometry_synthetic_features(self):
        encoder, masker, vlm = models()
        # Semantic contrast in one area. No object box or identity claim.
        encoder.images.return_value["front"][:,:,:] = [1., -1.]
        encoder.images.return_value["front"][12:20, 12:20] = [1., 1.]
        vlm.propose.return_value = []
        vlm.describe.return_value = [dict(view_id="0:front", summary="context", scene_cues=[])]
        vlm.select.side_effect = lambda packet: dict(option_id=packet["observation_options"][0]["option_id"],
                                                    rationale="never repeat")
        policy = Policy(sopan.public_target(task()), encoder, masker, vlm, sopan_motion)
        obs = frame()
        first, audit = policy.decide(obs)
        self.assertEqual(audit["mode"], "investigation")
        self.assertIsInstance(first, Primitive)
        json.dumps(audit, allow_nan=False)
        with self.assertRaises(RuntimeError):
            policy.decide(obs)
        policy.record(dict(status="blocked", travel_m=0.))
        _, follow = policy.decide(obs)
        self.assertEqual(follow["search_feedback"]["status"], "blocked")
        self.assertNotIn("never repeat", json.dumps(follow["packet"], allow_nan=False))
        self.assertNotIn("pose", follow["packet"]["public_target"])
        vlm.verify.assert_not_called()

    def test_prepare_matches_table_s3_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(task(), map_name=k, episode_id=str(n))
                    for k, count in sopan.COUNTS.items() for n in reversed(range(count))]
            (root/"val.json").write_text(json.dumps(rows))
            args = Namespace(valset=root, output=root/"prepared", prompts=None, extents=None, subset="s3")
            self.assertEqual(cli.prepare(args)["tasks"], 200)
            self.assertNotIn("SR", cli.summary(args.output))
            self.assertIn("Barnyard_test/3", cli.read(args.output/"plan.json")["tasks"])
            self.assertNotIn("Barnyard_test/0", cli.read(args.output/"plan.json")["tasks"])
            self.assertEqual(len(list(sopan.tasks(root, "full"))), 733)
            with self.assertRaises(FileExistsError):
                cli.prepare(args)
