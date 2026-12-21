"""Image-only and language protocols share execution, never their ground truth."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import sopan as cli
import sopan_image as image_cli
from lightning_vln.adapters.uavon import sopan, sopan_motion
from lightning_vln.core.sopan.reference import ImagePolicy, image_query
from lightning_vln.core.sopan.semantic import ENVIRONMENT_QUERIES
from test_sopan_episode import task, models, world, frame
from test_sopan_vlm import picture


def policy():
    encoder, masker, vlm = models()
    encoder.texts.return_value = np.ones((6, 2))
    encoder.reference_features.return_value = np.ones((32, 32, 2))
    vlm.reference_png = picture()
    return ImagePolicy(encoder, masker, vlm, sopan_motion)


class PairTest(unittest.TestCase):
    def test_reference_pool_ignores_patch_norm(self):
        dense = np.zeros((32, 32, 2))
        dense[:16, :, 0] = 9.
        dense[16:, :, 1] = 1.
        np.testing.assert_allclose(image_query(dense), [2**-.5, 2**-.5])
        with self.assertRaises(ValueError):
            image_query(np.zeros_like(dense))

    def test_accepted_eight_metre_target_no_longer_stops(self):
        controller = policy()
        controller.encoder.texts.assert_called_once_with(list(ENVIRONMENT_QUERIES))
        controller.vlm.bind_frames.assert_called_once_with(controller.frames)
        command, audit = controller.decide(frame())
        self.assertTrue(controller.objects.tracks)
        self.assertEqual(audit["mode"], "object")
        self.assertEqual(audit["goal"]["purpose"], "approach")
        self.assertNotEqual(command.action, "stop")
        self.assertEqual(audit["verdicts"][0]["decision"], "accept")
        self.assertGreater(next(iter(audit["tracks"].values()))["arrival_deficit"], 3.)
        self.assertNotIn("rectangular sign", json.dumps(audit))

    def test_measured_arrival_and_five_metre_external_boundary(self):
        controller, w = policy(), world()
        w.observe.return_value.views["front"].depth.fill(2.)
        t = dict(task(), pose=[5., 0., 0.])
        with TemporaryDirectory() as d, patch.object(
                sopan_motion, "execute", return_value=dict(
                trajectory=[[0., 0., 0.]], status="stop", travel_m=0.)):
            r = sopan.execute_episode(t, w, controller, Path(d)/"img", threshold=5.)
            self.assertTrue(r["success"])
            self.assertEqual(r["actions"], 1)
        t["pose"][0] += .001
        self.assertFalse(sopan.score(t, "stop", [[0., 0., 0.]], threshold=5.)["success"])
        self.assertTrue(sopan.score(t, "stop", [[0., 0., 0.]])["success"])

    def test_pair_requires_common_models_spawn_and_exact_target(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lang, img = root/"l", root/"i"
            val = root/"val"
            val.mkdir()
            rows = [dict(task(), map_name=k, episode_id=str(n))
                    for k, count in sopan.COUNTS.items() for n in range(count)]
            cli.save(val/"all.json", rows)
            cli.prepare(Namespace(valset=val, output=lang, prompts=None, extents=None, subset="full"))
            (root/"rgb.png").write_bytes(picture())
            meta = [dict(row, goal_image="rgb.png") for row in rows[:4]]
            meta[1]["start_pose"] = dict(meta[1]["start_pose"], start_position=[1., 0., 0.])
            meta[2]["pose"] = [1., 0., 0.]
            cli.save(root/"test.json", meta)
            image_cli.prepare(Namespace(scene="Barnyard_test", dataset=root/"test.json", output=img))
            for t in image_cli.rows(root/"test.json", "Barnyard_test"):
                self.assertFalse({"true_name", "size", "description"} & t.keys())
            signature = dict(model="model", service="local", radio_hub=1, radio_checkpoint=2,
                             sam_config="config", sam_checkpoint=3)
            for d in (lang, img):
                cli.save(d/"runtime.json", signature)
                cli.save(d/"Barnyard_test/0/result.json", dict(scene="Barnyard_test", episode_id=0))
            r = image_cli.compare(lang, img)
            self.assertEqual(r["counts"], {"paired": 1, "total": 4})
            self.assertEqual(set(r["excluded"].values()),
                             {"different_start", "different_or_ambiguous_target", "incomplete"})
            cli.save(img/"runtime.json", dict(signature, model="mismatch"))
            with self.assertRaises(ValueError):
                image_cli.compare(lang, img)
