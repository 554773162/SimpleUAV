"""Exercise the SAM/ConceptGraphs path with deterministic masks and no model downloads."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from lightning_vln.core.image_goal import conceptgraphs as cg
from lightning_vln.core.image_goal.mapping import InstanceMap, SAMSegmenter
from test_image_mapping import scene, wall


class ConceptGraphsTests(TestCase):
    def setUp(self):
        self.full = np.ones((128, 128), bool)
        self.inner = np.zeros_like(self.full)
        self.inner[32:96, 32:96] = True

    def test_no_rgbd_resplit_or_fabricated_instance(self):
        m = InstanceMap(segmenter=Mock(side_effect=[[self.full], []]))
        im = Image.new("RGB", (128, 128), "red")
        im.paste("blue", (64, 0, 128, 128))
        depth = wall(4)
        depth[:, 16:] *= 2
        m.update(scene(depth, im))
        self.assertEqual(list(m.instances), [1])
        self.assertTrue((m.current_labels["front"] == 1).all())
        m.update(scene(depth, im, stamp=2))
        self.assertEqual(m.current_boxes, {})
        self.assertFalse(m.observed_now(1))
        self.assertEqual(m.diagnostics()["last_views"]["front"]["unassigned_valid_pixels"], 1024)
        self.assertEqual(m.diagnostics()["backend"], "sam_conceptgraphs")

    def test_nested_mask_subtraction_and_tracking_in_3d(self):
        m = InstanceMap(segmenter=lambda rgb: [self.full, self.inner])
        depth = wall(9)
        depth[8:24, 8:24] = wall(4)[8:24, 8:24]
        m.update(scene(depth))
        self.assertEqual(m.current_boxes[2]["front"], [250, 250, 750, 750])
        self.assertTrue((m.current_labels["front"][8:24, 8:24] == 2).all())
        np.testing.assert_allclose(m.instances[1].points[:, 0], 9.)
        np.testing.assert_allclose(m.instances[2].points[:, 0], 4.)
        # Same surfaces, slightly translated camera. Both IDs persist.
        m.update(scene(depth, xyz=(0., .05, 0.), stamp=2))
        self.assertEqual([item.observations for item in m.instances.values()], [2, 2])
        m.update(scene(depth, xyz=(0., 50., 0.), stamp=3))
        self.assertEqual(set(m.current_boxes), {3, 4})

    def test_split_in_second_view_removes_retired_id_from_first_view(self):
        left = self.full.copy()
        left[:, 64:] = False
        m = InstanceMap(segmenter=Mock(side_effect=[[self.full], [left, ~left]]))
        obs = scene(wall())
        obs.views["right"] = obs.views["front"]
        events = m.update(obs)
        self.assertIn(dict(kind="split", id=1, children=[2, 3]), events)
        self.assertEqual(set(m.current_boxes), {2, 3})
        self.assertTrue((m.current_labels["front"] == -1).all())
        self.assertEqual(set(np.unique(m.current_labels["right"])), {2, 3})
        m.update(obs)
        self.assertFalse(m.current_boxes)
        self.assertFalse(m.current_labels)

    def test_asymmetric_overlap_and_weighted_feature_fusion(self):
        a = SimpleNamespace(points=np.array([[0., 0., 0.]]), pitch=.1,
                            features=np.array([1., 0.]), observations=3)
        b = SimpleNamespace(points=np.array([[.02, 0., 0.], [1., 0., 0.]]), pitch=.1,
                            features=np.array([0., 1.]), observations=1)
        self.assertEqual(cg.compute_overlap_matrix_2set([a], [b])[0, 0], .5)
        self.assertEqual(cg.compute_overlap_matrix_2set([b], [a])[0, 0], 1.)
        cg.merge_obj2_into_obj1(a, b, lambda points: points)
        np.testing.assert_allclose(a.features, np.array([3., 1.])/np.sqrt(10))
        self.assertEqual(a.observations, 4)

    def test_optional_openclip_uses_local_weights_and_one_batch(self):
        gen = Mock()
        gen.generate.return_value = [{"segmentation": mask} for mask in [self.full, self.inner]]
        clip, torch, model, preprocess = Mock(), Mock(), Mock(), Mock()
        clip.create_model_and_transforms.return_value = model, None, preprocess
        torch.inference_mode.return_value = nullcontext()
        model.encode_image.return_value.float.return_value.cpu.return_value.numpy.return_value = np.array(
            [[2., 0.], [0., 3.]])
        with patch.dict("sys.modules", {"open_clip": clip, "torch": torch}), TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "test.pt"
            path.touch()
            encoder = cg.openclip_encoder(path, "cpu")
            m = InstanceMap(segmenter=SAMSegmenter(gen, encoder))
            m.update(scene(wall()))
            clip.create_model_and_transforms.assert_called_once_with("ViT-H-14", pretrained=str(path), device="cpu")
            model.encode_image.assert_called_once()
            self.assertEqual(preprocess.call_count, 2)
            self.assertEqual(m.diagnostics()["appearance"], "openclip_vit_h_14")
            np.testing.assert_allclose(m.instances[2].features, [0., 1.])
            with self.assertRaises(FileNotFoundError):
                cg.openclip_encoder(path.parent / "missing", "cpu")
