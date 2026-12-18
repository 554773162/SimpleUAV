"""CPU fixtures use camera measurements only, including radial depth and changing poses."""

from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from lightning_vln.core.geometry import camera_rays
from lightning_vln.core.image_goal.mapping import InstanceMap, sam_segmenter
from lightning_vln.core.types import Observation, View


def scene(depth, image=None, xyz=(0, 0, 0), stamp=1, q=(0, 0, 0, 1)):
    data = BytesIO()
    (image or Image.new("RGB", (128, 128), "red")).save(data, "PNG")
    pos = np.array(xyz, dtype=float)
    return Observation(pos, {"front": View(data.getvalue(), depth, pos, np.array(q), 90., stamp)})


def wall(x=4.0, size=32):
    return x / camera_rays(size, size, 90)[..., 0]


def patch_frame(size, stamp, patch=None, offset=0.):
    image = Image.new("RGB", (128, 128), "grey")
    if patch is not None:
        image.paste("red", patch)
    frame = scene(wall(3.6, size), image, xyz=(0, offset, 0), stamp=stamp)
    data = BytesIO()
    image.save(data, "JPEG", quality=95)
    frame.views["front"].rgb = data.getvalue()
    return frame


class ImageMappingTests(unittest.TestCase):
    def test_projection_coverage_and_duplicate(self):
        m = InstanceMap()
        frame = scene(wall())
        self.assertEqual(m.update(frame), [{"kind": "new", "id": 1}])
        obj = m.instances[1]
        np.testing.assert_allclose(obj.points[:, 0], 4)
        self.assertTrue(obj.risk)
        self.assertEqual(m.update(frame), [])
        self.assertEqual(obj.observations, 1)
        obj.label = "wall"
        m.update(scene(wall(), stamp=2))
        self.assertEqual(len(obj.coverage), 1)
        m.update(scene(wall(), xyz=(0, 2, 0), stamp=3))
        self.assertEqual(len(m.instances), 1)
        self.assertEqual(len(obj.coverage), 2)
        self.assertEqual(m.summary()[0]["label"], "wall")
        self.assertLessEqual(len(obj.points), 512)
        self.assertEqual(obj.observations, 3)
        self.assertTrue(obj.crop.startswith(b"\xff\xd8"))
        json.dumps(m.summary(), allow_nan=False)

    def test_rotation_and_invalid_ranges(self):
        m = InstanceMap(max_depth=10)
        depth = np.full((32, 32), np.inf)
        depth[0] = np.nan
        depth[1] = 0
        depth[2] = .01
        depth[3] = 10
        self.assertEqual(m.update(scene(depth)), [])
        m.update(scene(wall(), q=(0, 0, 1, 1), xyz=(1, 2, 3)))
        np.testing.assert_allclose(m.instances[1].points[:, 1], 6)

    def test_rgbd_foreground_risk_and_spatial_neighbors(self):
        m = InstanceMap()
        depth = wall(9)
        depth[10:22, 10:22] = wall()[10:22, 10:22]
        m.update(scene(depth))
        self.assertEqual(len(m.instances), 2)
        front, back = sorted(m.instances.values(), key=lambda item: item.center[0])
        self.assertFalse(front.risk)
        self.assertTrue(back.risk)
        self.assertEqual(m.summary()[0]["nearest_id"], front.id)
        m.update(scene(depth, stamp=2))
        self.assertEqual(len(m.instances), 2)
        self.assertEqual(front.observations, 2)

    def test_split_retires_binding_and_prevents_remerge(self):
        m = InstanceMap()
        m.update(scene(wall()))
        m.instances[1].label = "old"
        image = Image.new("RGB", (128, 128), "red")
        image.paste("blue", (64, 0, 128, 128))
        changes = m.update(scene(wall(), image, stamp=2))
        self.assertIn(dict(kind="split", id=1, children=[2, 3]), changes)
        self.assertEqual(set(m.instances), {2, 3})
        self.assertEqual(m.instances[2].label, "unclassified")
        m.update(scene(wall(), stamp=3))
        self.assertEqual(set(m.instances), {2, 3})
        self.assertTrue((m.instances[2].points[:, 1] < 0).all())
        self.assertTrue((m.instances[3].points[:, 1] > 0).all())

    def test_foreground_occlusion_does_not_retire_or_refresh_background(self):
        m = InstanceMap()
        m.update(scene(wall(8)))
        background = m.instances[1]
        background.label = "wall"
        original = background.points.copy()
        depth = wall(8)
        depth[:, 12:20] = wall(4)[:, 12:20]
        # A nearer vertical strip cuts the same wall into disconnected visible pieces.
        self.assertEqual(m.update(scene(depth, stamp=2)), [{"kind": "new", "id": 2}])
        self.assertEqual(m.update(scene(depth, stamp=3)), [])
        self.assertFalse(m.observed_now(1))
        self.assertTrue(m.observed_now(2))
        self.assertEqual(background.observations, 1)
        np.testing.assert_array_equal(background.points, original)
        self.assertEqual(m.update(scene(wall(8), stamp=4)), [])
        self.assertTrue(m.observed_now(1))
        self.assertEqual(m.instances[1].label, "wall")
        self.assertEqual(background.observations, 2)

    def test_visible_boundary_still_splits_with_a_nearby_occluder(self):
        # Same appearance on both sides. A mask boundary persists below the occluder.
        mask = np.zeros((128, 128), bool)
        mask[:, :64] = True
        mask[:64, 48:80] = False  # Keep the foreground strip as one shared mask.
        # The segmenter supplies all three regions, including the occluder.
        strip = np.zeros_like(mask)
        strip[:64, 48:80] = True
        m = InstanceMap(segmenter=Mock(side_effect=[[np.ones_like(mask)], [mask, ~(mask | strip), strip]]))
        m.update(scene(wall(8)))
        depth = wall(8)
        depth[:16, 12:20] = wall(4)[:16, 12:20]
        changes = m.update(scene(depth, stamp=2))
        self.assertIn(dict(kind="split", id=1, children=[2, 3]), changes)
        self.assertNotIn(1, m.instances)

    def test_small_new_region_can_split_a_large_track(self):
        m = InstanceMap()
        m.update(scene(wall()))
        image = Image.new("RGB", (128, 128), "red")
        image.paste("blue", (56, 56, 72, 72))
        changes = m.update(scene(wall(), image, stamp=2))
        self.assertIn(dict(kind="split", id=1, children=[2, 3]), changes)
        self.assertNotIn(1, m.instances)
        self.assertLess(m.instances[3].extent[1], 1)
        self.assertEqual(m.update(scene(wall(), image, stamp=3)), [])

    def test_sparse_parent_votes_split_high_resolution_foreground(self):
        for size, radius in ((64, 16), (192, 16), (192, 8)):
            with self.subTest(size=size, radius=radius):
                m = InstanceMap()
                m.update(patch_frame(size, 1))
                patch = (64-radius, 64-radius, 64+radius, 64+radius)
                changes = m.update(patch_frame(size, 2, patch))
                self.assertIn(dict(kind="split", id=1, children=[2, 3]), changes)
                self.assertNotIn(1, m.instances)
                # The replacement background must not retain samples inside the new foreground.
                distance = np.max(np.abs(m.instances[2].points[:, 1:]), axis=1)
                self.assertGreater(distance.min(), 3.6*radius/64 - .01)
                self.assertEqual(m.update(patch_frame(size, 3, patch)), [])

    def test_grazing_overlap_adds_a_candidate_without_retiring_parent(self):
        m = InstanceMap()
        m.update(patch_frame(64, 1))
        # The old surface now overlaps only 4 of the foreground's 16 columns.
        changes = m.update(patch_frame(64, 2, (64, 48, 96, 80), offset=3.15))
        self.assertFalse(any(event["kind"] == "split" for event in changes))
        self.assertEqual(set(m.instances), {1, 2})

    def test_external_masks_are_resampled_without_target_input(self):
        def segment(rgb):
            self.assertEqual(rgb.shape, (128, 128, 3))
            mask = np.zeros(rgb.shape[:2], bool)
            mask[:, :64] = True
            return [mask]

        m = InstanceMap(segmenter=segment)
        m.update(scene(wall()))
        # Unassigned pixels are reported but do not manufacture a background instance.
        self.assertEqual(len(m.instances), 1)
        self.assertEqual(m.current_boxes[1]["front"], [0, 0, 500, 1000])
        self.assertTrue((m.current_labels["front"][:, 16:] == -1).all())
        self.assertEqual(m.diagnostics()["last_views"]["front"]["unassigned_valid_pixels"], 512)
        self.assertTrue(m.instances[1].risk)

    def test_sam_adapter(self):
        model = Mock()
        generator = Mock()
        rgb = np.zeros((16, 32, 3), np.uint8)
        mask = np.ones((16, 32), bool)
        generator.return_value.generate.return_value = [{"segmentation": mask}]
        sam = Mock(sam_model_registry={"vit_b": model}, SamAutomaticMaskGenerator=generator)
        with patch.dict("sys.modules", segment_anything=sam):
            segment = sam_segmenter("test.pth", device="cpu")
            self.assertIs(segment(rgb)[0], mask)
        model.assert_called_once_with(checkpoint="test.pth")
        model.return_value.to.assert_called_once_with(device="cpu")
        generator.return_value.generate.assert_called_once_with(rgb)

    def test_multiple_cameras_share_world_and_filter_vertical_baseline(self):
        m = InstanceMap()
        obs = scene(wall())
        obs.views["down"] = scene(wall(), q=(0, -1, 0, 1)).views["front"]
        m.update(obs)
        self.assertEqual(len(m.instances), 2)
        down = m.instances[2]
        np.testing.assert_allclose(down.points[:, 2], 4)
        self.assertEqual(down.coverage, [])
        self.assertEqual(m.update(obs), [])

    def test_bound_and_no_id_recycling(self):
        m = InstanceMap()
        depth = wall()
        depth[::3, :] = np.nan
        depth[:, ::4] = np.nan
        all_events = []
        for i in range(6):
            all_events.extend(m.update(scene(depth, xyz=(0, 15*i, 0))))
        self.assertLessEqual(len(m.instances), 128)
        removed = {e["id"] for e in all_events if e["kind"] == "removed"}
        self.assertTrue(removed)
        self.assertFalse(removed & m.instances.keys())
