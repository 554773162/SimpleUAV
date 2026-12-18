"""不同位置的实拍裁剪在建图时积累，独立于目标绑定。"""

import json
import unittest

import numpy as np
from PIL import Image

from lightning_vln.core.image_goal.mapping import InstanceMap
from test_image_mapping import scene, wall


def frame(stamp, green, y=0., z=0.):
    image = Image.new("RGB", (128, 128), (255, green, 0))
    return scene(wall(), image, (0., y, z), stamp)


class ImageViewHistoryTests(unittest.TestCase):
    def test_history_bounded_and_aligned_with_origins_in_both_backends(self):
        for segmenter in (None, lambda rgb: [np.ones(rgb.shape[:2], dtype=bool)]):
            with self.subTest(segmenter=segmenter):
                mapping = InstanceMap(segmenter=segmenter)
                by_origin = {}
                for index in range(9):
                    mapping.update(frame(index + 1, 3 * index, y=.25 * index))
                    obj = mapping.instances[1]
                    by_origin[(0., .25 * index, 0.)] = obj.crop
                    self.assertEqual(len(obj.view_crops), min(3, index))
                    self.assertNotIn(obj.crop, obj.view_crops)
                self.assertEqual(obj.label, "unclassified")
                summary = json.loads(json.dumps(mapping.summary(), allow_nan=False))[0]
                self.assertEqual(summary["crop_origin_ned_m"], [0., 2., 0.])
                origins = summary["prior_origins_ned_m"]
                self.assertEqual(origins[0], [0., 0., 0.])
                self.assertEqual([by_origin[tuple(p)] for p in origins], obj.view_crops)
                self.assertTrue(all(c.startswith(b"\xff\xd8") for c in obj.view_crops))

    def test_hover_duplicate_image_and_revisit(self):
        mapping = InstanceMap()
        mapping.update(frame(1, 0))
        obj = mapping.instances[1]
        mapping.update(frame(2, 10))
        self.assertEqual(obj.view_crops, [])
        mapping.update(frame(3, 20, y=.5))
        second = obj.crop
        self.assertEqual(len(obj.view_crops), 1)
        mapping.update(frame(4, 20, y=.75))
        self.assertNotIn(second, obj.view_crops)
        mapping.update(frame(5, 25))
        self.assertEqual(obj.view_crops, [second])
        self.assertEqual(mapping.summary()[0]["prior_origins_ned_m"], [(0., .75, 0.)])

    def test_height_change_and_split_do_not_transfer_parent_history(self):
        mapping = InstanceMap()
        mapping.update(frame(1, 0))
        mapping.update(frame(2, 10, z=.25))
        self.assertEqual(len(mapping.instances[1].view_crops), 1)
        split = Image.new("RGB", (128, 128), "red")
        split.paste("blue", (64, 0, 128, 128))
        mapping.update(scene(wall(), split, (0., 0., .25), stamp=3))
        self.assertEqual(set(mapping.instances), {2, 3})
        self.assertTrue(all(not child.view_crops for child in mapping.instances.values()))
        left, right = mapping.summary()
        self.assertEqual(left["nearest_id"], right["id"])
        np.testing.assert_allclose(left["nearest_delta_ned_m"], [0., 4., 0.])
        np.testing.assert_allclose(right["nearest_delta_ned_m"], [0., -4., 0.])


if __name__ == "__main__":
    unittest.main()
