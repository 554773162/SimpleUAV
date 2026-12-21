"""Measured component binding, NED height and guarded control for SOPAN §11.5."""

from io import BytesIO
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from lightning_vln.core.geometry import rays, rotation
from lightning_vln.core.sopan.height import vertical
from lightning_vln.core.sopan.types import Primitive
from lightning_vln.core.types import Observation, View


def downward(height):
    rgb = BytesIO()
    Image.new("RGB", (192, 128), color=(50, 100, 150)).save(rgb, "PNG")
    body = np.array([3., 8., -31.])
    view = View(rgb.getvalue(), np.ones((64, 96)), body + [.2, 0., .1],
                np.array([0., -1., 0., 1.]), 90., 0)
    # Sloped surface z = height + 0.1*x relative to the body, measured by
    # a displaced camera in radial range with half-resolution depth.
    directions = rays(view) @ rotation(view.quaternion).T
    view.depth = (height + .1*.2 - .1) / (directions[:, :, 2] - .1*directions[:, :, 0])
    return Observation(body, {"down": view})


class HeightTests(unittest.TestCase):
    def setUp(self):
        self.grid, self.vlm = Mock(), Mock()
        self.grid.clear.return_value = True
        self.vlm.terrain.return_value = dict(surface_class="paved_ground",
                                             support_region_matches=True, confidence=.65)

    def test_component_projection_and_ground_height_are_measured(self):
        obs = downward(8.)
        # Isolated depth discontinuity inside the support bbox must not be marked.
        obs.views["down"].depth[36, 52] = 1.
        decision = vertical(obs, self.grid, self.vlm)
        self.assertEqual(decision.action, "up")
        self.assertAlmostEqual(decision.value, 2.)
        np.testing.assert_allclose(self.grid.clear.call_args.args[1], [3., 8., -33.])
        payload, marked = self.vlm.terrain.call_args.args
        self.assertEqual(payload["camera_id"], "down")
        self.assertEqual(payload["component_binding"], "measured_component_v2")
        self.assertEqual(payload["image_shape_hw"], [128, 192])
        self.assertNotIn([105, 73], payload["actual_inlier_pixels_xy"])
        x0, y0, x1, y1 = payload["support_bbox_rgb_xyxy"]
        with Image.open(BytesIO(marked)) as image:
            self.assertEqual(image.getpixel((0, 0)), (50, 100, 150))
            for x, y in payload["actual_inlier_pixels_xy"]:
                self.assertTrue(x0 <= x < x1 and y0 <= y < y1)
                self.assertEqual(image.getpixel((x, y)), (255, 0, 255))
                self.assertEqual(image.getpixel((x+2, y)), (255, 0, 255))
                self.assertEqual(image.getpixel((x, y-2)), (255, 0, 255))

    def test_descent_respects_motion_guard(self):
        obs = downward(21.)
        self.assertEqual(vertical(obs, self.grid, self.vlm), Primitive("down", 3.))
        np.testing.assert_allclose(self.grid.clear.call_args.args[1], [3., 8., -28.])
        self.grid.clear.return_value = False
        self.assertIsNone(vertical(obs, self.grid, self.vlm))

    def test_interpretation_required(self):
        for override in (dict(surface_class="roof"), dict(surface_class="vegetation"),
                         dict(confidence=.64), dict(support_region_matches=False)):
            with self.subTest(override=override):
                self.vlm.terrain.return_value = dict(
                    surface_class="road", support_region_matches=True, confidence=.9) | override
                self.assertIsNone(vertical(downward(6.), self.grid, self.vlm))
        self.grid.clear.assert_not_called()

    def test_no_measurement_or_no_need_no_request(self):
        obs = downward(6.)
        obs.views["down"].depth.fill(np.nan)
        self.assertIsNone(vertical(obs, self.grid, self.vlm))
        self.assertIsNone(vertical(downward(12.), self.grid, self.vlm))
        self.vlm.terrain.assert_not_called()
