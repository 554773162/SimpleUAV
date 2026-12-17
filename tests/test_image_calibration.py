"""离线合成相机测试，无需权重、GPU 或模拟器。"""

import importlib.util
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from lightning_vln.core.image_goal.calibration import calibrate
from lightning_vln.core.types import View


def jpeg(gray):
    data = BytesIO()
    Image.fromarray(gray).save(data, "JPEG", quality=95)
    return data.getvalue()


def entity(*points):
    return SimpleNamespace(points=np.array(points, dtype=float))


def view(rgb, depth):
    return View(rgb, depth, np.array([100., 50., -10.]), np.array([0., 0., 0., 1.]), 90., 42)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.blank = jpeg(np.zeros((192, 256), dtype="uint8"))
        self.texture = np.random.default_rng(53).integers(0, 256, (192, 256), dtype="uint8")
        self.invalid = np.full((96, 128), np.nan)

    def test_no_reference_match_yields_only_aligned_regions(self):
        v = view(self.blank, self.invalid)
        v.quaternion = np.array([0., 0., 1., 1.])  # 偏航 90 度
        instances = {
            9: entity((100, 56, -10), (98, 56, -10)),
            1: entity((100, 53, -10)),
            2: entity((100, 60, -10)),  # 被 1 完全遮挡
            3: entity((100, 49, -10), (0, 51, -10), (np.nan, 0, 0)),
        }
        result = calibrate(self.blank, v, instances)
        self.assertEqual(result.mode, "layout")
        self.assertEqual(result.diagnostics["overlay_frame"], "aligned")
        self.assertEqual([r["id"] for r in result.regions], [1, 9])
        near, far = result.regions
        self.assertIsNone(near["bbox"])
        self.assertAlmostEqual(near["depth_m"], 3.)
        self.assertAlmostEqual(near["aligned_bbox"][0], 500, delta=5)
        self.assertEqual(far["occluded_by"], [1])
        self.assertGreater(far["aligned_bbox"][0], 600)
        json.dumps(result.regions, allow_nan=False)
        self.assertEqual(Image.open(BytesIO(result.overlay)).format, "JPEG")

    def test_depth_occluder_and_missing_opencv(self):
        live = view(jpeg(self.texture), np.full((96, 128), 3.))
        with patch.dict("sys.modules", {"cv2": None}):
            result = calibrate(live.rgb, live, {7: entity((106, 50, -10))})
        self.assertEqual(result.mode, "layout")
        self.assertEqual(result.diagnostics["fallback"], "opencv_unavailable")
        self.assertEqual(result.regions, [])

    def test_empty_map_and_fov(self):
        live = view(self.blank, self.invalid)
        self.assertEqual(calibrate(self.blank, live, {}).regions, [])
        with self.assertRaises(ValueError):
            calibrate(self.blank, live, {}, ref_fov=0)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV")
    def test_non_planar_depth_recovers_reference_projection(self):
        y, x = np.indices(self.invalid.shape)
        v = view(jpeg(self.texture), 7 + np.sin(y/5.) + np.cos(x/6.))
        instances = {2: entity((106, 50, -10), (106, 51, -10))}
        result = calibrate(v.rgb, v, instances)
        self.assertEqual(result.mode, "pnp", result.diagnostics)
        self.assertEqual(result.diagnostics["overlay_frame"], "reference")
        self.assertLess(result.diagnostics["median_error_px"], .1)
        self.assertGreaterEqual(result.diagnostics["pnp_inliers"], 10)
        self.assertAlmostEqual(result.regions[0]["bbox"][0], 500, delta=5)
        self.assertAlmostEqual(result.regions[0]["bbox"][2], 583, delta=5)
        self.assertAlmostEqual(result.regions[0]["depth_m"], 6, delta=.01)
        json.dumps(result.diagnostics, allow_nan=False)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV")
    def test_translated_camera_with_outliers_separates_old_and_new_ids(self):
        # 独立构造非平面场景与向右平移 0.8 m 的参考相机。两点在现场帧重叠，
        # 在参考图中应分开。更新地图后必须能恢复原来未被建图的近处实例。
        v = view(self.blank, self.invalid.copy())
        y, x = np.mgrid[10:91:10, 20:111:10]
        uv = np.column_stack((2*x.ravel()+.5, 2*y.ravel()+.5))
        z = 5. + (x+y) % 7
        v.depth[y, x] = z*np.sqrt(1 + ((x-63.5)/64)**2 + ((y-47.5)/64)**2)
        target = uv.copy()
        target[:, 0] -= 128*.8/z.ravel()
        target[::5] += (22, 31)
        items = {3: entity((108, 50, -10))}
        with patch("lightning_vln.core.image_goal.calibration._matches", return_value=(uv, target)):
            before = calibrate(self.blank, v, items)
            items[4] = entity((104, 50, -10))
            after = calibrate(self.blank, v, items)
        self.assertEqual(after.mode, "pnp", after.diagnostics)
        self.assertEqual([r["id"] for r in before.regions], [3])
        self.assertEqual([r["id"] for r in after.regions], [4, 3])
        self.assertAlmostEqual(after.regions[0]["bbox"][0], 400, delta=5)
        self.assertAlmostEqual(after.regions[1]["bbox"][0], 450, delta=5)
        self.assertEqual(before.regions[0], after.regions[1])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV")
    def test_background_matches_do_not_discard_a_textureless_foreground(self):
        live = view(self.blank, self.invalid)
        # 边缘地标支撑整图布局，中心小物体没有任何局部匹配点。
        xy = np.array([[x, y] for x in (12, 48, 208, 244) for y in (12, 64, 128, 180)], float)
        items = {1: entity((108, 45, -12), (108, 55, -8))}
        with patch("lightning_vln.core.image_goal.calibration._matches", return_value=(xy, xy)):
            before = calibrate(self.blank, live, items)
            items[2] = entity((105, 50, -10), (105, 50.1, -10))
            after = calibrate(self.blank, live, items)
        self.assertEqual(after.mode, "bridge")
        self.assertEqual([r["id"] for r in after.regions], [2, 1])
        foreground, background = after.regions
        self.assertEqual(foreground["status"], "aligned_only")
        self.assertIsNone(foreground["bbox"])
        self.assertAlmostEqual(foreground["aligned_bbox"][0], 500, delta=5)
        self.assertIsNotNone(background["bbox"])
        self.assertEqual(after.overlay, before.overlay)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV")
    def test_planar_depth_uses_weak_layout_transfer(self):
        y, x = np.indices(self.invalid.shape)
        distance = 6*np.sqrt(1+((x-63.5)/64)**2+((y-47.5)/64)**2)
        live = view(jpeg(self.texture), distance)
        reference = jpeg(np.roll(self.texture, 16, axis=1))
        item = entity((106, 49, -11), (106, 51, -9))
        result = calibrate(reference, live, {7: item})
        self.assertEqual(result.mode, "bridge", result.diagnostics)
        region = result.regions[0]
        self.assertEqual(region["id"], 7)
        self.assertAlmostEqual(region["bbox"][0]-region["aligned_bbox"][0], 62.5, delta=5)
        self.assertEqual(result.diagnostics["depth_frame"], "aligned")
        self.assertNotIn("aligned_to_reference_cv", result.diagnostics)


if __name__ == "__main__":
    unittest.main()
