"""航点投影使用当前实拍几何，图像和位姿保持不变。"""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from lightning_vln.core.image_goal.marks import _pixel, render_marks
from test_image_replay import StationaryWorld


def mark(n, xyz):
    return dict(waypoint_id=f"W{n}", action="explore", xyz=xyz)


class MarkTests(unittest.TestCase):
    def setUp(self):
        world = StationaryWorld()
        world.prepare(np.zeros(3), None)
        self.obs = world.observe()

    def test_camera_transforms_and_radial_depth(self):
        for name, point in (("front", [2, 0, 0]), ("left", [0, -2, 0]),
                            ("right", [0, 2, 0]), ("down", [0, 0, 2])):
            view = self.obs.views[name]
            self.assertEqual(_pixel(view, point, (128, 128)), (64, 64))
        front = self.obs.views["front"]
        front.position = np.array([1., -1., 3.])
        self.assertEqual(_pixel(front, [3., 0., 3.5], (128, 128)), (96, 80))
        front.depth[40, 48] = 2.1  # 大于轴向深度，小于真实径向距离
        self.assertIsNone(_pixel(front, [3., 0., 3.5], (128, 128)))
        front.depth[40, 48] = np.nan
        self.assertIsNone(_pixel(front, [3., 0., 3.5], (128, 128)))
        self.assertIsNone(_pixel(front, [0., -1., 3.], (128, 128)))
        self.assertIsNone(_pixel(front, [2., -1., 4.], (128, 128)))

    def test_invisible_and_undrawable_marks_not_offered(self):
        before = [v.rgb for v in self.obs.views.values()]
        for options in ([], [mark(1, [4., 0., 0.]), mark(2, [-2., 0., 0.]),
                             mark(3, [0., 0., -2.]), mark(4, [0., 0., 0.])]):
            images, shown = render_marks(self.obs, options)
            self.assertEqual(shown, [])
            self.assertEqual([data for _, data in images], before)
        tiny = BytesIO()
        Image.new("RGB", (8, 8)).save(tiny, "JPEG")
        self.obs.views["front"].rgb = tiny.getvalue()
        images, shown = render_marks(self.obs, [mark(5, [1., 0., 0.])])
        self.assertEqual(shown, [])
        self.assertEqual(images[0][1], tiny.getvalue())

    def test_one_action_per_body_ray_and_per_camera_pixel(self):
        self.obs.views["front"].position = np.array([0., .7, 0.])
        options = [mark(1, [1., 0., 0.]), mark(2, [2., 0., 0.]),  # 同一机体射线
                   mark(3, [2., -.7, 0.]),  # 与 W1 同一相机射线
                   mark(4, [2., -.69, 0.]),  # 与 W1 同一像素
                   mark(5, [2., 1., 0.]), mark(6, [0., -2., 0.])]
        before = [v.rgb for v in self.obs.views.values()]
        labels = []
        draw_text = ImageDraw.ImageDraw.text

        def record(draw, xy, text, *args, **kwargs):
            labels.append(text)
            return draw_text(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", record):
            images, shown = render_marks(self.obs, options)
        self.assertEqual(labels, ["W1", "W5", "W6"])
        self.assertEqual([o["waypoint_id"] for o in shown], labels)
        self.assertEqual(len(images), 4)
        self.assertEqual(before, [v.rgb for v in self.obs.views.values()])
        self.assertNotEqual(images[0][1], before[0])
        self.assertNotEqual(images[1][1], before[1])
        self.assertEqual([b for _, b in images[2:]], before[2:])

    def test_nearer_visible_mark_can_follow_occluded_one(self):
        options = [mark(1, [4., 0., 0.]), mark(2, [2., 0., 0.]), mark(3, [1., 0., 0.])]
        _, shown = render_marks(self.obs, options)
        self.assertEqual(shown, [options[1]])
