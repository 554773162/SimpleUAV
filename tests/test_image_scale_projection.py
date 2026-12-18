"""用两次真实 RGB-D 建图回放检验候选航点的投影尺度变化。"""
import unittest

import numpy as np

from lightning_vln.core.geometry import ground_bbox
from lightning_vln.core.image_goal.mapping import InstanceMap
from lightning_vln.core.image_goal.scale_projection import projected_scale_changes
from test_image_mapping import scene, wall


def frame(offset, stamp):
    depth = wall(15., 64)
    # 前景平面相距 8 米。相机每平移 0.5 米，实拍边界恰好移动两个像素。
    region = np.s_[24:40, 24-2*offset:40-2*offset]
    depth[region] = wall(8., 64)[region]
    return scene(depth, xyz=(0., .5 * offset, 0.), stamp=stamp)


def mark(key, xyz):
    return dict(waypoint_id=key, xyz=xyz)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.scene = InstanceMap()
        self.scene.update(frame(1, 1))
        self.obs = frame(0, 2)
        self.scene.update(self.obs)
        self.obj = min(self.scene.instances.values(), key=lambda obj: obj.center[0])
        self.bbox = self.scene.current_boxes[self.obj.id]["front"]
        self.anchor = ground_bbox(self.obs.views["front"], self.bbox)
        self.radial = self.anchor.copy()
        self.radial[2] = 0.

    def ratios(self, *marks, axis="height", **kwargs):
        return projected_scale_changes(self.scene, self.obs, "front", kwargs.get("bbox", self.bbox),
                                       axis, kwargs.get("anchor", self.anchor), marks)

    def test_retreat_approach_and_out_of_frame(self):
        for axis in ("width", "height"):
            ratios = self.ratios(mark("W1", -.25*self.radial), mark("W2", .5*self.radial),
                                 mark("W3", .99*self.radial), mark("W4", self.radial), axis=axis)
            self.assertEqual(set(ratios), {"W1", "W2"})
            self.assertAlmostEqual(ratios["W1"], .8)
            self.assertAlmostEqual(ratios["W2"], 2.)

    def test_orbit_changes_span_with_virtual_yaw_and_camera_offset(self):
        self.obs.position = np.array([-1., 0., 0.])  # 相机位于机身前方一米
        pivot = self.anchor.copy()
        pivot[2] = 0.
        turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        candidate = pivot + turn @ (self.obs.position - pivot)
        ratios = self.ratios(mark("W1", candidate))
        # 转过 90° 后，平面最近一侧的轴向深度决定高度，安装偏移随之旋转。
        virtual_center = pivot - turn @ pivot
        nearest = np.min(self.obj.points[:, 1] - virtual_center[1])
        self.assertAlmostEqual(ratios["W1"], 8 / nearest)
        self.assertNotEqual(ratios["W1"], 1.)

    def test_repeated_same_pose_and_retired_id_are_not_multiview(self):
        self.scene = InstanceMap()
        self.scene.update(frame(0, 1))
        self.scene.update(self.obs)
        self.assertEqual(self.ratios(mark("W1", self.obs.position)), {})
        self.scene.update(frame(1, 3))
        self.scene.update(frame(0, 4))
        self.assertTrue(self.ratios(mark("W1", self.obs.position)))
        del self.scene.instances[self.obj.id]
        self.assertEqual(self.ratios(mark("W1", self.obs.position)), {})

    def test_occlusion_bad_association_and_incompatible_measurements(self):
        option = mark("W1", self.obs.position)
        self.assertEqual(self.ratios(option, axis="none"), {})
        self.assertEqual(self.ratios(option, bbox=[50, 50, 900, 900]), {})
        self.assertEqual(self.ratios(option, bbox=[400, 390, 520, 510]), {})
        self.assertEqual(self.ratios(option, anchor=self.anchor * .75), {})
        self.assertEqual(self.ratios(option, anchor=None), {})
        self.scene.current_labels["front"][24:27, 24:27] = -1
        self.assertEqual(self.ratios(option), {})

    def test_degenerate_or_negative_depth_cloud(self):
        self.obj.points[:] = self.obj.points[0]
        self.assertEqual(self.ratios(mark("W1", self.obs.position)), {})
        self.obj.points[0, 0] = -1.
        self.assertEqual(self.ratios(mark("W1", self.obs.position)), {})
