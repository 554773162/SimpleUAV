"""取景尺度来自同一地标上的可比跨度，不涉及最终实例或参考照片的真实位姿。"""
from dataclasses import dataclass
import math

import numpy as np

from lightning_vln.core.geometry import rotation


@dataclass(frozen=True)
class ReferenceScale:
    landmark: str
    camera: str
    bbox: list[int]
    axis: str
    ref_fov_source: str
    current_z_m: float
    reference_z_m: float
    current_radius_m: float
    target_radius_m: float
    radius_interval_m: tuple[float, float]
    direction: str

    def hint(self):
        # 米制参数保留在空间工具和日志中，模型按图片中的 W 编号决策。
        return dict(status="estimated", landmark=self.landmark, axis=self.axis,
                    direction=self.direction, ref_fov_source=self.ref_fov_source)

    def projected_size(self, change):
        """将点云预测的新旧跨度比换算为相对参考照片的大小，仅作定性提示。"""
        ratio = self.reference_z_m / self.current_z_m * change
        if math.isclose(ratio, 1., rel_tol=1e-6):
            return "与参考图相当"
        return "比参考图大" if ratio > 1. else "比参考图小"


def _span(box, axis, size, fov):
    """用水平视场角和实际宽高比计算像面跨度 / 焦距，像素为正方形。"""
    if not box or not 0 < fov < 180 or min(size) <= 0:
        return None
    index = 1 if axis == "height" else 0
    lo, hi = box[index], box[index + 2]
    if not 0 < lo < hi < 1000:
        return None
    focal = size[0] / (2 * math.tan(math.radians(fov) / 2))
    span = (hi - lo) * size[index] / 1000
    # 两个端点取整带来的跨度误差上限：一个像素和一个归一化坐标单位。
    resolution = 1 + size[index] / 1000
    if span <= resolution:
        return None
    return span / focal, resolution / focal


def estimate_scale(obs, point, row, ref_box, ref_size, ref_fov, relation, fragmented):
    """保持当前相对方位、相机俯仰和高度，近似换算期望的水平取景半径。"""
    camera = row["cameras"][0]
    view = obs.views[camera]
    axis = row["scale_axis"]
    if axis not in ("height", "width"):
        return None, "no_comparable_span"
    if relation in ("side_or_above", "unseen") or camera == "down":
        return None, "incompatible_view"
    # 实拍 RGB 和 DepthPerspective 共视、等宽高比。用深度网格分辨率估计采样误差。
    live = _span(row["bbox"], axis, view.depth.shape[::-1], view.fov)
    ref = _span(ref_box, axis, ref_size, view.fov if ref_fov is None else ref_fov)
    if live is None or ref is None:
        return None, "missing_clipped_or_unresolved_span"

    # 参照点为现场框中心的实测世界点。AirSim 相机本地 +X 为光轴，深度图数值是径向距离。
    optical = rotation(view.quaternion)[:, 0]
    z = float(optical @ (point - view.position))
    delta = (point - obs.position)[:2]
    radius = float(np.linalg.norm(delta))
    if not math.isfinite(z) or z <= 0 or radius < 1e-6:
        return None, "invalid_depth"
    axial_per_horizontal = float(optical[:2] @ (delta / radius))
    if axial_per_horizontal <= 1e-6:
        return None, "no_horizontal_baseline"

    s, ds = live
    t, dt = ref
    target_z = z * s / t
    # 水平径向移动 dr 对光轴深度的影响为 dr * dot(optical, horizontal_ray)。
    def radius_at(depth):
        return radius + (depth - z) / axial_per_horizontal

    desired = radius_at(target_z)
    lower = radius_at(z * (s - ds) / (t + dt))
    upper = radius_at(z * (s + ds) / (t - dt))
    if not all(math.isfinite(v) and v > 0 for v in (lower, desired, upper)):
        return None, "unreachable_scale"
    if lower <= radius <= upper:
        desired = radius
    direction = "hold" if desired == radius else "widen" if desired > radius else "closer"
    if (fragmented or relation == "too_close") and direction != "widen":
        return None, "inconsistent_layout"
    return ReferenceScale(row["name"], camera, row["bbox"], axis,
                          "live_prior" if ref_fov is None else "configured",
                          z, target_z, radius, desired, (lower, upper), direction), None
