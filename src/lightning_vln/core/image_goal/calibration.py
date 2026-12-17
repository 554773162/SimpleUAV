"""把当前实体投回参考图。配准不足时只标记已知位姿的现场帧。"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from lightning_vln.core.geometry import rotation, valid_depth
from lightning_vln.core.types import View

if TYPE_CHECKING:
    from .mapping import Instance


@dataclass
class Calibration:
    mode: str
    regions: list[dict]
    overlay: bytes
    diagnostics: dict


def _image(data):
    with Image.open(BytesIO(data)) as image:
        image.thumbnail((1024, 1024))
        return image.convert("RGB")


def _camera(size, fov):
    if not 0 < fov < 180:
        raise ValueError("无效水平视场角")
    w, h = size
    f = w / (2 * np.tan(np.radians(fov) / 2))
    return np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1.]])


def _ranges(uv, size, depth):
    # RGB 与径向深度常有不同分辨率。最近邻取样，不跨越边界插值。
    shape = np.array(depth.shape[::-1])
    x, y = np.clip(((uv + .5) * shape / size).astype(int), 0, shape-1).T
    return depth[y, x]


def _matches(cv, live, ref):
    sift = cv.SIFT_create(nfeatures=1400)
    (a, da), (b, db) = [sift.detectAndCompute(np.asarray(i.convert("L")), None)
                        for i in (live, ref)]
    if min(len(a), len(b)) < 10:
        return np.empty((2, 0, 2))

    def unique(x, y):
        return {m.queryIdx: m.trainIdx for m, n in cv.BFMatcher().knnMatch(x, y, k=2)
                if m.distance < .75*n.distance}

    reverse = unique(db, da)
    pairs = [(a[i].pt, b[j].pt) for i, j in unique(da, db).items() if reverse.get(j) == i]
    return np.asarray(pairs).reshape(-1, 2, 2).transpose(1, 0, 2)


def _spread(xy, size):
    # 归一化后要求二维支撑，拒绝一条边上的近共线内点。
    return np.linalg.eigvalsh(np.cov((xy/size).T))[0] > .0016


def _pose(cv, uv, dst, live, ref, aligned, k, kr, info):
    distance = _ranges(uv, live.size, aligned.depth)
    keep = valid_depth(distance, 100.) & (distance >= .15)
    if keep.sum() < 10:
        return None
    # OpenCV 坐标为右、下、前。用对齐相机局部坐标求解，避免大世界坐标抵消。
    rays = (uv[keep] - k[:2, 2]) / k[0, 0]
    xyz = np.column_stack((rays, np.ones(len(rays))))
    xyz *= (distance[keep] / np.linalg.norm(xyz, axis=1))[:, None]
    pixels = np.ascontiguousarray(dst[keep])
    ok, r, t, indices = cv.solvePnPRansac(
        xyz, pixels, kr, None, flags=cv.SOLVEPNP_EPNP, iterationsCount=200,
        reprojectionError=4., confidence=.999)
    if not ok or indices is None:
        return None
    ii = indices.ravel()
    info["pnp_inliers"] = int(len(ii))
    if len(ii) < max(10, .5*len(xyz)) or not _spread(pixels[ii], ref.size):
        return None
    x = xyz[ii]
    singular = np.linalg.svd(x-x.mean(axis=0), compute_uv=False)
    if singular[-1] <= .01*singular[0]:
        return None
    r, t = cv.solvePnPRefineLM(x, pixels[ii], kr, None, r, t)
    matrix = cv.Rodrigues(r)[0]
    projected = (x @ matrix.T + t.ravel()) @ kr.T
    if not np.isfinite(projected).all() or np.min(projected[:, 2]) <= .05:
        return None
    error = np.linalg.norm(projected[:, :2]/projected[:, 2:] - pixels[ii], axis=1)
    info["median_error_px"] = round(float(np.median(error)), 3)
    info["p90_error_px"] = round(float(np.percentile(error, 90)), 3)
    if np.median(error) > 2.5 or info["p90_error_px"] > 4.:
        return None
    info["aligned_to_reference_cv"] = np.column_stack((matrix, t)).round(7).tolist()
    return matrix, t.ravel()


def _bridge(cv, uv, dst, live, ref, info):
    """仅传递近似布局。拒绝内点集中、图像翻折或尺度异常的单应性。"""
    h, mask = cv.findHomography(uv, dst, cv.RANSAC, 4.)
    if h is None or not np.isfinite(h).all():
        return None
    keep = mask.ravel().astype(bool)
    info["bridge_inliers"] = int(keep.sum())
    if (keep.sum() < max(10, .5*len(uv)) or not _spread(uv[keep], live.size)
            or not _spread(dst[keep], ref.size)):
        return None
    corners = np.array([[0, 0], [live.width, 0], live.size, [0, live.height]])
    warped = np.column_stack((corners, np.ones(4))) @ h.T
    if np.any(warped[:, 2] <= .01):
        return None
    contour = (warped[:, :2]/warped[:, 2:]).astype("float32")
    scale = cv.contourArea(contour, oriented=True) / (ref.width*ref.height)
    if cv.isContourConvex(contour) and .1 < scale < 10:
        return h, uv[keep]
    return None


def _register(live, ref, aligned, k, kr, info):
    try:
        import cv2 as cv
    except ImportError:
        info["fallback"] = "opencv_unavailable"
        return "layout", None
    try:
        uv, dst = _matches(cv, live, ref)
        info["matches"] = len(uv)
        if len(uv) >= 10:
            try:
                pose = _pose(cv, uv, dst, live, ref, aligned, k, kr, info)
            except cv.error:
                pose = None
            if pose is not None:
                return "pnp", pose
            bridge = _bridge(cv, uv, dst, live, ref, info)
            if bridge is not None:
                return "bridge", bridge
        info["fallback"] = "insufficient_geometric_support"
    except cv.error:
        info["fallback"] = "registration_failed"
    return "layout", None


def _visible(points, ids, k, size, depth=None):
    """光轴深度的稀疏 Z-buffer。已知现场视角时还要剔除实测表面后方的点。"""
    keep = np.isfinite(points).all(axis=1) & (points[:, 2] > .05)
    points, ids = points[keep], ids[keep]
    uv = points[:, :2] / points[:, 2:] * k[0, 0] + k[:2, 2]
    keep = ((uv >= -.5) & (uv < np.array(size)-.5)).all(axis=1)
    if depth is not None:
        d = _ranges(uv, size, depth)
        keep &= ~valid_depth(d, 100.) | (d < .15) | (np.linalg.norm(points, axis=1) <= d*1.03+.15)
    uv, z, ids = uv[keep], points[keep, 2], ids[keep]
    cell = np.maximum(1, np.array(size)//160)
    x, y = ((uv+.5)/cell).astype(int).T
    key = y*size[0]+x
    order = np.argsort(z, kind="stable")
    _, first, back = np.unique(key[order], return_index=True, return_inverse=True)
    front = order[first[back]]
    return uv[order], z[order], ids[order], ids[front]


def _box(uv, size):
    xy = np.floor(uv+.5).astype(int)
    return np.concatenate((np.floor(xy.min(axis=0)*1000/size),
                           np.ceil((xy.max(axis=0)+1)*1000/size))).astype(int).tolist()


def live_regions(view: View, instances: dict[int, Instance]):
    """弱配准时也可检查其他现场视角。这里只报告实拍区域，绝不伪造参考图坐标。"""
    if not instances:
        return []
    size = view.depth.shape[::-1]
    points = np.concatenate([item.points for item in instances.values()])
    ids = np.repeat(list(instances), [len(item.points) for item in instances.values()])
    xyz = ((points-view.position) @ rotation(view.quaternion))[:, [1, 2, 0]]
    uv, z, owners, front = _visible(xyz, ids, _camera(size, view.fov), size, view.depth)
    regions = []
    for instance_id in np.unique(owners):
        visible = (owners == instance_id) & (front == instance_id)
        if visible.sum() >= 4:
            regions.append(dict(id=int(instance_id), current_bbox=_box(uv[visible], size),
                                visible_points=int(visible.sum()), status="live_only", bbox=None,
                                current_depth_m=round(float(np.median(z[visible])), 3)))
    return regions


def calibrate(reference: bytes, aligned: View, instances: dict[int, Instance],
              ref_fov: float | None = None) -> Calibration:
    live, ref = _image(aligned.rgb), _image(reference)
    fov = aligned.fov if ref_fov is None else ref_fov
    k, kr = _camera(live.size, aligned.fov), _camera(ref.size, fov)
    info = {"ref_fov_prior": float(fov), "aligned_timestamp": int(aligned.timestamp)}
    mode, transform = _register(live, ref, aligned, k, kr, info)
    info["overlay_frame"] = "aligned" if mode == "layout" else "reference"
    info["depth_frame"] = "reference" if mode == "pnp" else "aligned"
    overlay = (live if mode == "layout" else ref).copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    regions = []
    if instances:
        world = np.concatenate([item.points for item in instances.values()])
        ids = np.repeat(list(instances), [len(item.points) for item in instances.values()])
        xyz = ((world-aligned.position) @ rotation(aligned.quaternion))[:, [1, 2, 0]]
        if mode == "pnp":
            matrix, t = transform
            uv, z, ids, owner = _visible(xyz @ matrix.T+t, ids, kr, ref.size)
        else:
            uv, z, ids, owner = _visible(xyz, ids, k, live.size, aligned.depth)
        for instance_id in np.unique(ids):
            visible = (ids == instance_id) & (owner == instance_id)
            pixels = uv[visible]
            if not len(pixels):
                continue
            region = {"id": int(instance_id), "depth_m": round(float(np.median(z[visible])), 3),
                      "visible_points": len(pixels),
                      "occluded_by": np.unique(owner[(ids == instance_id) & ~visible]).tolist()}
            if mode != "pnp":
                region["aligned_bbox"] = _box(pixels, live.size)
            if mode == "bridge":
                h, matches = transform
                # 背景单应性不一定适用于小前景。缺少局部支撑时仍保留实拍框和
                # 候选 ID 供模型核验，但不在参考图上画出未经支持的对应。
                pad = .04*np.array(live.size)
                near = (matches >= pixels.min(axis=0)-pad) & (matches <= pixels.max(axis=0)+pad)
                warped = np.column_stack((pixels, np.ones(len(pixels)))) @ h.T
                pixels = warped[:, :2]/warped[:, 2:]
                pixels = pixels[((pixels >= -.5) & (pixels < np.array(ref.size)-.5)).all(axis=1)]
                if not near.all(axis=1).any() or not len(pixels):
                    region.update(bbox=None, status="aligned_only")
                    regions.append(region)
                    continue
            region["bbox"] = None if mode == "layout" else _box(pixels, ref.size)
            regions.append(region)
            x, y = np.floor(pixels+.5).astype(int).T
            palette = ((255, 199, 0), (0, 238, 196), (254, 153, 224), (100, 190, 255))
            color = palette[instance_id % len(palette)]
            draw.point(list(zip(x.tolist(), y.tolist())), fill=(*color, 96))
            draw.rectangle((int(x.min()), int(y.min()), int(x.max()), int(y.max())), outline=color)
            draw.text((int(x.min()), int(y.min())), str(instance_id), fill=color,
                      stroke_width=1, stroke_fill="black")
    buffer = BytesIO()
    overlay.save(buffer, "JPEG", quality=90)
    regions.sort(key=lambda item: item["depth_m"])
    return Calibration(mode, regions, buffer.getvalue(), info)
