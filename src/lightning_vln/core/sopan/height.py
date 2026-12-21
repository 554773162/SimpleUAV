"""SOPAN §§8.3, 11.5. The VLM labels a measured surface; it never estimates z.

The paper leaves plane fitting and the sampling of marks unspecified. Here
we fit relative NED z = ax+by+c on the component under the body on a grid
of up to 96x96 rays. Within 3 m horizontally, require a sample within .75 m,
4-connected neighbours within .30 m in z and at least 9 points. Refit after
discarding residuals above .20 m. Display at most 32 actual inlier samples.
These are deterministic implementation choices, not paper hyperparameters.
"""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from ..geometry import rays, rotation
from .objects import height_delta
from .types import Primitive


def _component(valid, seed, z):
    if not valid[seed]:
        return np.empty((0, 2), dtype=int)
    seen = np.zeros_like(valid)
    seen[seed] = True
    component = [seed]
    h, w = valid.shape
    for y, x in component:
        for i, j in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if (0 <= i < h and 0 <= j < w and valid[i, j] and not seen[i, j]
                    and abs(z[i, j] - z[y, x]) <= .30):
                seen[i, j] = True
                component.append((i, j))
    return np.asarray(component)


def _measure(obs):
    view = obs.views.get("down")
    if view is None or not view.rgb:
        return None
    h, w = view.depth.shape
    u, v = np.meshgrid(np.linspace(0, w-1, min(w, 96)).round().astype(int),
                       np.linspace(0, h-1, min(h, 96)).round().astype(int))
    depth = view.depth[v, u]
    valid = np.isfinite(depth) & (depth > 0)
    directions = rays(view)[v, u] @ rotation(view.quaternion).T
    points = view.position - obs.position + directions * np.where(valid, depth, 0)[..., None]
    x, y, z = points.transpose(2, 0, 1)
    radius = np.hypot(x, y)
    valid &= (z > 0) & (radius <= 3.)
    seed = np.unravel_index(np.argmin(np.where(valid, radius, np.inf)), depth.shape)
    if not valid[seed] or radius[seed] > .75:
        return None
    for attempt in range(2):
        indices = _component(valid, seed, z)
        if len(indices) < 9:
            return None
        rows, cols = indices.T
        data = points[rows, cols]
        design = np.column_stack((data[:, :2], np.ones(len(data))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, data[:, 2], rcond=None)
        if rank < 3:
            return None
        a, b, c = coefficients
        residual = abs(a*x + b*y + c - z)
        if attempt == 0:
            valid &= residual <= .20
        elif (residual[rows, cols] > .20).any():
            return None

    with Image.open(BytesIO(view.rgb)) as raw:
        image = raw.convert("RGB")
    # SimpleUAV permits different RGB and depth resolutions at the same FOV.
    pixels = np.column_stack(((u[rows, cols]+.5)*image.width/w,
                              (v[rows, cols]+.5)*image.height/h)).astype(int)
    x0, y0 = pixels.min(axis=0).tolist()
    x1, y1 = pixels.max(axis=0).tolist()
    samples = pixels[np.linspace(0, len(pixels)-1, min(32, len(pixels)), dtype=int)].tolist()
    payload = dict(camera_id="down", support_bbox_rgb_xyxy=[x0, y0, x1+1, y1+1],
                   actual_inlier_pixels_xy=samples, image_shape_hw=[image.height, image.width],
                   plane={"body_relative_ned_z_equals_ax_plus_by_plus_c": coefficients.tolist()},
                   component_binding="measured_component_v2")
    draw = ImageDraw.Draw(image)
    r = max(2, min(image.size)//150)
    for px, py in samples:
        draw.line((px-r, py, px+r, py), fill=(255, 0, 255))
        draw.line((px, py-r, px, py+r), fill=(255, 0, 255))
    marked = BytesIO()
    image.save(marked, "PNG")
    return float(c), payload, marked.getvalue()


def vertical(obs, grid, vlm) -> Primitive | None:
    measured = _measure(obs)
    if measured is None:
        return None
    height, payload, marked = measured
    # Skip classification when even an accepted ground surface needs no action.
    if not height_delta(height, 1., binding=True, ground=True):
        return None
    result = vlm.terrain(payload, marked)
    delta = height_delta(
        height, result["confidence"],
        binding=result["support_region_matches"] is True,
        ground=result["surface_class"] in ("ground", "road", "paved_ground", "terrain"),
    )
    if not delta or not grid.clear(obs.position, obs.position - np.array([0., 0., delta])):
        return None
    return Primitive("up" if delta > 0 else "down", abs(delta))
