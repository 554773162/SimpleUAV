"""将本轮已通过预检的航点标记在当前实拍图副本上。"""
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lightning_vln.core.geometry import rotation, vector

_INK = "#102638"
_MARK = "#ffdb54"


def _pixel(view, xyz, size):
    """前、右、下相机坐标转换到 RGB 像素。用径向深度排除遮挡和无测量的射线。"""
    local = rotation(view.quaternion).T @ (vector(xyz, 3) - view.position)
    if local[0] <= 0:
        return None
    w, h = size
    f = w / (2 * math.tan(math.radians(view.fov) / 2))
    # 直角转向时消去四元数浮点误差，避免深度采样偏到相邻像素。
    u, v = np.round(local[1:] * f / local[0] + [w / 2, h / 2], 10)
    if not (0 <= u < w and 0 <= v < h):
        return None
    rows, cols = view.depth.shape
    depth = view.depth[int(v * rows / h), int(u * cols / w)]
    if np.isfinite(depth) and depth >= np.linalg.norm(local):
        return int(u), int(v)
    return None


def _jpeg(image):
    buf = BytesIO()
    image.save(buf, "JPEG", quality=93)
    return buf.getvalue()


def _draw(image, point, label, occupied):
    """编号直接落在投影处。画面太小或会遮住已有编号时放弃该点。"""
    font = ImageFont.load_default(size=min(24, max(11, image.width // 36)))
    w, h = math.ceil(font.getlength(label)) + 8, font.size + 8
    if image.width < w or image.height < h:
        return False
    x = min(max(0, point[0] - w // 2), image.width - w)
    y = min(max(0, point[1] - h // 2), image.height - h)
    if any(x < r and x + w > l and y < b and y + h > t for l, t, r, b in occupied):
        return False
    occupied.append((x, y, x + w, y + h))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=4, fill=_INK, outline=_MARK)
    draw.text((x + 4, y + h // 2), label, fill="white", font=font, anchor="lm")
    return True


def render_marks(obs, options):
    """按输入顺序保留每条射线的首个可显示航点。仅返回已画出的动作。"""
    images, shown, rays = {}, [], set()
    occupied = {name: [] for name in obs.views}
    if options:
        for name, view in obs.views.items():
            with Image.open(BytesIO(view.rgb)) as source:
                images[name] = source.convert("RGB")
    for option in options:
        delta = vector(option["xyz"], 3) - obs.position
        distance = np.linalg.norm(delta)
        if distance == 0:
            continue
        ray = tuple(np.round(delta / distance, 10))
        if ray in rays:
            continue
        for name, image in images.items():
            point = _pixel(obs.views[name], option["xyz"], image.size)
            if point is not None and _draw(image, point, option["waypoint_id"], occupied[name]):
                shown.append(option)
                rays.add(ray)
                break
    return [("当前相机 " + name, _jpeg(images[name]) if occupied[name] else view.rgb)
            for name, view in obs.views.items()], shown
