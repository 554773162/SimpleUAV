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


def _pin(image, label, xy, occupied):
    """将读图模型自己提供的位置返给选航点模型复查。圆心留空，不占用 W 的位置。"""
    w, h = image.size
    x, y = (min(n - 1, a * n // 1000) for n, a in zip((w, h), xy))
    font = ImageFont.load_default(size=max(10, min(20, w // 30)))
    width, height = math.ceil(font.getlength(label)) + 6, font.size + 6
    draw = ImageDraw.Draw(image)
    color = "#34f3f2"
    for dx, dy in ((9, 9), (9, -height-9), (-width-9, 9), (-width-9, -height-9)):
        left, top = x + dx, y + dy
        right, bottom = left + width, top + height
        if left < 0 or top < 0 or right > w or bottom > h:
            continue
        if any(left < r and right > l and top < b and bottom > t for l, t, r, b in occupied):
            continue
        occupied.append((left, top, right, bottom))
        draw.line((x + (5 if dx > 0 else -5), y + (5 if dy > 0 else -5),
                   left if dx > 0 else right, top if dy > 0 else bottom), fill=_INK, width=2)
        draw.rounded_rectangle((left, top, right, bottom), 3, fill=_INK)
        draw.text((left + 3, top + height // 2), label, fill=color, font=font, anchor="lm")
        break
    if not any(l <= x + 7 and x - 7 <= r and t <= y + 7 and y - 7 <= b for l, t, r, b in occupied):
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=_INK, width=3)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=color, width=2)


def render_marks(obs, options, *, pins=None):
    """按输入顺序保留每条射线的首个可显示航点。仅返回已画出的动作。"""
    images, shown, rays = {}, [], set()
    occupied = {name: [] for name in obs.views}
    if options or pins:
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
    pinned = set()
    for label, name, xy in pins or ():
        _pin(images[name], label, xy, occupied[name])
        pinned.add(name)
    return [("当前相机 " + name, _jpeg(images[name]) if occupied[name] or name in pinned else view.rgb)
            for name, view in obs.views.items()], shown
