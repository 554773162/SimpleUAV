"""按相机观测建图，不接受目标提示、参考图位姿或环境真值。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
import math

import numpy as np
from PIL import Image

from lightning_vln.core.geometry import rays, rotation, valid_depth, vector
from lightning_vln.core.types import Observation, View

from . import conceptgraphs


@dataclass(frozen=True)
class SAMSegmenter:
    generator: object
    encoder: Callable | None = None

    def __call__(self, rgb):
        return [item["segmentation"] for item in self.generator.generate(rgb)]


def sam_segmenter(checkpoint: str, model_type="vit_b", device="cuda", *, clip_checkpoint=None):
    """可选的 Meta SAM 自动掩码后端。仅从本地加载可信权重。"""
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    model = sam_model_registry[model_type](checkpoint=checkpoint).to(device=device).eval()
    encoder = conceptgraphs.openclip_encoder(clip_checkpoint, device) if clip_checkpoint is not None else None
    return SAMSegmenter(SamAutomaticMaskGenerator(model), encoder)


def _regions(view, image, valid, segmenter):
    """优先使用原始自动掩码。只有无模型的 RGB-D 对照才走四邻域分割。"""
    h, w = valid.shape
    # 放大时不在物体边缘插入颜色过渡带，避免破坏连通区域之间的边界。
    mode = Image.Resampling.NEAREST if w > image.width or h > image.height else Image.Resampling.BILINEAR
    color = np.asarray(image.resize((w, h), mode), dtype=np.int16)
    if segmenter is not None:
        labels, count = conceptgraphs.masks_to_labels(segmenter(np.asarray(image)), image.size, valid)
        return labels, color, count

    depth = np.where(valid, view.depth, 0)
    index = np.arange(h*w).reshape(h, w)
    edges = []
    for axis in (0, 1):
        a, b = ((np.s_[:-1, :], np.s_[1:, :]) if axis == 0
                else (np.s_[:, :-1], np.s_[:, 1:]))
        same = valid[a] & valid[b]
        same &= np.abs(depth[a] - depth[b]) <= np.maximum(0.10, 0.035 * np.minimum(depth[a], depth[b]))
        same &= np.abs(color[a] - color[b]).max(axis=-1) < 70
        edges.append((index[a][same], index[b][same]))

    # 并查集：按较小根合并，压缩路径后只保留尚未连通的边。
    roots = np.arange(h*w)
    left, right = (np.concatenate(pair) for pair in zip(*edges))
    while left.size:
        np.minimum.at(roots, np.maximum(left, right), np.minimum(left, right))
        while not np.array_equal(roots, roots[roots]):
            roots = roots[roots]
        left, right = roots[left], roots[right]
        separate = left != right
        left, right = left[separate], right[separate]

    sizes = np.bincount(roots[valid.ravel()], minlength=h*w)
    keep = np.flatnonzero(sizes >= max(6, h*w // 9000))
    keep = keep[np.argsort(-sizes[keep], kind="stable")[:32]]
    lookup = np.full(h*w, -1, dtype=int)
    lookup[keep] = np.arange(len(keep))
    return lookup[roots].reshape(h, w), color, len(keep)


def _attachment_risk(labels, depth, i, y, x):
    """轮廓截断、未知边缘或邻区深度接近时保守标记。"""
    h, w = depth.shape
    if y.min() == 0 or x.min() == 0 or y.max() == h-1 or x.max() == w-1:
        return True
    inside = depth[y, x]
    border = uncertain = 0
    for dy, dx in ((0, 1), (1, 0), (-1, 0), (0, -1)):
        edge = labels[y+dy, x+dx] != i
        neighbor = depth[y[edge]+dy, x[edge]+dx]
        border += len(neighbor)
        uncertain += np.count_nonzero(~np.isfinite(neighbor) |
                                      (neighbor <= inside[edge] + np.maximum(.3, inside[edge]*.05)))
    return bool(uncertain > .15 * border)


def _sample(points, limit=512):
    if len(points) <= limit:
        return points
    # 固定保留六个极值，避免反复抽样造成包围盒漂移。
    extreme = np.r_[points.argmin(axis=0), points.argmax(axis=0)]
    grid = np.linspace(0, len(points) - 1, limit - len(extreme), dtype=int)
    return points[np.unique(np.r_[extreme, grid])]


@dataclass
class Instance:
    id: int
    points: np.ndarray
    features: np.ndarray
    crop: bytes
    risk: bool
    label: str = "unclassified"
    description: str = ""
    observations: int = 1
    cameras: list = field(default_factory=list)
    last_seen: int = 0
    pitch: float = .025
    crop_origin: tuple[float, float, float] | None = None
    _prior_views: list[tuple[tuple[float, ...], bytes]] = field(default_factory=list, repr=False)

    @property
    def view_crops(self) -> list[bytes]:
        """与当前裁剪互补的实拍图，所有实体在绑定前就开始积累。"""
        return [image for _, image in self._prior_views]

    def update_crop(self, detection):
        # 每个相机位置仅保留最近一张，原地悬停与重复 JPEG 不占额外图像槽位。
        candidates = list(self._prior_views)
        if self.crop_origin is not None:
            candidates.insert(0, (self.crop_origin, self.crop))
        self.crop, self.crop_origin = detection.crop, detection.crop_origin
        if self.crop_origin is None:
            self._prior_views.clear()
            return
        candidates = [(p, image) for p, image in candidates
                      if p != self.crop_origin and image != self.crop]
        # 从当前机位开始做最远点采样，保留不同的侧向、纵向和高度基线。
        # 只用于限制视觉记忆大小，不判断是否需要飞行或停止。
        self._prior_views = []
        chosen = [self.crop_origin]
        while candidates and len(self._prior_views) < 3:
            sample = max(candidates, key=lambda pair: min(math.dist(pair[0], p) for p in chosen))
            self._prior_views.append(sample)
            chosen.append(sample[0])
            candidates.remove(sample)

    @property
    def center(self):
        return (self.points.min(axis=0) + self.points.max(axis=0)) / 2

    @property
    def extent(self):
        return np.ptp(self.points, axis=0)

    @property
    def coverage(self):
        # 以更新后的同一实体中心重算，不把原地旋转、垂直俯视当侧向基线。
        center = self.center
        angles = []
        for camera in self.cameras:
            x, y, z = camera - center
            if math.hypot(x, y) >= max(.2, abs(z) * .25):
                angles.append(round(math.degrees(math.atan2(y, x)) % 360, 2))
        return sorted(set(angles))


def _detections(view: View, valid, segmenter, encoder):
    with Image.open(BytesIO(view.rgb)) as original:
        image = original.convert("RGB")
    labels, color, count = _regions(view, image, valid, segmenter)
    matrix = rotation(view.quaternion)
    camera = vector(view.position, 3)
    h, w = labels.shape
    detections, boxes = [], []
    focal = w / (2 * math.tan(math.radians(view.fov) / 2))
    for i in range(count):
        y, x = np.nonzero(labels == i)
        points = (rays(view)[y, x] * view.depth[y, x, None]) @ matrix.T + camera
        # 归一化 RGB 直方图，用于跨帧外观匹配。
        hist = np.concatenate([np.bincount(c // 32, minlength=8) for c in color[y, x].T])
        box = (int(x.min()*image.width/w), int(y.min()*image.height/h),
               math.ceil((x.max()+1)*image.width/w), math.ceil((y.max()+1)*image.height/h))
        boxes.append(box)
        crop = image.crop(box)
        crop.thumbnail((256, 256))
        data = BytesIO()
        crop.save(data, "JPEG", quality=90)
        risk = _attachment_risk(labels, view.depth, i, y, x)
        sampled = _sample(points)
        # 从每像素的米制尺度和压采样比估算点间距，避免同一体素宽度跨高度使用。
        pitch = float(np.median(view.depth[y, x])) / focal * math.sqrt(len(points) / len(sampled))
        detections.append(Instance(0, sampled, hist / np.linalg.norm(hist),
                                   data.getvalue(), risk, cameras=[camera.copy()], pitch=pitch,
                                   crop_origin=tuple(camera.round(3).tolist())))
    if encoder is not None and detections:
        features = np.asarray(encoder(image, boxes))
        if (features.ndim != 2 or len(features) != len(detections) or not np.isfinite(features).all()
                or not (np.linalg.norm(features, axis=1) > 0).all()):
            raise ValueError("实例视觉编码器没有为每个检测输出有效的非零特征")
        for obj, row in zip(detections, features):
            obj.features = row / np.linalg.norm(row)
    norm_boxes = [[int(1000*x0//image.width), int(1000*y0//image.height),
                   math.ceil(1000*x1/image.width), math.ceil(1000*y1/image.height)]
                  for x0, y0, x1, y1 in boxes]
    return labels, detections, norm_boxes


def _overlap(view, labels, items, count):
    """将旧点投到当前深度网格。只有可见且测距一致的点参与关联。"""
    points = np.concatenate([obj.points for obj in items])
    owner = np.repeat(np.arange(len(items)), [len(obj.points) for obj in items])
    local = (points - view.position) @ rotation(view.quaternion)
    front = local[:, 0] > .01
    h, w = labels.shape
    focal = w / (2 * math.tan(math.radians(view.fov) / 2))
    uv = local[front, 1:] * focal / local[front, :1] + [(w-1)/2, (h-1)/2]
    u, v = np.rint(uv).astype(int).T
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = u[inside], v[inside]
    d = np.linalg.norm(local[front][inside], axis=1)
    error = view.depth[v, u] - d
    tolerance = np.maximum(.15, .03*d)
    valid = labels[v, u] >= 0
    # 一个 ID 在同一像素至多投一票，多帧点云重叠不能增加独立支撑数。
    projected = owner[front][inside] * (w*h) + v*w + u

    def tally(mask):
        tracks, pixel = np.divmod(np.unique(projected[mask]), w*h)
        pairs = tracks * count + labels.ravel()[pixel]
        votes = np.bincount(pairs, minlength=len(items)*count).reshape(len(items), count)
        return votes, tracks, pixel, pairs

    votes, tracks, pixel, pairs = tally(valid & (np.abs(error) <= tolerance))
    # 遮挡票仅用来诊断分裂，不能计入几何关联或当前可见证据。
    hidden = tally(valid & (error < -tolerance))[0]

    # 地图每个 ID 最多保留 512 点。用当前可见投影的采样密度估算小区域的
    # 应得票数，并要求投影点覆盖小区域的内部，防止边缘擦过引发错误分裂。
    def spans(group, size):
        area = np.ones(size, dtype=int)
        for coord in np.divmod(pixel, w):
            lo, hi = np.full(size, max(h, w)), np.full(size, -1)
            np.minimum.at(lo, group, coord)
            np.maximum.at(hi, group, coord)
            area *= np.maximum(hi - lo + 1, 1)
        return area

    density = votes.sum(axis=1) / spans(tracks, len(items))
    areas = np.bincount(labels[labels >= 0], minlength=count)
    expected = density[:, None] * areas
    spread = spans(pairs, votes.size).reshape(votes.shape)
    supported = (votes >= .5 * expected) & (spread >= .35 * areas)
    return votes, supported, hidden


def _occluded_fragments(labels, children, hidden, obj, proposals):
    """旧表面被同一更近的区域截断时，保留原 ID，待解除遮挡后再更新。"""
    blockers = np.flatnonzero(hidden >= 4)
    if not len(blockers) or any(obj.features @ proposals[i].features < .9 for i in children):
        return False
    adjacent = np.zeros((len(proposals), len(proposals)), dtype=bool)
    for a, b in ((labels[:-1], labels[1:]), (labels[:, :-1], labels[:, 1:])):
        edge = (a >= 0) & (b >= 0) & (a != b)
        adjacent[a[edge], b[edge]] = True
    adjacent |= adjacent.T
    # 直接相接的子区仍然允许分裂，避免旁边另有遮挡物时漏掉独立边界。
    return (not adjacent[np.ix_(children, children)].any()
            and adjacent[np.ix_(children, blockers)].all(axis=0).any())


def _rgbd_scores(votes, items, proposals):
    """仅无权重对照使用当前帧投影重叠。"""
    sizes = np.minimum.outer([len(p.points) for p in proposals], [len(o.points) for o in items])
    spatial = np.minimum(votes.T / sizes, 1.)
    scores = conceptgraphs.similarities(items, proposals, spatial)
    valid = (votes.T >= 3) & (spatial >= .12) & (scores >= .80)
    return np.where(valid, scores, -np.inf)


class InstanceMap:
    """按回合持有局部地图，ID 单调递增。分裂后的子实体重新积累证据。"""

    def __init__(self, max_depth=100.0, segmenter=None):
        self.max_depth = max_depth
        self.segmenter = segmenter
        self.instances: dict[int, Instance] = {}
        self.current_boxes: dict[int, dict[str, list[int]]] = {}
        self.current_labels: dict[str, np.ndarray] = {}
        self._views = {}
        self.encoder = segmenter.encoder if isinstance(segmenter, SAMSegmenter) else None
        self._last = {}
        self._next_id = 1
        self._step = 0

    def diagnostics(self):
        """报告真实后端和本轮各相机的掩码覆盖。未分配像素不冒充实体。"""
        return dict(backend="sam_conceptgraphs" if self.segmenter is not None else "rgbd",
                    appearance="openclip_vit_h_14" if self.encoder is not None else "rgb_histogram",
                    instances=len(self.instances), last_views=dict(self._views))

    def observed_now(self, instance_id: int) -> bool:
        return instance_id in self.instances and self.instances[instance_id].last_seen == self._step

    def update(self, obs: Observation) -> list[dict]:
        events = []
        self._step += 1
        self.current_boxes.clear()
        self.current_labels.clear()
        self._views.clear()
        for name, view in obs.views.items():
            if not view.rgb:
                continue
            key = (view.timestamp, tuple(view.position), tuple(view.quaternion), view.fov,
                   hash(view.rgb), view.depth.shape, hash(view.depth.tobytes()))
            if self._last.get(name) == key:
                continue
            valid = valid_depth(view.depth, self.max_depth) & (view.depth >= .15)
            self.current_labels[name] = np.full(valid.shape, -1, dtype=np.int64)
            proposals = []
            if valid.any():
                labels, proposals, boxes = _detections(view, valid, self.segmenter, self.encoder)
                if proposals:
                    updated = self._associate(view, labels, proposals, events)
                    ids = np.full(len(proposals) + 1, -1, dtype=np.int64)
                    for j, key_id in updated.items():
                        self.current_boxes.setdefault(key_id, {})[name] = boxes[j]
                        ids[j] = key_id
                    self.current_labels[name] = ids[labels]
            self._views[name] = dict(detections=len(proposals), valid_pixels=int(np.count_nonzero(valid)))
            self._last[name] = key
        # 后续相机可能让本轮较早的目标分裂或被容量上限淘汰。
        stale = self.current_boxes.keys() - self.instances.keys()
        if stale:
            for key_id in stale:
                del self.current_boxes[key_id]
            for current in self.current_labels.values():
                current[np.isin(current, list(stale))] = -1
        for name, counts in self._views.items():
            assigned = int(np.count_nonzero(self.current_labels[name] > 0))
            counts["unassigned_valid_pixels"] = counts["valid_pixels"] - assigned
        return events

    def _associate(self, view, labels, proposals, events):
        items = list(self.instances.values())
        matches, updated = {}, {}
        splits = {}
        occluded = set()
        if items:
            votes, supported, hidden = _overlap(view, labels, items, len(proposals))
            scores = (conceptgraphs.similarities(items, proposals) if self.segmenter is not None
                      else _rgbd_scores(votes, items, proposals))
            # 子掩码可能只占旧大实体的一小部分，分别检查双向支撑。
            for k, (obj, row) in enumerate(zip(items, votes)):
                children = np.flatnonzero((row >= 4) & ((row >= .12 * len(obj.points)) | supported[k]))
                if len(children) >= 2:
                    if (np.all((votes[:, children] >= 4).sum(axis=0) == 1)
                            and _occluded_fragments(labels, children, hidden[k], obj, proposals)):
                        occluded.update(children)
                        scores[children, :] = -np.inf
                        if not obj.risk:
                            obj.risk = True
                            events.append(dict(kind="changed", id=obj.id))
                        continue
                    splits[obj.id] = children
                    del self.instances[obj.id]
                    scores[:, k] = -np.inf
            # 逐检测匹配最相似实体，同一相机内每个 ID 最多吸收一个掩码。
            for j, k in conceptgraphs.match_detections_to_objects(scores):
                obj = matches[j] = items[k]
                if np.count_nonzero(votes[:, j] >= 4) > 1:
                    # 多个已知表面在新视角粘连，保留各自几何，不用混合掩码更新。
                    for i in np.flatnonzero(votes[:, j] >= 4):
                        other = items[i]
                        if other.id in self.instances:
                            if not other.risk:
                                events.append(dict(kind="changed", id=other.id))
                            other.risk = True
                    proposals[j] = obj
        for j, new in enumerate(proposals):
            if j in occluded:
                continue
            if j in matches:
                obj = matches[j]
                if new is obj:
                    continue
                new.id = obj.id
                before = obj.center
                conceptgraphs.merge_obj2_into_obj1(obj, new, _sample)
                obj.update_crop(new)
                if all(np.linalg.norm(view.position[:2]-p[:2]) >= .25 for p in obj.cameras):
                    obj.cameras = (obj.cameras + new.cameras)[-48:]
                if np.linalg.norm(obj.center-before) >= .5 or obj.risk != new.risk:
                    events.append(dict(kind="changed", id=obj.id))
                obj.risk = new.risk
            else:
                obj = new
                obj.id = self._next_id
                self._next_id += 1
                self.instances[obj.id] = obj
                events.append(dict(kind="new", id=obj.id))
            obj.last_seen = self._step
            updated[j] = obj.id
        for old, indices in splits.items():
            events.append(dict(kind="split", id=old, children=[proposals[i].id for i in indices]))
        while len(self.instances) > 128:
            stale = min(self.instances.values(), key=lambda obj: (obj.last_seen, obj.observations))
            del self.instances[stale.id]
            events.append(dict(kind="removed", id=stale.id))
        return updated

    def summary(self) -> list[dict]:
        items = list(self.instances.values())
        if not items:
            return []
        centers = np.array([obj.center for obj in items])
        distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        result = []
        for i, obj in enumerate(items):
            j = int(distances[i].argmin())
            result.append(dict(id=obj.id, label=obj.label, description=obj.description,
                               center=centers[i].round(3).tolist(), extent=obj.extent.round(3).tolist(),
                               risk=obj.risk, coverage=obj.coverage, observations=obj.observations,
                               crop_origin_ned_m=obj.crop_origin,
                               prior_origins_ned_m=[p for p, _ in obj._prior_views],
                               nearest_id=items[j].id if j != i else None,
                               nearest_delta_ned_m=(centers[j]-centers[i]).round(3).tolist() if j != i else None,
                               distance_m=round(float(distances[i, j]), 3) if j != i else None))
        return result
