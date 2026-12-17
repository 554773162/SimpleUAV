"""按相机观测建图，不接受目标提示、参考图位姿或环境真值。"""

from dataclasses import dataclass, field
from io import BytesIO
import math

import numpy as np
from PIL import Image

from lightning_vln.core.geometry import rays, rotation, valid_depth, vector
from lightning_vln.core.types import Observation, View


def sam_segmenter(checkpoint: str, model_type="vit_b", device="cuda"):
    """可选的 Meta SAM 自动掩码后端。仅从本地加载可信权重。"""
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    model = sam_model_registry[model_type](checkpoint=checkpoint).to(device=device).eval()
    generator = SamAutomaticMaskGenerator(model)

    def segment(rgb):
        return [item["segmentation"] for item in generator.generate(rgb)]

    return segment


def _regions(view, image, valid, segmenter):
    """四邻域图。可选分割器给出全图掩码，深度跳变始终截断连通性。"""
    h, w = valid.shape
    # 放大时不在物体边缘插入颜色过渡带，避免破坏连通区域之间的边界。
    mode = Image.Resampling.NEAREST if w > image.width or h > image.height else Image.Resampling.BILINEAR
    color = np.asarray(image.resize((w, h), mode), dtype=np.int16)
    depth = np.where(valid, view.depth, 0)
    labels = np.zeros((h, w), np.int32)
    if segmenter is not None:
        # 小掩码优先保留，未覆盖区仍能产生独立候选。
        masks = sorted(segmenter(np.asarray(image)), key=np.count_nonzero, reverse=True)
        for k, mask in enumerate(masks, 1):
            region = Image.fromarray(np.asarray(mask, dtype=bool))
            labels[np.asarray(region.resize((w, h), Image.Resampling.NEAREST))] = k

    index = np.arange(h*w).reshape(h, w)
    edges = []
    for axis in (0, 1):
        a, b = ((np.s_[:-1, :], np.s_[1:, :]) if axis == 0
                else (np.s_[:, :-1], np.s_[:, 1:]))
        same = valid[a] & valid[b] & (labels[a] == labels[b])
        same &= np.abs(depth[a] - depth[b]) <= np.maximum(0.10, 0.035 * np.minimum(depth[a], depth[b]))
        same &= (labels[a] != 0) | (np.abs(color[a] - color[b]).max(axis=-1) < 70)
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


def _detections(view: View, valid, segmenter):
    with Image.open(BytesIO(view.rgb)) as original:
        image = original.convert("RGB")
    labels, color, count = _regions(view, image, valid, segmenter)
    matrix = rotation(view.quaternion)
    camera = vector(view.position, 3)
    h, w = labels.shape
    detections = []
    for i in range(count):
        y, x = np.nonzero(labels == i)
        points = (rays(view)[y, x] * view.depth[y, x, None]) @ matrix.T + camera
        # 归一化 RGB 直方图，用于跨帧外观匹配。
        hist = np.concatenate([np.bincount(c // 32, minlength=8) for c in color[y, x].T])
        box = (int(x.min()*image.width/w), int(y.min()*image.height/h),
               math.ceil((x.max()+1)*image.width/w), math.ceil((y.max()+1)*image.height/h))
        crop = image.crop(box)
        crop.thumbnail((256, 256))
        data = BytesIO()
        crop.save(data, "JPEG", quality=90)
        risk = _attachment_risk(labels, view.depth, i, y, x)
        detections.append(Instance(0, _sample(points), hist / np.linalg.norm(hist),
                                   data.getvalue(), risk, cameras=[camera.copy()]))
    return labels, detections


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


def _scores(votes, items, proposals, phys_bias=.3):
    """检测 × 实体。无三维重叠时不允许仅凭外观关联。"""
    # NumPy port of ConceptGraphs' aggregate_similarities (sim_sum) and
    # merge_detections_to_objects, with projective support and RGB histograms.
    # https://github.com/concept-graphs/concept-graphs/blob/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph/slam/mapping.py
    sizes = np.minimum.outer([len(p.points) for p in proposals], [len(o.points) for o in items])
    spatial = np.minimum(votes.T / sizes, 1.)
    visual = np.stack([p.features for p in proposals]) @ np.stack([o.features for o in items]).T
    scores = (1 + phys_bias) * spatial + (1 - phys_bias) * visual
    valid = (votes.T >= 3) & (spatial >= .12) & (scores >= .80)
    return np.where(valid, scores, -np.inf)


class InstanceMap:
    """按回合持有局部地图，ID 单调递增。分裂后的子实体重新积累证据。"""

    def __init__(self, max_depth=100.0, segmenter=None):
        self.max_depth = max_depth
        self.segmenter = segmenter
        self.instances: dict[int, Instance] = {}
        self._last = {}
        self._next_id = 1
        self._step = 0

    def observed_now(self, instance_id: int) -> bool:
        return instance_id in self.instances and self.instances[instance_id].last_seen == self._step

    def update(self, obs: Observation) -> list[dict]:
        events = []
        self._step += 1
        for name, view in obs.views.items():
            if not view.rgb:
                continue
            key = (view.timestamp, tuple(view.position), tuple(view.quaternion), view.fov,
                   hash(view.rgb), view.depth.shape, hash(view.depth.tobytes()))
            if self._last.get(name) == key:
                continue
            valid = valid_depth(view.depth, self.max_depth) & (view.depth >= .15)
            if valid.any():
                labels, proposals = _detections(view, valid, self.segmenter)
                if proposals:
                    self._associate(view, labels, proposals, events)
            self._last[name] = key
        return events

    def _associate(self, view, labels, proposals, events):
        items = list(self.instances.values())
        matches = {}
        splits = {}
        occluded = set()
        if items:
            votes, supported, hidden = _overlap(view, labels, items, len(proposals))
            scores = _scores(votes, items, proposals)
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
            for j in np.argsort(-scores.max(axis=1), kind="stable"):
                k = int(scores[j].argmax())
                if not np.isfinite(scores[j, k]):
                    continue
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
                scores[:, k] = -np.inf
        for j, new in enumerate(proposals):
            if j in occluded:
                continue
            if j in matches:
                obj = matches[j]
                if new is obj:
                    continue
                new.id = obj.id
                before = obj.center
                if not np.array_equal(obj.points, new.points):
                    obj.points = _sample(np.unique(np.vstack((obj.points, new.points)), axis=0))
                features = obj.features + new.features
                obj.features = features / np.linalg.norm(features)
                obj.crop = new.crop
                obj.observations += 1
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
        for old, indices in splits.items():
            events.append(dict(kind="split", id=old, children=[proposals[i].id for i in indices]))
        while len(self.instances) > 128:
            stale = min(self.instances.values(), key=lambda obj: (obj.last_seen, obj.observations))
            del self.instances[stale.id]
            events.append(dict(kind="removed", id=stale.id))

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
                               nearest_id=items[j].id if j != i else None,
                               distance_m=round(float(distances[i, j]), 3) if j != i else None))
        return result
