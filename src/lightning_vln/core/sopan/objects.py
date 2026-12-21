"""SOPAN §§8.3, 11.2–3. Only measured object support enters this module.

The paper does not specify the depth-layer test, association fusion or the
scalar body bound. Here we use 1 m gaps and 15% occupancy, geometry voxels,
the latest measured support plus inter-view discrepancy, and the body's
half-diagonal. Camera depth in SimpleUAV is radial, not optical.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
from math import atan2, ceil, degrees, dist, floor, isfinite, sqrt

import numpy as np
from PIL import Image

from ..geometry import rays, rotation
from .grid import CELL as _VOXEL
from .types import Goal, Source, Support

_BODY = sqrt(2 * .8**2 + .4**2)


class SAMMasker:
    """Frozen SAM 2.1 image predictor. Reuse the image embedding across boxes."""

    def __init__(self, config, checkpoint, device="cuda"):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if not checkpoint:
            raise ValueError("SAM 2.1 checkpoint required")
        model = build_sam2(str(config), str(checkpoint), device=device)
        self.predictor = SAM2ImagePredictor(model.eval().requires_grad_(False))
        self.torch = torch
        self._view = None

    def __call__(self, view, box):
        with self.torch.inference_mode():
            if self._view is not view:
                with Image.open(BytesIO(view.rgb)) as image:
                    self.predictor.set_image(np.asarray(image.convert("RGB")))
                self._view = view
            masks, _, _ = self.predictor.predict(
                box=np.asarray(box, dtype=np.float32), multimask_output=False
            )
            return np.asarray(masks[0], dtype=bool)


@dataclass(frozen=True)
class _Measurement:
    box: tuple[float, ...]
    support: Support
    margin: float
    issues: tuple[str, ...]

    @property
    def source(self):
        return self.support.sources[-1]


def _central_layer(depth, box):
    """Qwen fallback. A layer must occupy >=15% of the entire box.

    Estimate its range only from the central half-width and half-height.
    The fallback can guide inspection, never verification or arrival.
    """
    x, y, right, bottom = box
    dx, dy = (right-x)/4, (bottom-y)/4
    center = depth[floor(y+dy):ceil(bottom-dy), floor(x+dx):ceil(right-dx)]
    center = center[np.isfinite(center) & (center > 0)]
    if not center.size:
        return None
    roi = np.s_[floor(y):ceil(bottom), floor(x):ceil(right)]
    patch = depth[roi]
    layer = np.isfinite(patch) & (patch > 0) & (abs(patch-np.median(center)) <= 1.)
    if layer.sum() < max(8, .15 * layer.size):
        return None
    mask = np.zeros_like(depth, dtype=bool)
    mask[roi] = layer
    return mask


def _disconnected(v, u):
    """Count significant 8-connected components, joining adjacent row runs.

    np.nonzero gives raster order; trimming preserves it. Use one union-find
    node per run, avoiding a second dense label image and optional OpenCV.
    """
    starts = np.r_[0, 1 + np.flatnonzero((np.diff(v) != 0) | (np.diff(u) != 1))]
    ends = np.r_[starts[1:], len(v)]
    parent = list(range(len(starts)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous, current = [], []
    last_y = -2
    for i, (a, b) in enumerate(zip(starts, ends)):
        y, left, right = v[a], u[a], u[b-1]
        if y != last_y:
            previous = current if y == last_y+1 else []
            current, last_y, j = [], y, 0
        while j < len(previous) and previous[j][1] < left-1:
            j += 1
        k = j
        while k < len(previous) and previous[k][0] <= right+1:
            parent[root(previous[k][2])] = i
            k += 1
        current.append((left, right, i))
    sizes = np.bincount([root(i) for i in range(len(parent))], weights=ends-starts)
    return (sizes >= .15*len(v)).sum() >= 2


def _measure(view, camera, capture, box, masker, public_extent):

    rgb_mask = np.asarray(masker(view, box), dtype=bool)
    h, w = view.depth.shape
    rh, rw = rgb_mask.shape
    x, y, right, bottom = box
    if not (0 <= x < right <= rw and 0 <= y < bottom <= rh):
        raise ValueError("Object box outside original RGB")
    # SimpleUAV shares camera pose and FOV across RGB and depth. Sample
    # each original depth centre once, never upsample measured ranges.
    mask = rgb_mask[np.ix_(((np.arange(h)+.5)*rh/h).astype(int),
                           ((np.arange(w)+.5)*rw/w).astype(int))]
    depth = view.depth
    valid = np.isfinite(depth) & (depth > 0)
    issues = []
    if (mask & valid).sum() < 8:
        mask = _central_layer(depth, (x*w/rw, y*h/rh, right*w/rw, bottom*h/rh))
        if mask is None:
            return None
        issues.append("box_depth")
    if (mask & ~valid).any():
        issues.append("invalid_depth")
    band = ceil(.005 * min(h, w))
    edges = mask.sum() - mask[band:-band, band:-band].sum()
    if edges >= max(2, .005 * mask.sum()):
        issues.append("edge")
    v, u = np.nonzero(mask & valid)
    ranges = depth[v, u].astype(float)
    median = np.median(ranges)
    mad = np.median(abs(ranges-median))
    keep = abs(ranges-median) <= max(1., 3*1.4826*mad)
    if keep.sum() < 8:
        return None
    if keep.mean() < .8:
        issues.append("trim")
    v, u, ranges = v[keep], u[keep], ranges[keep]
    if _disconnected(v, u):
        issues.append("disconnected")
    cuts = np.flatnonzero(np.diff(np.sort(ranges)) > 1.) + 1
    if ((cuts >= .15*len(u)) & (cuts <= .85*len(u))).any():
        issues.append("multilayer")

    local = rays(view)[v, u] * ranges[:, None]
    matrix = rotation(view.quaternion)
    points = local @ matrix.T + view.position
    center = np.median(points, axis=0)
    low, high = points.min(axis=0), points.max(axis=0)
    extent = np.linalg.norm(np.maximum(high-center, center-low))
    margin = sqrt(3)*_VOXEL/2 + .02*median + .5*mad + max(extent, public_extent)
    i = np.linalg.norm(points-center, axis=1).argmin()
    source = Source(capture, camera, tuple(map(float, view.position)),
                    degrees(atan2(matrix[1, 0], matrix[0, 0])),
                    (int(u[i]), int(v[i])), (w, h), float(view.fov), float(local[i, 0]))
    cells = np.unique(np.floor(points/_VOXEL).astype(int), axis=0)
    support = Support("", "object", tuple(center.tolist()), tuple(low.tolist()),
                      tuple(high.tolist()), (source,), 0., tuple(map(tuple, cells.tolist())))
    return _Measurement(box, support, float(margin), tuple(issues))


@dataclass
class Track:
    measured: _Measurement
    identity: str = "uncertain"
    disputed: bool = False
    position_conflict: bool = False
    last_review: Source | None = None
    unobserved: tuple[str, ...] = ()
    actions: int = 0
    cooldown_until: int = 0
    arrival_m: float = 18.

    @property
    def confirmed(self):
        return self.identity == "accept" and not self.disputed

    def active(self, capture):
        return self.confirmed or (
            self.identity != "reject" and capture >= self.cooldown_until
            and capture - self.measured.source.capture <= 30
        )

    def ready(self):
        return self.confirmed and not self.measured.issues and not self.position_conflict

    def arrival_deficit(self, point):
        return max(0., dist(point, self.measured.support.center) + self.measured.margin + _BODY - self.arrival_m)

    def due(self, capture, point):
        m = self.measured
        if (not self.active(capture) or m.source.capture != capture or m.issues
                or self.position_conflict or dist(point, m.support.center) > 22):
            return False
        previous = self.last_review
        if previous is None:
            return True
        age = capture - previous.capture
        a = np.subtract(previous.position[:2], m.support.center[:2])
        b = np.subtract(m.source.position[:2], m.support.center[:2])
        side = abs(degrees(atan2(a[0]*b[1]-a[1]*b[0], a @ b))) >= 25
        # Source depth is optical. For the same sensor, projected scale is
        # inversely proportional to depth. Normalize for different HFOVs.
        gain = (m.source.size[0]*previous.depth*np.tan(np.radians(previous.fov)/2)
                / (previous.size[0]*m.source.depth*np.tan(np.radians(m.source.fov)/2)))
        return age >= (2 if side else 5) and (side or gain >= 1.25)


class Objects:
    """Per-episode object memory. Capture index counts executed actions."""

    def __init__(self, masker, public_extent_m=0., *, arrival_m=18.):
        if arrival_m not in (5., 18.):
            raise ValueError("Invalid task arrival distance")
        self.arrival_m = arrival_m
        if not isfinite(public_extent_m) or public_extent_m < 0:
            raise ValueError("Expected a non-negative public extent")
        self.masker = masker
        self.extent = public_extent_m
        self.tracks: dict[str, Track] = {}
        self.capture = -1
        self._pending = set()

    def _associate(self, m):
        candidates = []
        cells = set(m.support.cells)
        for key, track in self.tracks.items():
            old = track.measured.support
            d = dist(old.center, m.support.center)
            if d <= 2 and not cells.isdisjoint(old.cells):
                candidates.append((d, key))
        candidates.sort()
        if not candidates or (len(candidates) > 1 and candidates[1][0]-candidates[0][0] <= .5):
            key = f"c{len(self.tracks)}"
            self.tracks[key] = Track(replace(m, support=replace(m.support, id=key)), arrival_m=self.arrival_m)
            return
        d, key = candidates[0]
        track = self.tracks[key]
        old = track.measured
        # Do not replace a qualified box with a worse one in the same call.
        if m.source.capture == old.source.capture and (bool(old.issues), old.margin) <= (
                bool(m.issues), m.margin):
            return
        support = replace(m.support, id=key, sources=old.support.sources + m.support.sources)
        # A median outside both individual localization envelopes needs
        # another consistent measurement. Never compound the discrepancy.
        track.position_conflict = d > max(old.margin, m.margin)
        track.measured = replace(m, support=support, margin=m.margin+d)

    def update(self, capture, obs, proposals):
        self.capture = capture
        self._pending.clear()
        for proposal in proposals:
            camera = proposal["camera_id"]
            box = tuple(map(float, proposal["bbox_xyxy"]))
            m = _measure(obs.views[camera], camera, capture, box, self.masker, self.extent)
            if m is not None:
                self._associate(m)

    def reviewable(self, capture, obs):
        if capture != self.capture:
            raise ValueError("Review requires the current capture")
        rows = [{"id": key, "camera_id": t.measured.source.camera,
                 "bbox_xyxy": list(t.measured.box)}
                for key, t in self.tracks.items() if t.due(capture, obs.position)][:4]
        self._pending = {row["id"] for row in rows}
        return rows

    def verify(self, capture, verdicts):
        if (capture != self.capture or len(verdicts) != len(self._pending)
                or {v["id"] for v in verdicts} != self._pending):
            raise ValueError("Review must cover the exact current candidates")
        fields = {"visible_matches", "visible_conflicts", "unobserved_attributes"}
        for v in verdicts:
            if set(v) != {"id", "decision"} | fields or any(
                    not isinstance(v[f], list) or len(v[f]) > 8
                    or any(not isinstance(s, str) or not s.strip() for s in v[f]) for f in fields):
                raise ValueError("Invalid review evidence")
            if (v["decision"] not in ("accept", "reject", "uncertain")
                    or v["decision"] == "accept" and (not v["visible_matches"] or v["visible_conflicts"])
                    or v["decision"] == "reject" and not v["visible_conflicts"]):
                raise ValueError("Decision unsupported by visible evidence")
        for v in verdicts:
            track = self.tracks[v["id"]]
            track.last_review = track.measured.source
            track.unobserved = tuple(v["unobserved_attributes"])
            if v["decision"] == "accept":
                track.identity, track.disputed = "accept", False
            elif track.identity == "accept":
                track.disputed |= bool(v["visible_conflicts"])
            elif v["decision"] == "reject":
                track.identity = "reject"
        self._pending.clear()

    def can_stop(self, obs):
        return any(t.ready() and t.arrival_deficit(obs.position) == 0 for t in self.tracks.values())

    def record_action(self, goal):
        track = self.tracks[goal.support.id]
        if not track.confirmed:
            track.actions += 1
            if track.actions >= 18:
                track.actions = 0
                track.cooldown_until = self.capture + 1 + 20

    def goal(self, grid, obs) -> Goal | None:
        from .planner import local_goal

        def rank(goal):
            return (not goal.complete, goal.deficit, goal.cost, goal.id)

        approach = []
        inspection = []
        for track in self.tracks.values():
            if not track.active(self.capture):
                continue
            if track.ready():
                goal = _approach(grid, obs, track)
                if goal is not None:
                    approach.append(goal)
            else:
                inspection.append(track)
        if approach:
            return min(approach, key=rank)

        options = []
        for track in inspection:
            m = track.measured
            nearby = dist(obs.position[:2], m.support.center[:2]) <= 22
            # Seek side evidence after unresolved attributes or a clipped
            # foreground. Do not parse the VLM's prose into flight commands.
            prefer_view = track.unobserved or "edge" in m.issues or track.disputed
            purposes = ("view", "scale") if prefer_view else ("scale", "view")
            for purpose in purposes:
                goal = local_goal(grid, obs, m.support, purpose, track.last_review or m.source,
                                  vertical=nearby)
                if goal is not None:
                    options.append(goal)
                    if prefer_view and goal.complete:
                        break
        return min(options, key=rank, default=None)


def _approach(grid, obs, track):
    """Guarded approach to the arrival sphere, never to an occupied centre.

    The paper gives the arrival test but not the sampling pattern. Check
    radial progress in the measured horizontal plane and optionally append
    guarded vertical segments within the permitted neighbourhood.
    """
    from .planner import face_yaw

    start = tuple(map(float, obs.position))
    m = track.measured
    center = m.support.center
    before = track.arrival_deficit(start)
    if before == 0:
        return None
    horizontal = dist(start[:2], center[:2])
    # The motion follower treats endpoints within half a cell as reached.
    # Plan inside that tolerance; Stop still tests the actual measured pose.
    radius = max(0., track.arrival_m - m.margin - _BODY - _VOXEL/2)
    dz = center[2]-start[2]
    best = None
    # Ascend/descend only within the allowed horizontal target radius.
    z_options = [0.]
    if abs(dz) > 1e-6:
        z_options.append(float(np.clip(dz, -6., 6.)))
    for change in z_options:
        target_range = sqrt(max(0., radius**2 - (dz-change)**2))
        travel = max(0., horizontal-target_range)
        while travel >= 0:
            fraction = travel / horizontal if horizontal else 0.
            p = (start[0] + (center[0]-start[0])*fraction,
                 start[1] + (center[1]-start[1])*fraction, start[2])
            if change and dist(p[:2], center[:2]) > 18:
                break
            path = list(grid.path(start, p)) if travel else [start]
            if path:
                for step in range(1, ceil(abs(change)/3)+1):
                    q = (p[0], p[1], start[2] + change*step/ceil(abs(change)/3))
                    if not grid.clear(path[-1], q):
                        break
                    path.append(q)
                end = path[-1]
                deficit = track.arrival_deficit(end)
                if deficit < before - 1e-6:
                    length = sum(dist(a, b) for a, b in zip(path, path[1:]))
                    yaw = face_yaw(obs, end, center)
                    goal = Goal(f"approach-{m.support.id}", m.support, m.source, "approach",
                                tuple(path), yaw, "front", deficit <= 1e-6, deficit, length,
                                dict(length_m=length, range_m=dist(center, end),
                                     margin_m=m.margin, body_m=_BODY))
                    if best is None or (goal.deficit, goal.cost) < (best.deficit, best.cost):
                        best = goal
                    break
            if not travel:
                break
            travel = max(0., travel-_VOXEL)
    return best


def height_delta(height_m, confidence, *, binding=True, ground=True):
    """Return metres UP, to be checked by the caller's motion guard.

    Input is a depth-measured plane and its bound ground/terrain verdict.
    The 1.5 m hysteresis expands the inactive band. Outside 4–30 m permit
    only corrective steps, without bypassing collision or coverage checks.
    """
    if (not binding or not ground or not isfinite(confidence) or not .65 <= confidence <= 1
            or not isfinite(height_m) or height_m <= 0):
        return 0.
    if height_m < 10 - 1.5:
        return min(3., 10-height_m, 30-height_m)
    if height_m > 15 + 1.5:
        return -min(3., height_m-15, height_m-4)
    return 0.
