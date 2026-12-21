"""SOPAN §8.1, semantic fusion (S1) and per-query spatial supports.

SimpleUAV provides radial DepthPerspective and world NED camera poses. We
sample the pixel at each feature patch centre, use radial range for the
condition bin and optical depth for S1. Angles are world ray azimuth and
elevation, uniformly binned from 0 and -90 degrees, respectively.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from math import atan2, degrees, dist, floor, pi, radians, tan
from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry import rays, rotation, vector
from ..types import Observation, View
from .types import Source, Support

ENVIRONMENT_QUERIES = ("building", "road", "water", "vegetation", "platform", "vehicle")
_GRID = 32
_HEAD = "siglip2-g"
_Cell = tuple[int, int, int]


class RadioEncoder:
    """NVIDIA RADIO Torch Hub API. Supply a trusted checkout and checkpoint.

    RADIO's SigLIP2 adaptor additionally loads its Hugging Face text model
    and processor. Missing dependencies/weights are fatal, never simulated.
    """

    def __init__(self, repo_path, checkpoint="c-radio_v3-b", device="cuda"):
        root = Path(repo_path)
        if not (root / "hubconf.py").is_file():
            raise FileNotFoundError(f"Missing NVlabs/RADIO checkout: {root}")
        if str(checkpoint) != "c-radio_v3-b" and not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Expected c-radio_v3-b or a local checkpoint: {checkpoint}")
        import torch

        self.torch = torch
        self.device = device
        self.model = torch.hub.load(
            str(root), "radio_model", source="local", version=str(checkpoint),
            adaptor_names=[_HEAD],
        ).eval().requires_grad_(False).to(device)

    def images(self, obs: Observation) -> dict[str, np.ndarray]:
        batch = self._dense([v.rgb for v in obs.views.values()])
        return dict(zip(obs.views, batch, strict=True))

    def reference_features(self, rgb: bytes) -> np.ndarray:
        return self._dense([rgb])[0]

    def _dense(self, images: list[bytes]) -> np.ndarray:
        frames = []
        for rgb in images:
            with Image.open(BytesIO(rgb)) as image:
                resized = image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
                frames.append(np.asarray(resized))
        with self.torch.inference_mode():
            batch = self.torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
            _, dense = self.model(batch.to(self.device).float() / 255, feature_fmt="NLC")[_HEAD]
            if dense.ndim != 3 or tuple(dense.shape[:2]) != (len(frames), _GRID**2):
                raise ValueError(f"Expected 32x32 SigLIP2 tokens per view, got {dense.shape}")
            grid = dense.float().cpu().numpy().reshape(len(frames), _GRID, _GRID, -1)
        return grid

    def texts(self, queries: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            head = self.model.adaptors[_HEAD]
            tokens = head.tokenizer(queries).to(self.device)
            return head.encode_text(tokens, normalize=True).float().cpu().numpy()


@dataclass
class _Voxel:
    fused: np.ndarray
    norm: float = 0.
    conditions: set[tuple[int, int, int]] = field(default_factory=set)
    sources: list[Source] = field(default_factory=list)


def _camera_groups(capture: int, camera: str, view: View, grid: np.ndarray, spawn: np.ndarray):
    """Yield one q-weighted feature mean and one mean q per camera group."""
    height, width = view.depth.shape
    axis = (np.arange(_GRID) + .5) / _GRID
    u, v = np.meshgrid((axis * width).astype(int), (axis * height).astype(int))
    depth = view.depth[v, u].astype(float)
    norms = np.linalg.norm(grid, axis=2)
    valid = np.isfinite(depth) & (depth > 0) & (norms > 0)
    if not valid.any():
        return
    u, v, distance = u[valid], v[valid], depth[valid]
    local = rays(view)[v, u]
    matrix = rotation(view.quaternion)
    world = local @ matrix.T
    cells = np.floor(view.position + world * distance[:, None])
    inside = np.all(np.abs(cells[:, :2] + .5 - spawn[:2]) <= 50, axis=1)
    if not inside.any():
        return
    z = distance * local[:, 0]
    focal = width / (2 * tan(radians(view.fov) / 2))
    s = focal * _GRID / (z * max(width, height))
    e = np.maximum(abs((2*u + 1)/width - 1), abs((2*v + 1)/height - 1))
    q = (.5 + .5 * np.minimum(1., s*s)) * (1. - .5 * e*e)
    az = np.arctan2(world[:, 1], world[:, 0]) % (2*pi)
    el = np.arctan2(-world[:, 2], np.hypot(world[:, 0], world[:, 1]))
    bins = np.column_stack((cells, np.floor(az / (pi/4)) % 8,
                            np.clip(np.floor(el / (pi/4)) + 2, 0, 3),
                            np.searchsorted([5., 15., 30.], distance, side="right")))
    # Descending q within each group gives a deterministic representative pixel.
    keys, inverse, counts = np.unique(bins[inside].astype(int), axis=0,
                                      return_inverse=True, return_counts=True)
    indices = np.flatnonzero(inside)[np.lexsort((-q[inside], inverse))]
    offsets = np.cumsum(counts) - counts
    total = np.add.reduceat(q[indices], offsets)
    features = grid[valid][indices] / norms[valid][indices, None]
    weighted = features * q[indices, None].astype(np.float32)
    means = np.add.reduceat(weighted, offsets, axis=0) / total[:, None].astype(np.float32)
    position = tuple(map(float, view.position))
    yaw = degrees(atan2(matrix[1, 0], matrix[0, 0]))
    for key, i, quality, mean in zip(keys, indices[offsets], total/counts, means, strict=True):
        source = Source(capture, camera, position, yaw, (int(u[i]), int(v[i])),
                        (width, height), float(view.fov), float(z[i]))
        yield tuple(key[:3].tolist()), tuple(key[3:].tolist()), quality, mean, source


def _components(cells, spawn):
    """Use eight spawn-centred azimuth sectors and 6-neighbours within a sector."""
    regions = {}
    for x, y, z in cells:
        angle = atan2(y + .5 - spawn[1], x + .5 - spawn[0]) % (2*pi)
        regions.setdefault(floor(angle / (pi/4)), set()).add((x, y, z))
    for remaining in regions.values():
        while remaining:
            seed = remaining.pop()
            connected = [seed]
            for x, y, z in connected:
                for neighbour in ((x-1,y,z), (x+1,y,z), (x,y-1,z), (x,y+1,z),
                                  (x,y,z-1), (x,y,z+1)):
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        connected.append(neighbour)
            if len(connected) >= 2:
                yield tuple(sorted(connected))


class SemanticMap:
    """One complete, chronological update per synchronized capture."""

    def __init__(self, spawn):
        self.spawn = vector(spawn, 3).copy()
        self._voxels: dict[_Cell, _Voxel] = {}
        self._dim = None
        self._last_capture = None

    def update(self, capture: int, obs: Observation, features: dict[str, np.ndarray]):
        if self._last_capture is not None and capture <= self._last_capture:
            raise ValueError("Capture IDs must increase")
        if not features or features.keys() != obs.views.keys():
            raise ValueError("Provide one feature grid per camera in the capture")
        groups = {}
        dim = self._dim
        for camera, view in obs.views.items():
            grid = np.asarray(features[camera], dtype=np.float32)
            if (grid.ndim != 3 or grid.shape[:2] != (_GRID, _GRID) or not grid.shape[2]
                    or dim not in (None, grid.shape[2]) or not np.isfinite(grid).all()):
                raise ValueError("Expected finite 32x32xD features of consistent dimension")
            dim = grid.shape[2]
            for cell, condition, q, mean, source in _camera_groups(
                    capture, camera, view, grid, self.spawn):
                groups.setdefault(cell, {}).setdefault(condition, []).append((q, mean, source))

        for cell, by_condition in groups.items():
            if cell not in self._voxels:
                self._voxels[cell] = _Voxel(np.zeros(dim, dtype=np.float32))
            voxel = self._voxels[cell]
            # k includes ALL groups of this capture. Only novel conditions
            # contribute to S_v; do not renormalize a group's cancelling mean.
            qualities = [max(q for q, _, _ in cameras) for cameras in by_condition.values()]
            factor = max(qualities) / sum(qualities)
            for (condition, cameras), qj in zip(by_condition.items(), qualities, strict=True):
                if condition in voxel.conditions:
                    continue
                voxel.conditions.add(condition)
                total = sum(q for q, _, _ in cameras)
                for q, mean, source in cameras:
                    voxel.fused += (qj * factor * q / total) * mean
                    voxel.sources.append(source)
            voxel.norm = float(np.linalg.norm(voxel.fused))
        self._dim = dim
        self._last_capture = capture

    def supports(self, query: str, embedding: np.ndarray) -> list[Support]:
        text = np.asarray(embedding, dtype=np.float32)
        if (text.ndim != 1 or self._dim not in (None, text.size)
                or not np.isfinite(text).all() or np.linalg.norm(text) == 0):
            raise ValueError("Expected a finite nonzero text vector matching the image features")
        text = text / np.linalg.norm(text)
        scores = {cell: float(voxel.fused @ text) / voxel.norm
                  for cell, voxel in self._voxels.items() if voxel.norm > 0}
        if not scores or max(scores.values()) - min(scores.values()) < 1e-6:
            return []
        ranked = sorted(scores, key=lambda c: (-scores[c], c))[:256]
        components = _components(ranked, self.spawn)
        # Rank by mean. Keep the earliest source as the geometric reference,
        # then add high-response cells from up to seven other capture/views.
        candidates = [(sum(scores[c] for c in cells) / len(cells), cells) for cells in components]
        result = []
        for score, cells in sorted(candidates, key=lambda pair: (-pair[0], pair[1])):
            points = np.array(cells, dtype="<i8")
            center = tuple((points.mean(axis=0) + .5).tolist())
            if any(dist(center[:2], old.center[:2]) < 4. for old in result):
                continue
            # Pin both the reference and key to the same capture/camera/pixel,
            # independently of response changes or query order (1 m, 45 deg).
            first = min((s for c in cells for s in self._voxels[c].sources),
                        key=lambda s: (s.capture, s.camera, s.pixel))
            sources = {(first.capture, first.camera): first}
            for cell in sorted(cells, key=lambda c: -scores[c]):
                for source in self._voxels[cell].sources:
                    sources.setdefault((source.capture, source.camera), source)
            pose = np.array([*(floor(x) for x in first.position), floor(first.yaw % 360 / 45)],
                            dtype="<i8")
            uid = "S" + sha256(points.tobytes() + pose.tobytes()).hexdigest()[:16]
            result.append(Support(uid, query, center, tuple(points.min(axis=0).tolist()),
                                  tuple((points.max(axis=0)+1).tolist()),
                                  tuple(sources.values())[:8], score, cells))
            if len(result) == 8:
                break
        return result
