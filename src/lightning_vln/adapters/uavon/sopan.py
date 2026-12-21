"""SOPAN Appendix 9. Keep public policy inputs separate from retrospective metrics."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import numpy as np

from lightning_vln.core.geometry import vector
from lightning_vln.core.observations import load_observation, observation_steps
from lightning_vln.core.sopan.grid import Grid, MOVES
from lightning_vln.core.sopan.policy import Policy
from lightning_vln.core.sopan.search import Frontier
from . import sopan_motion

# Table S2 order. ModularNeighborhood_test appears as Neighborhood in Table S3.
COUNTS = dict(Barnyard_test=94, BrushifyUrban_test=60, CabinLake_test=51,
              CityStreet_test=95, NYC_test=152, ModularNeighborhood_test=50,
              UrbanJapan_test=55, Venice_test=50, WesternTown_test=47, WinterTown_test=79)


def public_target(task):
    fields = dict(name=task["true_name"], size=task.get("size"), description=task["description"])
    if not all(isinstance(fields[k], str) and fields[k].strip() for k in ("name", "description")):
        raise ValueError("Missing public target name or description")
    return fields


def sample_ids():
    rng = random.Random(42)
    return {name: sorted(rng.sample(range(count), 20)) for name, count in COUNTS.items()}


def tasks(valset: Path, subset: str):
    """Read original valset files. Never sample independently per environment."""
    rows = defaultdict(dict)
    for path in sorted(valset.glob("*.json")):
        for row in json.loads(path.read_text()):
            scene = row["map_name"]
            if scene not in COUNTS:
                continue
            number = int(row["episode_id"])
            if number in rows[scene] or "original_episode_id" in row:
                raise ValueError("Expected original unique UAV-ON episodes")
            rows[scene][number] = row
    if subset not in ("full", "s3"):
        raise ValueError("Unknown SOPAN split")
    sample = sample_ids()
    for scene, count in COUNTS.items():
        if sorted(rows[scene]) != list(range(count)):
            raise ValueError(f"Expected original episodes 0..{count-1} for {scene}")
        for i in sample[scene] if subset == "s3" else range(count):
            yield rows[scene][i]


def score(task, status, points, *, threshold=20.):
    """All actual samples, strict OSR boundary, and zero path convention (§9.1)."""
    p = np.asarray(points, dtype=float)
    g = np.asarray(task["pose"], dtype=float)
    if g.ndim == 1:
        g = g[None]
    if any(a.ndim != 2 or not len(a) or a.shape[1] != 3 or not np.isfinite(a).all()
           for a in (p, g)):
        raise ValueError("Measured trajectory and targets must be nonempty finite N x 3")
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    shortest = task.get("info", {}).get("geodesic_distance")
    if shortest is None and threshold == 20.:
        raise ValueError("Original language evaluation requires the released geodesic distance")
    if shortest is not None and (not math.isfinite(shortest) or shortest <= 0):
        raise ValueError("Missing original geodesic distance")
    distances = np.linalg.norm(p[:, None, :] - g[None, :, :], axis=2).min(axis=1)
    success = status == "stop" and float(distances[-1]) <= threshold
    return dict(status=status, success=success,
                oracle_success=status != "collision" and float(distances.min()) < threshold,
                ne_m=float(distances[-1]), path_length_m=length,
                spl=None if shortest is None else (shortest/max(length, shortest) if length and success else 0.))


def replay(episode: Path, limit=None):
    """Geometry-only replay. No target semantics, no claimed execution or scoring."""
    poses = {}
    with (episode / "trajectory.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "decision_observation":
                i = int(row["iteration"])
                if i in poses:
                    raise ValueError("Ambiguous recorded body position")
                poses[i] = vector(row["position_ned_m"], 3)
    steps = observation_steps(episode)
    if not steps or steps != list(range(len(steps))) or (limit is not None and limit <= 0):
        raise ValueError("Expected a consecutive recording starting at 0 and a positive limit")
    grid = Grid(poses[0])
    for i in steps[:limit]:
        obs = load_observation(episode, i, poses[i])
        grid.update(i, obs)
        frontier_count = len(grid.frontiers(obs.position))
        # Each logged pose came from the original run, never from this recommendation.
        cmd = Frontier().choose(obs, grid, sopan_motion)
        yield dict(capture=i, **grid.stats(), frontiers=frontier_count,
                   **grid.frontier_stats(obs.position),
                   body_clear=grid.clear(obs.position, obs.position),
                   free_neighbors=sum(grid.can_step(obs.position, x, y) for x, y in MOVES),
                   first_geometric_primitive=cmd.action if cmd else None)


def _line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def fly(world, policy, stream):
    """The flight loop has no access to task or evaluation coordinates."""
    points = [vector(world.position(), 3).tolist()]
    actions, status = 0, "decision_limit"
    while actions < 150:
        if world.collided():
            status = "collision"
            break
        obs = world.observe()
        command, audit = policy.decide(obs)
        _line(stream, audit)
        if command is None:
            status = "unresolved"
            break
        result = sopan_motion.execute(world, obs, command, policy.grid)
        actions += 1
        _line(stream, dict(action=actions, execution=result))
        points.extend(result["trajectory"])
        policy.record(result)
        if result["status"] in ("collision", "stop"):
            status = result["status"]
            break
    points.append(vector(world.position(), 3).tolist())
    if world.collided():
        status = "collision"
    return status, actions, points


def run_episode(task, world, encoder, masker, vlm, output: Path, extent_m=0.):
    policy = Policy(public_target(task), encoder, masker, vlm, sopan_motion, public_extent_m=extent_m)
    return execute_episode(task, world, policy, output, threshold=20.)


def execute_episode(task, world, policy, output, *, threshold):
    start = task["start_pose"]
    output.mkdir(parents=True, exist_ok=False)
    world.lossless_rgb = True
    world.prepare(start["start_position"], start["start_quaternionr"])
    with (output / "trace.jsonl").open("x") as stream:
        status, actions, points = fly(world, policy, stream)
    # No ground-truth lookup until the episode has terminated.
    result = dict(scene=task["map_name"], episode_id=int(task["episode_id"]), size=task.get("size"),
                  actions=actions, collision=world.collision_record(), **score(task, status, points, threshold=threshold))
    (output/"positions.json").write_text(json.dumps(points, allow_nan=False))
    (output/"result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result
