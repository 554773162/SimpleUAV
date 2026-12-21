"""§§8.1, 8.2, 11.1. The selector cannot create motion or certify evidence."""
from dataclasses import asdict, dataclass, replace
import math

from . import planner


def key(goal):
    return goal.support.id, goal.purpose


@dataclass
class Attempt:
    actions: int = 0
    progress: int = 0
    completed: bool = False

    def exhausted(self, purpose):
        return self.completed or (self.actions >= 6 if purpose == "region"
                                  else self.actions >= 5 or self.progress >= 3)


class Search:
    def __init__(self):
        self.active = None
        self.budgets = {}
        self.feedback = []
        self.descriptions = {}

    def _describe(self, options, frames, vlm):
        pending = {}
        for g in options:
            s = g.source
            ref = (g.support.id, s)
            if ref not in self.descriptions:
                pending[ref] = (s, frames[s.capture][s.camera], g.support.id)
        keys = list(pending)
        while keys:
            batch = [keys.pop(0)]
            if keys and keys[0][0] != batch[0][0]:
                batch.append(keys.pop(0))
            rows = vlm.describe([pending[k] for k in batch])
            by_view = {row["view_id"]: row for row in rows}
            for ref in batch:
                support_id, s = ref
                item = by_view[f"{s.capture}:{s.camera}"]
                # Only exact crop bindings may be used as local facts. Whole
                # frame and unbound observations retain their original scope.
                self.descriptions[ref] = dict(
                    view_id=item["view_id"], summary=item["summary"],
                    scene_cues=[cue for cue in item["scene_cues"]
                                if cue["scope"] != "support_local" or
                                cue["support_refs"] == [support_id]])

    def packet(self, options, obs, capture, frames, target, vlm):
        self._describe(options, frames, vlm)
        facts, contracts, choices, costs, memory = [], [], [], [], []
        for g in options:
            support = g.support
            attempt = self.budgets.get(key(g), Attempt())
            ref = f"fact-{g.id}"
            facts.append(dict(fact_id=ref, support_ref=support.id,
                              query=support.query, response=support.score,
                              center=support.center, bounds=[support.low, support.high],
                              cells=support.cells, source=asdict(g.source),
                              contributing_views=[asdict(s) for s in support.sources],
                              scene=self.descriptions[support.id, g.source]))
            region = g.purpose == "region"
            matched = [f for f in self.feedback if f["support_ref"] == support.id]
            local = [f["feedback_id"] for f in matched if f["purpose"] != "region"]
            context = [f["feedback_id"] for f in matched if f["purpose"] == "region"]
            sight = g.conditions.get("sight")
            if sight not in {"known_blocked", "unknown_cells_remaining", "no_known_blocker_unverified"}:
                sight = "not_recorded"
            contracts.append(dict(option_id=g.id, supporting_fact_refs=[ref],
                                  local_feedback_refs=local[-8:], context_feedback_refs=context[-8:],
                                  omitted_local=max(0, len(local)-8), omitted_context=max(0, len(context)-8),
                                  sightline_interpretation=sight, identity_interpretation="unverified"))
            choices.append(dict(option_id=g.id, purpose=g.purpose, support_ref=support.id,
                                kind="search_environment_region" if region else "inspect_target_support",
                                source=asdict(g.source), endpoint=g.path[-1], heading_deg=g.yaw,
                                camera=g.camera, predicted=g.conditions, complete=g.complete,
                                deficit_m=g.deficit, supporting_fact_refs=[ref]))
            costs.append(dict(option_id=g.id, cost=g.cost,
                              **{k: g.conditions[k] for k in ("length_m", "turn_deg", "translations", "turns")}))
            memory.append(dict(option_id=g.id, **asdict(attempt)))
        return dict(facts=facts, situation_brief=dict(capture=capture, position=obs.position.tolist()),
                    working_memory=memory, observation_options=choices, task_cost_table=costs,
                    observation_feedback=[f for f in self.feedback if f["purpose"] != "region"],
                    region_search_feedback=[f for f in self.feedback if f["purpose"] == "region"],
                    support_relations=dict(assessment_contracts=contracts), public_target=target)

    def observe(self, grid, obs, capture, motion, goal, result):
        """Called once on a *fresh* capture after each attempted search action."""
        attempt = self.budgets[key(goal)]
        reached = motion.arrived(obs, goal)
        measured = planner.measure(obs, goal)
        if measured:
            camera = obs.views[goal.camera]
            measured["sight"] = grid.sight(camera.position, goal.support.center)
        self.feedback.append(dict(
            feedback_id=f"F{capture}", support_ref=goal.support.id,
            source=asdict(goal.source), purpose=goal.purpose, capture=capture,
            status=result["status"], travel_m=result["travel_m"], reached=reached,
            position=obs.position.tolist(), achieved_projection=measured,
            cameras=list(obs.views)))
        if result["status"] != "executed" or reached:
            self.active = None
        if reached and result["status"] == "executed":
            achieved = (measured and measured["deficit"] <= 1e-6 and
                        measured["sight"] != "known_blocked")
            if goal.purpose == "region" or achieved:
                attempt.completed = True
            else:
                attempt.progress += 1
                if not attempt.exhausted(goal.purpose):
                    self.active = planner.local_goal(grid, obs, goal.support, goal.purpose, goal.source)
        if attempt.exhausted(goal.purpose):
            self.active = None

    def choose(self, grid, obs, capture, motion, regions, local, frames, target, vlm, audit):
        excluded = {k for k, a in self.budgets.items() if a.exhausted(k[1])}
        if self.active:
            command = motion.primitive(obs, self.active, grid)
            if command is not None:
                return self.active, command
            excluded.add(key(self.active))
            self.active = None
        candidates = planner.menu(grid, obs, regions, local, excluded)
        # Bind IDs to the current request. Never let a stale response select a
        # new endpoint. A menu item needs a checked first executable primitive.
        offered = {}
        for i, goal in enumerate(candidates):
            if key(goal) in excluded:
                continue
            command = motion.primitive(obs, goal, grid)
            if command is not None:
                goal = replace(goal, id=f"C{capture}G{i}")
                offered[goal.id] = goal, command
        if not offered:
            return None, None
        packet = self.packet([g for g, _ in offered.values()], obs, capture, frames, target, vlm)
        answer = vlm.select(packet)
        audit.update(packet=packet, selection=answer)
        choice = answer["option_id"]
        if choice is None:
            return None, None
        if choice not in offered:
            raise ValueError("Unknown or stale investigation option")
        self.active, command = offered[choice]
        self.budgets.setdefault(key(self.active), Attempt())
        return self.active, command

    def record_action(self, goal):
        self.budgets[key(goal)].actions += 1


class Frontier:
    """Deterministic fallback convention where §3 leaves tie breaks unspecified."""

    def __init__(self):
        self.failed = set()
        self.endpoint = None
        self.turns = 0

    def record(self, command, result):
        if command.action == "turn_right" and self.endpoint is None:
            self.turns += 1
        elif result["status"] == "blocked" and self.endpoint:
            self.failed.add(self.endpoint)
        elif result["travel_m"] > 0:
            self.turns = 0

    def choose(self, obs, grid, motion):
        from .types import Primitive
        start = tuple(map(float, obs.position))
        self.endpoint = None
        for point in sorted(grid.frontiers(start), key=lambda p: (math.dist(start, p), p)):
            cell = tuple(round(2*x) for x in point)
            if cell in self.failed:
                continue
            path = grid.path(start, point)
            if len(path) > 1:
                command = motion.follow(obs, path, grid)
                if command is not None:
                    self.endpoint = cell
                    return command
        # A full local sweep without an admissible route is an explicit
        # unresolved episode, never a successful Stop.
        return Primitive("turn_right", 90.) if self.turns < 4 else None
