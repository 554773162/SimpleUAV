"""One state machine per episode. No task pose, reference image or scorer input."""
from dataclasses import asdict

from .grid import Grid
from .height import vertical
from .objects import Objects
from .search import Frontier, Search
from .semantic import ENVIRONMENT_QUERIES, SemanticMap
from .types import Primitive


class Policy:
    def __init__(self, target, encoder, masker, vlm, motion, *, public_extent_m=0.):
        if set(target) != {"name", "size", "description"}:
            raise ValueError("SOPAN requires only the three public target fields")
        self.target = dict(target)
        self.vlm, self.encoder, self.motion = vlm, encoder, motion
        self.queries, self.embeddings = self._queries()
        self.objects = Objects(masker, public_extent_m, arrival_m=self.arrival_m)
        self.search, self.frontier = Search(), Frontier()
        self.frames = {}
        self.previous = None
        self.pending = None
        self.grid = self.map = None

    arrival_m = 18.

    def _queries(self):
        queries = [self.target["name"] + " " + self.target["description"], *ENVIRONMENT_QUERIES]
        return queries, self.encoder.texts(queries)

    def decide(self, obs):
        if self.pending is not None:
            raise RuntimeError("Missing execution feedback")
        capture = len(self.frames)
        if capture >= 150:
            raise RuntimeError("Episode primitive limit")
        if self.grid is None:
            self.grid, self.map = Grid(obs.position), SemanticMap(obs.position)
        self.frames[capture] = obs.views
        self.grid.update(capture, obs)
        self.map.update(capture, obs, self.encoder.images(obs))
        audit = dict(capture=capture, position=obs.position.tolist(), grid=self.grid.stats())
        if self.previous is not None:
            goal, result = self.previous
            self.search.observe(self.grid, obs, capture, self.motion, goal, result)
            audit["search_feedback"] = self.search.feedback[-1]
            self.previous = None

        proposals = self.vlm.propose(self.target, obs)
        self.objects.update(capture, obs, proposals)
        candidates = self.objects.reviewable(capture, obs)
        verdicts = self.vlm.verify(self.target, obs, candidates) if candidates else []
        self.objects.verify(capture, verdicts)
        audit.update(proposals=proposals, reviewed=candidates, verdicts=verdicts,
                     tracks={k: dict(identity=t.identity, disputed=t.disputed,
                                     conflict=t.position_conflict, issues=sorted(t.measured.issues),
                                     margin=t.measured.margin, center=t.measured.support.center,
                                     arrival_deficit=t.arrival_deficit(obs.position))
                             for k, t in self.objects.tracks.items()})

        def issue(mode, command, goal=None):
            audit["mode"] = mode
            if goal is not None:
                audit["goal"] = asdict(goal)
            if command is not None:
                audit["command"] = asdict(command)
                self.pending = mode, command, goal
            return command, audit

        if self.objects.can_stop(obs):
            return issue("arrival", Primitive("stop"))
        goal = self.objects.goal(self.grid, obs)
        if goal is not None:
            command = self.motion.primitive(obs, goal, self.grid)
            if command is not None:
                return issue("object", command, goal)
        local, *environment = [self.map.supports(query, features) for query, features in
                               zip(self.queries, self.embeddings, strict=True)]
        regions = dict(zip(ENVIRONMENT_QUERIES, environment, strict=True))
        goal, command = self.search.choose(self.grid, obs, capture, self.motion, regions,
                                           local, self.frames, self.target, self.vlm, audit)
        if command is not None:
            return issue("investigation", command, goal)
        command = vertical(obs, self.grid, self.vlm)
        if command is not None:
            return issue("height", command)
        return issue("exploration", self.frontier.choose(obs, self.grid, self.motion))

    def record(self, result):
        if self.pending is None:
            raise RuntimeError("Unsolicited execution feedback")
        mode, command, goal = self.pending
        self.pending = None
        if (mode != "exploration" and command.action in {"forward", "left", "right", "up", "down"}
                and result["travel_m"] > 0):
            self.frontier.turns = 0
        if mode == "object":
            self.objects.record_action(goal)
        elif mode == "investigation":
            self.search.record_action(goal)
            self.previous = goal, result
        elif mode == "exploration":
            self.frontier.record(command, result)
