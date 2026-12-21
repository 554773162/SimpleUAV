"""CPU tests, including real projection guards and a deterministic controller double."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from lightning_vln.adapters.uavon.sopan_motion import arrived, execute, follow, primitive
from lightning_vln.core.sopan.grid import Grid
from lightning_vln.core.sopan.types import Primitive
from lightning_vln.core.types import Observation, View


def _observation(position, yaw, depth=20.):
    views = {}
    for name, angle in (("front", 0), ("left", -90), ("right", 90)):
        t = math.radians(yaw + angle) / 2
        q = [0., 0., math.sin(t), math.cos(t)]
        views[name] = View(b"", np.full((32, 32), depth), position.copy(), np.array(q), 110., 1)
    q = np.array([0., -math.sqrt(.5), 0., math.sqrt(.5)])
    views["down"] = View(b"", np.full((32, 32), depth), position.copy(), q, 110., 1)
    return Observation(position.copy(), views)


class _World:
    def __init__(self, yaw=0):
        self.pos = np.zeros(3)
        self.yaw = yaw
        self.crash = False
        self.holds = self.turns = self.advances = 0
        self.depth = 20.
        self.skip_turn = False

    def position(self):
        return self.pos.copy()

    def collided(self):
        return self.crash

    def observe(self, with_rgb=True):
        return _observation(self.pos, self.yaw, self.depth)

    def face(self, goal):
        x, y, _ = goal - self.pos
        self.turns += 1
        if not self.skip_turn:
            self.yaw = math.degrees(math.atan2(y, x))
        return True

    def advance(self, velocity, duration):
        self.pos += velocity * duration
        self.advances += 1

    def hold(self):
        self.holds += 1


class Motion(unittest.TestCase):
    def setUp(self):
        self.world = _World()
        self.start = self.world.observe()
        self.grid = SimpleNamespace(clear=lambda a, b: True)

    def test_bounds_and_forbidden_combinations(self):
        for action, value in (("back", 1), ("forward", 10.1), ("left", -1), ("right", True),
                              ("up", 3.01), ("down", 0), ("turn_right", 90.1), ("turn_left", math.inf),
                              ("stop", .1), ("forward", math.nan)):
            with self.subTest(action=action), self.assertRaises(ValueError):
                execute(self.world, self.start, Primitive(action, value), self.grid)
        self.assertEqual((self.world.turns, self.world.advances), (0, 0))

    def test_primitives_follow_real_yaw_and_arrival(self):
        route = ((0, 0, 0), (2, 2, 0))
        goal = SimpleNamespace(path=route, yaw=-90.)
        commands = []
        for _ in range(4):
            obs = self.world.observe()
            command = primitive(obs, goal, self.grid)
            commands.append(command)
            result = execute(self.world, obs, command, self.grid)
            self.assertEqual(result["status"], "executed")
        self.assertEqual([c.action for c in commands], ["turn_right", "forward", "turn_left", "turn_left"])
        self.assertEqual([commands[i].value for i in (0, 2, 3)], [45., 90., 45.])
        self.assertTrue(arrived(self.world.observe(), goal))
        self.assertIsNone(primitive(self.world.observe(), goal, self.grid))
        self.assertEqual(self.world.turns, 3)
        self.assertEqual(self.world.holds, 4)
        self.assertEqual(execute(self.world, self.world.observe(), Primitive("stop"), self.grid)["status"],
                         "stop")

    def test_side_and_vertical_are_separate(self):
        route = ((0, 0, 0), (0, -12, 0), (0, -12, 5))
        self.assertEqual(follow(self.start, route, self.grid), Primitive("left", 10.))
        self.world.pos[:] = (0, -12, 0)
        self.assertEqual(follow(self.world.observe(), route, self.grid), Primitive("down", 3.))
        self.world.pos[:] = 0
        self.world.yaw = 90
        obs = self.world.observe()
        command = follow(obs, [(0, 0, 0), (-2, 0, 0)], self.grid)
        self.assertEqual(command, Primitive("right", 2.))
        result = execute(self.world, obs, command, self.grid)
        self.assertEqual(result["status"], "executed")
        self.assertAlmostEqual(result["travel_m"], 2)
        self.assertEqual(self.world.turns, 0)
        np.testing.assert_allclose(self.world.pos, [-2, 0, 0], atol=1e-6)

    def test_no_corner_cut(self):
        grid = SimpleNamespace(clear=lambda a, b: abs(b[0]) < 1e-8 or abs(b[1]) < 1e-8)
        route = ((0, 0, 0), (3, 0, 0), (3, 3, 0))
        self.assertEqual(follow(self.start, route, grid), Primitive("forward", 3.))

    def test_preserve_partial_motion_when_live_depth_blocks(self):
        move = self.world.advance

        def close_wall(v, seconds):
            move(v, seconds)
            self.world.depth = .9

        self.world.advance = close_wall
        result = execute(self.world, self.start, Primitive("forward", 1.), self.grid)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["control_commands"], 1)
        self.assertAlmostEqual(result["travel_m"], .2)
        self.assertEqual(result["trajectory"][-1], self.world.pos.tolist())
        self.assertEqual(self.world.holds, 1)

    def test_unknown_is_not_legal_ascent(self):
        grid = Grid(self.start.position)
        grid.update(0, self.start)
        self.assertIsNone(follow(self.start, [(0, 0, 0), (0, 0, -3)], grid))
        result = execute(self.world, self.start, Primitive("up", 3.), grid)
        self.assertEqual(result["reason"], "grid_blocked")
        self.assertEqual(self.world.advances, 0)
        result = execute(self.world, self.start, Primitive("down", 1.), grid)
        self.assertEqual(result["status"], "executed")
        self.assertAlmostEqual(self.world.pos[2], 1.)

    def test_false_turn_and_collision(self):
        self.world.skip_turn = True
        result = execute(self.world, self.start, Primitive("turn_right", 45.), self.grid)
        self.assertEqual(result["reason"], "yaw_not_reached")
        self.world.crash = True
        result = execute(self.world, self.start, Primitive("stop"), self.grid)
        self.assertEqual(result["status"], "collision")
        self.assertEqual(self.world.holds, 2)

    def test_fail_safe_braking(self):
        def crash(*_):
            raise RuntimeError("controller failed")

        self.world.advance = crash
        with self.assertRaisesRegex(RuntimeError, "controller failed"):
            execute(self.world, self.start, Primitive("forward", 1.), self.grid)
        self.assertEqual(self.world.holds, 1)


if __name__ == "__main__":
    unittest.main()
