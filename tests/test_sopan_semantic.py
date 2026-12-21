"""CPU checks of SOPAN §8.1 with known dense features, without a model download."""

import unittest

import numpy as np

from lightning_vln.core.geometry import rays
from lightning_vln.core.sopan.semantic import RadioEncoder, SemanticMap
from lightning_vln.core.types import Observation, View


def camera(position, samples):
    """Make calibrated radial depth from specified (u, v, optical z, feature)."""
    depth = np.full((32, 32), np.nan)
    view = View(b"", depth, np.array(position), np.array([0., 0., 0., 1.]), 90., 0)
    grid = np.zeros((32, 32, 2))
    for u, v, z, feature in samples:
        view.depth[v, u] = z / rays(view)[v, u, 0]
        grid[v, u] = feature
    return view, grid


def update(mapping, capture, **cameras):
    obs = Observation(np.zeros(3), {name: pair[0] for name, pair in cameras.items()})
    mapping.update(capture, obs, {name: pair[1] for name, pair in cameras.items()})


def frontal(z, feature):
    return camera((0., 0., 0.), [(16, 16, z, feature)])


class SemanticTests(unittest.TestCase):
    def test_s1_camera_means_condition_weights_and_first_capture(self):
        mapping = SemanticMap([0, 0, 0])
        a = camera((8., 0., 0.), [(16, 16, 2.2, [4, 0]), (17, 16, 2.2, [0, 1])])
        b = camera((8., 0., 0.), [(18, 16, 2.2, [-1, 0])])
        c = camera((4., 0., 0.), [(16, 16, 6.2, [0, -3])])
        update(mapping, 0, front=a, left=b, right=c)
        # All three see one voxel. a and b share a condition, c crosses 5 m.
        q1, q2, q3 = (1 - .5*(i/32)**2 for i in (1, 3, 5))
        qa = (q1+q2)/2
        ab = (qa*np.array([q1, q2])/(q1+q2) + q3*np.array([-1., 0.])) / (qa+q3)
        expected = (qa*ab + q1*np.array([0., -1.])) * q1/(qa+q1)
        voxel = mapping._voxels[(10, 0, 0)]
        np.testing.assert_allclose(voxel.fused, expected, atol=1e-6)
        self.assertEqual(len(voxel.conditions), 2)
        update(mapping, 1, front=c)
        np.testing.assert_allclose(voxel.fused, expected, atol=1e-6)
        self.assertEqual([source.capture for source in voxel.sources], [0, 0, 0])
        self.assertAlmostEqual(voxel.sources[2].depth, 6.2)

    def test_no_peaks_for_flat_or_cancelling_features(self):
        mapping = SemanticMap([0, 0, 0])
        update(mapping, 0, front=frontal(10.2, [1, 0]), left=frontal(10.2, [-1, 0]))
        self.assertEqual(mapping._voxels[(10, 0, 0)].norm, 0)
        update(mapping, 1, front=frontal(20.2, [1, 0]))
        update(mapping, 2, front=frontal(21.2, [2, 0]))
        self.assertEqual(mapping.supports("test", [1, 0]), [])

    def test_ranking_extent_sources_and_domain(self):
        mapping = SemanticMap([0, 0, 0])
        for i, z in enumerate([10.2, 11.2, 21.2, 22.2, 30.2, 51.2]):
            update(mapping, i, front=frontal(z, [2, 0] if i < 2 else [0, 3]))
        a, b = mapping.supports("q1", [8, 0])
        self.assertEqual(a.cells, ((10, 0, 0), (11, 0, 0)))
        self.assertEqual(a.center, (11., .5, .5))
        self.assertEqual(a.low, (10, 0, 0))
        self.assertEqual(a.high, (12, 1, 1))
        self.assertEqual([s.capture for s in a.sources], [0, 1])
        self.assertEqual(a.sources[0].pixel, (16, 16))
        self.assertAlmostEqual(a.sources[0].depth, 10.2)
        self.assertEqual(len(mapping._voxels), 5)
        self.assertEqual(mapping.supports("q2", [0, 1])[0].id, b.id)
        # Additional observations in a new range bin keep the same support key.
        update(mapping, 6, front=camera((8., 0., 0.), [(16, 16, 2.2, [2, 1])]))
        self.assertEqual(mapping.supports("q1", [8, 0])[0].id, a.id)

    def test_anchor_survives_source_truncation_and_query_changes(self):
        mapping = SemanticMap([0, 0, 0])
        for i in range(10):
            update(mapping, i, front=frontal(10.2+i, [0, 1] if i == 0 else [1, 0]))
        a, = mapping.supports("q1", [1, 0])
        b, = mapping.supports("q2", [0, 1])
        self.assertEqual(len(a.sources), 8)
        self.assertEqual(a.sources[0].capture, 0)
        self.assertEqual(a.sources[0], b.sources[0])
        self.assertEqual(a.id, b.id)

    def test_separation_and_limits(self):
        mapping = SemanticMap([0, 0, 0])
        for i, z in enumerate([1.2, 2.2, 4.2, 5.2] +
                              [x+d for x in range(9, 50, 5) for d in (.2, 1.2)]):
            update(mapping, i, front=frontal(z, [1, i]))
        supports = mapping.supports("test", [1, 0])
        self.assertEqual(len(supports), 8)
        self.assertEqual(supports[0].center[0], 2.)
        self.assertEqual(supports[1].center[0], 10.)

    def test_malformed_or_missing_inputs_fail_closed(self):
        mapping = SemanticMap([0, 0, 0])
        view, grid = frontal(3., [1, 0])
        with self.assertRaises(ValueError):
            update(mapping, 0, front=(view, grid[:1]))
        update(mapping, 0, front=(view, grid))
        with self.assertRaises(ValueError):
            update(mapping, 0, front=(view, grid))
        with self.assertRaises(ValueError):
            mapping.supports("q", [0, 0])
        with self.assertRaises(ValueError):
            mapping.supports("q", [1, 0, 0])
        with self.assertRaises(FileNotFoundError):
            RadioEncoder("missing-radio-checkout")


if __name__ == "__main__":
    unittest.main()
