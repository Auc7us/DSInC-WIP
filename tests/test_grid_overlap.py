import csv
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from utils.grid_overlap import GridOverlapLogger, explored_world_cells, overlap_counts
from utils.evaluation_seed import seed_generators


def make_map(points):
    mask = np.zeros((20, 20), dtype=bool)
    for x, y in points:
        mask[10+x, 10-y] = True
    return SimpleNamespace(explored_area=mask, pixels_per_meter=1, _episode_pixel_origin=np.array([10, 10]))


def episode(position=(0, 0, 0), rotation=(0, 0, 0, 1)):
    return SimpleNamespace(start_position=position, start_rotation=rotation)


class OverlapTests(unittest.TestCase):
    def test_axis_order_and_signs(self):
        cells = explored_world_cells(make_map([(1, 2)]), episode(), 1)
        np.testing.assert_array_equal(cells, [[-2, -1]])

    def test_different_local_origins_align_in_world(self):
        a = explored_world_cells(make_map([(1, 2)]), episode(), 1)
        b = explored_world_cells(make_map([(1, 3)]), episode((1, 0, 0)), 1)
        self.assertEqual(overlap_counts(a, b, 1, 0)['grid_iou'], 1)

    def test_same_array_at_different_world_origins_is_not_overlap(self):
        m = make_map([(1, 2)])
        a = explored_world_cells(m, episode(), 1)
        b = explored_world_cells(m, episode((5, 0, 0)), 1)
        self.assertEqual(overlap_counts(a, b, 1, 0)['grid_intersection_cells'], 0)

    def test_quaternion_rotation(self):
        q = (0, np.sqrt(.5), 0, np.sqrt(.5))
        cells = explored_world_cells(make_map([(1, 2)]), episode(rotation=q), 1)
        np.testing.assert_array_equal(cells, [[-1, 2]])

    def test_partial_overlap_area_and_denominators(self):
        a = np.array([[0, 0], [1, 0], [2, 0]])
        b = np.array([[1, 0], [2, 0], [3, 0]])
        r = overlap_counts(a, b, .1, 8)
        self.assertEqual(r['grid_union_cells'], 4)
        self.assertEqual(r['grid_iou'], .5)
        self.assertEqual(r['grid_overlap_fraction_min'], 2/3)
        self.assertAlmostEqual(r['grid_intersection_m2'], .02)

    def test_empty_masks_are_defined_and_do_not_mutate(self):
        m = make_map([])
        before = m.explored_area.copy()
        cells = explored_world_cells(m, episode(), .1)
        r = overlap_counts(cells, cells, .1, 0)
        self.assertEqual(r['grid_iou'], 0)
        self.assertEqual(r['grid_union_cells'], 0)
        np.testing.assert_array_equal(m.explored_area, before)

    def test_logger_episode_reset_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = GridOverlapLogger(directory, 1)
            a, b = make_map([(1, 2)]), make_map([(1, 2)])
            before = a.explored_area.copy()
            policies = [SimpleNamespace(_obstacle_map=a), SimpleNamespace(_obstacle_map=b)]
            logger.start_episode(2, 1, 'scene', 'a')
            logger.observe(policies, [episode(), episode()], 0)
            self.assertEqual(logger.latest['grid_iou'], 1)
            logger.start_episode(2, 2, 'scene', 'b')
            self.assertEqual(logger.latest['grid_union_cells'], 0)
            logger.observe(policies, [episode(), episode((5, 0, 0))], 0)
            with logger.path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]['episode_id'], 'b')
            self.assertEqual(float(rows[1]['grid_iou']), 0)
            np.testing.assert_array_equal(a.explored_area, before)

    def test_resolution_and_rotated_area(self):
        m = make_map([(x, y) for x in range(4) for y in range(4)])
        cells = explored_world_cells(m, episode(), .5)
        self.assertEqual(len(cells), 64)
        angle = np.pi/4
        rotated = explored_world_cells(m, episode(rotation=(0, np.sin(angle/2), 0, np.cos(angle/2))), .5)
        self.assertLess(abs(len(rotated)*.25-16), 2.)


class SeedTests(unittest.TestCase):
    def test_generators_repeat_for_same_seed_and_change_for_new_seed(self):
        def draws(seed):
            seed_generators(seed)
            return (random.random(), np.random.rand(), torch.rand(1).item())
        self.assertEqual(draws(2), draws(2))
        self.assertNotEqual(draws(2), draws(3))


if __name__ == '__main__':
    unittest.main()
