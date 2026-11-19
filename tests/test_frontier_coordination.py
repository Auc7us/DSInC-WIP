import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))

from vlfm.chrono_env.frontier_coordination import (  # noqa: E402
    FrontierClaim,
    FrontierCoordinator,
    NoOpFrontierCoordinator,
)
from vlfm.policy.itm_policy_DSInC import BaseITMPolicy  # noqa: E402
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer  # noqa: E402


class FakeObstacleMap:

    def __init__(self, size=200, pixels_per_meter=10):
        self.size = size
        self.pixels_per_meter = pixels_per_meter
        self.explored_area = np.zeros((size, size), dtype=bool)
        self._navigable_map = np.ones((size, size), dtype=bool)
        self._episode_pixel_origin = np.array([size // 2, size // 2])

    def _xy_to_px(self, points):
        px = np.rint(points[:, ::-1] * self.pixels_per_meter) + self._episode_pixel_origin
        px[:, 0] = self.size - px[:, 0]
        return px.astype(int)

    def mark_explored(self, xy, radius_m):
        px = self._xy_to_px(np.asarray([xy], dtype=np.float32))[0]
        radius = int(round(radius_m * self.pixels_per_meter))
        rows = slice(max(px[1] - radius, 0), px[1] + radius + 1)
        cols = slice(max(px[0] - radius, 0), px[0] + radius + 1)
        self.explored_area[rows, cols] = True


def make_policy(robot_id=1, coordinator=None, coordination=True, novelty_gate=False):
    p = object.__new__(BaseITMPolicy)
    p._robot_id = robot_id
    p._frontier_coordinator = coordinator
    p._frontier_coordination_enabled = coordination
    p._frontier_conflict_radius = 2.0
    p._frontier_cost_weight = 0.1
    p._frontier_coverage_weight = 0.5
    p._novelty_gate_enabled = novelty_gate
    p._independence_progress_m = 1.5
    p._independence_view_steps = 5
    p._reset_independence_evidence()
    p._obstacle_map = FakeObstacleMap()
    p._acyclic_enforcer = AcyclicEnforcer()
    p._acyclic_enforcer.history = set()
    p._last_frontier = np.zeros(2)
    p._last_value = float("-inf")
    p._num_steps = 30
    p._same_start_mode = False
    p._same_start_first_split_pending = False
    p._same_start_partner_frontier = None
    p._same_start_origin = None
    p._same_start_split_applied = False
    p._same_start_last_selected_frontier = None
    return p


class ClaimTests(unittest.TestCase):
    def claim(self, robot_id, utility, xy=(0., 0.), step=0):
        return FrontierClaim(robot_id, np.array(xy, dtype=np.float32), utility, step)

    def test_higher_utility_outranks(self):
        self.assertTrue(self.claim(2, 1.0).outranks(0.5, 1))
        self.assertFalse(self.claim(2, 0.5).outranks(1.0, 1))

    def test_exact_ties_fall_to_the_lower_robot_id_on_both_sides(self):
        self.assertTrue(self.claim(1, 0.9).outranks(0.9, 2))
        self.assertFalse(self.claim(2, 0.9).outranks(0.9, 1))

    def test_peer_claims_exclude_self_and_expire(self):
        coordinator = FrontierCoordinator(conflict_radius=2.0, claim_ttl_steps=3)
        coordinator.register_agent(1)
        coordinator.register_agent(2)
        coordinator.claim(1, np.array([1., 0.]), 0.5, step=10)
        coordinator.claim(2, np.array([0., 1.]), 0.7, step=10)
        peers = coordinator.peer_claims(1, step=10)
        self.assertEqual([c.robot_id for c in peers], [2])
        self.assertEqual(coordinator.peer_claims(1, step=12)[0].robot_id, 2)
        self.assertEqual(coordinator.peer_claims(1, step=13), [])

    def test_release_and_reset_clear_claims(self):
        coordinator = FrontierCoordinator()
        coordinator.register_agent(1)
        coordinator.register_agent(2)
        coordinator.claim(2, np.array([0., 1.]), 0.7, step=0)
        coordinator.release(2)
        self.assertEqual(coordinator.peer_claims(1, step=0), [])
        coordinator.claim(2, np.array([0., 1.]), 0.7, step=0)
        coordinator.reset()
        self.assertEqual(coordinator.peer_claims(1, step=0), [])

    def test_duplicate_registration_is_rejected(self):
        coordinator = FrontierCoordinator()
        coordinator.register_agent(1)
        with self.assertRaises(ValueError):
            coordinator.register_agent(1)

    def test_invalid_configuration_is_rejected(self):
        for radius, ttl in ((0., 5), (-1., 5), (math.nan, 5), (2., 0)):
            with self.assertRaises(ValueError):
                FrontierCoordinator(conflict_radius=radius, claim_ttl_steps=ttl)


class UtilityTests(unittest.TestCase):
    def setUp(self):
        self.policy = make_policy()

    def test_utility_combines_target_evidence_coverage_and_travel_cost(self):
        p = self.policy
        self.assertAlmostEqual(p._frontier_utility(np.array([5., 0.]), 0.9, np.zeros(2)), 0.9)
        self.assertAlmostEqual(p._frontier_utility(np.array([2.5, 0.]), 0.9, np.zeros(2)), 1.15)

    def test_coverage_gain_drops_where_the_area_is_already_explored(self):
        p = self.policy
        self.assertAlmostEqual(p._frontier_coverage_gain(np.array([5., 0.])), 1.0)
        p._obstacle_map.mark_explored((5., 0.), 3.0)
        self.assertAlmostEqual(p._frontier_coverage_gain(np.array([5., 0.])), 0.0)

    def test_coverage_gain_is_zero_without_an_obstacle_map(self):
        p = self.policy
        p._obstacle_map = None
        self.assertEqual(p._frontier_coverage_gain(np.array([5., 0.])), 0.0)


class CoordinationTests(unittest.TestCase):
    def setUp(self):
        self.coordinator = FrontierCoordinator(conflict_radius=2.0, claim_ttl_steps=5)
        self.coordinator.register_agent(1)
        self.coordinator.register_agent(2)
        self.policy = make_policy(robot_id=1, coordinator=self.coordinator)
        self.pts = np.array([[5., 0.], [-5., 0.]], dtype=np.float32)
        self.values = [0.9, 0.8]
        self.robot_xy = np.zeros(2, dtype=np.float32)

    def choose(self, preferred_idx=0):
        return self.policy._coordinate_frontier_choice(
            self.pts, self.values, self.robot_xy, preferred_idx, tuple(self.values[:2])
        )

    def test_stronger_peer_claim_moves_us_to_a_different_region(self):
        self.coordinator.claim(2, np.array([5., 0.]), 1.5, step=30)
        with self.assertLogs(level="INFO") as logs:
            idx, utility = self.choose()
        self.assertEqual(idx, 1)
        self.assertAlmostEqual(utility, 0.8)
        self.assertTrue(any("action=reassign" in line for line in logs.output))

    def test_weaker_peer_claim_does_not_displace_us(self):
        self.coordinator.claim(2, np.array([5., 0.]), 0.5, step=30)
        idx, utility = self.choose()
        self.assertEqual(idx, 0)
        self.assertAlmostEqual(utility, 0.9)

    def test_tied_claims_are_resolved_the_same_way_by_both_robots(self):
        self.coordinator.claim(2, np.array([5., 0.]), 0.9, step=30)
        self.assertEqual(self.choose()[0], 0)
        other = make_policy(robot_id=3, coordinator=self.coordinator)
        idx, _ = other._coordinate_frontier_choice(
            self.pts, self.values, self.robot_xy, 0, tuple(self.values[:2])
        )
        self.assertEqual(idx, 1)

    def test_contested_frontier_stays_selectable_when_nothing_better_exists(self):
        self.coordinator.claim(2, np.array([5., 0.]), 9.0, step=30)
        self.pts = self.pts[:1]
        self.values = self.values[:1]
        with self.assertLogs(level="INFO") as logs:
            idx, _ = self.choose()
        self.assertEqual(idx, 0)
        self.assertTrue(any("action=hold" in line for line in logs.output))

    def test_frontiers_outside_the_conflict_radius_are_untouched(self):
        self.coordinator.claim(2, np.array([9., 0.]), 5.0, step=30)
        self.assertEqual(self.choose()[0], 0)

    def test_stale_claims_stop_steering_the_choice(self):
        self.coordinator.claim(2, np.array([5., 0.]), 1.5, step=30)
        self.assertEqual(self.choose()[0], 1)
        self.policy._num_steps = 35
        self.assertEqual(self.choose()[0], 0)

    def test_coordination_is_inert_when_disabled(self):
        self.coordinator.claim(2, np.array([5., 0.]), 1.5, step=30)
        self.policy._frontier_coordination_enabled = False
        self.assertEqual(self.choose()[0], 0)
        self.policy._frontier_coordinator = NoOpFrontierCoordinator()
        self.policy._frontier_coordination_enabled = True
        self.assertEqual(self.choose()[0], 0)

    def test_selection_publishes_the_chosen_frontier_and_its_utility(self):
        p = self.policy
        p._observations_cache = {"robot_xy": self.robot_xy}
        p._sort_frontiers_by_value = lambda obs, frontiers: (self.pts, self.values)
        self.coordinator.claim(2, np.array([5., 0.]), 1.5, step=30)
        best_frontier, best_value = p._get_best_frontier({}, self.pts)
        np.testing.assert_allclose(best_frontier, self.pts[1])
        self.assertAlmostEqual(best_value, 0.8)
        claim = self.coordinator.peer_claims(2, step=30)[0]
        self.assertEqual(claim.robot_id, 1)
        np.testing.assert_allclose(claim.frontier, self.pts[1])
        self.assertAlmostEqual(claim.utility, 0.8, places=6)


class TwoRobotSelectionTests(unittest.TestCase):

    def setUp(self):
        self.coordinator = FrontierCoordinator(conflict_radius=2.0, claim_ttl_steps=5)
        self.coordinator.register_agent(1)
        self.coordinator.register_agent(2)
        self.pts = np.array([[6., 0.], [0., 6.], [-6., 0.]], dtype=np.float32)
        self.values = [0.90, 0.88, 0.40]

    def build(self, robot_id, robot_xy):
        p = make_policy(robot_id=robot_id, coordinator=self.coordinator)
        p._observations_cache = {"robot_xy": np.asarray(robot_xy, dtype=np.float32)}
        p._sort_frontiers_by_value = lambda obs, frontiers: (self.pts, self.values)
        return p

    def test_robots_that_want_the_same_opening_end_up_on_different_ones(self):
        first = self.build(1, (0., 0.))
        second = self.build(2, (-0.1, 0.))
        first_choice, _ = first._get_best_frontier({}, self.pts)
        with self.assertLogs(level="INFO") as logs:
            second_choice, _ = second._get_best_frontier({}, self.pts)
        np.testing.assert_allclose(first_choice, self.pts[0])
        self.assertGreater(float(np.linalg.norm(second_choice - first_choice)), 2.0)
        self.assertTrue(any("action=reassign" in line for line in logs.output))

    def test_the_cheaper_robot_keeps_the_opening_and_the_other_yields_next_step(self):
        first = self.build(1, (0., 0.))
        second = self.build(2, (0.1, 0.))
        first._get_best_frontier({}, self.pts)
        second_choice, _ = second._get_best_frontier({}, self.pts)
        np.testing.assert_allclose(second_choice, self.pts[0])
        first._last_frontier = np.zeros(2)
        first._num_steps += 1
        first_choice, _ = first._get_best_frontier({}, self.pts)
        self.assertGreater(float(np.linalg.norm(first_choice - second_choice)), 2.0)

    def test_without_coordination_both_robots_take_the_same_opening(self):
        first = self.build(1, (0., 0.))
        second = self.build(2, (-0.1, 0.))
        first._frontier_coordination_enabled = False
        second._frontier_coordination_enabled = False
        first_choice, _ = first._get_best_frontier({}, self.pts)
        second_choice, _ = second._get_best_frontier({}, self.pts)
        np.testing.assert_allclose(first_choice, second_choice)


class SameStartSplitTests(unittest.TestCase):

    def setUp(self):
        self.coordinator = FrontierCoordinator(conflict_radius=2.0, claim_ttl_steps=5)
        self.coordinator.register_agent(2)
        self.pts = np.array([[6., 0.], [0., 6.], [-6., 0.]], dtype=np.float32)
        self.values = [0.90, 0.88, 0.40]

    def build(self, coordination):
        p = make_policy(robot_id=2, coordinator=self.coordinator, coordination=coordination)
        p._same_start_mode = True
        p._same_start_first_split_pending = True
        p._same_start_partner_frontier = np.array([6., 0.], dtype=np.float32)
        return p

    def test_split_still_applies_without_coordination(self):
        p = self.build(coordination=False)
        idx = p._select_same_start_split_frontier(self.pts, self.values, np.zeros(2))
        np.testing.assert_allclose(self.pts[idx], self.pts[2])

    def test_coordination_supersedes_the_split(self):
        p = self.build(coordination=True)
        with self.assertLogs(level="INFO") as logs:
            idx = p._select_same_start_split_frontier(self.pts, self.values, np.zeros(2))
        self.assertIsNone(idx)
        self.assertTrue(any("supersede_same_start_split" in line for line in logs.output))

    def test_coordination_picks_the_best_remaining_frontier_not_the_opposite_one(self):
        p = self.build(coordination=True)
        p._observations_cache = {"robot_xy": np.zeros(2, dtype=np.float32)}
        p._sort_frontiers_by_value = lambda obs, frontiers: (self.pts, self.values)
        self.coordinator.claim(1, np.array([6., 0.]), 5.0, step=p._num_steps)
        best_frontier, _ = p._get_best_frontier({}, self.pts)
        np.testing.assert_allclose(best_frontier, self.pts[1])


class IndependenceGateTests(unittest.TestCase):
    def setUp(self):
        self.coordinator = FrontierCoordinator(conflict_radius=2.0, claim_ttl_steps=5)
        self.coordinator.register_agent(1)
        self.coordinator.register_agent(2)
        self.policy = make_policy(robot_id=1, coordinator=self.coordinator, novelty_gate=True)
        self.assignment = np.array([5., 0.], dtype=np.float32)

    def gather_views(self, count):
        p = self.policy
        for _ in range(count + 1):
            p._obstacle_map.explored_area[0, int(p._independence_explored_cells or 0)] = True
            p._count_new_view()

    def test_suppression_starts_inactive_and_elapsed_steps_alone_do_not_enable_it(self):
        p = self.policy
        self.assertFalse(p._novelty_suppression_active())
        for step in range(200):
            p._num_steps = step
            p._update_independence_evidence(self.assignment, np.zeros(2))
        self.assertFalse(p._novelty_suppression_active())

    def test_separation_without_a_distinct_assignment_does_not_enable_it(self):
        p = self.policy
        self.coordinator.claim(2, self.assignment + 0.5, 0.7, step=30)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.gather_views(10)
        p._update_independence_evidence(self.assignment, np.array([20., 0.]))
        self.assertFalse(p._novelty_suppression_active())

    def test_new_views_without_progress_do_not_enable_it(self):
        p = self.policy
        self.coordinator.claim(2, np.array([-5., 0.]), 0.7, step=30)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.gather_views(10)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.assertFalse(p._novelty_suppression_active())

    def test_progress_without_new_views_does_not_enable_it(self):
        p = self.policy
        self.coordinator.claim(2, np.array([-5., 0.]), 0.7, step=30)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        p._update_independence_evidence(self.assignment, np.array([3., 0.]))
        self.assertFalse(p._novelty_suppression_active())

    def test_distinct_assignment_plus_progress_plus_new_views_enables_it(self):
        p = self.policy
        self.coordinator.claim(2, np.array([-5., 0.]), 0.7, step=30)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.gather_views(5)
        with self.assertLogs(level="INFO") as logs:
            p._update_independence_evidence(self.assignment, np.array([2., 0.]))
        self.assertTrue(p._novelty_suppression_active())
        self.assertTrue(any("[novelty-gate]" in line and "state=active" in line for line in logs.output))

    def test_activation_latches_for_the_episode_and_resets_with_it(self):
        p = self.policy
        self.coordinator.claim(2, np.array([-5., 0.]), 0.7, step=30)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.gather_views(5)
        p._update_independence_evidence(self.assignment, np.array([2., 0.]))
        self.coordinator.reset()
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.assertTrue(p._novelty_suppression_active())
        p._reset_independence_evidence()
        self.assertFalse(p._novelty_suppression_active())

    def test_returning_to_the_peers_region_restarts_the_evidence(self):
        p = self.policy
        self.coordinator.claim(2, np.array([-5., 0.]), 0.7, step=30)
        p._update_independence_evidence(self.assignment, np.zeros(2))
        self.gather_views(5)
        p._update_independence_evidence(np.array([-5., 0.5]), np.array([2., 0.]))
        self.assertIsNone(p._independence_anchor_frontier)
        self.assertEqual(p._independence_new_view_steps, 0)
        self.assertFalse(p._novelty_suppression_active())

    def test_gate_off_keeps_suppression_active_as_before(self):
        p = make_policy(robot_id=1, coordinator=self.coordinator, novelty_gate=False)
        self.assertTrue(p._novelty_suppression_active())


class NoveltyScoringTests(unittest.TestCase):
    def setUp(self):
        self.coordinator = FrontierCoordinator()
        self.coordinator.register_agent(1)
        self.policy = make_policy(robot_id=1, coordinator=self.coordinator, novelty_gate=True)
        p = self.policy
        p._comm_schedule = "fixed"
        p._comm_novelty_threshold, p._comm_novelty_beta = 0.85, 0.003
        self.x = torch.tensor([[1., 0.]])
        p._peer_feats_index = [self.x]

    def test_peer_overlap_does_not_down_weight_the_map_before_independence(self):
        p = self.policy
        scored = p._attach_peer_scores([[(0.7, self.x)]])
        self.assertEqual(scored[0][0][2], 1.0)
        self.assertAlmostEqual(p._peer_similarity_scores[(0, 0)], 1.0, places=5)

    def test_peer_overlap_down_weights_the_map_once_independence_is_confirmed(self):
        p = self.policy
        p._independence_confirmed = True
        scored = p._attach_peer_scores([[(0.7, self.x)]])
        self.assertLess(scored[0][0][2], 0.05)


if __name__ == "__main__":
    unittest.main()
