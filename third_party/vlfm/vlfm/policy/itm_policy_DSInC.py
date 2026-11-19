# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import os
import math
import logging
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
from torch import Tensor

from vlfm.mapping.frontier_map import FrontierMap
from vlfm.mapping.value_map import ValueMap
from vlfm.policy.base_objectnav_policy_DSInC import BaseObjectNavPolicy
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer
from vlfm.utils.geometry_utils import closest_point_within_threshold
from vlfm.utils.feature_fusion import FusionWindow, per_query_gated_fusion, compute_cosine_similarity
from vlfm.vlm.blip2itm import BLIP2ITMClient
from vlfm.vlm.detections import ObjectDetections
import matplotlib.pyplot as plt
import time

try:
    from habitat_baselines.common.tensor_dict import TensorDict
except Exception:
    pass

PROMPT_SEPARATOR = "|"


class BaseITMPolicy(BaseObjectNavPolicy):
    _target_object_color: Tuple[int, int, int] = (0, 255, 0)
    _selected__frontier_color: Tuple[int, int, int] = (0, 255, 255)
    _frontier_color: Tuple[int, int, int] = (0, 0, 255)
    _circle_marker_thickness: int = 2
    _circle_marker_radius: int = 5
    _last_value: float = float("-inf")
    _last_frontier: np.ndarray = np.zeros(2)

    @staticmethod
    def _vis_reduce_fn(i: np.ndarray) -> np.ndarray:
        return np.max(i, axis=-1)

    def __init__(
        self,
        text_prompt: str,
        use_max_confidence: bool = True,
        sync_explored_areas: bool = False,
        comm_fuse_window: int = 8,
        comm_novelty_threshold: float = 0.85,
        comm_novelty_beta: float = 0.003,
        comm_schedule: str = "legacy",
        comm_fusion_mode: str = "legacy",
        comm_fusion_mu: float = None,
        comm_fusion_beta: float = None,
        comm_redundancy_patience: int = 5,
        comm_embedding_log_dir: str = "",
        comm_frontier_coordination: bool = False,
        comm_frontier_conflict_radius: float = 2.0,
        comm_frontier_cost_weight: float = 0.1,
        comm_frontier_coverage_weight: float = 0.5,
        comm_novelty_gate: bool = False,
        comm_independence_progress_m: float = 1.5,
        comm_independence_views: int = 5,
        comm_descriptor: str = "blip2",
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._itm = BLIP2ITMClient(port=int(os.environ.get("BLIP2ITM_PORT", "12182")))
        if comm_descriptor not in ("blip2", "eigenplaces"):
            raise ValueError(f"Unknown comm_descriptor: {comm_descriptor}")
        # Descriptor used for inter-agent matching/fusion/broadcast. The BLIP-2 text score
        # always drives the value map; only the shared image descriptor is swapped.
        self._comm_descriptor = comm_descriptor
        self._place_encoder = None
        if comm_descriptor == "eigenplaces":
            from vlfm.vlm.eigenplaces import EigenPlacesEncoder
            self._place_encoder = EigenPlacesEncoder()
        self._comm_fuse_window = max(int(comm_fuse_window), 1)
        self._comm_novelty_threshold = float(comm_novelty_threshold)
        self._comm_novelty_beta = max(float(comm_novelty_beta), 1e-12)
        if comm_schedule not in ("legacy", "fixed") or comm_fusion_mode not in (
            "legacy", "cosine", "mean", "latest"
        ):
            raise ValueError("Unknown communication schedule or fusion mode")
        if comm_fusion_mode in ("mean", "latest") and comm_schedule != "fixed":
            raise ValueError("Mean and latest aggregation require the fixed schedule")
        if comm_fusion_mode == "cosine" and (
            comm_fusion_mu is None or comm_fusion_beta is None
            or not math.isfinite(comm_fusion_mu) or not math.isfinite(comm_fusion_beta)
            or comm_fusion_beta <= 0
        ):
            raise ValueError("Cosine fusion requires finite comm_fusion_mu and positive comm_fusion_beta")
        if comm_redundancy_patience < 1:
            raise ValueError("comm_redundancy_patience must be positive")
        if not math.isfinite(comm_frontier_conflict_radius) or comm_frontier_conflict_radius <= 0:
            raise ValueError("comm_frontier_conflict_radius must be positive and finite")
        if not math.isfinite(comm_frontier_cost_weight) or comm_frontier_cost_weight < 0:
            raise ValueError("comm_frontier_cost_weight must be nonnegative and finite")
        if not math.isfinite(comm_frontier_coverage_weight) or comm_frontier_coverage_weight < 0:
            raise ValueError("comm_frontier_coverage_weight must be nonnegative and finite")
        if not math.isfinite(comm_independence_progress_m) or comm_independence_progress_m < 0:
            raise ValueError("comm_independence_progress_m must be nonnegative and finite")
        if comm_independence_views < 0:
            raise ValueError("comm_independence_views must be nonnegative")
        self._frontier_coordination_enabled = bool(comm_frontier_coordination)
        self._frontier_conflict_radius = float(comm_frontier_conflict_radius)
        self._frontier_cost_weight = float(comm_frontier_cost_weight)
        self._frontier_coverage_weight = float(comm_frontier_coverage_weight)
        self._novelty_gate_enabled = bool(comm_novelty_gate)
        self._independence_progress_m = float(comm_independence_progress_m)
        self._independence_view_steps = int(comm_independence_views)
        self._comm_schedule = comm_schedule
        self._comm_fusion_mode = comm_fusion_mode
        self._comm_fusion_mu = comm_fusion_mu
        self._comm_fusion_beta = comm_fusion_beta
        self._comm_redundant_frame_limit = comm_redundancy_patience
        self._comm_embedding_log_dir = comm_embedding_log_dir
        self._comm_log_session = f"{os.getpid()}_{time.time_ns()}"
        self._text_prompt = text_prompt
        self._value_map: ValueMap = ValueMap(
            value_channels=len(text_prompt.split(PROMPT_SEPARATOR)),
            use_max_confidence=use_max_confidence,
            obstacle_map=self._obstacle_map if sync_explored_areas else None,
        )
        self._acyclic_enforcer = AcyclicEnforcer()

    @staticmethod
    def _sigmoid_scalar(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def _reset(self) -> None:
        super()._reset()
        self._value_map.reset()
        self._acyclic_enforcer = AcyclicEnforcer()
        self._last_value = float("-inf")
        self._last_frontier = np.zeros(2)
        self._fuse_state = {}
        self._fusion_windows = {}
        self._comm_observation_step = 0
        self._comm_log_frames = {}
        self._same_start_split_applied = False
        self._same_start_last_selected_frontier = None
        self._same_start_origin = None
        self._last_coordination_log = None
        self._reset_independence_evidence()

    def _reset_independence_evidence(self) -> None:
        self._independence_confirmed = False
        self._independence_anchor_xy = None
        self._independence_anchor_frontier = None
        self._independence_anchor_goal_dist = None
        self._independence_new_view_steps = 0
        self._independence_explored_cells = None
        self._independence_last_log_step = None

    def _ensure_same_start_origin(self, robot_xy: np.ndarray) -> np.ndarray:
        origin = getattr(self, "_same_start_origin", None)
        if origin is None:
            origin = np.asarray(robot_xy, dtype=np.float32).copy()
            self._same_start_origin = origin
        return np.asarray(origin, dtype=np.float32)

    def _select_same_start_split_frontier(
        self,
        sorted_pts: np.ndarray,
        sorted_values: List[float],
        robot_xy: np.ndarray,
    ) -> Union[int, None]:
        if not bool(getattr(self, "_same_start_mode", False)):
            return None
        if not bool(getattr(self, "_same_start_first_split_pending", False)):
            return None
        if int(getattr(self, "_robot_id", 0)) != 2:
            return None

        partner_frontier = getattr(self, "_same_start_partner_frontier", None)
        if partner_frontier is None or len(sorted_pts) < 2:
            return None

        if self._coordination_active():
            logging.info(
                "[frontier-coord] robot=%s step=%s action=supersede_same_start_split "
                "partner_frontier=(%.2f, %.2f)",
                self._robot_id, int(getattr(self, "_num_steps", 0)),
                float(partner_frontier[0]), float(partner_frontier[1]),
            )
            return None

        origin = self._ensure_same_start_origin(robot_xy)
        primary = np.asarray(partner_frontier, dtype=np.float32)[:2]
        primary_vec = primary - origin
        primary_norm = float(np.linalg.norm(primary_vec))
        if primary_norm <= 1e-6:
            return None

        best_idx = None
        best_angle = -1.0
        best_value = float("-inf")
        best_dist = float("-inf")
        for idx, frontier in enumerate(sorted_pts):
            frontier_xy = np.asarray(frontier, dtype=np.float32)[:2]
            if float(np.linalg.norm(frontier_xy - primary)) <= 0.25:
                continue
            frontier_vec = frontier_xy - origin
            frontier_norm = float(np.linalg.norm(frontier_vec))
            if frontier_norm <= 1e-6:
                continue
            cosine = float(
                np.clip(
                    np.dot(primary_vec, frontier_vec) / (primary_norm * frontier_norm),
                    -1.0,
                    1.0,
                )
            )
            angle = float(np.degrees(np.arccos(cosine)))
            if angle <= 0.0:
                continue
            frontier_value = float(sorted_values[idx])
            if (
                angle > best_angle + 1e-6
                or (
                    abs(angle - best_angle) <= 1e-6
                    and (
                        frontier_value > best_value + 1e-9
                        or (
                            abs(frontier_value - best_value) <= 1e-9
                            and frontier_norm > best_dist
                        )
                    )
                )
            ):
                best_idx = idx
                best_angle = angle
                best_value = frontier_value
                best_dist = frontier_norm
        return best_idx

    def _coordination_active(self) -> bool:
        coordinator = getattr(self, "_frontier_coordinator", None)
        return coordinator is not None and bool(
            getattr(self, "_frontier_coordination_enabled", False)
        )

    def _frontier_coverage_gain(self, frontier_xy: np.ndarray) -> float:
        obstacle_map = getattr(self, "_obstacle_map", None)
        explored = getattr(obstacle_map, "explored_area", None)
        navigable = getattr(obstacle_map, "_navigable_map", None)
        if explored is None or navigable is None:
            return 0.0
        point = np.asarray(frontier_xy, dtype=np.float32).reshape(1, -1)[:, :2]
        px = obstacle_map._xy_to_px(point)[0]
        radius = max(int(round(self._frontier_conflict_radius * obstacle_map.pixels_per_meter)), 1)
        height, width = explored.shape[:2]
        row_lo, row_hi = max(int(px[1]) - radius, 0), min(int(px[1]) + radius + 1, height)
        col_lo, col_hi = max(int(px[0]) - radius, 0), min(int(px[0]) + radius + 1, width)
        if row_lo >= row_hi or col_lo >= col_hi:
            return 0.0
        window_navigable = np.asarray(navigable[row_lo:row_hi, col_lo:col_hi], dtype=bool)
        window_explored = np.asarray(explored[row_lo:row_hi, col_lo:col_hi], dtype=bool)
        reachable = int(window_navigable.sum())
        if reachable == 0:
            return 0.0
        unseen = int(np.logical_and(window_navigable, ~window_explored).sum())
        return float(unseen) / float(reachable)

    def _frontier_utility(self, frontier_xy: np.ndarray, value: float, robot_xy: np.ndarray) -> float:
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        travel_cost = float(np.linalg.norm(frontier - np.asarray(robot_xy, dtype=np.float32)[:2]))
        return (
            float(value)
            + self._frontier_coverage_weight * self._frontier_coverage_gain(frontier)
            - self._frontier_cost_weight * travel_cost
        )

    def _peer_overlap_penalty(
        self, frontier_xy: np.ndarray, utility: float, peer_claims: List[Any]
    ) -> Tuple[float, Any]:
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        radius = self._frontier_conflict_radius
        scale = 1.0 + self._frontier_coverage_weight
        worst_penalty = 0.0
        blocking_claim = None
        for claim in peer_claims:
            distance = float(np.linalg.norm(frontier - np.asarray(claim.frontier, dtype=np.float32)[:2]))
            if distance >= radius:
                continue
            if not claim.outranks(utility, int(getattr(self, "_robot_id", 0))):
                continue
            penalty = (1.0 - distance / radius) * scale
            if penalty > worst_penalty:
                worst_penalty = penalty
                blocking_claim = claim
        return worst_penalty, blocking_claim

    def _should_log_coordination(self, key: Tuple, step: int) -> bool:
        last = getattr(self, "_last_coordination_log", None)
        if last is not None and last[0] == key and step - last[1] < 10:
            return False
        self._last_coordination_log = (key, step)
        return True

    def _coordinate_frontier_choice(
        self,
        sorted_pts: np.ndarray,
        sorted_values: List[float],
        robot_xy: np.ndarray,
        preferred_idx: int,
        top_two_values: Tuple,
    ) -> Tuple[int, float]:
        utilities = [
            self._frontier_utility(pt, value, robot_xy)
            for pt, value in zip(sorted_pts, sorted_values)
        ]
        if not self._coordination_active():
            return preferred_idx, utilities[preferred_idx]

        coordinator = self._frontier_coordinator
        step = int(getattr(self, "_num_steps", 0))
        peer_claims = coordinator.peer_claims(int(getattr(self, "_robot_id", 0)), step)
        if not peer_claims:
            return preferred_idx, utilities[preferred_idx]

        penalties = []
        blockers = []
        for idx, pt in enumerate(sorted_pts):
            penalty, blocker = self._peer_overlap_penalty(pt, utilities[idx], peer_claims)
            penalties.append(penalty)
            blockers.append(blocker)

        if penalties[preferred_idx] <= 0.0:
            return preferred_idx, utilities[preferred_idx]

        scores = [utilities[idx] - penalties[idx] for idx in range(len(sorted_pts))]
        candidates = [
            idx
            for idx in range(len(sorted_pts))
            if idx == preferred_idx
            or not self._acyclic_enforcer.check_cyclic(robot_xy, sorted_pts[idx], top_two_values)
        ]
        chosen_idx = max(candidates, key=lambda idx: (scores[idx], -idx))
        if chosen_idx == preferred_idx:
            if not self._should_log_coordination(
                ("hold", preferred_idx, tuple(np.round(sorted_pts[preferred_idx][:2], 2)),
                 getattr(blockers[preferred_idx], "robot_id", None)),
                step,
            ):
                return preferred_idx, utilities[preferred_idx]
            logging.info(
                "[frontier-coord] robot=%s step=%s action=hold frontier=(%.2f, %.2f) "
                "utility=%.4f penalty=%.4f peer=%s peer_utility=%.4f",
                getattr(self, "_robot_id", 0), step,
                float(sorted_pts[preferred_idx][0]), float(sorted_pts[preferred_idx][1]),
                utilities[preferred_idx], penalties[preferred_idx],
                getattr(blockers[preferred_idx], "robot_id", None),
                getattr(blockers[preferred_idx], "utility", float("nan")),
            )
            return preferred_idx, utilities[preferred_idx]

        blocker = blockers[preferred_idx]
        os.environ["DEBUG_INFO"] = (
            os.environ.get("DEBUG_INFO", "") + "Frontier reassigned by coordination. "
        )
        if not self._should_log_coordination(
            ("reassign", tuple(np.round(sorted_pts[preferred_idx][:2], 2)),
             tuple(np.round(sorted_pts[chosen_idx][:2], 2)),
             getattr(blocker, "robot_id", None)),
            step,
        ):
            return chosen_idx, utilities[chosen_idx]
        logging.info(
            "[frontier-coord] robot=%s step=%s action=reassign from=(%.2f, %.2f) to=(%.2f, %.2f) "
            "from_value=%.4f to_value=%.4f from_utility=%.4f to_utility=%.4f penalty=%.4f "
            "peer=%s peer_frontier=(%.2f, %.2f) peer_utility=%.4f",
            getattr(self, "_robot_id", 0), step,
            float(sorted_pts[preferred_idx][0]), float(sorted_pts[preferred_idx][1]),
            float(sorted_pts[chosen_idx][0]), float(sorted_pts[chosen_idx][1]),
            float(sorted_values[preferred_idx]), float(sorted_values[chosen_idx]),
            utilities[preferred_idx], utilities[chosen_idx], penalties[preferred_idx],
            getattr(blocker, "robot_id", None),
            float(np.asarray(blocker.frontier)[0]), float(np.asarray(blocker.frontier)[1]),
            float(blocker.utility),
        )
        return chosen_idx, utilities[chosen_idx]

    def _novelty_suppression_active(self) -> bool:
        if not bool(getattr(self, "_novelty_gate_enabled", False)):
            return True
        return bool(getattr(self, "_independence_confirmed", False))

    def _count_new_view(self) -> None:
        obstacle_map = getattr(self, "_obstacle_map", None)
        explored = getattr(obstacle_map, "explored_area", None)
        if explored is None:
            return
        cells = int(np.asarray(explored, dtype=bool).sum())
        previous = getattr(self, "_independence_explored_cells", None)
        self._independence_explored_cells = cells
        if previous is None or getattr(self, "_independence_anchor_xy", None) is None:
            return
        if cells > previous:
            self._independence_new_view_steps = int(
                getattr(self, "_independence_new_view_steps", 0)
            ) + 1

    def _update_independence_evidence(
        self, assigned_frontier: np.ndarray, robot_xy: np.ndarray
    ) -> None:
        if not bool(getattr(self, "_novelty_gate_enabled", False)):
            return
        if bool(getattr(self, "_independence_confirmed", False)):
            return
        if not self._coordination_active():
            return

        robot_id = int(getattr(self, "_robot_id", 0))
        step = int(getattr(self, "_num_steps", 0))
        peer_claims = self._frontier_coordinator.peer_claims(robot_id, step)
        frontier = np.asarray(assigned_frontier, dtype=np.float32)[:2]
        position = np.asarray(robot_xy, dtype=np.float32)[:2]
        radius = self._frontier_conflict_radius

        separations = [
            float(np.linalg.norm(frontier - np.asarray(claim.frontier, dtype=np.float32)[:2]))
            for claim in peer_claims
        ]
        if not separations or min(separations) <= radius:
            self._independence_anchor_xy = None
            self._independence_anchor_frontier = None
            self._independence_anchor_goal_dist = None
            self._independence_new_view_steps = 0
            return

        anchor_frontier = getattr(self, "_independence_anchor_frontier", None)
        if anchor_frontier is None or float(np.linalg.norm(frontier - anchor_frontier)) > 2.0 * radius:
            self._independence_anchor_frontier = frontier.copy()
            self._independence_anchor_xy = position.copy()
            self._independence_anchor_goal_dist = float(np.linalg.norm(frontier - position))
            self._independence_new_view_steps = 0
            return

        progress = float(self._independence_anchor_goal_dist) - float(
            np.linalg.norm(frontier - position)
        )
        new_views = int(getattr(self, "_independence_new_view_steps", 0))
        if progress >= self._independence_progress_m and new_views >= self._independence_view_steps:
            self._independence_confirmed = True
            logging.info(
                "[novelty-gate] robot=%s step=%s state=active progress_m=%.2f "
                "new_view_steps=%s peer_separation_m=%.2f assignment=(%.2f, %.2f)",
                robot_id, step, progress, new_views, min(separations),
                float(frontier[0]), float(frontier[1]),
            )
            return

        last_log = getattr(self, "_independence_last_log_step", None)
        if last_log is None or step - last_log >= 10:
            self._independence_last_log_step = step
            logging.info(
                "[novelty-gate] robot=%s step=%s state=pending progress_m=%.2f/%.2f "
                "new_view_steps=%s/%s peer_separation_m=%.2f",
                robot_id, step, progress, self._independence_progress_m,
                new_views, self._independence_view_steps, min(separations),
            )

    def _explore(self, observations: Union[Dict[str, Tensor], "TensorDict"]) -> Tensor:
        frontiers = self._observations_cache["frontier_sensor"]
        if np.array_equal(frontiers, np.zeros((1, 2))) or len(frontiers) == 0:
            if self._coordination_active():
                self._frontier_coordinator.release(int(getattr(self, "_robot_id", 0)))
            print("Robot",self._robot_id,": No frontiers found during exploration, stopping.")
            return self._stop_action
        best_frontier, best_value = self._get_best_frontier(observations, frontiers)
        os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
        print(f"Robot{self._robot_id}: Best value: {best_value*100:.2f}%")
        pointnav_action = self._pointnav(best_frontier, stop=False)

        return pointnav_action

    def _get_best_frontier(
        self,
        observations: Union[Dict[str, Tensor], "TensorDict"],
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        sorted_pts, sorted_values = self._sort_frontiers_by_value(observations, frontiers)
        robot_xy = self._observations_cache["robot_xy"]
        self._ensure_same_start_origin(robot_xy)
        best_frontier_idx = None
        top_two_values = tuple(sorted_values[:2])

        os.environ["DEBUG_INFO"] = ""
        split_frontier_idx = self._select_same_start_split_frontier(
            sorted_pts, sorted_values, robot_xy
        )
        if split_frontier_idx is not None:
            best_frontier_idx = split_frontier_idx
            self._same_start_split_applied = True
            self._same_start_first_split_pending = False
            self._same_start_partner_frontier = None
            os.environ["DEBUG_INFO"] += "Same-start split. "
        elif (
            bool(getattr(self, "_same_start_mode", False))
            and bool(getattr(self, "_same_start_first_split_pending", False))
            and int(getattr(self, "_robot_id", 0)) == 2
            and getattr(self, "_same_start_partner_frontier", None) is not None
        ):
            self._same_start_split_applied = False
            self._same_start_first_split_pending = False
            self._same_start_partner_frontier = None

        if best_frontier_idx is None and not np.array_equal(self._last_frontier, np.zeros(2)):
            curr_index = None

            for idx, p in enumerate(sorted_pts):
                if np.array_equal(p, self._last_frontier):
                    curr_index = idx
                    break

            if curr_index is None:
                closest_index = closest_point_within_threshold(sorted_pts, self._last_frontier, threshold=0.5)

                if closest_index != -1:
                    curr_index = closest_index

            if curr_index is not None:
                curr_value = sorted_values[curr_index]
                if curr_value + 0.01 > self._last_value:
                    print("Sticking to last point.")
                    os.environ["DEBUG_INFO"] += "Sticking to last point. "
                    best_frontier_idx = curr_index

        if best_frontier_idx is None:
            for idx, frontier in enumerate(sorted_pts):
                cyclic = self._acyclic_enforcer.check_cyclic(robot_xy, frontier, top_two_values)
                if cyclic:
                    print("Suppressed cyclic frontier.")
                    continue
                best_frontier_idx = idx
                break

        if best_frontier_idx is None:
            print("Robot ",self._robot_id,": All frontiers are cyclic. Just choosing the closest one.")
            os.environ["DEBUG_INFO"] += "All frontiers are cyclic. "
            best_frontier_idx = max(
                range(len(frontiers)),
                key=lambda i: np.linalg.norm(frontiers[i] - robot_xy),
            )

        if split_frontier_idx is None:
            best_frontier_idx, chosen_utility = self._coordinate_frontier_choice(
                sorted_pts, sorted_values, robot_xy, best_frontier_idx, top_two_values
            )
        else:
            chosen_utility = self._frontier_utility(
                sorted_pts[best_frontier_idx], sorted_values[best_frontier_idx], robot_xy
            )

        best_frontier = sorted_pts[best_frontier_idx]
        best_value = sorted_values[best_frontier_idx]
        if self._coordination_active():
            self._frontier_coordinator.claim(
                int(getattr(self, "_robot_id", 0)),
                best_frontier,
                chosen_utility,
                int(getattr(self, "_num_steps", 0)),
            )
            self._update_independence_evidence(best_frontier, robot_xy)
        self._acyclic_enforcer.add_state_action(robot_xy, best_frontier, top_two_values)
        self._last_value = best_value
        self._last_frontier = best_frontier
        self._same_start_last_selected_frontier = np.asarray(best_frontier, dtype=np.float32).copy()
        os.environ["DEBUG_INFO"] += f" Best value: {best_value*100:.2f}%"

        return best_frontier, best_value

    def _get_policy_info(self, detections: ObjectDetections) -> Dict[str, Any]:
        policy_info = super()._get_policy_info(detections)

        if not self._visualize:
            return policy_info

        markers = []

        frontiers = self._observations_cache["frontier_sensor"]
        for frontier in frontiers:
            marker_kwargs = {
                "radius": self._circle_marker_radius,
                "thickness": self._circle_marker_thickness,
                "color": self._frontier_color,
            }
            markers.append((frontier[:2], marker_kwargs))

        if not np.array_equal(self._last_goal, np.zeros(2)):
            if any(np.array_equal(self._last_goal, frontier) for frontier in frontiers):
                color = self._selected__frontier_color
            else:
                color = self._target_object_color
            marker_kwargs = {
                "radius": self._circle_marker_radius,
                "thickness": self._circle_marker_thickness,
                "color": color,
            }
            markers.append((self._last_goal, marker_kwargs))
        policy_info["value_map"] = cv2.cvtColor(
            self._value_map.visualize(markers, reduce_fn=self._vis_reduce_fn),
            cv2.COLOR_BGR2RGB,
        )

        plt.figure(figsize=(16, 8))
        plt.subplot(1, 4, 1)
        plt.title("Annotated RGB")
        plt.imshow(policy_info["annotated_rgb"])
        plt.axis('off')

        plt.subplot(1, 4, 2)
        plt.title("Annotated Depth")
        plt.imshow(policy_info["annotated_depth"])
        plt.axis('off')

        obstacle_map_rgb = policy_info["obstacle_map"]
        height, width, _ = obstacle_map_rgb.shape
        cropped_map = obstacle_map_rgb[
            height // 2 - height // 5: height // 2 + height // 5,
            width // 2 - width // 5: width // 2 + width // 5
        ]

        plt.subplot(1, 4, 3)
        plt.title("Obstacle Map")
        plt.imshow(cropped_map)
        plt.axis('off')

        value_map = policy_info["value_map"]
        height, width, _ = value_map.shape
        cropped_value_map = value_map[
            height // 2 - height // 5: height // 2 + height // 5,
            width // 2 - width // 5: width // 2 + width // 5
        ]
        plt.subplot(1, 4, 4)
        plt.title("Value Map")
        plt.imshow(cropped_value_map)
        plt.axis('off')

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        target_name = self._target_object.split(PROMPT_SEPARATOR)[0] if self._target_object else "unknown"
        episode_num = os.environ.get("VLFM_EPISODE_NUM", "na")
        episode_dir = os.path.join("tmp_viz", f"episode_{episode_num}")
        os.makedirs(episode_dir, exist_ok=True)
        step_num = policy_info.get("step", "na")
        mode = policy_info.get("mode", "na")
        action = policy_info.get("action", "na")
        target_found = policy_info.get("target_detected", "na")
        blocked = policy_info.get("blocked_by_obstacle", "na")
        plt.suptitle(
            (
                f"Episode: {episode_num} | Robot: {self._robot_id} | Target: {target_name}\n"
                f"Step: {step_num} | Mode: {mode} | Action: {action} | "
                f"Target Found: {target_found} | Blocked: {blocked}"
            ),
            fontsize=12,
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.savefig(os.path.join(episode_dir, f"R{self._robot_id}_{step_num}_{timestamp}.png"))
        plt.close()

        return policy_info

    def _fuse_image_features(self, batch_results):
        for view_idx, results in enumerate(batch_results):
            for prompt_idx, result in enumerate(results):
                key = (view_idx, prompt_idx)
                if key not in self._fusion_windows:
                    self._fusion_windows[key] = FusionWindow(
                        self._comm_fuse_window, self._comm_redundant_frame_limit,
                        self._comm_novelty_threshold, self._comm_fusion_mode,
                        self._comm_fusion_mu, self._comm_fusion_beta,
                    )
                self._fusion_windows[key].accumulate(result[1])

    def _broadcast_fused_features(self, batch_results):
        for view_idx, results in enumerate(batch_results):
            for prompt_idx, _result in enumerate(results):
                key = (view_idx, prompt_idx)
                window = self._fusion_windows[key]
                closes_window = window.count >= window.size
                outgoing = window.finish_step(
                    self._peer_similarity_scores[key], bool(self._peer_feats_index),
                    self._sharing_enabled(),
                )
                if outgoing is not None:
                    peer_match = max(
                        (compute_cosine_similarity(outgoing, peer)
                         for peer in self._peer_feats_index),
                        default=-1.0,
                    )
                    if (
                        self._comm_fusion_mode != "latest"
                        and peer_match >= self._comm_novelty_threshold
                    ):
                        logging.info(
                            "[comm-echo-blocked] robot=%s view=%s prompt=%s similarity=%.6f",
                            self._robot_id, view_idx, prompt_idx, peer_match,
                        )
                        outgoing = None
                    else:
                        self._comm_manager.push(self._robot_id, outgoing)
                if closes_window and self._comm_embedding_log_dir:
                    logging.info(
                        "[comm-window] robot=%s view=%s prompt=%s observation_step=%s redundant_frames=%s sent=%s",
                        self._robot_id, view_idx, prompt_idx, self._comm_observation_step,
                        window.redundant_frames, outgoing is not None,
                    )

    def _log_embedding_windows(self, batch_results):
        self._comm_observation_step += 1
        if not self._comm_embedding_log_dir:
            return
        from pathlib import Path

        episode = os.environ.get("VLFM_EPISODE_NUM", "unknown")
        folder = Path(self._comm_embedding_log_dir) / self._comm_log_session / f"robot_{self._robot_id}" / f"episode_{episode}"
        folder.mkdir(parents=True, exist_ok=True)
        for view_idx, results in enumerate(batch_results):
            for prompt_idx, result in enumerate(results):
                key = (view_idx, prompt_idx)
                frames = self._comm_log_frames.setdefault(key, [])
                frames.append(result[1].detach().float().cpu())
                if len(frames) == self._comm_fuse_window:
                    torch.save({
                        "embeddings": torch.stack(frames), "robot": self._robot_id,
                        "episode": episode, "view": view_idx, "prompt": prompt_idx,
                        "end_step": self._comm_observation_step,
                        "schedule": self._comm_schedule, "fusion_mode": self._comm_fusion_mode,
                    }, folder / f"view_{view_idx}_prompt_{prompt_idx}_step_{self._comm_observation_step}.pt")
                    frames.clear()

    def _legacy_fuse_image_features(self, batch_results):
        if not hasattr(self, '_fuse_state'):
            self._fuse_state = {}

        for view_idx, infer_out in enumerate(batch_results):
            view_state = self._fuse_state.setdefault(view_idx, {})
            for prompt_idx, result in enumerate(infer_out):
                if len(result) == 3:
                    _cosine, feat, novelty = result
                else:
                    _cosine, feat = result
                    novelty = 1.0
                state = view_state.setdefault(prompt_idx, {'fused': None, 'count': 0})
                redundant_frames = int(state.get('redundant_frames', 0))
                if float(novelty) < self._comm_novelty_threshold:
                    redundant_frames += 1
                    state['redundant_frames'] = redundant_frames
                    if redundant_frames >= self._comm_redundant_frame_limit:
                        continue
                else:
                    state['redundant_frames'] = 0

                if state['fused'] is None:
                    state['fused'] = (
                        torch.nn.functional.normalize(feat.float(), dim=-1, eps=1e-8)
                        if self._comm_fusion_mode == "cosine" else feat
                    )
                else:
                    state['fused'] = per_query_gated_fusion(
                        state['fused'], feat, mode=self._comm_fusion_mode,
                        mu=self._comm_fusion_mu, beta_g=self._comm_fusion_beta,
                    )

                state['count'] += 1

                if state['count'] >= self._comm_fuse_window:
                    if self._sharing_enabled():
                        self._comm_manager.push(self._robot_id, state['fused'])
                    state['fused'] = None
                    state['count'] = 0

    def _attach_peer_scores(self, batch_results):
        peer_feats = getattr(self, "_peer_feats_index", [])
        suppression_active = self._novelty_suppression_active()
        self._peer_similarity_scores = {}
        new_batch = []
        for view_idx, view_results in enumerate(batch_results):
            new_view = []
            for prompt_idx, (local_cos, feat) in enumerate(view_results):
                max_score = -1.0 if peer_feats and self._comm_schedule == "fixed" else 0.0
                for peer_feat in peer_feats:
                    score = compute_cosine_similarity(feat, peer_feat)
                    if score > max_score:
                        max_score = score
                self._peer_similarity_scores[(view_idx, prompt_idx)] = max_score
                novelty_activation = self._sigmoid_scalar(
                    (max_score - self._comm_novelty_threshold)
                    / self._comm_novelty_beta
                )
                novelty_score = float(
                    np.clip(1.0 - max_score * novelty_activation, 0.0, 1.0)
                )
                if not suppression_active:
                    novelty_score = 1.0
                if (novelty_score < 0.2):
                    print("Robot",self._robot_id,": Match found, Area was explored by a peer, novelty score:", novelty_score)
                new_view.append((local_cos, feat, novelty_score))
            new_batch.append(new_view)
        return new_batch

    def _update_value_map(self) -> None:
        all_rgb = [i[0] for i in self._observations_cache["value_map_rgbd"]]
        batch_results = [
            [
                self._itm.infer(
                    rgb,
                    p.replace("target_object", self._target_object.replace("|", "/")),
                )
                for p in self._text_prompt.split(PROMPT_SEPARATOR)
            ]
            for rgb in all_rgb
        ]
        if self._place_encoder is not None:
            # Same per-frame cadence as BLIP-2: one EigenPlaces descriptor per view per step
            # replaces the BLIP-2 image feature in the comm path (fusion window, peer
            # matching/novelty, echo blocking, broadcast, embedding logs).
            batch_results = [
                [(score, place_desc) for score, _blip_feat in view_results]
                for view_results, place_desc in zip(
                    batch_results, (self._place_encoder(rgb) for rgb in all_rgb)
                )
            ]

        self._count_new_view()
        self._log_embedding_windows(batch_results)
        if self._comm_schedule == "fixed":
            self._fuse_image_features(batch_results)
        self.retrieve_peer_features()
        batch_results = self._attach_peer_scores(batch_results)
        if self._comm_schedule == "fixed":
            self._broadcast_fused_features(batch_results)
        else:
            self._legacy_fuse_image_features(batch_results)

        
        for infer_out, (rgb, depth, tf, min_depth, max_depth, fov) in zip(
            batch_results, self._observations_cache["value_map_rgbd"]
        ):
            cosine, feats, novelty = zip(*[(c, f, n) for c, f, n in infer_out])
            updated_cosine = np.array(cosine) * np.array(novelty)
            self._value_map.update_map(np.array(updated_cosine), depth, tf, min_depth, max_depth, fov)

        self._value_map.update_agent_traj(
            self._observations_cache["robot_xy"],
            self._observations_cache["robot_heading"],
        )

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        raise NotImplementedError


class ITMPolicy(BaseITMPolicy):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frontier_map: FrontierMap = FrontierMap()

    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        self._pre_step(observations, masks)
        if self._visualize:
            self._update_value_map()
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _reset(self) -> None:
        super()._reset()
        self._frontier_map.reset()

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        rgb = self._observations_cache["object_map_rgbd"][0][0]
        text = self._text_prompt.replace("target_object", self._target_object)
        self._frontier_map.update(frontiers, rgb, text)  # type: ignore
        return self._frontier_map.sort_waypoints()


class ITMPolicyV2(BaseITMPolicy):
    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Any:
        self._pre_step(observations, masks)
        self._update_value_map()
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        sorted_frontiers, sorted_values = self._value_map.sort_waypoints(frontiers, 0.5)
        return sorted_frontiers, sorted_values


class ITMPolicyV3(ITMPolicyV2):
    def __init__(self, exploration_thresh: float, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._exploration_thresh = exploration_thresh

        def visualize_value_map(arr: np.ndarray) -> np.ndarray:
            first_channel = arr[:, :, 0]
            max_values = np.max(arr, axis=2)
            mask = first_channel > exploration_thresh
            result = np.where(mask, first_channel, max_values)

            return result

        self._vis_reduce_fn = visualize_value_map  # type: ignore

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        sorted_frontiers, sorted_values = self._value_map.sort_waypoints(frontiers, 0.5, reduce_fn=self._reduce_values)

        return sorted_frontiers, sorted_values

    def _reduce_values(self, values: List[Tuple[float, float]]) -> List[float]:
        target_values = [v[0] for v in values]
        max_target_value = max(target_values)

        if max_target_value < self._exploration_thresh:
            explore_values = [v[1] for v in values]
            return explore_values
        else:
            return [v[0] for v in values]
