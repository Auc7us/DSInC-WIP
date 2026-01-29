import os
import sys
import time
import math
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import types

# Import action classes to register them - must happen before habitat is imported
# Add multi-robot-setting to path and import the nav module
multi_robot_path = os.path.join(os.path.dirname(__file__), 'multi-robot-setting')
sys.path.insert(0, multi_robot_path)
# Import the module to trigger the @registry.register_task_action decorators
import importlib
importlib.import_module('habitat.tasks.nav.nav')

repo_root = Path(__file__).resolve().parents[2]
vlfm_root = repo_root / "vlfm"
for path_entry in (repo_root, vlfm_root):
    entry_str = str(path_entry)
    if entry_str not in sys.path:
        sys.path.insert(0, entry_str)

try:
    import depth_camera_filtering  # type: ignore
except ImportError:  # pragma: no cover - runtime fallback
    fallback_module = types.ModuleType("depth_camera_filtering")

    def _fallback_filter_depth(depth, blur_type=None):
        arr = np.asarray(depth)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr.astype(np.float32, copy=False)

    fallback_module.filter_depth = _fallback_filter_depth  # type: ignore[attr-defined]
    sys.modules["depth_camera_filtering"] = fallback_module
    warnings.warn(
        "depth_camera_filtering package not found; using identity fallback. "
        "Install the upstream module for proper depth denoising.",
        RuntimeWarning,
    )

try:
    import frontier_exploration.base_explorer  # type: ignore
except ImportError:  # pragma: no cover - runtime fallback
    frontier_pkg = types.ModuleType("frontier_exploration")
    base_explorer_mod = types.ModuleType("frontier_exploration.base_explorer")
    frontier_detection_mod = types.ModuleType("frontier_exploration.frontier_detection")
    utils_pkg = types.ModuleType("frontier_exploration.utils")
    fog_of_war_mod = types.ModuleType("frontier_exploration.utils.fog_of_war")

    class _FallbackBaseExplorer:
        cls_uuid: str = "frontier_explorer"

    def _fallback_detect_frontier_waypoints(*args, **kwargs):
        return np.zeros((0, 2), dtype=np.int32)

    def _fallback_reveal_fog_of_war(top_down_map, *args, **kwargs):
        return np.zeros_like(top_down_map, dtype=np.uint8)

    base_explorer_mod.BaseExplorer = _FallbackBaseExplorer  # type: ignore[attr-defined]
    frontier_detection_mod.detect_frontier_waypoints = _fallback_detect_frontier_waypoints  # type: ignore[attr-defined]
    fog_of_war_mod.reveal_fog_of_war = _fallback_reveal_fog_of_war  # type: ignore[attr-defined]
    utils_pkg.fog_of_war = fog_of_war_mod  # type: ignore[attr-defined]
    frontier_pkg.base_explorer = base_explorer_mod  # type: ignore[attr-defined]
    frontier_pkg.frontier_detection = frontier_detection_mod  # type: ignore[attr-defined]
    frontier_pkg.utils = utils_pkg  # type: ignore[attr-defined]
    sys.modules["frontier_exploration"] = frontier_pkg
    sys.modules["frontier_exploration.base_explorer"] = base_explorer_mod
    sys.modules["frontier_exploration.frontier_detection"] = frontier_detection_mod
    sys.modules["frontier_exploration.utils"] = utils_pkg
    sys.modules["frontier_exploration.utils.fog_of_war"] = fog_of_war_mod
    warnings.warn(
        "frontier_exploration package not found; using minimal BaseExplorer stub. "
        "Install the upstream module for frontier-based exploration features.",
        RuntimeWarning,
    )

try:
    import open3d  # type: ignore  # noqa: F401
except ImportError:  # pragma: no cover - runtime fallback
    open3d_pkg = types.ModuleType("open3d")
    geometry_mod = types.ModuleType("open3d.geometry")
    utility_mod = types.ModuleType("open3d.utility")

    class _StubPointCloud:
        def __init__(self):
            self.points = None

        def cluster_dbscan(self, eps, min_points):
            if self.points is None:
                return np.array([], dtype=int)
            return np.zeros(len(self.points), dtype=int)

    def _vector3d_vector(arr):
        return np.asarray(arr, dtype=float)

    geometry_mod.PointCloud = _StubPointCloud  # type: ignore[attr-defined]
    utility_mod.Vector3dVector = _vector3d_vector  # type: ignore[attr-defined]
    open3d_pkg.geometry = geometry_mod  # type: ignore[attr-defined]
    open3d_pkg.utility = utility_mod  # type: ignore[attr-defined]
    sys.modules["open3d"] = open3d_pkg
    sys.modules["open3d.geometry"] = geometry_mod
    sys.modules["open3d.utility"] = utility_mod
    warnings.warn(
        "open3d package not found; using stub implementation. "
        "Install Open3D for point-cloud clustering support.",
        RuntimeWarning,
    )

import habitat
import habitat_sim
from habitat.sims.habitat_simulator.actions import (
    HabitatSimActions,
    HabitatSimV1ActionSpaceConfiguration,
)
import quaternion
from habitat_sim.utils.common import quat_from_angle_axis, quat_from_two_vectors
from habitat_sim.geo import FRONT


from envs.habitat.multi_agent_env_vlm import Multi_Agent_Env
from arguments import get_args

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager
from vlfm.policy.chrono_policy_DSInC import (
    ChronoITMPolicyV2,
    TorchActionIDs,
)
from constants import hm3d_category, category_to_id, object_category

from PIL import Image

from utils.debug_data import (
    log_spawn_states,
    save_rgb_first_frame_per_episode,
)
from utils.spawn_additional_agent import (
    randomize_agent_after_reset,
    get_scene_and_episode,
)

@habitat.registry.register_action_space_configuration
class PreciseTurn(HabitatSimV1ActionSpaceConfiguration):
    def get(self):
        config = super().get()
        config[HabitatSimActions.TURN_LEFT_S] = habitat_sim.ActionSpec(
            "turn_left", habitat_sim.ActuationSpec(amount=self.config.TURN_ANGLE_S)
        )
        config[HabitatSimActions.TURN_RIGHT_S] = habitat_sim.ActionSpec(
            "turn_right", habitat_sim.ActuationSpec(amount=self.config.TURN_ANGLE_S)
        )
        return config


GOAL_NAME_PRIORITY = [
    hm3d_category,
    category_to_id,
    object_category,
]


class HabitatDSInCPolicy(ChronoITMPolicyV2):
    def __init__(
        self,
        *args: Any,
        angle_threshold_deg: float = 15.0,
        stop_distance: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._angle_threshold = math.radians(angle_threshold_deg)
        self._stop_distance = stop_distance

    @staticmethod
    def _wrap_to_pi(angle: float) -> float:
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def _discrete_pointnav(self, goal: np.ndarray, allow_stop: bool) -> torch.Tensor:
        robot_xy = np.asarray(self._observations_cache["robot_xy"], dtype=np.float32)
        heading = float(self._observations_cache["robot_heading"])
        goal_xy = np.asarray(goal, dtype=np.float32)
        delta = goal_xy - robot_xy
        distance = float(np.linalg.norm(delta))
        if allow_stop and distance <= self._stop_distance:
            self._called_stop = True
            return TorchActionIDs.STOP
        if distance <= 1e-3:
            return TorchActionIDs.STOP
        desired_heading = math.atan2(delta[1], delta[0])
        heading_err = self._wrap_to_pi(desired_heading - heading)
        if heading_err > self._angle_threshold:
            return TorchActionIDs.TURN_LEFT
        if heading_err < -self._angle_threshold:
            return TorchActionIDs.TURN_RIGHT
        return TorchActionIDs.MOVE_FORWARD

    def _pointnav(self, goal: np.ndarray, stop: bool = False) -> torch.Tensor:
        return self._discrete_pointnav(goal, stop)

    def _pointnav_navigate(self, goal: np.ndarray, stop: bool = False) -> torch.Tensor:
        return self._discrete_pointnav(goal, stop)


def goal_index_to_name(goal_idx: int) -> str:
    for names in GOAL_NAME_PRIORITY:
        if 0 <= goal_idx < len(names):
            return names[goal_idx]
    return str(goal_idx)


def resolve_goal_name(env: Any, agent_idx: int, goal_idx: int) -> str:
    base_env = getattr(env, "_env", env)
    candidate = None
    if hasattr(base_env, "current_episodes"):
        episodes = getattr(base_env, "current_episodes")
        if isinstance(episodes, (list, tuple)) and len(episodes) > 0:
            candidate = episodes[min(agent_idx, len(episodes) - 1)]
    if candidate is None and hasattr(base_env, "current_episode"):
        candidate = getattr(base_env, "current_episode")
    if candidate is not None:
        category = getattr(candidate, "object_category", None)
        if isinstance(category, (list, tuple)) and len(category) > 0:
            category = category[min(agent_idx, len(category) - 1)]
        if isinstance(category, str):
            return category
    return goal_index_to_name(goal_idx)


def ensure_agent_obs_list(obs: Any) -> List[Dict[str, Any]]:
    if isinstance(obs, dict):
        agent_keys = [k for k in obs.keys() if isinstance(k, str) and k.startswith("agent_")]
        if agent_keys:
            return [obs[k] for k in sorted(agent_keys)]
        return [obs]
    if isinstance(obs, (list, tuple)):
        return list(obs)
    return [obs]


def prepare_policy_obs(
    raw_obs: Dict[str, Any],
    args,
    env: Any,
    agent_idx: int,
) -> Dict[str, Any]:
    rgb = raw_obs.get("rgb")
    if rgb is None:
        raise KeyError("RGB sensor missing from observation.")
    rgb_np = np.asarray(rgb)
    if rgb_np.dtype != np.uint8:
        rgb_np = np.clip(rgb_np, 0, 255).astype(np.uint8)

    depth = raw_obs.get("depth")
    if depth is None:
        raise KeyError("Depth sensor missing from observation.")
    depth_np = np.asarray(depth, dtype=np.float32)
    if depth_np.ndim == 3 and depth_np.shape[-1] == 1:
        depth_np = depth_np[..., 0]
    depth_np = np.nan_to_num(depth_np, nan=args.max_depth, posinf=args.max_depth)
    denom = max(args.max_depth - args.min_depth, 1e-6)
    depth_norm = (depth_np - args.min_depth) / denom
    depth_norm = np.clip(depth_norm, 0.0, 1.0)
    if np.isnan(depth_norm).any():
        depth_norm = np.nan_to_num(depth_norm, nan=1.0)
    if np.all(depth_norm == 0):
        depth_norm = np.zeros_like(depth_norm, dtype=np.float32)

    gps = raw_obs.get("gps")
    if gps is None:
        raise KeyError("GPS sensor missing from observation.")
    gps_np = np.asarray(gps, dtype=np.float32).reshape(-1)
    # Habitat GPS is usually 3D (x, y, z) or 2D (x, z) depending on config
    # If 3D, Y is height (up). We want X and Z for top-down navigation.
    if gps_np.size == 3:
        gps_xy = np.array([gps_np[0], gps_np[2]], dtype=np.float32)
    else:
        # If 2D, assume it's already planar coordinates
        if gps_np.size < 2:
            gps_np = np.pad(gps_np, (0, 2 - gps_np.size), mode="constant")
        gps_xy = gps_np[:2]

    compass = raw_obs.get("compass")
    compass_val = float(np.asarray(compass).reshape(-1)[0]) if compass is not None else 0.0

    objectgoal = raw_obs.get("objectgoal")
    if objectgoal is None:
        raise KeyError("objectgoal sensor missing from observation.")
    goal_idx = int(np.asarray(objectgoal).reshape(-1)[0])
    goal_name = resolve_goal_name(env, agent_idx, goal_idx)

    obs_dict: Dict[str, Any] = {
        "rgb": torch.from_numpy(np.ascontiguousarray(rgb_np)),
        "depth": torch.from_numpy(np.ascontiguousarray(depth_norm.astype(np.float32))),
        "gps": torch.tensor(gps_xy, dtype=torch.float32),
        "compass": torch.tensor(compass_val, dtype=torch.float32),
        "objectgoal": goal_name,
    }
    return obs_dict


def main():
    args = get_args()

    # ------------------------------------------------------------------
    # Config / Env setup 
    # ------------------------------------------------------------------
    HabitatSimActions.extend_action_space("TURN_LEFT_S")
    HabitatSimActions.extend_action_space("TURN_RIGHT_S")

    config_env = habitat.get_config(
        config_paths=["envs/habitat/configs/" + args.task_config]
    )
    config_env.defrost()

    agent_sensors = ["RGB_SENSOR", "DEPTH_SENSOR", "SEMANTIC_SENSOR"]
    config_env.SIMULATOR.AGENT_0.SENSORS = agent_sensors
    config_env.SIMULATOR.SEMANTIC_SENSOR.WIDTH = args.env_frame_width
    config_env.SIMULATOR.SEMANTIC_SENSOR.HEIGHT = args.env_frame_height
    config_env.SIMULATOR.SEMANTIC_SENSOR.HFOV = args.hfov
    config_env.SIMULATOR.SEMANTIC_SENSOR.POSITION = [0, args.camera_height, 0]

    # Add precise turn actions & bind action-space config
    config_env.TASK.POSSIBLE_ACTIONS = (
        config_env.TASK.POSSIBLE_ACTIONS + ["TURN_LEFT_S", "TURN_RIGHT_S"]
    )
    config_env.TASK.ACTIONS.TURN_LEFT_S = habitat.config.Config()
    config_env.TASK.ACTIONS.TURN_LEFT_S.TYPE = "TurnLeftAction_S"
    config_env.TASK.ACTIONS.TURN_RIGHT_S = habitat.config.Config()
    config_env.TASK.ACTIONS.TURN_RIGHT_S.TYPE = "TurnRightAction_S"
    config_env.SIMULATOR.ACTION_SPACE_CONFIG = "PreciseTurn"

    config_env.freeze()

    # Instantiate multi-agent env
    env = Multi_Agent_Env(config_env=config_env)

    num_episodes = env.number_of_episodes
    assert num_episodes > 0, "No episodes found in the dataset/split."
    num_agents = config_env.SIMULATOR.NUM_AGENTS

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_dir = f"{args.dump_location}/logs/{args.exp_name}/"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_dir, "output.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    print(f"[multi-eval] episodes={num_episodes}, agents={num_agents}")
    logging.info(f"episodes={num_episodes}, agents={num_agents}")

    # ------------------------------------------------------------------
    # Action helpers: map names -> enum ids (for your policy convenience)
    # ------------------------------------------------------------------
    A = HabitatSimActions
    # Typical discrete set; add/remove as your policy needs
    ACTION_SET = {
        "STOP": int(A.STOP),
        "FORWARD": int(A.MOVE_FORWARD),
        "LEFT": int(A.TURN_LEFT),
        "RIGHT": int(A.TURN_RIGHT),
        "LEFT_S": int(A.TURN_LEFT_S),
        "RIGHT_S": int(A.TURN_RIGHT_S),
    }
    stop_action = ACTION_SET["STOP"]
    torch_to_habitat = {
        int(TorchActionIDs.STOP.item()): stop_action,
        int(TorchActionIDs.MOVE_FORWARD.item()): ACTION_SET["FORWARD"],
        int(TorchActionIDs.TURN_LEFT.item()): ACTION_SET["LEFT"],
        int(TorchActionIDs.TURN_RIGHT.item()): ACTION_SET["RIGHT"],
    }

    # Instantiate DSInC policies (one per agent) with shared feature exchange
    comms_manager = FusedFeatureExchangeManager()
    policy_weights_path = Path(__file__).resolve().parents[2] / "vlfm" / "data" / "pointnav_weights.pth"
    policies: List[HabitatDSInCPolicy] = []
    for agent_idx in range(num_agents):
        policies.append(
            HabitatDSInCPolicy(
                camera_height=args.camera_height,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                camera_fov=args.hfov,
                image_width=args.env_frame_width,
                text_prompt="Seems like there is a target_object ahead.",
                use_max_confidence=False,
                pointnav_policy_path=str(policy_weights_path),
                depth_image_shape=(args.env_frame_height, args.env_frame_width),
                pointnav_stop_radius=0.5,
                object_map_erosion_size=5,
                obstacle_map_area_threshold=1.5,
                min_obstacle_height=0.3,
                max_obstacle_height=0.5,
                hole_area_thresh=100000,
                use_vqa=False,
                vqa_prompt="Is this ",
                coco_threshold=0.65,
                non_coco_threshold=0.3,
                agent_radius=0.15,
                robot_id=agent_idx + 1,
                comms_manager=comms_manager,
                angle_threshold_deg=15.0,
                stop_distance=0.5,
            )
        )

    # ------------------------------------------------------------------
    # Minimal eval loop (plug your policy where indicated)
    # ------------------------------------------------------------------
    t0 = time.time()
    steps_total = 0

    first_frames_root = f"{args.dump_location}/first_frames/{args.exp_name}"
    os.makedirs(first_frames_root, exist_ok=True)

    for ep in range(num_episodes):
        obs = env.reset()
        scene_id, episode_id = get_scene_and_episode(env)
        obs_list = ensure_agent_obs_list(obs)

        # derive a per-episode seed from your global seed (for reproducible variety)
        global_seed = int(config_env.SEED)
        per_ep_seed = (global_seed ^ (hash(episode_id) & 0xFFFFFFFF)) & 0xFFFFFFFF

        if num_agents > 1:
            randomize_agent_after_reset(
                env,
                agent_index=1,
                anchor_agent_index=0,
                min_geodesic=7.0,
                same_floor_eps=0.35,
                max_tries=15,
                episode_seed=per_ep_seed,  # comment this out if you DON'T want per-episode reseeding
            )

        hidden_states: List[Any] = [None] * num_agents
        prev_actions: List[Any] = [None] * num_agents
        masks: List[torch.Tensor] = [torch.zeros((1, 1), dtype=torch.float32) for _ in range(num_agents)]

        # Example: if you want per-episode policy state, init it here
        # my_policy_state = [None for _ in range(num_agents)]
        save_rgb_first_frame_per_episode(env, obs, first_frames_root)
        log_spawn_states(env, logging)
        while not env.episode_over:
            # ---- Build one action per agent ----
            actions: List[int] = []
            # Ensure we have observations for all agents to avoid crossing logic
            if len(obs_list) < num_agents:
                print(f"WARNING: Expected {num_agents} obs but got {len(obs_list)}. Duplicating last obs.")
                while len(obs_list) < num_agents:
                    obs_list.append(obs_list[-1])

            for agent_idx in range(num_agents):
                agent_obs = obs_list[agent_idx]
                policy_input = prepare_policy_obs(agent_obs, args, env, agent_idx)
                action_tensor, hidden_states[agent_idx] = policies[agent_idx].act(
                    policy_input,
                    hidden_states[agent_idx],
                    prev_actions[agent_idx],
                    masks[agent_idx],
                )
                # Handle Waypoint (Teleport) vs Discrete
                sim_action = stop_action
                action_value = 0
                
                if action_tensor.ndim > 1 and action_tensor.shape[-1] == 2:
                    # Waypoint logic: Teleport agent in Habitat
                    # The policy outputs a target in the "GPS frame" (relative to start).
                    # We must compute the delta and apply it to the absolute world position.
                    target_xy = action_tensor[0].detach().cpu().numpy()
                    current_gps = policy_input["gps"].detach().cpu().numpy()
                    
                    delta = target_xy - current_gps
                    
                    # Attempt to access simulator
                    sim = getattr(env, "sim", None)
                    if sim is None and hasattr(env, "_env"):
                        sim = getattr(env._env, "sim", None)
                    
                    if sim:
                        agent = sim.agents[agent_idx]
                        state = agent.get_state()
                        current_pos = state.position # [x, y, z] (Habitat usually Y-up)
                        
                        # Calculate new position by applying delta to World X/Z
                        # Assuming GPS X -> World X, GPS Y -> World Z (standard Habitat)
                        new_pos = np.array(current_pos)
                        new_pos[0] += delta[0]
                        new_pos[2] += delta[1]
                        
                        # Update rotation to face target (optional but good for visuals)
                        # Note: We use the delta vector for rotation
                        if np.linalg.norm(delta) > 1e-5:
                            target_vec = np.array([delta[0], 0, delta[1]])
                            target_vec = target_vec / np.linalg.norm(target_vec)
                            # Habitat forward is FRONT (-Z).
                            new_rot = quat_from_two_vectors(FRONT, target_vec)
                            state.rotation = new_rot

                        state.position = new_pos
                        agent.set_state(state)
                        
                    sim_action = stop_action
                    action_value = 0 # Dummy ID for prev_actions
                else:
                    action_value = int(torch.as_tensor(action_tensor).view(-1)[0].item())
                    sim_action = torch_to_habitat.get(action_value, stop_action)
                actions.append(sim_action)
                prev_actions[agent_idx] = torch.tensor([[action_value]], dtype=torch.long)
                masks[agent_idx] = torch.ones_like(masks[agent_idx])
            # Step the env for all agents at once
            obs = env.step(actions)
            obs_list = ensure_agent_obs_list(obs)
            steps_total += 1

        # ---- Per-episode logging (customize for your metrics) ----
        msg = f"[episode {ep+1}/{num_episodes}] steps_total={steps_total}"
        print(msg)
        logging.info(msg)

    # Done
    dt = time.time() - t0
    print(f"[multi-eval] Done in {dt:.1f}s, FPS ~ {steps_total/max(dt,1e-6):.2f}")


if __name__ == "__main__":
    main()
