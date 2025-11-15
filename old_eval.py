import os
import sys
import time
import logging
import numpy as np

multi_robot_path = os.path.join(os.path.dirname(__file__), "multi-robot-setting")
if multi_robot_path not in sys.path:
    sys.path.insert(0, multi_robot_path)
import habitat.tasks.nav.nav  # noqa: F401  # ensure custom actions are registered

import habitat
import habitat_sim
from habitat.sims.habitat_simulator.actions import (
    HabitatSimActions,
    HabitatSimV1ActionSpaceConfiguration,
)

from envs.habitat.multi_agent_env_vlm import Multi_Agent_Env
from arguments import get_args

from pathlib import Path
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
    allowed_actions = [ACTION_SET["FORWARD"], ACTION_SET["LEFT"], ACTION_SET["RIGHT"]]
    stop_action = ACTION_SET["STOP"]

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

        # derive a per-episode seed from your global seed (for reproducible variety)
        global_seed = int(config_env.SEED)
        per_ep_seed = (global_seed ^ (hash(episode_id) & 0xFFFFFFFF)) & 0xFFFFFFFF

        randomize_agent_after_reset(
            env,
            agent_index=1,
            anchor_agent_index=0,
            min_geodesic=7.0,
            same_floor_eps=0.35,
            max_tries=15,
            episode_seed=per_ep_seed,  # comment this out if you DON'T want per-episode reseeding
        )

        # Example: if you want per-episode policy state, init it here
        # my_policy_state = [None for _ in range(num_agents)]
        save_rgb_first_frame_per_episode(env, obs, first_frames_root)
        log_spawn_states(env, logging)
        while not env.episode_over:
            # ---- Build one action per agent ----
            actions = [None] * num_agents
            for i in range(num_agents):
                # === Plug YOUR policy here ===
                # obs[i] is a dict with keys from your sensors, e.g.: 'rgb', 'depth', 'semantic'
                # action must be an int matching the HabitatSimActions id
                #
                # Example placeholder: random walk with tiny stop chance
                if np.random.rand() < 0.01:
                    actions[i] = stop_action
                else:
                    actions[i] = int(np.random.choice(allowed_actions))

                # If your policy needs action dicts instead of ids, adjust to:
                # actions[i] = {"action": ACTION_SET["FORWARD"]}  # etc.

            # Step the env for all agents at once
            obs = env.step(actions)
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
