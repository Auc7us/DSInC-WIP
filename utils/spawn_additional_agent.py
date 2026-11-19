from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import habitat_sim


def get_sim(env):
    base = getattr(env, "_env", env)
    sim = getattr(base, "sim", None) or getattr(base, "_sim", None)
    if sim is None:
        raise RuntimeError("Simulator handle not found on env")
    return sim


def get_scene_and_episode(env) -> Tuple[str, str]:
    base = getattr(env, "_env", env)
    ep = getattr(base, "current_episode", None) or getattr(base, "episode", None)
    if ep is None:
        return "unknown_scene", "unknown_ep"
    return getattr(ep, "scene_id", "unknown_scene"), str(getattr(ep, "episode_id", "unknown_ep"))


def maybe_reseed_sim(sim, seed: Optional[int]) -> None:
    if seed is None:
        return
    if hasattr(sim, "seed"):
        try:
            sim.seed(int(seed))
        except Exception:
            pf = getattr(sim, "pathfinder", None)
            if pf is not None and hasattr(pf, "seed"):
                pf.seed(int(seed))

def _as_wxyz_vec1d(rot) -> np.ndarray:
    import numpy as np
    try:
        import quaternion as np_quat
        if isinstance(rot, np_quat.quaternion):
            wxyz = np.array([rot.w, rot.x, rot.y, rot.z], dtype=np.float64)
            wxyz /= max(np.linalg.norm(wxyz), 1e-12)
            return wxyz.astype(np.float32)
    except Exception:
        pass
    if all(hasattr(rot, a) for a in ("w", "x", "y", "z")):
        wxyz = np.array([float(rot.w), float(rot.x), float(rot.y), float(rot.z)], dtype=np.float64)
        wxyz /= max(np.linalg.norm(wxyz), 1e-12)
        return wxyz.astype(np.float32)
    arr = np.asarray(rot, dtype=np.float64).reshape(-1)
    if arr.size == 4:
        arr /= max(np.linalg.norm(arr), 1e-12)
        return arr.astype(np.float32)
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def randomize_agent_after_reset(
    env,
    agent_index: int = 1,
    anchor_agent_index: int = 0,
    same_floor_eps: float = 0.35,
    max_tries: int = 100,
    episode_seed: Optional[int] = None,
    max_separation: float = 2.0,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    import numpy as np
    import habitat_sim
    import logging

    sim = get_sim(env)
    pf = sim.pathfinder
    maybe_reseed_sim(sim, episode_seed)

    num_agents = len(getattr(sim, "agents", [])) or getattr(env, "num_agents", 0)
    if agent_index >= num_agents:
        logging.error(f"Agent index {agent_index} >= num_agents={num_agents}")
        return None, None

    s_anchor = sim.get_agent_state(anchor_agent_index)
    y_anchor = float(s_anchor.position[1])

    spath = habitat_sim.ShortestPath()
    spath.requested_start = np.array(s_anchor.position, dtype=np.float32)

    setattr(
        env,
        "_last_spawn_randomization",
        {
            "used_tier": None,
            "used_relaxed_best": False,
            "same_location": False,
            "geodesic": None,
            "euclidean": None,
        },
    )

    result = _spawn_within_separation(
        env=env,
        sim=sim,
        pf=pf,
        spath=spath,
        agent_index=agent_index,
        anchor_position=np.asarray(s_anchor.position, dtype=np.float32),
        y_anchor=y_anchor,
        max_separation=float(max_separation),
        same_floor_eps=same_floor_eps,
        max_tries=max(int(max_tries), 1),
    )
    _set_seeded_heading(sim, agent_index, episode_seed)
    return result


def _set_seeded_heading(sim, agent_index: int, seed: Optional[int]) -> None:
    """Draw the spawned agent's yaw from the spawn seed.

    Without this the heading is whatever habitat-sim drew at env.reset(), which
    depends on earlier episodes in the shard rather than on the episode itself.
    """
    if seed is None:
        return
    from habitat_sim.utils.common import quat_from_angle_axis

    yaw = float(np.random.default_rng(int(seed)).uniform(0.0, 2.0 * np.pi))
    state = sim.get_agent_state(agent_index)
    state.rotation = quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
    sim.get_agent(agent_index).set_state(state, True)
    logging.info(f"[spawn-heading] agent{agent_index} yaw={np.degrees(yaw):.1f}deg seed={int(seed)}")


def _spawn_within_separation(
    *,
    env,
    sim,
    pf,
    spath,
    agent_index: int,
    anchor_position: np.ndarray,
    y_anchor: float,
    max_separation: float,
    same_floor_eps: float,
    max_tries: int,
) -> Tuple[Optional[np.ndarray], Optional[float]]:

    def sample_near():
        if hasattr(pf, "get_random_navigable_point_near"):
            try:
                p = pf.get_random_navigable_point_near(
                    circle_center=anchor_position, radius=max_separation, max_tries=100
                )
                p = np.asarray(p, dtype=np.float32)
                if p.shape == (3,) and np.all(np.isfinite(p)):
                    return p
            except Exception:
                pass
        if hasattr(pf, "get_random_navigable_point"):
            return np.asarray(pf.get_random_navigable_point(), dtype=np.float32)
        return np.asarray(sim.sample_navigable_point(), dtype=np.float32)

    best_p: Optional[np.ndarray] = None
    best_d = float("inf")
    best_euc = float("inf")

    for _ in range(max_tries):
        p = sample_near()
        if abs(float(p[1]) - y_anchor) > same_floor_eps:
            continue
        if hasattr(pf, "is_navigable") and not pf.is_navigable(p):
            continue
        spath.requested_end = p
        if not pf.find_path(spath):
            continue
        d = float(spath.geodesic_distance)
        euclid = float(np.linalg.norm(p - anchor_position))
        if d < best_d:
            best_p, best_d, best_euc = p, d, euclid
        if d <= max_separation:
            break

    if best_p is None:
        state = sim.get_agent_state(agent_index)
        state.position = anchor_position.copy()
        sim.get_agent(agent_index).set_state(state, True)
        setattr(
            env,
            "_last_spawn_randomization",
            {
                "used_tier": ("max_separation", max_separation),
                "used_relaxed_best": True,
                "same_location": True,
                "geodesic": 0.0,
                "euclidean": 0.0,
            },
        )
        logging.warning(
            f"No reachable spawn within {max_separation:.2f}m for agent{agent_index}; "
            "falling back to anchor start."
        )
        print(f"[spawn-same-location] agent{agent_index} -> pos={anchor_position.tolist()}")
        return anchor_position.copy(), 0.0

    within_cap = best_d <= max_separation
    state = sim.get_agent_state(agent_index)
    state.position = best_p
    sim.get_agent(agent_index).set_state(state, True)
    setattr(
        env,
        "_last_spawn_randomization",
        {
            "used_tier": ("max_separation", max_separation),
            "used_relaxed_best": not within_cap,
            "same_location": best_euc <= 0.25,
            "geodesic": best_d,
            "euclidean": best_euc,
        },
    )
    label = "spawn-capped" if within_cap else "spawn-capped-relaxed"
    message = (
        f"agent{agent_index} -> pos={best_p.tolist()}  geodesic={best_d:.2f}m  "
        f"euclid={best_euc:.2f}m  cap={max_separation:.2f}m"
    )
    if within_cap:
        logging.info(f"[{label}] {message}")
    else:
        logging.warning(f"[{label}] closest reachable spawn exceeds the cap: {message}")
    print(f"[{label}] {message}")
    return best_p, best_d
