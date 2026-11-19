
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class FrontierClaim:

    robot_id: int
    frontier: np.ndarray
    utility: float
    step: int

    def outranks(self, utility: float, robot_id: int) -> bool:
        if self.utility > utility + 1e-9:
            return True
        if self.utility < utility - 1e-9:
            return False
        return self.robot_id < robot_id


class FrontierCoordinator:

    def __init__(self, conflict_radius: float = 2.0, claim_ttl_steps: int = 5):
        if not np.isfinite(conflict_radius) or conflict_radius <= 0:
            raise ValueError("conflict_radius must be positive and finite")
        if claim_ttl_steps < 1:
            raise ValueError("claim_ttl_steps must be positive")
        self.conflict_radius = float(conflict_radius)
        self.claim_ttl_steps = int(claim_ttl_steps)
        self._claims: Dict[int, FrontierClaim] = {}
        self._registered: List[int] = []

    def register_agent(self, robot_id: int) -> None:
        if robot_id in self._registered:
            raise ValueError(f"agent {robot_id} already registered")
        self._registered.append(int(robot_id))

    def claim(self, robot_id: int, frontier: np.ndarray, utility: float, step: int) -> FrontierClaim:
        claim = FrontierClaim(
            robot_id=int(robot_id),
            frontier=np.asarray(frontier, dtype=np.float32)[:2].copy(),
            utility=float(utility),
            step=int(step),
        )
        self._claims[int(robot_id)] = claim
        return claim

    def release(self, robot_id: int) -> None:
        self._claims.pop(int(robot_id), None)

    def peer_claims(self, robot_id: int, step: int) -> List[FrontierClaim]:
        return [
            claim
            for peer_id, claim in sorted(self._claims.items())
            if peer_id != int(robot_id) and int(step) - claim.step < self.claim_ttl_steps
        ]

    def reset(self) -> None:
        self._claims = {}


class NoOpFrontierCoordinator:

    conflict_radius = 0.0
    claim_ttl_steps = 1

    def register_agent(self, robot_id: int) -> None:
        pass

    def claim(self, robot_id: int, frontier: np.ndarray, utility: float, step: int):
        return None

    def release(self, robot_id: int) -> None:
        pass

    def peer_claims(self, robot_id: int, step: int) -> List[FrontierClaim]:
        return []

    def reset(self) -> None:
        pass
