"""
vrp_env.py — Gym-like environment for the Capacitated Vehicle Routing Problem.

The environment tracks vehicle state as it visits customers and returns to
the depot.  It is used by step-by-step agents (e.g. GreedyAgent) and for
evaluation of DL agent solutions.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from environment.scenario import VRPScenario


class VRPEnv:
    """
    Capacitated VRP environment.

    Nodes:  0 = depot, 1..n_customers = customers.
    Action: integer in [0, n_customers] — the next node to visit.
    """

    def __init__(self, scenario: VRPScenario, use_road_distances: bool = False):
        self.scenario = scenario
        self.use_road = use_road_distances and scenario.road_distance_matrix is not None
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> Dict:
        """Reset environment. Vehicle starts at depot with full capacity."""
        self.current = 0
        self.visited = set()
        self.remaining_capacity = self.scenario.vehicle_capacity
        self.total_distance = 0.0
        self.route: List[int] = [0]
        self._done = False
        return self._state()

    # ------------------------------------------------------------------
    def step(self, action: int) -> Tuple[Dict, float, bool, Dict]:
        """
        Take one step: move to *action* node.

        Returns (state, reward, done, info).
        """
        if self._done:
            raise RuntimeError("Episode is done — call reset()")

        # Distance
        dist = self._dist(self.current, action)
        self.total_distance += dist

        # Update capacity / visited
        if action == 0:
            self.remaining_capacity = self.scenario.vehicle_capacity
        else:
            self.remaining_capacity -= self.scenario.demands[action]
            self.visited.add(action)

        self.current = action
        self.route.append(action)

        # Check completion
        if len(self.visited) == self.scenario.n_customers:
            # Return to depot
            dist_back = self._dist(self.current, 0)
            self.total_distance += dist_back
            self.route.append(0)
            self._done = True

        reward = -dist  # minimise distance
        info = {"total_distance": self.total_distance, "route": list(self.route)}
        return self._state(), reward, self._done, info

    # ------------------------------------------------------------------
    def get_valid_actions(self) -> List[int]:
        """Return list of valid next-node indices."""
        valid = []
        for i in range(self.scenario.n_nodes):
            if i == 0:
                # Depot: valid unless already at depot with no visited customers
                if self.current != 0 or len(self.visited) > 0:
                    valid.append(0)
            elif i not in self.visited:
                if self.scenario.demands[i] <= self.remaining_capacity + 1e-6:
                    valid.append(i)
        # If no customers reachable, must go to depot
        if not valid:
            valid = [0]
        return valid

    @property
    def done(self) -> bool:
        return self._done

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _dist(self, i: int, j: int) -> float:
        if self.use_road:
            return self.scenario.road_distance(i, j)
        return self.scenario.euclidean_distance(i, j)

    def _state(self) -> Dict:
        return {
            "current": self.current,
            "visited": frozenset(self.visited),
            "remaining_capacity": self.remaining_capacity,
            "coordinates": self.scenario.coordinates,
            "demands": self.scenario.demands,
            "done": self._done,
        }
