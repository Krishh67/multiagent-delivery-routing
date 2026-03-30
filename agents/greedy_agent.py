"""
greedy_agent.py — Nearest-neighbour greedy heuristic for CVRP.

Always picks the closest unvisited feasible customer.
Returns to depot when no feasible customer exists.
"""

import numpy as np
from agents.base_agent import BaseAgent
from environment.vrp_env import VRPEnv


class GreedyAgent(BaseAgent):
    """Nearest-neighbour greedy agent (baseline)."""

    def __init__(self, use_road_distances: bool = False):
        self.use_road = use_road_distances

    def solve(self, env: VRPEnv) -> dict:
        return self._rollout(env, self._pick_nearest)

    def _pick_nearest(self, state, valid_actions):
        coords = state["coordinates"]
        current = state["current"]

        best_action = valid_actions[0]
        best_dist = float("inf")

        for a in valid_actions:
            if a == 0:
                continue  # prefer customers; depot is fallback
            d = np.linalg.norm(coords[current] - coords[a])
            if d < best_dist:
                best_dist = d
                best_action = a

        # If only depot is valid, return depot
        return best_action
