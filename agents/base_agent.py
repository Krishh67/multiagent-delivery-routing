"""
base_agent.py — Abstract base class for delivery routing agents.
"""

from abc import ABC, abstractmethod
from typing import List
from environment.vrp_env import VRPEnv


class BaseAgent(ABC):
    """Base agent interface for solving CVRP."""

    @abstractmethod
    def solve(self, env: VRPEnv) -> dict:
        """
        Solve a VRP instance using the given environment.

        Returns
        -------
        dict with keys:
            route : list[int]    — sequence of node visits
            total_distance : float
        """
        ...

    def _rollout(self, env: VRPEnv, action_fn) -> dict:
        """Utility: run an episode using action_fn to pick actions."""
        state = env.reset()
        while not env.done:
            valid = env.get_valid_actions()
            action = action_fn(state, valid)
            state, _, done, info = env.step(action)
        return info
