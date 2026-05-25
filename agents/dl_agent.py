"""
dl_agent.py — Deep-learning agent that wraps the AttentionModel.

Provides a `solve()` interface compatible with VRPEnv so it can be
compared directly with GreedyAgent.
"""

import numpy as np
import torch

from agents.base_agent import BaseAgent
from agents.attention_model import AttentionModel
from environment.vrp_env import VRPEnv


class DLAgent(BaseAgent):
    """Agent powered by a trained AttentionModel."""

    def __init__(self, model: AttentionModel, device: str = "cpu"):
        self.model = model
        self.device = device

    def solve(self, env: VRPEnv) -> dict:
        """
        Solve a VRP instance by running the attention model greedily.

        Converts the scenario into tensors, runs the model, then replays
        the solution through the env to get real distances.
        """
        sc = env.scenario

        # Build tensors (single instance batch)
        coords = torch.tensor(sc.coordinates, dtype=torch.float32, device=self.device).unsqueeze(0)
        demands = torch.tensor(sc.demands, dtype=torch.float32, device=self.device).unsqueeze(0)
        demands = demands / sc.vehicle_capacity  # normalise

        self.model.eval()
        with torch.no_grad():
            actions, _, model_cost = self.model(coords, demands, greedy=True)

        tour = actions.squeeze(0).cpu().tolist()

        # Replay through environment to get real (possibly road) distances
        env.reset()
        for a in tour:
            if env.done:
                break
            valid = env.get_valid_actions()
            if a in valid:
                env.step(a)
            else:
                # Fallback: if model action is invalid, pick nearest valid
                env.step(valid[0])

        # If not all customers visited, finish greedily
        while not env.done:
            valid = env.get_valid_actions()
            env.step(valid[0])

        return {
            "route": list(env.route),
            "total_distance": env.total_distance,
            "model_cost": model_cost.item(),
        }

    @classmethod
    def load(cls, path: str, device: str = "cpu", **model_kwargs) -> "DLAgent":
        """Load a trained model from disk."""
        model = AttentionModel(**model_kwargs)
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        return cls(model, device)
