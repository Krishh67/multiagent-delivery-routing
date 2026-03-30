"""
multi_agent_solver.py — Fleet coordination for Phase 4.

Two solvers are provided:

GreedyFleetSolver
    Round-robin: vehicles take turns picking the nearest unvisited customer.
    Fast, simple, good baseline for fleet comparison.

DLFleetSolver
    Uses the trained AttentionModel to generate an optimised single-vehicle
    tour, then splits it greedily across N vehicles respecting capacity.
    Reuses the Phase 3 model without any retraining.
"""

import numpy as np
import torch
from typing import List, Dict

from environment.multi_vrp_env import MultiVRPEnv
from environment.scenario import VRPScenario
from agents.attention_model import AttentionModel


# ─────────────────────────────────────────────────────────────────────────────
# Greedy Fleet Solver
# ─────────────────────────────────────────────────────────────────────────────

class GreedyFleetSolver:
    """
    Round-robin nearest-neighbour fleet solver.

    On each "tick", the vehicle with the least accumulated distance
    takes a step toward its nearest unvisited feasible customer.
    Vehicles return to the depot to reload when they cannot serve
    any remaining customer.
    """

    def solve(self, env: MultiVRPEnv) -> Dict:
        env.reset()
        sc = env.scenario

        while not env.all_done:
            # Pick the vehicle that has travelled least (load balancing)
            active = [v for v in env.vehicles if not v.done]
            if not active:
                break
            v = min(active, key=lambda x: x.total_distance)
            vid = v.vehicle_id
            valid = env.get_valid_actions(vid)

            # Pick nearest customer; fall back to depot
            customers = [a for a in valid if a != 0]
            if customers:
                action = min(
                    customers,
                    key=lambda a: env._dist(v.current, a),
                )
            else:
                action = 0  # return to depot

            env.step(vid, action)

        # Force any non-done vehicles back to depot
        for v in env.vehicles:
            if not v.done:
                env.finish_vehicle(v.vehicle_id)

        return env.summary()


# ─────────────────────────────────────────────────────────────────────────────
# DL Fleet Solver
# ─────────────────────────────────────────────────────────────────────────────

class DLFleetSolver:
    """
    Fleet solver powered by the trained Phase-3 AttentionModel.

    Strategy (split-tour):
      1. Run the DL model greedily to produce an optimal-ish single-vehicle
         tour visiting all customers.
      2. Partition the tour across N vehicles: assign customers in DL tour
         order, opening a new vehicle trip whenever capacity would be exceeded.
      3. Replay each vehicle's assignment through MultiVRPEnv to get real
         road distances.

    This lets us reuse the Phase 3 model without retraining for multi-vehicle.
    """

    def __init__(self, model: AttentionModel, device: str = "cpu"):
        self.model = model
        self.device = device

    def solve(self, env: MultiVRPEnv) -> Dict:
        env.reset()
        sc = env.scenario

        # ── Step 1: DL single-vehicle tour ──────────────────────────────────
        coords  = torch.tensor(sc.coordinates, dtype=torch.float32,
                               device=self.device).unsqueeze(0)
        demands = torch.tensor(sc.demands, dtype=torch.float32,
                               device=self.device).unsqueeze(0)
        demands_norm = demands / sc.vehicle_capacity

        self.model.eval()
        with torch.no_grad():
            actions, _, _ = self.model(coords, demands_norm, greedy=True)

        dl_tour: List[int] = actions.squeeze(0).cpu().tolist()
        # Keep only unique customer indices from the DL output (no depot repeats)
        customer_order = []
        seen: set = set()
        for a in dl_tour:
            if a != 0 and a not in seen and a < sc.n_nodes:
                customer_order.append(a)
                seen.add(a)
        # Append any customers the model missed (safety net)
        all_customers = set(range(1, sc.n_nodes))
        for c in sorted(all_customers - seen):
            customer_order.append(c)

        # ── Step 2: Split tour across vehicles ──────────────────────────────
        n_vehicles = env.n_vehicles
        # Assign customers to vehicles in DL order, respecting capacity
        vehicle_assignments: List[List[int]] = [[] for _ in range(n_vehicles)]
        remaining_cap = [sc.vehicle_capacity] * n_vehicles
        v_idx = 0

        for c in customer_order:
            demand = sc.demands[c]
            # Try to fit in current vehicle; if not, move to next
            placed = False
            for offset in range(n_vehicles):
                vi = (v_idx + offset) % n_vehicles
                if remaining_cap[vi] >= demand - 1e-6:
                    vehicle_assignments[vi].append(c)
                    remaining_cap[vi] -= demand
                    v_idx = vi
                    placed = True
                    break
            if not placed:
                # Overflow: reset all capacities (all vehicles reload) and retry
                remaining_cap = [sc.vehicle_capacity] * n_vehicles
                vehicle_assignments[v_idx % n_vehicles].append(c)
                remaining_cap[v_idx % n_vehicles] -= demand

        # ── Step 3: Replay through MultiVRPEnv ──────────────────────────────
        env.reset()
        for vid, customers in enumerate(vehicle_assignments):
            for c in customers:
                if c not in env.globally_visited and c < sc.n_nodes:
                    valid = env.get_valid_actions(vid)
                    if c in valid:
                        env.step(vid, c)
                    else:
                        # Reload (return to depot) then visit
                        env.step(vid, 0)
                        env.step(vid, c)

        # Force all vehicles home
        for vid in range(env.n_vehicles):
            env.finish_vehicle(vid)

        return env.summary()

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DLFleetSolver":
        """Load a trained AttentionModel from disk."""
        model = AttentionModel(d_model=128, n_heads=8, n_encoder_layers=3)
        model.load_state_dict(
            torch.load(path, map_location=device, weights_only=True)
        )
        model.to(device)
        return cls(model, device)
