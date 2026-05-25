"""
multi_vrp_env.py — Multi-vehicle shared VRP environment.

Extends the single-vehicle VRPEnv concept to a fleet of N vehicles.
Key properties:
  - Globally shared visited set: no two vehicles serve the same customer.
  - Each vehicle has its own state (position, capacity, route, distance).
  - step(vehicle_id, action) moves one vehicle at a time.
  - get_valid_actions(vehicle_id) respects global assignment & per-vehicle capacity.
  - Supports time windows (VRPTW) if scenario.time_windows is set.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Set

from environment.scenario import VRPScenario


# ─────────────────────────────────────────────────────────────────────────────
# Per-vehicle state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VehicleState:
    vehicle_id: int
    current: int = 0                          # current node index (0 = depot)
    remaining_capacity: float = 0.0
    route: List[int] = field(default_factory=list)
    total_distance: float = 0.0
    current_time_s: float = 0.0              # clock (seconds from start)
    late_penalties: int = 0                  # number of late arrivals
    done: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Multi-vehicle environment
# ─────────────────────────────────────────────────────────────────────────────

class MultiVRPEnv:
    """
    Multi-vehicle Capacitated VRP environment.

    Vehicles share a global pool of customers; once any vehicle serves a
    customer it is removed from the pool.

    Parameters
    ----------
    scenario : VRPScenario
    n_vehicles : int
        Number of vehicles in the fleet.
    use_road_distances : bool
        If True and road_distance_matrix is available, use real road distances.
    service_speed_mps : float
        Speed used to advance the clock when time windows are active (m/s).
    """

    def __init__(
        self,
        scenario: VRPScenario,
        n_vehicles: int = 3,
        use_road_distances: bool = True,
        service_speed_mps: float = 8.33,     # ≈ 30 km/h
    ):
        self.scenario = scenario
        self.n_vehicles = n_vehicles
        self.use_road = use_road_distances and scenario.road_distance_matrix is not None
        self.has_tw = scenario.time_windows is not None
        self.speed = service_speed_mps
        self.reset()

    # ─────────────────────────────────────────────────────────────────────────
    def reset(self):
        """Reset all vehicles; return initial shared state dict."""
        cap = self.scenario.vehicle_capacity
        day_start = (
            self.scenario.time_windows[0, 0]
            if self.has_tw else 0.0
        )
        self.vehicles: List[VehicleState] = [
            VehicleState(
                vehicle_id=i,
                current=0,
                remaining_capacity=cap,
                route=[0],
                total_distance=0.0,
                current_time_s=day_start,
                late_penalties=0,
                done=False,
            )
            for i in range(self.n_vehicles)
        ]
        self.globally_visited: Set[int] = set()   # customer indices served
        return self._state()

    # ─────────────────────────────────────────────────────────────────────────
    def step(self, vehicle_id: int, action: int):
        """
        Move vehicle *vehicle_id* to node *action*.

        Returns (state, reward, all_done, info).
        """
        v = self.vehicles[vehicle_id]
        if v.done:
            return self._state(), 0.0, self.all_done, {}

        dist = self._dist(v.current, action)
        v.total_distance += dist

        # Advance clock
        if self.speed > 0:
            v.current_time_s += dist / self.speed

        # Update capacity / visited
        if action == 0:
            # Return to depot — refuel
            v.remaining_capacity = self.scenario.vehicle_capacity
        else:
            v.remaining_capacity -= self.scenario.demands[action]
            self.globally_visited.add(action)

            # Time-window penalty
            if self.has_tw:
                tw_open  = self.scenario.time_windows[action, 0]
                tw_close = self.scenario.time_windows[action, 1]
                if v.current_time_s < tw_open:
                    # Wait until window opens
                    v.current_time_s = tw_open
                elif v.current_time_s > tw_close:
                    v.late_penalties += 1

        v.current = action
        v.route.append(action)

        # Mark vehicle done if all customers are globally served AND it's at depot
        if self._all_customers_served() and v.current != 0:
            # Force return to depot
            back = self._dist(v.current, 0)
            v.total_distance += back
            if self.speed > 0:
                v.current_time_s += back / self.speed
            v.route.append(0)
            v.done = True
        elif self._all_customers_served() and v.current == 0:
            v.done = True

        reward = -dist
        info = {
            "vehicle_id": vehicle_id,
            "total_distance": v.total_distance,
            "late_penalties": v.late_penalties,
            "route": list(v.route),
        }
        return self._state(), reward, self.all_done, info

    # ─────────────────────────────────────────────────────────────────────────
    def get_valid_actions(self, vehicle_id: int) -> List[int]:
        """
        Return feasible next-node indices for vehicle *vehicle_id*.

        A customer is feasible if:
          - Not yet globally visited
          - Fits within the vehicle's remaining capacity

        Time windows are treated as SOFT constraints (late arrivals incur
        a penalty counted in `late_penalties` but are always allowed).
        This prevents deadlock when all windows are technically missed.
        """
        v = self.vehicles[vehicle_id]
        if v.done:
            return [0]

        valid = []
        for i in range(1, self.scenario.n_nodes):
            if i in self.globally_visited:
                continue
            if self.scenario.demands[i] > v.remaining_capacity + 1e-6:
                continue
            valid.append(i)

        # Depot is always valid (if not already sitting idle at it)
        can_depot = v.current != 0 or len(valid) == 0
        if can_depot:
            valid.append(0)

        if not valid:
            valid = [0]
        return valid

    # ─────────────────────────────────────────────────────────────────────────
    def finish_vehicle(self, vehicle_id: int):
        """Force a vehicle back to depot (used after all customers assigned)."""
        v = self.vehicles[vehicle_id]
        if v.done or v.current == 0:
            v.done = True
            return
        dist = self._dist(v.current, 0)
        v.total_distance += dist
        if self.speed > 0:
            v.current_time_s += dist / self.speed
        v.route.append(0)
        v.done = True

    # ─────────────────────────────────────────────────────────────────────────
    @property
    def all_done(self) -> bool:
        return self._all_customers_served() and all(v.done for v in self.vehicles)

    def _all_customers_served(self) -> bool:
        return len(self.globally_visited) == self.scenario.n_customers

    def fleet_total_distance(self) -> float:
        return sum(v.total_distance for v in self.vehicles)

    def fleet_late_penalties(self) -> int:
        return sum(v.late_penalties for v in self.vehicles)

    def summary(self) -> Dict:
        return {
            "n_vehicles": self.n_vehicles,
            "fleet_distance_km": self.fleet_total_distance() / 1000.0,
            "late_deliveries": self.fleet_late_penalties(),
            "customers_served": len(self.globally_visited),
            "vehicle_routes": [list(v.route) for v in self.vehicles],
            "vehicle_distances_km": [v.total_distance / 1000.0 for v in self.vehicles],
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _dist(self, i: int, j: int) -> float:
        if self.use_road:
            return self.scenario.road_distance(i, j)
        return self.scenario.euclidean_distance(i, j)

    def _state(self) -> Dict:
        return {
            "vehicles": self.vehicles,
            "globally_visited": frozenset(self.globally_visited),
            "all_done": self.all_done,
        }
