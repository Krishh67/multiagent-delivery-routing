"""
dynamic_events.py — Real-time dynamic events for the Phase 4 simulation.

Supports:
  1. New customer arrivals mid-delivery (Online VRP)
  2. Road congestion events (edge weight multiplier on the graph)
  3. Road closures (block specific edges)

Usage
-----
    manager = DynamicEventManager(scenario, G)
    # During simulation:
    new_id = manager.add_customer(G, lat, lon, demand)
    manager.apply_congestion(1.8)     # 80% slower
    manager.clear_congestion()
"""

import numpy as np
from typing import Optional, List, Tuple
from environment.scenario import VRPScenario


class DynamicEventManager:
    """
    Manages runtime mutations to a VRP scenario and road graph.

    Parameters
    ----------
    scenario : VRPScenario
        The base scenario (will be mutated in-place).
    G : networkx.MultiDiGraph, optional
        Road graph; required for congestion events.
    service_speed_mps : float
        Used for time-window estimation on new customers.
    """

    def __init__(
        self,
        scenario: VRPScenario,
        G=None,
        service_speed_mps: float = 8.33,
    ):
        self.scenario = scenario
        self.G = G
        self.speed = service_speed_mps
        self._congestion_factor: float = 1.0
        self._closed_edges: List[Tuple] = []
        self._event_log: List[str] = []

    # ─────────────────────────────────────────────────────────────────────────
    # New customer arrival
    # ─────────────────────────────────────────────────────────────────────────

    def add_customer(
        self,
        G,
        lat: float,
        lon: float,
        demand: float,
        label: Optional[str] = None,
        time_window: Optional[Tuple[float, float]] = None,
    ) -> int:
        """
        Add a new customer to the scenario dynamically.

        Snaps the GPS point to the nearest road node, computes road distances
        to all existing nodes, and extends the scenario arrays.

        Returns
        -------
        new_idx : int
            Scenario-node index of the new customer.
        """
        import osmnx as ox
        import networkx as nx

        sc = self.scenario

        # Snap to road
        new_osm = ox.distance.nearest_nodes(G, X=lon, Y=lat)

        # Normalise coordinates to [0,1] using existing bounds
        node_data = list(G.nodes(data=True))
        lats = [d["y"] for _, d in node_data]
        lons = [d["x"] for _, d in node_data]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        norm_lat = (G.nodes[new_osm]["y"] - min_lat) / (max_lat - min_lat)
        norm_lon = (G.nodes[new_osm]["x"] - min_lon) / (max_lon - min_lon)
        new_coord = np.array([[norm_lat, norm_lon]], dtype=np.float32)

        # New scenario index
        new_idx = sc.n_nodes    # appending

        # Extend coordinates
        sc.coordinates = np.vstack([sc.coordinates, new_coord])

        # Extend demands
        sc.demands = np.append(sc.demands, float(demand))

        # Extend road distance matrix from (old_n × old_n) to (new_n × new_n)
        if sc.road_distance_matrix is not None:
            old_n = sc.road_distance_matrix.shape[0]   # size BEFORE appending new node

            # Distances from existing nodes → new node, and new node → existing nodes
            dist_existing_to_new = np.full(old_n, np.inf)
            dist_new_to_existing = np.full(old_n, np.inf)

            for i in range(old_n):
                osm_i = sc.osm_node_ids[i] if sc.osm_node_ids else None
                if osm_i is None:
                    continue
                try:
                    dist_existing_to_new[i] = nx.shortest_path_length(
                        G, osm_i, new_osm, weight="length"
                    )
                    dist_new_to_existing[i] = nx.shortest_path_length(
                        G, new_osm, osm_i, weight="length"
                    )
                except nx.NetworkXNoPath:
                    pass

            # Append new column (existing → new) to old matrix
            new_col = dist_existing_to_new.reshape(-1, 1)
            extended = np.hstack([sc.road_distance_matrix, new_col])

            # Append new row (new → existing, then 0.0 on diagonal)
            new_row = np.append(dist_new_to_existing, 0.0).reshape(1, -1)
            sc.road_distance_matrix = np.vstack([extended, new_row])


        # Extend OSM IDs and labels
        if sc.osm_node_ids is not None:
            sc.osm_node_ids.append(new_osm)
        if sc.node_labels is not None:
            sc.node_labels.append(label or f"C{new_idx}")

        # Extend time windows if present
        if sc.time_windows is not None and time_window is not None:
            sc.time_windows = np.vstack([
                sc.time_windows, np.array(time_window).reshape(1, 2)
            ])
        elif sc.time_windows is not None:
            # Auto: open window = now + travel time from depot, close = open + 1h
            travel = sc.road_distance(0, new_idx) / self.speed if sc.road_distance_matrix is not None else 3600.0
            day_open = sc.time_windows[0, 0]
            win_open = day_open + travel
            win_close = win_open + 3600.0
            sc.time_windows = np.vstack([
                sc.time_windows, np.array([[win_open, win_close]])
            ])

        # Update customer count
        sc.n_customers += 1

        msg = f"[DynEvent] ➕ New customer C{new_idx} added at ({lat:.4f}, {lon:.4f}) demand={demand}"
        self._event_log.append(msg)
        print(msg)
        return new_idx

    # ─────────────────────────────────────────────────────────────────────────
    # Congestion / road closures
    # ─────────────────────────────────────────────────────────────────────────

    def apply_congestion(self, factor: float = 1.5):
        """
        Multiply all road distances by *factor* to simulate traffic slowdown.
        Also scales the road_distance_matrix in the scenario.
        """
        if self.scenario.road_distance_matrix is not None:
            self.scenario.road_distance_matrix *= factor / self._congestion_factor
        self._congestion_factor = factor
        msg = f"[DynEvent] 🚦 Congestion applied: ×{factor:.1f} speed reduction"
        self._event_log.append(msg)
        print(msg)

    def clear_congestion(self):
        """Restore road distances to their original (pre-congestion) values."""
        if self._congestion_factor != 1.0 and self.scenario.road_distance_matrix is not None:
            self.scenario.road_distance_matrix /= self._congestion_factor
        self._congestion_factor = 1.0
        msg = "[DynEvent] ✅ Congestion cleared — normal traffic restored"
        self._event_log.append(msg)
        print(msg)

    def close_road(self, u: int, v: int, key: int = 0):
        """
        Block a specific road edge in the graph (sets weight to very high value).
        Use OSM node IDs for u and v.
        """
        if self.G is None:
            raise ValueError("Graph G must be provided to close roads.")
        if self.G.has_edge(u, v, key):
            orig = self.G[u][v][key].get("length", 1.0)
            self.G[u][v][key]["length"] = 1e9
            self._closed_edges.append((u, v, key, orig))
            msg = f"[DynEvent] 🚧 Road closed: {u} → {v}"
            self._event_log.append(msg)
            print(msg)

    def reopen_roads(self):
        """Restore all closed road edges."""
        for (u, v, key, orig) in self._closed_edges:
            if self.G.has_edge(u, v, key):
                self.G[u][v][key]["length"] = orig
        self._closed_edges.clear()
        msg = "[DynEvent] 🟢 All roads reopened"
        self._event_log.append(msg)
        print(msg)

    # ─────────────────────────────────────────────────────────────────────────
    def event_log(self) -> List[str]:
        """Return the full log of events."""
        return list(self._event_log)
