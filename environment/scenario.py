"""
scenario.py — VRP (Vehicle Routing Problem) scenario generation.

Supports:
  - Random instances in [0,1]x[0,1] for fast DL training
  - Real Navi Mumbai map instances for evaluation
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List

import torch


@dataclass
class VRPScenario:
    """A single Capacitated VRP instance."""

    coordinates: np.ndarray       # (n_nodes, 2) — depot at index 0
    demands: np.ndarray           # (n_nodes,)   — depot demand = 0
    vehicle_capacity: float
    n_customers: int

    # Optional: real-map metadata
    node_labels: Optional[List[str]] = None
    osm_node_ids: Optional[List[int]] = None
    road_distance_matrix: Optional[np.ndarray] = None  # real road dists (metres)

    # Optional: time windows [open, close] per node (seconds from start)
    # depot window is [0, +inf] by convention
    time_windows: Optional[np.ndarray] = None          # (n_nodes, 2)

    @property
    def n_nodes(self):
        return self.n_customers + 1

    def euclidean_distance(self, i: int, j: int) -> float:
        return float(np.linalg.norm(self.coordinates[i] - self.coordinates[j]))

    def road_distance(self, i: int, j: int) -> float:
        if self.road_distance_matrix is not None:
            return float(self.road_distance_matrix[i, j])
        return self.euclidean_distance(i, j)

    def euclidean_distance_matrix(self) -> np.ndarray:
        n = len(self.coordinates)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(self.coordinates[i] - self.coordinates[j])
                D[i, j] = D[j, i] = d
        return D


# ---------------------------------------------------------------------------
# Random scenario generation (for training)
# ---------------------------------------------------------------------------

def generate_random_scenario(
    n_customers: int = 20,
    vehicle_capacity: float = 50.0,
    min_demand: int = 1,
    max_demand: int = 9,
    seed: Optional[int] = None,
) -> VRPScenario:
    """Generate a random CVRP instance in [0,1]x[0,1]."""
    rng = np.random.RandomState(seed)
    n_nodes = n_customers + 1
    coordinates = rng.uniform(0, 1, size=(n_nodes, 2)).astype(np.float32)
    demands = np.zeros(n_nodes, dtype=np.float32)
    demands[1:] = rng.randint(min_demand, max_demand + 1, size=n_customers)
    return VRPScenario(
        coordinates=coordinates,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        n_customers=n_customers,
    )


def generate_batch_tensors(
    batch_size: int,
    n_customers: int = 20,
    vehicle_capacity: float = 50.0,
    device: str = "cpu",
) -> tuple:
    """
    Generate a batch of random CVRP instances as tensors (efficient for training).

    Returns
    -------
    coords : (batch, n_nodes, 2)
    demands : (batch, n_nodes)  — normalised by vehicle capacity
    """
    n_nodes = n_customers + 1
    coords = torch.rand(batch_size, n_nodes, 2, device=device)
    demands = torch.zeros(batch_size, n_nodes, device=device)
    demands[:, 1:] = (
        torch.randint(1, 10, (batch_size, n_customers), device=device).float()
        / vehicle_capacity
    )
    return coords, demands


# ---------------------------------------------------------------------------
# Real-map scenario generation (for evaluation)
# ---------------------------------------------------------------------------

def generate_navi_mumbai_scenario(
    G,
    n_customers: int = 10,
    vehicle_capacity: float = 50.0,
    min_demand: int = 1,
    max_demand: int = 9,
    seed: Optional[int] = None,
) -> VRPScenario:
    """
    Generate a CVRP scenario on the real Navi Mumbai road network.

    Nodes are sampled exclusively from the largest strongly connected
    component (SCC) of the graph so that every pair of nodes has a
    valid road path and no distance is infinite.

    Parameters
    ----------
    G : networkx.MultiDiGraph
        The road network (from Phase 1 map_loader).
    n_customers : int
        Number of customer locations.
    """
    import osmnx as ox
    import networkx as nx

    rng = np.random.RandomState(seed)

    # ── 1. Work only inside the largest SCC so all pairs are reachable ──
    scc_nodes = max(nx.strongly_connected_components(G), key=len)
    G_scc = G.subgraph(scc_nodes)          # view — no copy needed
    print(f"  Largest SCC has {len(scc_nodes):,} of {len(G.nodes):,} nodes")

    # Graph bounds (from SCC)
    node_data = [(n, G_scc.nodes[n]) for n in G_scc.nodes()]
    lats = [d["y"] for _, d in node_data]
    lons = [d["x"] for _, d in node_data]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)

    # ── 2. Sample unique random road nodes (all inside SCC) ─────────────
    n_nodes = n_customers + 1  # depot + customers
    selected_osm = []
    attempts = 0
    while len(selected_osm) < n_nodes and attempts < n_nodes * 100:
        lat = rng.uniform(min_lat, max_lat)
        lon = rng.uniform(min_lon, max_lon)
        node = ox.distance.nearest_nodes(G_scc, X=lon, Y=lat)
        if node not in selected_osm and node in scc_nodes:
            selected_osm.append(node)
        attempts += 1

    if len(selected_osm) < n_nodes:
        raise RuntimeError(
            f"Could only find {len(selected_osm)} unique nodes in SCC. "
            f"Try fewer customers."
        )

    # ── 3. Build GPS coordinates ─────────────────────────────────────────
    gps_coords = np.array(
        [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in selected_osm], dtype=np.float64
    )

    # Normalise GPS to [0,1]x[0,1] for the model
    lat_range = max_lat - min_lat
    lon_range = max_lon - min_lon
    norm_coords = np.zeros_like(gps_coords, dtype=np.float32)
    norm_coords[:, 0] = (gps_coords[:, 0] - min_lat) / lat_range
    norm_coords[:, 1] = (gps_coords[:, 1] - min_lon) / lon_range

    # ── 4. Demands ───────────────────────────────────────────────────────
    demands = np.zeros(n_nodes, dtype=np.float32)
    demands[1:] = rng.randint(min_demand, max_demand + 1, size=n_customers)

    # ── 5. Real road-distance matrix (metres) ───────────────────────────
    print(f"  Computing {n_nodes}x{n_nodes} road-distance matrix ...")
    dist_matrix = np.full((n_nodes, n_nodes), np.inf)
    np.fill_diagonal(dist_matrix, 0.0)

    # Compute average metres-per-unit for Euclidean fallback
    # (1 degree lat ≈ 111_000 m; similarly for lon)
    avg_lat = np.mean(gps_coords[:, 0])
    metres_per_unit_lat = lat_range * 111_000.0
    metres_per_unit_lon = lon_range * 111_000.0 * np.cos(np.radians(avg_lat))

    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            try:
                length = nx.shortest_path_length(
                    G, selected_osm[i], selected_osm[j], weight="length"
                )
                dist_matrix[i, j] = length
            except nx.NetworkXNoPath:
                # Fallback: scaled Euclidean (should not happen inside SCC)
                dx = (norm_coords[i, 0] - norm_coords[j, 0]) * metres_per_unit_lat
                dy = (norm_coords[i, 1] - norm_coords[j, 1]) * metres_per_unit_lon
                dist_matrix[i, j] = float(np.hypot(dx, dy))

    # Safety: replace any remaining inf with scaled Euclidean
    inf_mask = np.isinf(dist_matrix)
    if inf_mask.any():
        print(f"  ⚠️  {inf_mask.sum()} inf values replaced with Euclidean fallback")
        for i, j in zip(*np.where(inf_mask)):
            dx = (norm_coords[i, 0] - norm_coords[j, 0]) * metres_per_unit_lat
            dy = (norm_coords[i, 1] - norm_coords[j, 1]) * metres_per_unit_lon
            dist_matrix[i, j] = float(np.hypot(dx, dy))

    # ── 6. Labels ────────────────────────────────────────────────────────
    labels = ["Depot"] + [f"C{i}" for i in range(1, n_customers + 1)]

    return VRPScenario(
        coordinates=norm_coords,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        n_customers=n_customers,
        node_labels=labels,
        osm_node_ids=selected_osm,
        road_distance_matrix=dist_matrix,
    )


# ---------------------------------------------------------------------------
# Time-window generator (for Phase 4 VRPTW)
# ---------------------------------------------------------------------------

def generate_time_windows(
    scenario: VRPScenario,
    service_speed_mps: float = 8.33,   # ~30 km/h average urban speed
    window_width_s: float = 3600.0,    # 1-hour delivery windows
    day_start_s: float = 8 * 3600.0,  # 8:00 AM
    day_end_s: float = 18 * 3600.0,   # 6:00 PM
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate time windows [open, close] (seconds from midnight) per node.

    Depot: [day_start, day_end].
    Customers: a 1-hour window spread randomly across the operational day,
    with the opening no earlier than the depot-to-customer travel time.

    Returns
    -------
    time_windows : np.ndarray, shape (n_nodes, 2)
    """
    rng = np.random.RandomState(seed)
    n = scenario.n_nodes

    if scenario.road_distance_matrix is not None:
        travel_times = scenario.road_distance_matrix[0, :] / service_speed_mps
    else:
        travel_times = np.array([
            scenario.euclidean_distance(0, i) * 20_000 / service_speed_mps
            for i in range(n)
        ])

    time_windows = np.zeros((n, 2), dtype=np.float64)
    time_windows[0] = [day_start_s, day_end_s]   # depot always open

    for i in range(1, n):
        earliest_open = day_start_s + travel_times[i]
        half_w = window_width_s / 2.0
        lo = earliest_open + half_w
        hi = day_end_s - half_w
        if lo > hi:
            lo = hi
        centre = rng.uniform(lo, max(lo, hi))
        open_t  = max(day_start_s, centre - half_w)
        close_t = open_t + window_width_s
        time_windows[i] = [open_t, close_t]

    return time_windows
