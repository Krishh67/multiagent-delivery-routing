"""
delivery_viz.py — Visualise delivery routes on real maps.

Generates interactive Folium HTML maps showing depot, customers,
demands, and the vehicle route.
"""

import os
import folium
import numpy as np
from typing import List, Optional


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def plot_delivery_route(
    G,
    osm_node_ids: List[int],
    route: List[int],
    node_labels: Optional[List[str]] = None,
    demands: Optional[np.ndarray] = None,
    total_distance: float = 0.0,
    title: str = "Delivery Route",
    filename: str = "delivery_route.html",
) -> str:
    """
    Plot a delivery route on an interactive Folium map.

    Parameters
    ----------
    G : networkx.MultiDiGraph
        Road network graph.
    osm_node_ids : list[int]
        OSM node IDs for [depot, customer1, customer2, ...].
    route : list[int]
        Sequence of scenario-node indices (0=depot, 1..N=customers).
    node_labels, demands : optional metadata for display.
    total_distance : total route distance in metres.
    filename : output HTML filename.
    """
    import networkx as nx

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Centre map on depot
    depot_osm = osm_node_ids[0]
    depot_lat = G.nodes[depot_osm]["y"]
    depot_lon = G.nodes[depot_osm]["x"]

    m = folium.Map(
        location=[depot_lat, depot_lon],
        zoom_start=13,
        tiles="CartoDB positron",
    )

    # Colour palette for sub-routes (depot → depot segments)
    colours = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6", "#f39c12",
               "#1abc9c", "#e67e22", "#e91e63"]

    # Draw route segments
    sub_route_idx = 0
    for i in range(len(route) - 1):
        src = osm_node_ids[route[i]]
        dst = osm_node_ids[route[i + 1]]

        if route[i + 1] == 0:
            sub_route_idx += 1

        # Get road path between consecutive scenario nodes
        try:
            road_path = nx.shortest_path(G, src, dst, weight="length")
            path_coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in road_path]
        except nx.NetworkXNoPath:
            src_ll = (G.nodes[src]["y"], G.nodes[src]["x"])
            dst_ll = (G.nodes[dst]["y"], G.nodes[dst]["x"])
            path_coords = [src_ll, dst_ll]

        colour = colours[sub_route_idx % len(colours)]
        folium.PolyLine(
            path_coords,
            color=colour,
            weight=4,
            opacity=0.85,
        ).add_to(m)

    # Markers
    for idx, osm_id in enumerate(osm_node_ids):
        lat = G.nodes[osm_id]["y"]
        lon = G.nodes[osm_id]["x"]
        label = node_labels[idx] if node_labels else f"Node {idx}"
        demand_str = f"<br>Demand: {int(demands[idx])}" if demands is not None else ""

        if idx == 0:
            # Depot
            folium.Marker(
                [lat, lon],
                popup=f"<b>{label}</b> (Depot)",
                icon=folium.Icon(color="darkblue", icon="home", prefix="fa"),
            ).add_to(m)
        else:
            # Customer
            folium.Marker(
                [lat, lon],
                popup=f"<b>{label}</b>{demand_str}",
                icon=folium.Icon(color="red", icon="box", prefix="fa"),
            ).add_to(m)

    # Distance badge
    dist_km = total_distance / 1000.0
    folium.Marker(
        [depot_lat + 0.005, depot_lon],
        icon=folium.DivIcon(
            html=f'<div style="font-size:14px;font-weight:bold;color:#2c3e50;'
                 f'background:white;padding:6px 12px;border-radius:8px;'
                 f'box-shadow:0 2px 8px rgba(0,0,0,0.3);">'
                 f'🚚 {title}: {dist_km:.2f} km</div>'
        ),
    ).add_to(m)

    out_path = os.path.join(OUTPUT_DIR, filename)
    m.save(out_path)
    return out_path
