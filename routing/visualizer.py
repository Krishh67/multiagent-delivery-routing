"""
visualizer.py — Static (Matplotlib) and interactive (Folium) route visualisation.
"""

import os
import folium
import osmnx as ox
import networkx as nx
import matplotlib
matplotlib.use("Agg")  # non-interactive backend so it works headless
import matplotlib.pyplot as plt
from typing import List, Optional

from routing.pathfinder import path_coordinates, path_length


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def plot_route_static(
    G: nx.MultiDiGraph,
    path: List[int],
    filepath: Optional[str] = None,
    figsize: tuple = (12, 12),
) -> str:
    """
    Render the route on a Matplotlib figure and save as PNG.

    Returns the path to the saved image.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = filepath or os.path.join(OUTPUT_DIR, "route_static.png")

    fig, ax = ox.plot_graph_route(
        G,
        path,
        route_color="#e74c3c",
        route_linewidth=4,
        node_size=0,
        bgcolor="#1a1a2e",
        edge_color="#404060",
        edge_linewidth=0.5,
        figsize=figsize,
        show=False,
        close=False,
    )
    fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"[visualizer] Static route map saved to {filepath}")
    return filepath


def plot_route_interactive(
    G: nx.MultiDiGraph,
    path: List[int],
    filepath: Optional[str] = None,
    start_label: str = "Start",
    end_label: str = "End",
) -> str:
    """
    Create an interactive Folium map with the route highlighted.

    Returns the path to the saved HTML file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = filepath or os.path.join(OUTPUT_DIR, "route_map.html")

    coords = path_coordinates(G, path)
    dist_km = path_length(G, path) / 1000.0

    # Centre the map on the midpoint of the route
    mid_idx = len(coords) // 2
    centre = coords[mid_idx]

    m = folium.Map(location=centre, zoom_start=14, tiles="cartodbpositron")

    # Draw the route
    folium.PolyLine(
        coords,
        color="#e74c3c",
        weight=5,
        opacity=0.85,
        tooltip=f"Distance: {dist_km:.2f} km",
    ).add_to(m)

    # Start marker
    folium.Marker(
        coords[0],
        popup=f"{start_label}<br>Node {path[0]}",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(m)

    # End marker
    folium.Marker(
        coords[-1],
        popup=f"{end_label}<br>Node {path[-1]}",
        icon=folium.Icon(color="red", icon="flag-checkered", prefix="fa"),
    ).add_to(m)

    # Distance badge
    folium.Marker(
        centre,
        icon=folium.DivIcon(
            html=f'<div style="font-size:14px;font-weight:bold;color:#e74c3c;'
                 f'background:white;padding:4px 8px;border-radius:6px;'
                 f'box-shadow:0 2px 6px rgba(0,0,0,0.3);">'
                 f'🚚 {dist_km:.2f} km</div>'
        ),
    ).add_to(m)

    m.save(filepath)
    print(f"[visualizer] Interactive route map saved to {filepath}")
    return filepath
