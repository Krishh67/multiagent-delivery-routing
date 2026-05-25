"""
fleet_viz.py — Multi-vehicle fleet visualisation on Folium maps.

Generates colour-coded interactive HTML maps showing:
  - Each vehicle's route in a distinct colour
  - Depot (home icon)
  - Customer markers (numbered, with demand tooltips)
  - Time-window indicators (if present)
  - Distance + late-delivery summary badge
"""

import os
import folium
import numpy as np
from typing import List, Optional, Dict


OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output"
)

# Colour palette — one warm + one cool per vehicle
VEHICLE_COLOURS = [
    "#e74c3c",   # red
    "#2ecc71",   # green
    "#3498db",   # blue
    "#f39c12",   # orange
    "#9b59b6",   # purple
    "#1abc9c",   # teal
    "#e91e63",   # pink
    "#00bcd4",   # cyan
]

VEHICLE_ICONS = ["truck", "bus", "motorcycle", "bicycle", "car",
                 "shuttle-van", "ambulance", "taxi"]


def plot_fleet_routes(
    G,
    scenario,
    vehicle_routes: List[List[int]],
    vehicle_distances_km: Optional[List[float]] = None,
    title: str = "Fleet Delivery",
    filename: str = "fleet_routes.html",
    late_deliveries: int = 0,
) -> str:
    """
    Plot multi-vehicle delivery routes on an interactive Folium map.

    Parameters
    ----------
    G : networkx.MultiDiGraph
        Road network graph.
    scenario : VRPScenario
        Used for osm_node_ids, node_labels, demands, time_windows.
    vehicle_routes : list[list[int]]
        One route per vehicle; values are scenario node indices.
    vehicle_distances_km : list[float], optional
        Total distance per vehicle in km (for labels).
    title : str
        Map title shown in the header badge.
    filename : str
        Output HTML filename.
    late_deliveries : int
        Number of late deliveries (for badge display).

    Returns
    -------
    str : absolute path of the saved HTML file.
    """
    import networkx as nx

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    osm_ids    = scenario.osm_node_ids
    node_labels = scenario.node_labels
    demands    = scenario.demands
    time_windows = scenario.time_windows

    # Centre on depot
    depot_osm = osm_ids[0]
    depot_lat = G.nodes[depot_osm]["y"]
    depot_lon = G.nodes[depot_osm]["x"]

    m = folium.Map(
        location=[depot_lat, depot_lon],
        zoom_start=13,
        tiles="CartoDB positron",
    )

    # ── Draw each vehicle's route ────────────────────────────────────────────
    for vid, route in enumerate(vehicle_routes):
        colour = VEHICLE_COLOURS[vid % len(VEHICLE_COLOURS)]
        dist_str = (
            f" ({vehicle_distances_km[vid]:.1f} km)"
            if vehicle_distances_km else ""
        )

        for i in range(len(route) - 1):
            src_osm = osm_ids[route[i]]
            dst_osm = osm_ids[route[i + 1]]
            try:
                road_path = nx.shortest_path(G, src_osm, dst_osm, weight="length")
                path_coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in road_path]
            except nx.NetworkXNoPath:
                path_coords = [
                    (G.nodes[src_osm]["y"], G.nodes[src_osm]["x"]),
                    (G.nodes[dst_osm]["y"], G.nodes[dst_osm]["x"]),
                ]

            folium.PolyLine(
                path_coords,
                color=colour,
                weight=4,
                opacity=0.85,
                tooltip=f"Vehicle {vid + 1}{dist_str}",
            ).add_to(m)

    # ── Depot marker ─────────────────────────────────────────────────────────
    folium.Marker(
        [depot_lat, depot_lon],
        popup=f"<b>Depot</b><br>All {len(vehicle_routes)} vehicles start here",
        tooltip="Depot",
        icon=folium.Icon(color="darkblue", icon="home", prefix="fa"),
    ).add_to(m)

    # ── Customer markers ─────────────────────────────────────────────────────
    # Figure out which vehicle serves which customer
    cust_to_vehicle: Dict[int, int] = {}
    for vid, route in enumerate(vehicle_routes):
        for node in route:
            if node != 0:
                cust_to_vehicle[node] = vid

    for idx in range(1, scenario.n_nodes):
        osm_id = osm_ids[idx]
        lat = G.nodes[osm_id]["y"]
        lon = G.nodes[osm_id]["x"]
        label = node_labels[idx] if node_labels else f"C{idx}"
        demand_val = int(demands[idx]) if demands is not None else "?"
        vid = cust_to_vehicle.get(idx, 0)
        colour = VEHICLE_COLOURS[vid % len(VEHICLE_COLOURS)]

        # Time-window info
        tw_str = ""
        if time_windows is not None:
            h_open  = int(time_windows[idx, 0] // 3600)
            m_open  = int((time_windows[idx, 0] % 3600) // 60)
            h_close = int(time_windows[idx, 1] // 3600)
            m_close = int((time_windows[idx, 1] % 3600) // 60)
            tw_str = f"<br>Window: {h_open:02d}:{m_open:02d}–{h_close:02d}:{m_close:02d}"

        popup_html = (
            f"<b>{label}</b><br>"
            f"Demand: {demand_val}<br>"
            f"Vehicle: {vid + 1}"
            f"{tw_str}"
        )

        # Numbered circle marker in vehicle colour
        folium.CircleMarker(
            [lat, lon],
            radius=10,
            color=colour,
            fill=True,
            fill_color=colour,
            fill_opacity=0.85,
            popup=popup_html,
            tooltip=f"{label} (D:{demand_val})",
        ).add_to(m)

        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(
                html=(
                    f'<div style="font-size:9px;font-weight:bold;color:white;'
                    f'text-align:center;line-height:20px;">{idx}</div>'
                ),
                icon_size=(20, 20),
                icon_anchor=(10, 10),
            ),
        ).add_to(m)

    # ── Fleet summary badge ───────────────────────────────────────────────────
    total_km = sum(vehicle_distances_km) if vehicle_distances_km else 0.0
    n_v = len(vehicle_routes)
    late_str = f" | ⚠️ {late_deliveries} late" if late_deliveries > 0 else ""

    # Legend for each vehicle
    legend_rows = ""
    for vid in range(n_v):
        c = VEHICLE_COLOURS[vid % len(VEHICLE_COLOURS)]
        d = f"{vehicle_distances_km[vid]:.1f} km" if vehicle_distances_km else ""
        legend_rows += (
            f'<tr><td><span style="background:{c};display:inline-block;'
            f'width:14px;height:14px;border-radius:3px;"></span></td>'
            f'<td style="padding-left:6px;">Van {vid+1}</td>'
            f'<td style="padding-left:10px;">{d}</td></tr>'
        )

    legend_html = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                background:white;padding:14px 18px;border-radius:12px;
                box-shadow:0 4px 16px rgba(0,0,0,0.25);font-family:sans-serif;">
      <b style="font-size:14px;">🚚 {title}</b><br>
      <span style="font-size:12px;color:#555;">
        {n_v} vehicles | {total_km:.1f} km total{late_str}
      </span>
      <table style="margin-top:8px;font-size:12px;">
        {legend_rows}
      </table>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    out_path = os.path.join(OUTPUT_DIR, filename)
    m.save(out_path)
    print(f"  [fleet_viz] Saved → {out_path}")
    return out_path
