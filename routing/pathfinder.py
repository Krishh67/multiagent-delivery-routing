"""
pathfinder.py — GPS-to-node snapping and shortest-path computation.
"""

import networkx as nx
import osmnx as ox
from typing import List, Tuple, Optional


def gps_to_node(G: nx.MultiDiGraph, lat: float, lon: float) -> int:
    """
    Snap a GPS coordinate to the nearest node in graph *G*.

    Parameters
    ----------
    G : networkx.MultiDiGraph
        Road network graph (must have 'x'/'y' node attributes).
    lat, lon : float
        Latitude and longitude of the point.

    Returns
    -------
    node_id : int
        The OSM node id closest to (lat, lon).
    """
    return ox.distance.nearest_nodes(G, X=lon, Y=lat)


def shortest_path(
    G: nx.MultiDiGraph,
    orig_node: int,
    dest_node: int,
    weight: str = "length",
) -> Optional[List[int]]:
    """
    Compute the shortest path between two nodes.

    Parameters
    ----------
    G : networkx.MultiDiGraph
    orig_node, dest_node : int
        Source and target OSM node ids.
    weight : str
        Edge attribute to minimise ('length' for distance in metres).

    Returns
    -------
    path : list[int] or None
        Ordered list of node ids forming the shortest path,
        or None if no path exists.
    """
    try:
        return nx.shortest_path(G, orig_node, dest_node, weight=weight)
    except nx.NetworkXNoPath:
        print(f"[pathfinder] No path between {orig_node} and {dest_node}")
        return None


def path_length(G: nx.MultiDiGraph, path: List[int], weight: str = "length") -> float:
    """
    Compute total distance (in metres) of a path.

    Parameters
    ----------
    G : networkx.MultiDiGraph
    path : list[int]
        Ordered node ids.
    weight : str
        Edge attribute to sum.

    Returns
    -------
    total : float
        Total path distance in metres.
    """
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        # MultiDiGraph may have parallel edges; take the one with the smallest weight
        edge_data = G.get_edge_data(u, v)
        if edge_data:
            total += min(d.get(weight, 0) for d in edge_data.values())
    return total


def path_coordinates(G: nx.MultiDiGraph, path: List[int]) -> List[Tuple[float, float]]:
    """
    Convert a path of node ids to a list of (lat, lon) tuples.
    """
    return [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in path]
