"""
map_loader.py — Download and cache city road networks from OpenStreetMap.
"""

import os
import osmnx as ox
import networkx as nx

# Cache directory relative to project root
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_graph(
    place: str = "Navi Mumbai, India",
    network_type: str = "drive",
    simplify: bool = True,
    cache: bool = True,
) -> nx.MultiDiGraph:
    """
    Download a road network graph for *place* from OpenStreetMap via OSMnx.

    Parameters
    ----------
    place : str
        Name of the city / area recognised by Nominatim.
    network_type : str
        One of 'drive', 'walk', 'bike', 'all'.
    simplify : bool
        Whether to simplify topology (merge degree-2 nodes).
    cache : bool
        If True, save/load a GraphML file under data/ so the network
        is only downloaded once.

    Returns
    -------
    G : networkx.MultiDiGraph
        The street network with node/edge attributes (length in metres, etc.).
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # Build a safe filename from the place name
    safe_name = place.lower().replace(" ", "_").replace(",", "")
    cache_path = os.path.join(DATA_DIR, f"{safe_name}.graphml")

    if cache and os.path.exists(cache_path):
        print(f"[map_loader] Loading cached graph from {cache_path}")
        G = ox.load_graphml(cache_path)
    else:
        print(f"[map_loader] Downloading road network for '{place}' ...")
        G = ox.graph_from_place(place, network_type=network_type, simplify=simplify)
        if cache:
            ox.save_graphml(G, cache_path)
            print(f"[map_loader] Cached graph to {cache_path}")

    print(f"[map_loader] Graph has {len(G.nodes)} nodes and {len(G.edges)} edges")
    return G


def graph_stats(G: nx.MultiDiGraph) -> dict:
    """Return basic statistics about the graph."""
    stats = ox.stats.basic_stats(G)
    return {
        "nodes": len(G.nodes),
        "edges": len(G.edges),
        "avg_street_length_m": round(stats.get("street_length_avg", 0), 1),
        "total_street_length_km": round(stats.get("street_length_total", 0) / 1000, 2),
    }
