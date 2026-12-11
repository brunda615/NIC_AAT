import random
import networkx as nx
import numpy as np

def build_pipeline_network(grid_size=5, n_points=8, seed=42):
    """Create a connected grid graph as a synthetic pipeline network."""
    rng = random.Random(seed)
    G = nx.grid_2d_graph(grid_size, grid_size)

    # Positive edge weights represent illustrative pipeline travel distance/cost.
    for u, v in G.edges():
        G[u][v]["weight"] = rng.randint(1, 10)

    depot = (0, 0)
    candidates = [node for node in G.nodes if node != depot]
    inspection_points = rng.sample(candidates, n_points)
    pos = {(i, j): (j, -i) for i, j in G.nodes}
    return G, depot, inspection_points, pos


def build_distance_matrix(G, locations):
    """Metric closure: shortest network distance between each pair of required locations."""
    n = len(locations)
    D = np.zeros((n, n), dtype=float)
    for i, source in enumerate(locations):
        lengths = nx.single_source_dijkstra_path_length(G, source, weight="weight")
        for j, target in enumerate(locations):
            D[i, j] = lengths[target]
    return D


def expand_inspection_route(G, route_indices, locations):
    """Expand a tour over required locations into actual pipeline junctions."""
    expanded = []
    for a, b in zip(route_indices[:-1], route_indices[1:]):
        segment = nx.shortest_path(
            G, locations[a], locations[b], weight="weight"
        )
        if expanded:
            expanded.extend(segment[1:])
        else:
            expanded.extend(segment)
    return expanded
