import time
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st

from algorithms import cuckoo_search, ant_colony_optimization
from network_model import build_pipeline_network, build_distance_matrix, expand_inspection_route

st.set_page_config(page_title="Water Pipeline Inspection Optimizer", page_icon="💧", layout="wide")

st.title("💧 Water Pipeline Inspection Route Optimizer")
st.caption("Comparative simulation: Discrete Cuckoo Search vs Ant Colony Optimization | SDG 6")

st.info(
    "This is a synthetic educational simulation. It models a pipeline network as a graph "
    "and plans a closed inspection tour through required inspection points. It does not "
    "detect leaks, model hydraulic flow, or represent a real city's pipeline map."
)

with st.sidebar:
    st.header("Simulation settings")
    grid_size = st.slider("Network grid size", 4, 8, 5)
    n_points = st.slider("Inspection points", 4, min(12, grid_size * grid_size - 1), min(8, grid_size * grid_size - 1))
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=42, step=1)
    iterations = st.slider("Iterations", 50, 500, 200, step=50)
    population = st.slider("Population / nests", 10, 60, 25, step=5)
    ants = st.slider("Ants per iteration", 10, 60, 25, step=5)
    evaporation = st.slider("ACO pheromone evaporation", 0.05, 0.8, 0.35, step=0.05)
    run = st.button("Run comparison", type="primary", use_container_width=True)

if "results" not in st.session_state:
    st.session_state.results = None

if run:
    random.seed(int(seed))
    np.random.seed(int(seed))
    G, depot, inspection_points, pos = build_pipeline_network(
        grid_size=grid_size, n_points=n_points, seed=int(seed)
    )
    locations = [depot] + inspection_points
    D = build_distance_matrix(G, locations)

    t0 = time.perf_counter()
    cs_route, cs_cost, cs_history = cuckoo_search(
        D, iterations=iterations, population_size=population, seed=int(seed)
    )
    cs_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    aco_route, aco_cost, aco_history = ant_colony_optimization(
        D, iterations=iterations, n_ants=ants, evaporation=evaporation, seed=int(seed)
    )
    aco_time = time.perf_counter() - t0

    st.session_state.results = {
        "G": G, "depot": depot, "points": inspection_points, "pos": pos, "D": D,
        "cs_route": cs_route, "cs_cost": cs_cost, "cs_history": cs_history, "cs_time": cs_time,
        "aco_route": aco_route, "aco_cost": aco_cost, "aco_history": aco_history, "aco_time": aco_time,
        "seed": int(seed), "iterations": iterations
    }

result = st.session_state.results

if result is None:
    st.subheader("How the model works")
    st.markdown(
        """
        1. Generate a connected grid representing a simplified pipeline network.
        2. Choose one depot and several inspection junctions.
        3. Calculate shortest-path distances between all required locations.
        4. Run both algorithms on the same distance matrix.
        5. Compare route cost, execution time and convergence history.
        """
    )
    st.write("Set the parameters in the sidebar and click **Run comparison**.")
else:
    G = result["G"]
    depot = result["depot"]
    points = result["points"]
    pos = result["pos"]

    st.subheader("Pipeline network")
    fig, ax = plt.subplots(figsize=(8, 6))
    nx.draw_networkx_edges(G, pos, ax=ax, width=1.5, edge_color="#9aa4ad")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=330, node_color="#b9dce8")
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=[depot], node_size=650, node_color="#2ca25f", label="Depot")
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=points, node_size=500, node_color="#fdae61", label="Inspection points")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7)
    ax.set_title("Synthetic pipeline junction network")
    ax.legend()
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Cuckoo Search")
        st.metric("Route distance (cost units)", f'{result["cs_cost"]:.2f}')
        st.metric("Execution time", f'{result["cs_time"]:.4f} s')
        st.write("Inspection order:", " → ".join(map(str, [0] + result["cs_route"] + [0])))
    with c2:
        st.markdown("### Ant Colony Optimization")
        st.metric("Route distance (cost units)", f'{result["aco_cost"]:.2f}')
        st.metric("Execution time", f'{result["aco_time"]:.4f} s')
        st.write("Inspection order:", " → ".join(map(str, [0] + result["aco_route"] + [0])))

    # Draw each expanded path on the original network
    for label, route, color in [
        ("Cuckoo Search route", result["cs_route"], "#d95f02"),
        ("Ant Colony route", result["aco_route"], "#1b9e77")
    ]:
        expanded = expand_inspection_route(G, [0] + route + [0], [depot] + points)
        fig, ax = plt.subplots(figsize=(8, 6))
        nx.draw_networkx_edges(G, pos, ax=ax, width=1.3, edge_color="#c4cbd1")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=260, node_color="#dceaf0")
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=[depot], node_size=550, node_color="#2ca25f")
        nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=points, node_size=400, node_color="#fdae61")
        route_edges = list(zip(expanded[:-1], expanded[1:]))
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=route_edges, width=3, edge_color=color, arrows=True)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=7)
        ax.set_title(label + " (expanded over pipeline links)")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Convergence comparison")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(result["cs_history"], label="Cuckoo Search", linewidth=2)
    ax.plot(result["aco_history"], label="Ant Colony Optimization", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best route distance so far")
    ax.set_title("Convergence history (lower is better)")
    ax.grid(alpha=0.25)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Performance summary")
    best = min(result["cs_cost"], result["aco_cost"])
    rows = {
        "Algorithm": ["Discrete Cuckoo Search", "Ant Colony Optimization"],
        "Best route distance": [result["cs_cost"], result["aco_cost"]],
        "Execution time (seconds)": [result["cs_time"], result["aco_time"]],
        "Inspection points visited": [len(points), len(points)]
    }
    st.dataframe(rows, use_container_width=True, hide_index=True)
    if abs(result["cs_cost"] - result["aco_cost"]) < 1e-9:
        st.success("Both algorithms found routes with the same total distance in this run.")
    elif result["cs_cost"] < result["aco_cost"]:
        st.success(f"Cuckoo Search found the shorter route in this run (difference: {result['aco_cost'] - result['cs_cost']:.2f}).")
    else:
        st.success(f"Ant Colony Optimization found the shorter route in this run (difference: {result['cs_cost'] - result['aco_cost']:.2f}).")

    st.caption(
        "Do not conclude that one algorithm is universally better from a single run. "
        "Repeat with several random seeds and compare average cost and variability for a fair report."
    )
