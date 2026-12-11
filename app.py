import json
import time
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from algorithms import cuckoo_search, ant_colony_optimization
from network_model import build_pipeline_network, build_distance_matrix, expand_inspection_route

st.set_page_config(page_title="Water Pipeline Inspection Optimizer", page_icon="💧", layout="wide")


def build_pipeline_animation_html(G, pos, depot, inspection_points, routes):
    x_values = [pos[node][0] for node in G.nodes]
    y_values = [pos[node][1] for node in G.nodes]
    min_x, max_x = min(x_values), max(x_values)
    min_y, max_y = min(y_values), max(y_values)

    def to_svg_position(node):
        x = 45 + (pos[node][0] - min_x) / max(max_x - min_x, 1) * 590
        y = 45 + (max_y - pos[node][1]) / max(max_y - min_y, 1) * 400
        return [round(x, 2), round(y, 2)]

    inspection_set = set(inspection_points)
    nodes = [
        {
            "id": f"{node[0]},{node[1]}",
            "x": to_svg_position(node)[0],
            "y": to_svg_position(node)[1],
            "label": f"{node[0]},{node[1]}",
            "kind": "depot" if node == depot else "inspection" if node in inspection_set else "junction",
        }
        for node in G.nodes
    ]
    edges = [
        {
            "a": f"{start[0]},{start[1]}",
            "b": f"{end[0]},{end[1]}",
            "weight": data["weight"],
        }
        for start, end, data in G.edges(data=True)
    ]
    inspection_order = [depot] + inspection_points
    route_options = []
    for label, route in routes:
        expanded = expand_inspection_route(G, [0] + route + [0], inspection_order)
        route_options.append(
            {
                "name": label,
                "nodes": [f"{node[0]},{node[1]}" for node in expanded],
                "order": [0] + route + [0],
            }
        )

    model = json.dumps({"nodes": nodes, "edges": edges, "routes": route_options})
    return f"""
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; font-family: sans-serif; color: #172b3a; background: #fff; }}
      .panel {{ border: 1px solid #dce5eb; border-radius: 12px; padding: 14px; }}
      .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 9px; margin-bottom: 10px; }}
      select, button {{ border: 1px solid #b7c8d3; border-radius: 7px; background: white; padding: 8px 11px; font-size: 14px; }}
      button {{ cursor: pointer; font-weight: 600; }}
      button:hover {{ background: #eef6fa; }}
      .status {{ margin-left: auto; font-size: 13px; color: #38556a; }}
      svg {{ display: block; width: 100%; height: auto; max-height: 470px; background: #f7fbfd; border-radius: 9px; }}
      .pipe {{ stroke: #9eafb9; stroke-width: 7; stroke-linecap: round; }}
      .flow {{ fill: #18a9e3; opacity: .9; }}
      .route {{ fill: none; stroke: #e87922; stroke-width: 5; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 10 7; opacity: .85; }}
      .junction {{ fill: #c9dce6; stroke: #527283; stroke-width: 1.5; }}
      .inspection {{ fill: #f5a623; stroke: #7b4b00; stroke-width: 2; }}
      .depot {{ fill: #2ca25f; stroke: #155d36; stroke-width: 2; }}
      .label {{ font-size: 10px; fill: #334d5b; text-anchor: middle; }}
      .inspector {{ fill: #5b47c5; stroke: white; stroke-width: 3; }}
      .legend {{ padding-top: 9px; font-size: 12px; color: #38556a; }}
      .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 4px 0 12px; }}
      .dot:first-child {{ margin-left: 0; }}
    </style>
    <div class="panel">
      <div class="controls">
        <label for="algorithm">Route:</label>
        <select id="algorithm"></select>
        <label for="speed">Speed:</label>
        <select id="speed">
          <option value="0.65">Slow</option>
          <option value="1" selected>Normal</option>
          <option value="1.7">Fast</option>
        </select>
        <button id="toggle">Pause</button>
        <button id="reset">Restart</button>
        <span class="status" id="status"></span>
      </div>
      <svg id="map" viewBox="0 0 680 490" role="img" aria-label="Animated illustrative pipeline network"></svg>
      <div class="legend">
        <span class="dot" style="background:#18a9e3"></span>Illustrative water movement
        <span class="dot" style="background:#5b47c5"></span>Inspection team
        <span class="dot" style="background:#2ca25f"></span>Depot
        <span class="dot" style="background:#f5a623"></span>Inspection point
      </div>
    </div>
    <script>
      const model = {model};
      const svg = document.getElementById("map");
      const byId = Object.fromEntries(model.nodes.map(node => [node.id, node]));
      const edgeWeights = new Map();
      const movingWater = [];
      const ns = "http://www.w3.org/2000/svg";
      const make = (tag, attrs) => {{
        const element = document.createElementNS(ns, tag);
        for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
        svg.appendChild(element);
        return element;
      }};
      for (const edge of model.edges) {{
        const first = byId[edge.a], second = byId[edge.b];
        const path = make("path", {{d: `M ${{first.x}} ${{first.y}} L ${{second.x}} ${{second.y}}`, class: "pipe"}});
        edgeWeights.set([edge.a, edge.b].sort().join("|"), edge.weight);
        const dot = make("circle", {{r: 3.2, class: "flow"}});
        movingWater.push({{first, second, dot, phase: Math.random()}});
      }}
      const routeLine = make("polyline", {{class: "route"}});
      for (const node of model.nodes) {{
        make("circle", {{cx: node.x, cy: node.y, r: node.kind === "depot" ? 11 : node.kind === "inspection" ? 8 : 5,
          class: node.kind}});
        if (node.kind !== "junction") {{
          const label = make("text", {{x: node.x, y: node.y - 13, class: "label"}});
          label.textContent = node.kind === "depot" ? "DEPOT" : "INSPECT";
        }}
      }}
      const inspector = make("circle", {{r: 10, class: "inspector"}});
      const algorithm = document.getElementById("algorithm");
      const speed = document.getElementById("speed");
      const toggle = document.getElementById("toggle");
      const status = document.getElementById("status");
      model.routes.forEach((route, index) => {{
        const option = document.createElement("option");
        option.value = index;
        option.textContent = route.name;
        algorithm.appendChild(option);
      }});
      let elapsed = 0, lastFrame = 0, playing = true;
      let segments = [], totalDuration = 1;
      function selectedRoute() {{ return model.routes[Number(algorithm.value) || 0]; }}
      function prepareRoute() {{
        const route = selectedRoute();
        const points = route.nodes.map(id => byId[id]);
        routeLine.setAttribute("points", points.map(point => `${{point.x}},${{point.y}}`).join(" "));
        segments = [];
        totalDuration = 0;
        for (let index = 0; index < points.length - 1; index++) {{
          const first = points[index], second = points[index + 1];
          const weight = edgeWeights.get([first.id, second.id].sort().join("|")) || 1;
          const duration = weight * 170;
          segments.push({{first, second, duration}});
          totalDuration += duration;
        }}
        elapsed = 0;
        status.textContent = `${{route.name}} · inspection order ${{route.order.join(" → ")}}`;
      }}
      function frame(now) {{
        if (playing) {{
          if (lastFrame) elapsed += now - lastFrame;
          lastFrame = now;
        }}
        const waterElapsed = now * 0.00045;
        for (const item of movingWater) {{
          const progress = (waterElapsed + item.phase) % 1;
          const x = item.first.x + (item.second.x - item.first.x) * progress;
          const y = item.first.y + (item.second.y - item.first.y) * progress;
          item.dot.setAttribute("cx", x);
          item.dot.setAttribute("cy", y);
        }}
        const multiplier = Number(speed.value);
        let routeTime = (elapsed * multiplier) % totalDuration;
        let currentSegment = 0;
        while (currentSegment < segments.length - 1 && routeTime >= segments[currentSegment].duration) {{
          routeTime -= segments[currentSegment].duration;
          currentSegment++;
        }}
        const segment = segments[currentSegment];
        if (segment) {{
          const progress = routeTime / segment.duration;
          inspector.setAttribute("cx", segment.first.x + (segment.second.x - segment.first.x) * progress);
          inspector.setAttribute("cy", segment.first.y + (segment.second.y - segment.first.y) * progress);
          status.textContent = `${{selectedRoute().name}} · segment ${{currentSegment + 1}}/${{segments.length}} · order ${{selectedRoute().order.join(" → ")}}`;
        }}
        requestAnimationFrame(frame);
      }}
      algorithm.addEventListener("change", prepareRoute);
      speed.addEventListener("change", () => {{ lastFrame = 0; }});
      toggle.addEventListener("click", () => {{
        playing = !playing;
        toggle.textContent = playing ? "Pause" : "Play";
        lastFrame = 0;
      }});
      document.getElementById("reset").addEventListener("click", () => {{ elapsed = 0; lastFrame = 0; }});
      prepareRoute();
      requestAnimationFrame(frame);
    </script>
    """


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
    locations = [depot] + points
    cs_expanded_route = expand_inspection_route(
        G, [0] + result["cs_route"] + [0], locations
    )
    aco_expanded_route = expand_inspection_route(
        G, [0] + result["aco_route"] + [0], locations
    )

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

    st.subheader("Animated pipeline model")
    st.caption(
        "Blue markers show illustrative movement through the synthetic network; "
        "the purple marker follows the selected inspection route. This animation "
        "does not simulate real water pressure, flow rate, or leak detection."
    )
    animation_html = build_pipeline_animation_html(
        G,
        pos,
        depot,
        points,
        [
            ("Cuckoo Search", result["cs_route"]),
            ("Ant Colony Optimization", result["aco_route"]),
        ],
    )
    components.html(animation_html, height=590, scrolling=False)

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
        if cs_expanded_route == aco_expanded_route:
            if result["cs_route"] == result["aco_route"]:
                st.success("Both algorithms found the same inspection order, pipeline route, and total distance.")
            else:
                st.success(
                    "Both algorithms found the same physical pipeline route and total distance, "
                    "although their inspection orders differ."
                )
        else:
            st.success(
                "Both algorithms found routes with the same total distance, but their pipeline paths differ."
            )
    elif result["cs_cost"] < result["aco_cost"]:
        st.success(f"Cuckoo Search found the shorter route in this run (difference: {result['aco_cost'] - result['cs_cost']:.2f}).")
    else:
        st.success(f"Ant Colony Optimization found the shorter route in this run (difference: {result['cs_cost'] - result['aco_cost']:.2f}).")

    st.caption(
        "Do not conclude that one algorithm is universally better from a single run. "
        "Repeat with several random seeds and compare average cost and variability for a fair report."
    )
