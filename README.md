# Water Pipeline Inspection Route Optimizer

A small interactive educational model comparing a discrete Cuckoo Search adaptation
with Ant Colony Optimization (ACO) for planning a closed inspection tour over a
synthetic water-distribution pipeline network.

## SDG connection
SDG 6: Clean Water and Sanitation. The model explores how inspection teams could
plan routes to visit required pipeline junctions efficiently. It does not detect
leaks or simulate hydraulic pressure, flow, or water quality.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Files

- `app.py`: Streamlit user interface, charts, and algorithm comparison.
- `network_model.py`: synthetic pipeline graph and shortest-path distance matrix.
- `algorithms.py`: discrete Cuckoo Search adaptation and ACO implementation.
- `requirements.txt`: Python dependencies.

## Simulation assumptions

- The pipeline network is a connected grid graph.
- Each edge has a randomly generated positive weight representing illustrative
  travel distance/cost units.
- One depot and a set of inspection points are selected.
- Each algorithm must visit every inspection point exactly once and return to
  the depot.
- Shortest-path distances between required locations are used as the route-cost
  matrix. The displayed route is expanded back onto the underlying graph.
- The animated view illustrates movement along the synthetic network and shows
  an inspection marker following the selected route. It does not simulate
  hydraulic flow, pressure, or leak detection.

## Algorithm notes

ACO constructs routes probabilistically using pheromone and inverse-distance
heuristic information.

The Cuckoo Search implementation is a **discrete permutation-based adaptation**:
each nest is a route permutation, variable-size swap mutations provide
Lévy-like exploration, greedy replacement selects improved nests, and a fraction
of poor nests is abandoned and replaced. This is not the original continuous
Cuckoo Search formulation; state this clearly in the report.

## Fair comparison

For a stronger experiment:
- Use the same network, distance matrix, number of iterations, and random seeds.
- Repeat the comparison across at least 20 different seeds.
- Report mean and standard deviation of route cost and runtime.
- Do not claim one algorithm is universally superior based on one run.

## Suggested future improvements

- Use a real or openly published water-network map.
- Add inspection priorities or service times.
- Add multiple inspection teams and route balancing.
- Add road accessibility or travel-time constraints.
