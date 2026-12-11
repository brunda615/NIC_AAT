# Report notes and methodology

## Objective
Compare a discrete Cuckoo Search adaptation and Ant Colony Optimization for
finding a low-cost closed inspection tour visiting all required pipeline
inspection locations in a synthetic network.

## Problem representation
- Graph: G = (V, E)
- Vertices: pipeline junctions
- Edges: pipeline links
- Edge weights: illustrative travel distance/cost
- Depot: fixed starting and ending vertex
- Required inspection points: vertices that must be visited

The graph is converted into a distance matrix using weighted shortest paths.
The optimization problem is then a travelling-salesperson-style closed tour
over the depot and required inspection points.

## Important limitation
The model plans an inspection team's route. It does not model hydraulic
simulation, leak detection, pipe condition, pressure, water quality, or actual
municipal infrastructure. Avoid describing simulated weights as measured
real-world distances.

## Suggested experiments
Run 20 or more independent seeds. For each seed, record:
- best route distance
- algorithm runtime
- number of iterations
- inspection-point count

Report mean, standard deviation, minimum and maximum route distance. Keep
network size and iteration budget identical between algorithms.

## Research question
Under the same synthetic network and computational budget, how do the discrete
Cuckoo Search adaptation and ACO compare in route cost, runtime, and convergence?
