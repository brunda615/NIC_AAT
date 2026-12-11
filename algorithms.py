import random
import numpy as np


def route_cost(route, D):
    """Closed tour: depot (index 0) -> all inspection points -> depot."""
    full = [0] + list(route) + [0]
    return float(sum(D[full[i], full[i + 1]] for i in range(len(full) - 1)))


def random_route(n, rng):
    route = list(range(1, n))
    rng.shuffle(route)
    return route


def _swap_mutation(route, rng, swaps=1):
    child = route.copy()
    if len(child) < 2:
        return child
    for _ in range(swaps):
        i, j = rng.sample(range(len(child)), 2)
        child[i], child[j] = child[j], child[i]
    return child


def _two_opt(route, D):
    """Simple local improvement for a permutation route."""
    best = route.copy()
    best_cost = route_cost(best, D)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cost = route_cost(candidate, D)
                if cost + 1e-12 < best_cost:
                    best, best_cost = candidate, cost
                    improved = True
    return best


def cuckoo_search(D, iterations=200, population_size=25, pa=0.25, seed=42):
    """
    Discrete Cuckoo Search adaptation for a permutation/TSP-style route.
    Nests are route permutations; Lévy-like exploration is approximated by
    variable numbers of swap mutations. Worst nests are abandoned and replaced.
    """
    rng = random.Random(seed)
    n = D.shape[0]
    route_length = n - 1
    nests = [random_route(route_length + 1, rng) for _ in range(population_size)]
    costs = [route_cost(route, D) for route in nests]

    best_idx = int(np.argmin(costs))
    best_route = nests[best_idx].copy()
    best_cost = costs[best_idx]
    history = []

    for _ in range(iterations):
        # Generate a new candidate from a randomly selected nest.
        idx = rng.randrange(population_size)
        current = nests[idx]
        # Variable perturbation size emulates occasional long/short Lévy-like moves.
        swaps = min(route_length // 2 + 1, 1 + int(rng.paretovariate(2.0)))
        candidate = _swap_mutation(current, rng, swaps)
        candidate_cost = route_cost(candidate, D)

        # Greedy nest replacement.
        j = rng.randrange(population_size)
        if candidate_cost < costs[j]:
            nests[j], costs[j] = candidate, candidate_cost

        # Abandon a fraction of poor nests and create new random nests.
        abandon_count = max(1, int(pa * population_size))
        worst_indices = np.argsort(costs)[-abandon_count:]
        for wi in worst_indices:
            nests[int(wi)] = random_route(route_length + 1, rng)
            costs[int(wi)] = route_cost(nests[int(wi)], D)

        # Preserve the best solution found so far.
        current_best_idx = int(np.argmin(costs))
        if costs[current_best_idx] < best_cost:
            best_route = nests[current_best_idx].copy()
            best_cost = costs[current_best_idx]

        history.append(best_cost)

    best_route = _two_opt(best_route, D)
    best_cost = route_cost(best_route, D)
    if history:
        history[-1] = min(history[-1], best_cost)
    return best_route, best_cost, history


def ant_colony_optimization(D, iterations=200, n_ants=25, alpha=1.0,
                            beta=3.0, evaporation=0.35, seed=42):
    """Ant Colony Optimization for a closed inspection tour."""
    rng = random.Random(seed)
    n_locations = D.shape[0]
    n_points = n_locations - 1

    # Pheromone and heuristic information; avoid division by zero on diagonal.
    pheromone = np.ones((n_locations, n_locations), dtype=float)
    heuristic = 1.0 / (D + 1e-12)
    np.fill_diagonal(heuristic, 0.0)

    best_route = None
    best_cost = float("inf")
    history = []

    for _ in range(iterations):
        iteration_routes = []
        iteration_costs = []

        for _ant in range(n_ants):
            unvisited = set(range(1, n_locations))
            route = []
            current = 0

            while unvisited:
                candidates = sorted(unvisited)
                weights = []
                for nxt in candidates:
                    value = (pheromone[current, nxt] ** alpha) * (heuristic[current, nxt] ** beta)
                    weights.append(float(value))

                total = sum(weights)
                if total <= 0 or not np.isfinite(total):
                    chosen = rng.choice(candidates)
                else:
                    threshold = rng.random() * total
                    cumulative = 0.0
                    chosen = candidates[-1]
                    for node, weight in zip(candidates, weights):
                        cumulative += weight
                        if cumulative >= threshold:
                            chosen = node
                            break

                route.append(chosen)
                unvisited.remove(chosen)
                current = chosen

            cost = route_cost(route, D)
            iteration_routes.append(route)
            iteration_costs.append(cost)

            if cost < best_cost:
                best_route = route.copy()
                best_cost = cost

        # Evaporate pheromone.
        pheromone *= (1.0 - evaporation)

        # Deposit pheromone from each ant, proportional to route quality.
        for route, cost in zip(iteration_routes, iteration_costs):
            full = [0] + route + [0]
            deposit = 1.0 / max(cost, 1e-12)
            for a, b in zip(full[:-1], full[1:]):
                pheromone[a, b] += deposit
                pheromone[b, a] += deposit

        history.append(best_cost)

    best_route = _two_opt(best_route, D)
    best_cost = route_cost(best_route, D)
    if history:
        history[-1] = min(history[-1], best_cost)
    return best_route, best_cost, history
