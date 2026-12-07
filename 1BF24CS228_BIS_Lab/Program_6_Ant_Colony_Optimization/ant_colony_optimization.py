import numpy as np

# Ant Colony Optimization for the Traveling Salesman Problem
cities = {"A": (10, 20), "B": (30, 40), "C": (60, 10), "D": (50, 50), "E": (20, 60)}
names = list(cities)
n = len(names)
coords = np.array([cities[c] for c in names], dtype=float)

# Distance matrix d_ij = sqrt((xi-xj)^2 + (yi-yj)^2)
dist = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
print("Distance A-B = %.2f" % dist[0, 1])

# Parameters
ANTS, ALPHA, BETA, RHO, ITERS, Q = 5, 1, 2, 0.5, 100, 100
tau = np.full((n, n), 0.1)               # initial pheromone
with np.errstate(divide='ignore'):
    eta = 1 / dist                       # heuristic information 1/d_ij
np.fill_diagonal(eta, 0)


def build_route():
    start = np.random.randint(n)
    route, visited = [start], {start}
    while len(route) < n:
        i = route[-1]
        allowed = [j for j in range(n) if j not in visited]
        p = np.array([(tau[i, j] ** ALPHA) * (eta[i, j] ** BETA) for j in allowed])
        j = np.random.choice(allowed, p=p / p.sum())  # selection probability
        route.append(j); visited.add(j)
    return route


def length(route):
    return sum(dist[route[k], route[(k + 1) % n]] for k in range(n))


best_route, best_len = None, float("inf")
for it in range(1, ITERS + 1):
    routes = [build_route() for _ in range(ANTS)]
    lens = [length(r) for r in routes]
    tau *= (1 - RHO)                     # evaporation
    for r, L in zip(routes, lens):       # deposit dTau = Q / L
        for k in range(n):
            a, b = r[k], r[(k + 1) % n]
            tau[a, b] += Q / L
            tau[b, a] += Q / L
    if min(lens) < best_len:
        best_len = min(lens)
        best_route = routes[int(np.argmin(lens))]
    if it % 20 == 0:
        print(f"Iteration {it:3d}: best distance = {best_len:.2f}")

k = best_route.index(0)                  # rotate so route starts at A
best_route = best_route[k:] + best_route[:k]
print("\nBest route :", " -> ".join(names[i] for i in best_route + [best_route[0]]))
print("Min distance: %.2f" % best_len)
