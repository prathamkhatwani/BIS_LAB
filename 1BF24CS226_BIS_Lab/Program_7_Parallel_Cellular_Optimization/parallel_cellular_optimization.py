import numpy as np

# Parallel Cellular Optimization - economic load dispatch of 3 generators
DEMAND = 300.0
P_MIN = np.array([50.0, 50.0, 50.0])
P_MAX = np.array([200.0, 150.0, 100.0])
a = np.array([0.003, 0.005, 0.004])
b = np.array([5.3, 5.5, 5.8])
c = np.array([100.0, 120.0, 150.0])

G, T, ALPHA, MUT = 3, 100, 0.5, 0.1      # grid size, iterations, update factor, mutation rate


def cost(P):                             # C(P) = a P^2 + b P + c (summed over generators)
    return float(np.sum(a * P ** 2 + b * P + c))


def repair(P):
    """Respect capacity limits and force total generation = demand."""
    P = np.clip(P, P_MIN, P_MAX)
    for _ in range(50):
        diff = DEMAND - P.sum()
        if abs(diff) < 1e-9:
            break
        free = (P < P_MAX) if diff > 0 else (P > P_MIN)
        if not free.any():
            break
        P = np.clip(P + diff / free.sum() * free, P_MIN, P_MAX)
    return P


# Initialise G x G cells randomly
grid = [[repair(np.random.uniform(P_MIN, P_MAX)) for _ in range(G)] for _ in range(G)]
fit = [[cost(grid[i][j]) for j in range(G)] for i in range(G)]


def best_cell():
    i, j = min(((i, j) for i in range(G) for j in range(G)), key=lambda ij: fit[ij[0]][ij[1]])
    return grid[i][j].copy(), fit[i][j]


best_P, best_cost = best_cell()
print("Initial best cost: %.3f" % best_cost)

for it in range(1, T + 1):
    new_grid = [[None] * G for _ in range(G)]
    for i in range(G):
        for j in range(G):
            # up, down, left, right neighbours -> pick the one with minimum cost
            nbrs = [(i + di, j + dj) for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= i + di < G and 0 <= j + dj < G]
            ni, nj = min(nbrs, key=lambda ij: fit[ij[0]][ij[1]])
            old = grid[i][j]
            new = old + ALPHA * (grid[ni][nj] - old)   # P_new = P_old + a (P_nbr - P_old)
            if np.random.rand() < MUT:                 # mutation
                new = new + np.random.normal(0, 3, 3)
            new = repair(new)                          # capacity + demand constraints
            new_grid[i][j] = new if cost(new) < fit[i][j] else old  # accept if better
    grid = new_grid                                    # all cells updated simultaneously
    fit = [[cost(grid[i][j]) for j in range(G)] for i in range(G)]
    P, f = best_cell()
    if f < best_cost:
        best_P, best_cost = P, f
    if it % 20 == 0:
        print(f"Iteration {it:3d}: best cost = {best_cost:.4f}")

print("\nOptimal generation")
for k, p in enumerate(best_P, 1):
    print(f"  G{k}: {p:7.2f} MW")
print(f"  Total: {best_P.sum():.2f} MW")
print("Minimum generation cost: %.2f cost units/hour" % best_cost)
