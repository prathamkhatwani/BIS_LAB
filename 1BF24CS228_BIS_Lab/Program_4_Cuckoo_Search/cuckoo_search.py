import numpy as np
from math import gamma, sin, pi

# Initialize robot environment: start, goal and circular obstacles (x, y, radius)
START, GOAL = np.array([0.0, 0.0]), np.array([10.0, 10.0])
OBSTACLES = [(3.0, 3.0, 1.5), (6.0, 7.0, 1.5), (7.0, 3.0, 1.0)]

# Cuckoo Search parameters
N, T, PA, ALPHA = 5, 20, 0.25, 0.5       # nests, iterations, abandonment prob., step size
N_WAY = 4                                # intermediate waypoints per path


def collisions(path):
    """Count sampled points of the path lying inside an obstacle."""
    count = 0
    for a, b in zip(path[:-1], path[1:]):
        for t in np.linspace(0, 1, 20):
            p = a + t * (b - a)
            count += sum(np.linalg.norm(p - np.array([ox, oy])) < r for ox, oy, r in OBSTACLES)
    return count


def fitness(way):
    path = np.vstack([START, way.reshape(-1, 2), GOAL])
    length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    seg = np.diff(path, axis=0)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    smooth = np.sum(np.abs(np.diff(ang)))  # total turning
    return length + 50 * collisions(path) + 0.5 * smooth


def levy(size, lam=1.5):
    sigma = (gamma(1 + lam) * sin(pi * lam / 2) /
             (gamma((1 + lam) / 2) * lam * 2 ** ((lam - 1) / 2))) ** (1 / lam)
    u = np.random.normal(0, sigma, size)
    v = np.random.normal(0, 1, size)
    return u / np.abs(v) ** (1 / lam)


def clip(w):
    return np.clip(w, 0, 10)


# Generate N random candidate paths (nests) and evaluate them
base = np.linspace(START, GOAL, N_WAY + 2)[1:-1].ravel()  # straight-line waypoints
nests = np.array([clip(base + np.random.uniform(-3, 3, 2 * N_WAY)) for _ in range(N)])
fit = np.array([fitness(n) for n in nests])
best, best_fit = nests[fit.argmin()].copy(), fit.min()
print("Initial best fitness:", round(best_fit, 3))

for t in range(1, T + 1):
    # Generate new paths using Levy flight: x(t+1) = x(t) + alpha (+) Levy(lambda)
    for i in range(N):
        new = clip(nests[i] + ALPHA * levy(2 * N_WAY) * (nests[i] - best + 0.1))
        f_new = fitness(new)
        j = np.random.randint(N)         # compare with a random nest
        if f_new < fit[j]:
            nests[j], fit[j] = new, f_new
    # Abandon worst nests with probability Pa and build new paths for them
    order = np.argsort(fit)[::-1]
    for i in order[:max(1, int(PA * N))]:
        if np.random.rand() < PA + 0.5:
            nests[i] = clip(nests[i] + np.random.uniform(-2, 2, 2 * N_WAY))
            fit[i] = fitness(nests[i])
    if fit.min() < best_fit:
        best_fit, best = fit.min(), nests[fit.argmin()].copy()
    if t % 5 == 0:
        print(f"Iteration {t:2d}: best fitness = {best_fit:.3f}")

path = np.vstack([START, best.reshape(-1, 2), GOAL])
print("\nOptimal path (waypoints):")
for p in path:
    print("  (%.2f, %.2f)" % tuple(p))
print("Path length      : %.3f" % np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
print("Collisions found :", collisions(path))
print("Straight-line distance start->goal: %.3f" % np.linalg.norm(GOAL - START))
