import numpy as np

# Objective: minimise total vehicle waiting time cost  f(x) = sum(A_i / x_i + 0.5 * x_i)
DIRECTIONS = ["North", "South", "East", "West"]
A = np.array([680.0, 500.0, 890.0, 130.0])  # traffic arrival factor of each direction
TOTAL_GREEN = 120.0                          # total green time in seconds
X_MIN, X_MAX = 10.0, 60.0                    # limits of a single green phase


def repair(x):
    """Keep every phase within limits and the total green time equal to 120 s."""
    x = np.clip(x, X_MIN, X_MAX)
    for _ in range(20):
        x = np.clip(x * TOTAL_GREEN / x.sum(), X_MIN, X_MAX)
    return x


def fitness(x):
    return np.sum(A / x + 0.5 * x)


# PSO parameters
N, T, W, C1, C2 = 30, 100, 0.7, 1.5, 1.5

# Initialise particles: random green-light durations and random velocities
pos = np.array([repair(np.random.uniform(X_MIN, X_MAX, 4)) for _ in range(N)])
vel = np.random.uniform(-5, 5, (N, 4))
fit = np.array([fitness(p) for p in pos])

pbest, pbest_fit = pos.copy(), fit.copy()
gbest, gbest_fit = pos[fit.argmin()].copy(), fit.min()
print("Initial best fitness: %.3f" % gbest_fit)

for it in range(1, T + 1):
    for i in range(N):
        r1, r2 = np.random.rand(4), np.random.rand(4)
        vel[i] = W * vel[i] + C1 * r1 * (pbest[i] - pos[i]) + C2 * r2 * (gbest - pos[i])
        pos[i] = repair(pos[i] + vel[i])
        f = fitness(pos[i])
        if f < pbest_fit[i]:             # update personal best
            pbest[i], pbest_fit[i] = pos[i].copy(), f
        if f < gbest_fit:                # update global best
            gbest, gbest_fit = pos[i].copy(), f
    if it % 20 == 0:
        print(f"Iteration {it:3d}: global best fitness = {gbest_fit:.4f}")

print("\nOptimal green-light durations")
for d, g in zip(DIRECTIONS, gbest):
    print(f"  {d:6s}: {g:6.2f} s")
print(f"  Total : {gbest.sum():6.2f} s")
print("Minimum waiting-time cost: %.4f" % gbest_fit)
