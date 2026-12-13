import numpy as np

np.random.seed(5)

# Tension/compression spring design: x = [d (wire dia), D (mean coil dia), N (active coils)]
LB = np.array([0.05, 0.25, 2.0])
UB = np.array([2.00, 1.30, 15.0])
POP_SIZE, MAX_GEN, DIM = 30, 200, 3

def cost(x):
    weight = (x[2] + 2) * x[1] * x[0] ** 2
    g1 = 1 - (x[1] ** 3 * x[2]) / (71785 * x[0] ** 4)
    g2 = ((4 * x[1] ** 2 - x[0] * x[1]) / (12566 * (x[1] * x[0] ** 3 - x[0] ** 4))
          + 1 / (5108 * x[0] ** 2) - 1)
    g3 = 1 - (140.45 * x[0]) / (x[1] ** 2 * x[2])
    g4 = (x[0] + x[1]) / 1.5 - 1
    penalty = sum(1e6 * max(0, g) ** 2 for g in (g1, g2, g3, g4))
    return weight + penalty

def gwo():
    pop = np.random.uniform(LB, UB, (POP_SIZE, DIM))
    fit = np.array([cost(p) for p in pop])
    order = np.argsort(fit)
    alpha, beta, delta = pop[order[0]].copy(), pop[order[1]].copy(), pop[order[2]].copy()
    a_fit, b_fit, d_fit = fit[order[0]], fit[order[1]], fit[order[2]]
    for t in range(MAX_GEN):
        a = 2.0 - t * (2.0 / MAX_GEN)
        for i in range(POP_SIZE):
            for d in range(DIM):
                X = []
                for leader in (alpha, beta, delta):
                    A = 2 * a * np.random.rand() - a
                    C = 2 * np.random.rand()
                    D = abs(C * leader[d] - pop[i][d])
                    X.append(leader[d] - A * D)
                pop[i][d] = np.clip(sum(X) / 3.0, LB[d], UB[d])
            f = cost(pop[i])
            if f < a_fit:   delta, d_fit, beta, b_fit, alpha, a_fit = beta.copy(), b_fit, alpha.copy(), a_fit, pop[i].copy(), f
            elif f < b_fit: delta, d_fit, beta, b_fit = beta.copy(), b_fit, pop[i].copy(), f
            elif f < d_fit: delta, d_fit = pop[i].copy(), f
        if t == 0 or (t + 1) % 25 == 0:
            print(f"Generation {t+1:>3}: best weight = {a_fit:.6f}")
    return alpha, a_fit

best, w = gwo()
print("\nOptimal (d, D, N):", np.round(best, 6))
print(f"Minimum Weight: {w:.6f}")
