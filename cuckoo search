import numpy as np
import math

np.random.seed(8)

POP_SIZE, PA, MAX_GEN, DIM = 15, 0.25, 200, 2
ALPHA, LAMBDA = 0.01, 1.5
LB, UB = 0.0, math.pi

def michalewicz2d(x, y, m=10):
    term1 = math.sin(x) * (math.sin(x ** 2 / math.pi)) ** (2 * m)
    term2 = math.sin(y) * (math.sin(2 * y ** 2 / math.pi)) ** (2 * m)
    return -(term1 + term2)

def get_levy_step(lam, dim):
    sigma_u = (math.gamma(1 + lam) * math.sin(math.pi * lam / 2) /
               (math.gamma((1 + lam) / 2) * lam * 2 ** ((lam - 1) / 2))) ** (1 / lam)
    u = np.random.normal(0, sigma_u, dim)
    v = np.random.normal(0, 1, dim)
    return u / (np.abs(v) ** (1 / lam))

def f(n): return michalewicz2d(n[0], n[1])

nests = np.random.uniform(LB, UB, (POP_SIZE, DIM))
fitness = np.array([f(n) for n in nests])
best_idx = int(np.argmin(fitness))
best_nest, best_fitness = nests[best_idx].copy(), fitness[best_idx]

for gen in range(MAX_GEN):
    for i in range(POP_SIZE):                       # Levy flight phase
        step_size = get_levy_step(LAMBDA, DIM)
        new_nest = nests[i] + ALPHA * step_size * (nests[i] - best_nest)
        new_nest = np.clip(new_nest, LB, UB)
        new_fit = f(new_nest)
        j = np.random.randint(0, POP_SIZE)
        if new_fit < fitness[j]:
            nests[j], fitness[j] = new_nest, new_fit
    for i in range(POP_SIZE):                       # discovery / abandon phase
        if np.random.uniform(0, 1) > PA:
            r1, r2 = np.random.randint(0, POP_SIZE), np.random.randint(0, POP_SIZE)
            step = np.random.uniform(0, 1) * (nests[r1] - nests[r2])
            new_nest = np.clip(nests[i] + step, LB, UB)
            new_fit = f(new_nest)
            if new_fit < fitness[i]:
                nests[i], fitness[i] = new_nest, new_fit
    idx = int(np.argmin(fitness))
    if fitness[idx] < best_fitness:
        best_fitness, best_nest = fitness[idx], nests[idx].copy()
    if gen == 0 or (gen + 1) % 25 == 0:
        print(f"Generation {gen+1:>3}: best fitness = {best_fitness:.6f}")

print("\nBest solution (x, y):", np.round(best_nest, 6))
print(f"Global minimum of Michalewicz function: {best_fitness:.6f}")
