import random, math

random.seed(11)

cities = [(0, 0), (0, 3), (4, 3), (4, 0)]
names = ['A', 'B', 'C', 'D']

def calculate_distance(c1, c2):
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)

N_C, N_A, MAX_ITER = 4, 5, 20
ALPHA, BETA, RHO, Q, INIT_PH = 1.0, 2.0, 0.5, 100.0, 1.0

distance = [[calculate_distance(cities[i], cities[j]) for j in range(N_C)] for i in range(N_C)]
pheromone = [[INIT_PH] * N_C for _ in range(N_C)]
best_tour, best_length = None, float('inf')

for it in range(1, MAX_ITER + 1):
    ant_tours, ant_lengths = [], []
    for ant in range(N_A):
        c = random.randint(0, N_C - 1)
        tour, visited = [c], {c}
        while len(visited) < N_C:
            probs, total = [], 0.0
            for nxt in range(N_C):
                if nxt not in visited:
                    tau = pheromone[c][nxt] ** ALPHA
                    eta = (1.0 / distance[c][nxt]) ** BETA
                    probs.append((nxt, tau * eta)); total += tau * eta
            r, cum, chosen = random.uniform(0, total), 0.0, probs[-1][0]
            for city, p in probs:
                cum += p
                if r <= cum:
                    chosen = city; break
            tour.append(chosen); visited.add(chosen); c = chosen
        length = sum(distance[tour[i]][tour[(i + 1) % N_C]] for i in range(N_C))
        ant_tours.append(tour); ant_lengths.append(length)
        if length < best_length:
            best_length, best_tour = length, tour[:]
    for i in range(N_C):                       # evaporation
        for j in range(N_C):
            pheromone[i][j] *= (1.0 - RHO)
    for k in range(N_A):                       # deposit
        deposit = Q / ant_lengths[k]
        for i in range(N_C):
            c1, c2 = ant_tours[k][i], ant_tours[k][(i + 1) % N_C]
            pheromone[c1][c2] += deposit
            pheromone[c2][c1] += deposit
    if it == 1 or it % 5 == 0:
        print(f"Iteration {it:>2}: best length so far = {best_length:.2f}")

s = best_tour.index(0)
best_tour = best_tour[s:] + best_tour[:s]
print("\nANT COLONY OPTIMIZATION FOR TSP")
print("Best Tour    :", " -> ".join(names[i] for i in best_tour + [best_tour[0]]))
print("Best Distance:", round(best_length, 2))
