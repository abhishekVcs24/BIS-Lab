import random

random.seed(21)

# Minimise f(x) = x^2 on a 1-D ring of cells; each cell talks only to its left/right neighbours
def evaluate_fitness(p):
    return p * p

GRID_SIZE, MAX_ITERATIONS, LEARNING_RATE = 10, 50, 0.1

grid = [random.uniform(-10, 10) for _ in range(GRID_SIZE)]
print("Initial cells:", [round(c, 3) for c in grid])
print()
for it in range(1, MAX_ITERATIONS + 1):
    fitness = [evaluate_fitness(c) for c in grid]
    new_grid = []
    for i in range(GRID_SIZE):                      # synchronous update
        left, right = grid[(i - 1) % GRID_SIZE], grid[(i + 1) % GRID_SIZE]
        best_neighbor = min((left, right), key=evaluate_fitness)
        new_pos = grid[i] + LEARNING_RATE * (best_neighbor - grid[i])
        new_pos += random.gauss(0, 0.1)             # small random step (exploration)
        new_grid.append(new_pos)
    grid = new_grid
    if it == 1 or it % 10 == 0:
        b = min(grid, key=evaluate_fitness)
        print(f"Iteration {it:>2}: best x = {b:>9.5f}, f(x) = {evaluate_fitness(b):.6f}")

best = min(grid, key=evaluate_fitness)
print("\nFinal cells:", [round(c, 3) for c in grid])
print(f"Best cell position: {best:.5f}")
print(f"Best fitness f(x) : {evaluate_fitness(best):.6f}")
