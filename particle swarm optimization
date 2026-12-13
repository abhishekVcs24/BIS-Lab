import random

random.seed(7)

# Minimise f(x, y) = x^2 + y^2 , x, y in [-5, 5]
def fitness_function(position):
    return position[0] * position[0] + position[1] * position[1]

def particle_swarm_optimization():
    num_particles, max_iter = 25, 30
    w, c1, c2 = 0.5, 1.5, 1.5
    bound_low, bound_high = -5.0, 5.0

    positions = [[random.uniform(bound_low, bound_high) for _ in range(2)] for _ in range(num_particles)]
    velocities = [[random.uniform(-1.0, 1.0) for _ in range(2)] for _ in range(num_particles)]
    p_best_position = [p[:] for p in positions]
    p_best_score = [fitness_function(p) for p in positions]

    g_best_idx = p_best_score.index(min(p_best_score))
    g_best_position = p_best_position[g_best_idx][:]
    g_best_score = p_best_score[g_best_idx]

    print(f"{'Iter':<6}{'Best x':<12}{'Best y':<12}{'Best Fitness'}")
    for it in range(1, max_iter + 1):
        for i in range(num_particles):
            current = fitness_function(positions[i])
            if current < p_best_score[i]:
                p_best_score[i] = current
                p_best_position[i] = positions[i][:]
            if current < g_best_score:
                g_best_score = current
                g_best_position = positions[i][:]
        for i in range(num_particles):
            r1, r2 = random.uniform(0, 1), random.uniform(0, 1)
            for d in range(2):
                velocities[i][d] = (w * velocities[i][d]
                                    + c1 * r1 * (p_best_position[i][d] - positions[i][d])
                                    + c2 * r2 * (g_best_position[d] - positions[i][d]))
                positions[i][d] += velocities[i][d]
                positions[i][d] = max(bound_low, min(bound_high, positions[i][d]))
        if it == 1 or it % 5 == 0:
            print(f"{it:<6}{g_best_position[0]:<12.6f}{g_best_position[1]:<12.6f}{g_best_score:.8f}")
    return g_best_position, g_best_score

pos, score = particle_swarm_optimization()
print("\nOptimization Complete!")
print(f"Global best position (x, y): ({pos[0]:.6f}, {pos[1]:.6f})")
print(f"Minimum fitness f(x, y): {score:.8f}")
