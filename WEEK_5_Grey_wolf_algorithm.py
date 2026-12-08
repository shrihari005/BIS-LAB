import numpy as np

def objective_function(position):
    x, y = position[0], position[1]
    return np.sin(x) * np.cos(y) + (x**2 + y**2) / 20.0

def grey_wolf_optimizer(obj_func, bounds, num_wolves=20, max_iter=100):
    dim = len(bounds)
    lower_bound = np.array([b[0] for b in bounds])
    upper_bound = np.array([b[1] for b in bounds])

    wolves_pos = np.random.uniform(lower_bound, upper_bound, (num_wolves, dim))

    alpha_pos = np.zeros(dim)
    alpha_score = float("inf")

    beta_pos = np.zeros(dim)
    beta_score = float("inf")

    delta_pos = np.zeros(dim)
    delta_score = float("inf")

    for t in range(max_iter):
        for i in range(num_wolves):
            wolves_pos[i] = np.clip(wolves_pos[i], lower_bound, upper_bound)
            fitness = obj_func(wolves_pos[i])

            if fitness < alpha_score:
                delta_score = beta_score
                delta_pos = beta_pos.copy()
                beta_score = alpha_score
                beta_pos = alpha_pos.copy()
                alpha_score = fitness
                alpha_pos = wolves_pos[i].copy()

            elif fitness < beta_score:
                delta_score = beta_score
                delta_pos = beta_pos.copy()
                beta_score = fitness
                beta_pos = wolves_pos[i].copy()

            elif fitness < delta_score:
                delta_score = fitness
                delta_pos = wolves_pos[i].copy()

        a = 2 - t * (2 / max_iter)

        for i in range(num_wolves):
            for j in range(dim):
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - wolves_pos[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha

                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - wolves_pos[i, j])
                X2 = beta_pos[j] - A2 * D_beta

                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - wolves_pos[i, j])
                X3 = delta_pos[j] - A3 * D_delta

                wolves_pos[i, j] = (X1 + X2 + X3) / 3.0

    return alpha_pos, alpha_score

bounds = [(-10, 10), (-10, 10)]
best_coords, min_cost = grey_wolf_optimizer(objective_function, bounds, num_wolves=30, max_iter=50)

print("--- Optimization Results ---")
print(f"Optimal Drone Coordinates (X, Y): {best_coords}")
print(f"Minimized Cost Value: {min_cost:.4f}")
