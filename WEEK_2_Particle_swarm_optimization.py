import random


def catchment_efficiency_fitness(position):
    x, y = position
    if not (0 <= x <= 100 and 0 <= y <= 100):
        return 1e9

    roof_center_x, roof_center_y = 50, 50
    downspout_x, downspout_y = 20, 20

    distance_to_downspout = ((x - downspout_x) ** 2 + (y - downspout_y) ** 2) ** 0.5
    distance_to_house = ((x - roof_center_x) ** 2 + (y - roof_center_y) ** 2) ** 0.5

    if distance_to_house < 15:
        return 1e9

    return distance_to_downspout + (100 / (distance_to_house + 1e-5))


def optimize_tank_placement():
    num_particles = 40
    dimensions = 2
    max_iter = 150
    w = 0.5
    c1 = 1.5
    c2 = 1.5

    positions = [
        [random.uniform(0, 100), random.uniform(0, 100)]
        for _ in range(num_particles)
    ]
    velocities = [
        [random.uniform(-2, 2), random.uniform(-2, 2)]
        for _ in range(num_particles)
    ]

    p_best_pos = list(positions)
    p_best_fit = [catchment_efficiency_fitness(p) for p in positions]

    g_best_fit = min(p_best_fit)
    g_best_pos = list(p_best_pos[p_best_fit.index(g_best_fit)])

    for _ in range(max_iter):
        for i in range(num_particles):
            fit = catchment_efficiency_fitness(positions[i])

            if fit < p_best_fit[i]:
                p_best_fit[i] = fit
                p_best_pos[i] = list(positions[i])

                if fit < g_best_fit:
                    g_best_fit = fit
                    g_best_pos = list(positions[i])

        for i in range(num_particles):
            for d in range(dimensions):
                r1, r2 = random.random(), random.random()
                cognitive = c1 * r1 * (p_best_pos[i][d] - positions[i][d])
                social = c2 * r2 * (g_best_pos[d] - positions[i][d])
                velocities[i][d] = w * velocities[i][d] + cognitive + social
                positions[i][d] += velocities[i][d]

                if d == 0:
                    positions[i][d] = max(0, min(100, positions[i][d]))
                else:
                    positions[i][d] = max(0, min(100, positions[i][d]))

    return g_best_pos, g_best_fit


best_coords, best_score = optimize_tank_placement()
print(f"Optimal Tank Coordinates (X, Y): {best_coords}")
print(f"Minimized Cost/Distance Score: {best_score}")

