import numpy as np
from concurrent.futures import ThreadPoolExecutor

CITY_SIZE = 20.0
NUM_STATIONS = 3

HOTSPOTS = np.array([
    [3.0,  4.0,  10],
    [4.5,  6.0,   8],
    [10.0, 10.0, 15],
    [11.5, 9.0,  12],
    [16.0, 15.0,  9],
    [15.0, 17.0,  7],
    [17.0, 4.0,   6],
    [2.0,  16.0,  5]
])

def fitness_function(stations):
    total_weighted_dist = 0.0
    for hx, hy, weight in HOTSPOTS:
        distances = np.sqrt((stations[:, 0] - hx)**2 + (stations[:, 1] - hy)**2)
        nearest_dist = np.min(distances)
        total_weighted_dist += weight * nearest_dist
    return total_weighted_dist

GRID_ROWS, GRID_COLS = 6, 6
MAX_ITER = 100
ALPHA = 0.5

np.random.seed(42)

grid = np.random.uniform(0, CITY_SIZE, size=(GRID_ROWS, GRID_COLS, NUM_STATIONS, 2))
fitness_grid = np.zeros((GRID_ROWS, GRID_COLS))

def eval_cell(coords):
    i, j = coords
    return i, j, fitness_function(grid[i, j])

all_coords = [(i, j) for i in range(GRID_ROWS) for j in range(GRID_COLS)]

with ThreadPoolExecutor() as executor:
    for i, j, fit in executor.map(eval_cell, all_coords):
        fitness_grid[i, j] = fit

best_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
best_stations = grid[best_idx].copy()
best_fitness = fitness_grid[best_idx]

print(f"Initial Best Weighted Distance: {best_fitness:.2f} km")

def update_cell(coords):
    i, j = coords
    neighbors = [
        ((i - 1) % GRID_ROWS, j),
        ((i + 1) % GRID_ROWS, j),
        (i, (j - 1) % GRID_COLS),
        (i, (j + 1) % GRID_COLS)
    ]
    best_neighbor_pos = min(neighbors, key=lambda pos: fitness_grid[pos])
    local_best_stations = grid[best_neighbor_pos]

    r = np.random.rand(NUM_STATIONS, 2)
    noise = np.random.normal(0, 0.2, size=(NUM_STATIONS, 2))
    candidate = grid[i, j] + ALPHA * r * (local_best_stations - grid[i, j]) + noise
    candidate = np.clip(candidate, 0, CITY_SIZE)

    candidate_fit = fitness_function(candidate)

    if candidate_fit < fitness_grid[i, j]:
        return i, j, candidate, candidate_fit
    return i, j, grid[i, j], fitness_grid[i, j]

for t in range(1, MAX_ITER + 1):
    new_grid = np.empty_like(grid)
    new_fitness_grid = np.empty_like(fitness_grid)

    with ThreadPoolExecutor() as executor:
        results = executor.map(update_cell, all_coords)
        for i, j, updated_stations, updated_fit in results:
            new_grid[i, j] = updated_stations
            new_fitness_grid[i, j] = updated_fit

    grid = new_grid
    fitness_grid = new_fitness_grid

    curr_best_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
    if fitness_grid[curr_best_idx] < best_fitness:
        best_fitness = fitness_grid[curr_best_idx]
        best_stations = grid[curr_best_idx].copy()

print("\n=== OPTIMAL AMBULANCE STATION PLACEMENT ===")
print(f"Final Minimized Weighted Distance : {best_fitness:.2f} km")
for idx, (sx, sy) in enumerate(best_stations, start=1):
    print(f"Ambulance Station {idx}               : ({sx:.2f} km, {sy:.2f} km)")
