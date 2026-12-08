import numpy as np
import random
import matplotlib.pyplot as plt

class WarehousePickingCS:
    def __init__(self, num_shelves=12, nest_size=20, pa=0.25, max_iter=200):
        self.num_shelves = num_shelves
        self.nest_size = nest_size
        self.pa = pa
        self.max_iter = max_iter
        np.random.seed(42)
        random.seed(42)
        self.coords = np.random.rand(self.num_shelves, 2) * 100
        self.dist_matrix = self.compute_distance_matrix()

    def compute_distance_matrix(self):
        matrix = np.zeros((self.num_shelves, self.num_shelves))
        for i in range(self.num_shelves):
            for j in range(self.num_shelves):
                matrix[i, j] = np.linalg.norm(self.coords[i] - self.coords[j])
        return matrix

    def fitness(self, tour):
        full_tour = [0] + list(tour) + [0]
        total_dist = 0
        for i in range(len(full_tour) - 1):
            total_dist += self.dist_matrix[full_tour[i], full_tour[i+1]]
        return total_dist

    def generate_random_tour(self):
        shelves = list(range(1, self.num_shelves))
        random.shuffle(shelves)
        return shelves

    def levy_flight_step(self, tour, best_tour):
        new_tour = list(tour)
        u = np.random.normal(0, 1)
        v = np.random.normal(0, 1)
        step = u / (abs(v) ** (1 / 1.5))
        num_mutations = max(1, min(int(abs(step)), self.num_shelves // 2))

        for _ in range(num_mutations):
            i, j = random.sample(range(len(new_tour)), 2)
            new_tour[i], new_tour[j] = new_tour[j], new_tour[i]

        if random.random() > 0.5:
            idx = random.randint(0, len(new_tour) - 2)
            target_val = best_tour[idx]
            curr_idx = new_tour.index(target_val)
            new_tour[idx], new_tour[curr_idx] = new_tour[curr_idx], new_tour[idx]

        return new_tour

    def optimize(self):
        nests = [self.generate_random_tour() for _ in range(self.nest_size)]
        fitness_values = [self.fitness(n) for n in nests]

        best_idx = np.argmin(fitness_values)
        global_best_tour = list(nests[best_idx])
        global_best_fitness = fitness_values[best_idx]

        for iteration in range(self.max_iter):
            for i in range(self.nest_size):
                new_cuckoo = self.levy_flight_step(nests[i], global_best_tour)
                new_fit = self.fitness(new_cuckoo)

                j = random.randint(0, self.nest_size - 1)
                if new_fit < fitness_values[j]:
                    nests[j] = new_cuckoo
                    fitness_values[j] = new_fit

            sorted_indices = np.argsort(fitness_values)
            num_abandon = int(self.nest_size * self.pa)

            for idx in sorted_indices[-num_abandon:]:
                nests[idx] = self.generate_random_tour()
                fitness_values[idx] = self.fitness(nests[idx])

            current_best_idx = np.argmin(fitness_values)
            if fitness_values[current_best_idx] < global_best_fitness:
                global_best_fitness = fitness_values[current_best_idx]
                global_best_tour = list(nests[current_best_idx])

        final_route = [0] + global_best_tour + [0]
        return final_route, global_best_fitness

if __name__ == "__main__":
    optimizer = WarehousePickingCS(num_shelves=12, nest_size=25, pa=0.2, max_iter=250)
    best_route, shortest_distance = optimizer.optimize()
    print(f"Route: {best_route}")
    print(f"Distance: {shortest_distance:.2f}")

    
x_coords = optimizer.coords[:, 0]
y_coords = optimizer.coords[:, 1]

plt.figure(figsize=(10, 8))

for i in range(optimizer.nest_size):
    pass

best_x = [optimizer.coords[node, 0] for node in best_route]
best_y = [optimizer.coords[node, 1] for node in best_route]

plt.scatter(x_coords, y_coords, color='red', s=100, zorder=5, label='Shelves')
plt.scatter(x_coords[0], y_coords[0], color='blue', s=200, marker='*', zorder=6, label='Depot / Packing Station')

for idx, (x, y) in enumerate(zip(x_coords, y_coords)):
    plt.text(x + 1, y + 1, f"{idx}", fontsize=12, fontweight='bold')

plt.plot(best_x, best_y, color='darkorange', linewidth=3, linestyle='-', marker='o', label=f'Best Route (Dist: {shortest_distance:.2f})')

plt.title('Warehouse Picking Optimization: Best Route Highlighted', fontsize=14)
plt.xlabel('X Dimension (meters)')
plt.ylabel('Y Dimension (meters)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.show()

print(f"Optimal Sequence: {' -> '.join(map(str, best_route))}")
print(f"Shortest Route Distance: {shortest_distance:.2f} meters")
