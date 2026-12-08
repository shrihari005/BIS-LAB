import random


def allocation_fitness(schedule):
    staff_per_shift = [0] * 3
    for employee_id, shift in enumerate(schedule):
        staff_per_shift[shift] += 1

    required_staff = [12, 10, 8]
    understaffing_penalty = 0

    for i in range(3):
        if staff_per_shift[i] < required_staff[i]:
            understaffing_penalty += (required_staff[i] - staff_per_shift[i]) * 100

    overstaffing_penalty = 0
    for i in range(3):
        if staff_per_shift[i] > required_staff[i]:
            overstaffing_penalty += (staff_per_shift[i] - required_staff[i]) * 10

    total_cost = understaffing_penalty + overstaffing_penalty
    return total_cost


def optimize_hospital_staff():
    num_staff = 32
    pop_size = 50
    generations = 100
    mutation_rate = 0.15

    population = [
        [random.randint(0, 2) for _ in range(num_staff)] for _ in range(pop_size)
    ]

    for _ in range(generations):
        population = sorted(population, key=allocation_fitness)

        next_generation = list(population[:10])

        while len(next_generation) < pop_size:
            p1 = random.choice(population[:20])
            p2 = random.choice(population[:20])

            child = [
                p1[i] if random.random() < 0.5 else p2[i] for i in range(num_staff)
            ]

            for i in range(num_staff):
                if random.random() < mutation_rate:
                    child[i] = random.randint(0, 2)

            next_generation.append(child)

        population = next_generation

    population = sorted(population, key=allocation_fitness)
    best_schedule = population[0]

    return best_schedule, allocation_fitness(best_schedule)


best_alloc, final_penalty = optimize_hospital_staff()
print(f"Final Schedule (Shift 0, 1, or 2 for each employee): {best_alloc}")
print(f"Shift 0 count: {best_alloc.count(0)} (Target: 12)")
print(f"Shift 1 count: {best_alloc.count(1)} (Target: 10)")
print(f"Shift 2 count: {best_alloc.count(2)} (Target: 8)")
print(f"Total Schedule Penalty Score: {final_penalty}")
