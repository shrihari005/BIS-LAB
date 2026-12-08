import numpy as np

PATIENTS = np.array([
    [0.85, 0.80, 0.70, 1],
    [0.90, 0.75, 0.85, 1],
    [0.78, 0.88, 0.65, 1],
    [0.95, 0.92, 0.80, 1],
    [0.72, 0.82, 0.75, 1],
    [0.82, 0.79, 0.68, 1],
    [0.30, 0.40, 0.25, 0],
    [0.25, 0.35, 0.30, 0],
    [0.45, 0.50, 0.35, 0],
    [0.35, 0.42, 0.20, 0],
    [0.50, 0.45, 0.40, 0],
    [0.20, 0.30, 0.28, 0]
])

G_DATA = PATIENTS[:, 0]
B_DATA = PATIENTS[:, 1]
A_DATA = PATIENTS[:, 2]
Y_TRUE = PATIENTS[:, 3]

OPERATORS = ['+', '-', '*']
TERMINALS = ['g', 'b', 'a', '1', '2']
HEAD_LEN = 5
TAIL_LEN = HEAD_LEN + 1
GENE_LEN = HEAD_LEN + TAIL_LEN

POP_SIZE = 60
GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.15

np.random.seed(42)

def random_gene():
    head = [np.random.choice(OPERATORS + TERMINALS) for _ in range(HEAD_LEN)]
    tail = [np.random.choice(TERMINALS) for _ in range(TAIL_LEN)]
    return head + tail

def express_gene(gene):
    idx = 0
    def decode():
        nonlocal idx
        symbol = gene[idx]
        idx += 1
        if symbol in OPERATORS:
            left = decode()
            right = decode()
            return f"({left} {symbol} {right})"
        return symbol
    return decode()

def fitness_function(gene):
    expr = express_gene(gene)
    try:
        g, b, a = G_DATA, B_DATA, A_DATA
        scores = np.array(eval(expr), dtype=float)
        if scores.ndim == 0:
            scores = np.full_like(Y_TRUE, scores)
        predictions = (scores > 0).astype(int)
        accuracy = np.mean(predictions == Y_TRUE)
        simplicity_bonus = 0.001 * (1.0 / len(expr))
        return accuracy + simplicity_bonus
    except Exception:
        return 0.0

population = [random_gene() for _ in range(POP_SIZE)]

best_gene = None
best_expr = ""
best_fitness = -1.0

for gen in range(GENERATIONS):
    fitness_values = [fitness_function(ind) for ind in population]

    gen_best_idx = int(np.argmax(fitness_values))
    if fitness_values[gen_best_idx] > best_fitness:
        best_fitness = fitness_values[gen_best_idx]
        best_gene = population[gen_best_idx].copy()
        best_expr = express_gene(best_gene)

    if best_fitness >= 1.0:
        break

    new_population = [best_gene.copy()]

    while len(new_population) < POP_SIZE:
        i1, i2 = np.random.choice(POP_SIZE, 2, replace=False)
        p1 = population[i1] if fitness_values[i1] > fitness_values[i2] else population[i2]

        i3, i4 = np.random.choice(POP_SIZE, 2, replace=False)
        p2 = population[i3] if fitness_values[i3] > fitness_values[i4] else population[i4]

        if np.random.rand() < CROSSOVER_RATE:
            pt = np.random.randint(1, GENE_LEN)
            c1 = p1[:pt] + p2[pt:]
            c2 = p2[:pt] + p1[pt:]
        else:
            c1, c2 = p1.copy(), p2.copy()

        for child in (c1, c2):
            for pos in range(GENE_LEN):
                if np.random.rand() < MUTATION_RATE:
                    if pos < HEAD_LEN:
                        child[pos] = np.random.choice(OPERATORS + TERMINALS)
                    else:
                        child[pos] = np.random.choice(TERMINALS)
            if len(new_population) < POP_SIZE:
                new_population.append(child)

    population = new_population

g, b, a = G_DATA, B_DATA, A_DATA
final_scores = np.array(eval(best_expr), dtype=float)
if final_scores.ndim == 0:
    final_scores = np.full_like(Y_TRUE, final_scores)
final_acc = np.mean((final_scores > 0).astype(int) == Y_TRUE) * 100

print("=== DISCOVERED DISEASE RISK FORMULA ===")
print(f"Best Gene Sequence      : {best_gene}")
print(f"Expressed Risk Equation : f(g, b, a) = {best_expr}")
print(f"Diagnostic Accuracy     : {final_acc:.2f}%")
