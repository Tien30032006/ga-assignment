import random

# Pure functions, Immutable data structures (tuples)
def generate_population(size, length=100):
    return tuple(tuple(random.randint(0, 1) for _ in range(length)) for _ in range(size))

def evaluate_population(population, fitness_func):
    return tuple(map(fitness_func, population))

def tournament_selection(population, fitnesses, k=3):
    participants = random.sample(list(zip(population, fitnesses)), k)
    best = max(participants, key=lambda x: x[1])
    return best[0]

def crossover(p1, p2, prob=0.9):
    if random.random() > prob: return p1, p2
    pt = random.randint(1, len(p1) - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]

def mutate(ind, prob=0.01):
    return tuple(1 - bit if random.random() < prob else bit for bit in ind)

def next_generation(population, fitnesses, elitism=2, crossover_prob=0.9, mutation_prob=0.01):
    pop_fit = sorted(zip(population, fitnesses), key=lambda x: x[1], reverse=True)
    next_gen = [x[0] for x in pop_fit[:elitism]]
    
    while len(next_gen) < len(population):
        p1 = tournament_selection(population, fitnesses)
        p2 = tournament_selection(population, fitnesses)
        o1, o2 = crossover(p1, p2, crossover_prob)
        next_gen.extend([mutate(o1, mutation_prob), mutate(o2, mutation_prob)])
        
    return tuple(next_gen[:len(population)])

def run_ga(fitness_func, pop_size=100, length=100, generations=300):
    pop = generate_population(pop_size, length)
    history = []
    
    for _ in range(generations):
        fitnesses = evaluate_population(pop, fitness_func)
        best_fit = max(fitnesses)
        history.append(best_fit)
        pop = next_generation(pop, fitnesses, mutation_prob=1.0/length)
        
    final_fitnesses = evaluate_population(pop, fitness_func)
    best_ind = max(zip(pop, final_fitnesses), key=lambda x: x[1])
    return best_ind, history