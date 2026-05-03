import random
import json
import os
import time
import matplotlib.pyplot as plt
from src.ga import GeneticAlgorithm, TournamentSelection, OnePointCrossover, BitFlipMutation

# Shared problems setup ensuring reproducibility
random.seed(42)
KNAPSACK_W = [random.randint(1, 50) for _ in range(100)]
KNAPSACK_V = [random.randint(10, 100) for _ in range(100)]
KNAPSACK_CAP = sum(KNAPSACK_W) * 0.4

def onemax_fitness(bits): 
    return sum(bits)

def knapsack_fitness(bits):
    weight = sum(w * b for w, b in zip(KNAPSACK_W, bits))
    value = sum(v * b for v, b in zip(KNAPSACK_V, bits))
    return value if weight <= KNAPSACK_CAP else 0

def plot_and_save(history, title, filename):
    plt.figure()
    plt.plot(history)
    plt.title(title)
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    os.makedirs('reports', exist_ok=True)
    plt.savefig(f'reports/{filename}')
    plt.close()

if __name__ == "__main__":
    random.seed(42) # Ensure exact reproducibility
    
    selection = TournamentSelection(k=3)
    crossover = OnePointCrossover(prob=0.9)
    mutation = BitFlipMutation(prob=1/100)
    
    # Run OneMax Problem
    start_time = time.time()
    ga_onemax = GeneticAlgorithm(onemax_fitness, selection, crossover, mutation)
    best_onemax, hist_onemax = ga_onemax.run()
    onemax_time = time.time() - start_time
    
    # Run Knapsack Problem
    start_time = time.time()
    ga_knapsack = GeneticAlgorithm(knapsack_fitness, selection, crossover, mutation)
    best_knapsack, hist_knapsack = ga_knapsack.run()
    knapsack_time = time.time() - start_time
    
    # Generate Reports with exact filenames
    plot_and_save(hist_onemax, "OneMax Convergence - OOP", "onemax_curve.png")
    plot_and_save(hist_knapsack, "Knapsack Convergence - OOP", "knapsack_curve.png")
    
    results = {
        "onemax": {"best_fitness": best_onemax.fitness, "runtime": onemax_time, "history": hist_onemax},
        "knapsack": {"best_fitness": best_knapsack.fitness, "runtime": knapsack_time, "history": hist_knapsack}
    }
    
    with open('reports/results_oop.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("OOP Run Complete. Check the 'reports' directory.")