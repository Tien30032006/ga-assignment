import random
import json
import os
import time
import matplotlib.pyplot as plt
from src.ga import run_ga

# Shared problems setup ensuring reproducibility
random.seed(42)
KNAPSACK_W = tuple(random.randint(1, 50) for _ in range(100))
KNAPSACK_V = tuple(random.randint(10, 100) for _ in range(100))
KNAPSACK_CAP = sum(KNAPSACK_W) * 0.4

def onemax_fitness(bits): 
    return sum(bits)

def knapsack_fitness(bits):
    weight = sum(map(lambda wb: wb[0]*wb[1], zip(KNAPSACK_W, bits)))
    value = sum(map(lambda vb: vb[0]*vb[1], zip(KNAPSACK_V, bits)))
    return value if weight <= KNAPSACK_CAP else 0

def plot_combined(history_fp, title, filename, problem_key):
    plt.figure()
    
    # Vẽ đường của FP (màu xanh lục, nét liền)
    plt.plot(history_fp, label='FP Convergence', color='#2ca02c', linewidth=2)
    
    # Thử đọc data của OOP từ file JSON đã lưu trước đó
    try:
        with open('reports/results_oop.json', 'r') as f:
            oop_data = json.load(f)
            history_oop = oop_data[problem_key]['history']
            # Vẽ đường của OOP (màu cam, nét đứt để dễ phân biệt)
            plt.plot(history_oop, label='OOP Convergence', color='#ff7f0e', linestyle='--', linewidth=2)
    except FileNotFoundError:
        pass # Nếu chưa chạy OOP thì thôi, chỉ vẽ FP
        
    plt.title(title)
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.legend(loc="lower right") # Thêm chú thích vào góc phải dưới
    plt.grid(True, linestyle=':', alpha=0.6) # Thêm lưới cho dễ nhìn
    
    os.makedirs('reports', exist_ok=True)
    plt.savefig(f'reports/{filename}')
    plt.close()

if __name__ == "__main__":
    random.seed(42) # Ensure exact reproducibility
    
    # Run OneMax Problem
    start_time = time.time()
    best_onemax, hist_onemax = run_ga(onemax_fitness)
    onemax_time = time.time() - start_time
    
    # Run Knapsack Problem
    start_time = time.time()
    best_knapsack, hist_knapsack = run_ga(knapsack_fitness)
    knapsack_time = time.time() - start_time
    
    # Generate Combined Reports
    plot_combined(hist_onemax, "OneMax Convergence: OOP vs FP", "onemax_curve.png", "onemax")
    plot_combined(hist_knapsack, "Knapsack Convergence: OOP vs FP", "knapsack_curve.png", "knapsack")
    
    results = {
        "onemax": {"best_fitness": best_onemax[1], "runtime": onemax_time, "history": hist_onemax},
        "knapsack": {"best_fitness": best_knapsack[1], "runtime": knapsack_time, "history": hist_knapsack}
    }
    
    with open('reports/results_fp.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("FP Run Complete. Check the 'reports' directory for the combined plots!")