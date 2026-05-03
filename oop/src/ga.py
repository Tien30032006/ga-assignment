import random
from abc import ABC, abstractmethod
import copy

# --- Abstractions ---
class SelectionStrategy(ABC):
    @abstractmethod
    def select(self, population): pass

class CrossoverStrategy(ABC):
    @abstractmethod
    def crossover(self, parent1, parent2): pass

class MutationStrategy(ABC):
    @abstractmethod
    def mutate(self, chromosome): pass

# --- Components ---
class Chromosome:
    def __init__(self, bits):
        self._bits = bits
        self._fitness = None

    @property
    def bits(self): return self._bits
    
    @property
    def fitness(self): return self._fitness
    
    @fitness.setter
    def fitness(self, val): self._fitness = val

class TournamentSelection(SelectionStrategy):
    def __init__(self, k=3): self.k = k
    
    def select(self, population):
        tournament = random.sample(population.individuals, self.k)
        return max(tournament, key=lambda ind: ind.fitness)

class OnePointCrossover(CrossoverStrategy):
    def __init__(self, prob=0.9): self.prob = prob
    
    def crossover(self, parent1, parent2):
        if random.random() > self.prob:
            return Chromosome(copy.deepcopy(parent1.bits)), Chromosome(copy.deepcopy(parent2.bits))
        
        pt = random.randint(1, len(parent1.bits) - 1)
        b1 = parent1.bits[:pt] + parent2.bits[pt:]
        b2 = parent2.bits[:pt] + parent1.bits[pt:]
        return Chromosome(b1), Chromosome(b2)

class BitFlipMutation(MutationStrategy):
    def __init__(self, prob=None): self.prob = prob
    
    def mutate(self, chromosome):
        p = self.prob if self.prob is not None else 1.0 / len(chromosome.bits)
        if p <= 0.0:
            return Chromosome(chromosome.bits.copy())
        new_bits = [1 - bit if random.random() < p else bit for bit in chromosome.bits]
        return Chromosome(new_bits)

class Population:
    def __init__(self, size, length=100):
        self.individuals = [Chromosome([random.randint(0, 1) for _ in range(length)]) for _ in range(size)]

# --- Main Engine ---
class GeneticAlgorithm:
    def __init__(self, fitness_func, selection, crossover, mutation, pop_size=100, elitism=2):
        self.fitness_func = fitness_func
        self.selection = selection
        self.crossover = crossover
        self.mutation = mutation
        self.pop_size = pop_size
        self.elitism = elitism

    def evaluate(self, population):
        for ind in population.individuals:
            if ind.fitness is None:
                ind.fitness = self.fitness_func(ind.bits)

    def run(self, generations=300):
        pop = Population(self.pop_size)
        history = []
        
        for _ in range(generations):
            self.evaluate(pop)
            pop.individuals.sort(key=lambda x: x.fitness, reverse=True)
            best_fitness = pop.individuals[0].fitness
            history.append(best_fitness)
            
            # Elitism
            next_gen = pop.individuals[:self.elitism]
            
            while len(next_gen) < self.pop_size:
                p1 = self.selection.select(pop)
                p2 = self.selection.select(pop)
                o1, o2 = self.crossover.crossover(p1, p2)
                next_gen.extend([self.mutation.mutate(o1), self.mutation.mutate(o2)])
                
            pop.individuals = next_gen[:self.pop_size]
            
        self.evaluate(pop)
        pop.individuals.sort(key=lambda x: x.fitness, reverse=True)
        return pop.individuals[0], history