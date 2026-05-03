import unittest
import random
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ga import (
    Chromosome, Population, TournamentSelection, 
    OnePointCrossover, BitFlipMutation, GeneticAlgorithm
)

class TestOOPGA(unittest.TestCase):
    def setUp(self):
        random.seed(42)

    def test_fitness_evaluation(self):
        c1 = Chromosome([1, 1, 0, 0, 1])
        c2 = Chromosome([0, 0, 0, 0, 0])
        pop = Population(0) 
        pop.individuals = [c1, c2]
        
        ga = GeneticAlgorithm(sum, None, None, None, pop_size=2)
        ga.evaluate(pop)
        
        self.assertEqual(pop.individuals[0].fitness, 3)
        self.assertEqual(pop.individuals[1].fitness, 0)

    def test_selection(self):
        pop = Population(0)
        c1, c2, c3 = Chromosome([0]), Chromosome([1]), Chromosome([0])
        c1.fitness, c2.fitness, c3.fitness = 10, 50, 20
        pop.individuals = [c1, c2, c3]
        
        selector = TournamentSelection(k=3)
        self.assertEqual(selector.select(pop).fitness, 50)

    def test_crossover(self):
        crossover = OnePointCrossover(prob=1.0)
        p1, p2 = Chromosome([1] * 10), Chromosome([0] * 10)
        o1, o2 = crossover.crossover(p1, p2)
        
        self.assertEqual(len(o1.bits), 10)
        self.assertTrue(0 < sum(o1.bits) < 10)
        self.assertIsNot(o1.bits, p1.bits)

    def test_mutation(self):
        mutation_100 = BitFlipMutation(prob=1.0)
        mutation_0 = BitFlipMutation(prob=0.0)
        
        p = Chromosome([0, 0, 0, 0])
        
        self.assertEqual(sum(mutation_100.mutate(p).bits), 4)
        self.assertEqual(mutation_0.mutate(p).bits, [0, 0, 0, 0])

    def test_improvement_over_generations(self):
        ga = GeneticAlgorithm(
            sum, 
            TournamentSelection(2), 
            OnePointCrossover(0.9), 
            BitFlipMutation(0.01), 
            20, 
            elitism=2
        )
        best_ind, history = ga.run(generations=15)
        
        self.assertGreaterEqual(history[-1], history[0])
        self.assertEqual(len(history), 15)

if __name__ == '__main__':
    unittest.main()