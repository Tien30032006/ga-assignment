import unittest
import random
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ga import (
    evaluate_population, tournament_selection, 
    crossover, mutate, run_ga
)

class TestFPGA(unittest.TestCase):
    def setUp(self):
        random.seed(42)

    def test_fitness_evaluation(self):
        pop = ((1, 1, 0), (0, 0, 0), (1, 1, 1))
        fitnesses = evaluate_population(pop, sum)
        
        self.assertEqual(fitnesses, (2, 0, 3))
        self.assertTrue(isinstance(fitnesses, tuple))

    def test_selection(self):
        pop = ((1, 0), (1, 1), (0, 0))
        fitnesses = (1, 2, 0)
        
        selected = tournament_selection(pop, fitnesses, k=3)
        self.assertEqual(selected, (1, 1))
        self.assertTrue(isinstance(selected, tuple))

    def test_crossover(self):
        p1, p2 = (1, 1, 1, 1), (0, 0, 0, 0)
        
        o1, o2 = crossover(p1, p2, prob=1.0)
        self.assertEqual(len(o1), 4)
        self.assertTrue(isinstance(o1, tuple))
        self.assertNotEqual(o1, p1)
        
        o3, o4 = crossover(p1, p2, prob=0.0)
        self.assertEqual(o3, p1)

    def test_mutation(self):
        p = (0, 0, 0)
        
        o1 = mutate(p, prob=1.0)
        self.assertEqual(sum(o1), 3)
        self.assertTrue(isinstance(o1, tuple))
        
        o2 = mutate(p, prob=0.0)
        self.assertEqual(o2, p)

    def test_improvement_over_generations(self):
        best_ind, history = run_ga(sum, pop_size=20, length=20, generations=15)
        
        self.assertGreaterEqual(history[-1], history[0])
        self.assertEqual(len(history), 15)

if __name__ == '__main__':
    unittest.main()