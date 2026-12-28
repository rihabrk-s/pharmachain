"""
Algorithme Genetique (AG) pour le routage multi-flotte.

Representation : pour chaque flotte, un chromosome = permutation des commandes
de son flux. Le decoupage en vehicules (respect de capacite) est obtenu par
``objective.split_by_capacity`` lors de l'evaluation (schema "giant tour / split").

Operateurs :
  - Initialisation : population de permutations aleatoires.
  - Selection      : tournoi.
  - Croisement     : Order Crossover (OX) qui preserve la validite de la
    permutation (chaque commande apparait une et une seule fois).
  - Mutation       : echange de deux positions (swap) + inversion de segment.
  - Elitisme       : les meilleurs individus passent a la generation suivante.
  - Arret          : nombre de generations fixe.

Contrainte flux<->flotte structurelle (une permutation par flux). Capacite,
SLA et froid penalises par la fonction objectif commune.
"""
from __future__ import annotations

import numpy as np

from config import settings as cfg
from modules.routing import objective as obj


class GARouter:
    def __init__(self, network, orders, weights=None, road_extra=None,
                 pop_size=30, generations=50, cx_rate=0.8, mut_rate=0.3,
                 elite=3, tournament=3, seed=cfg.RANDOM_SEED):
        self.net = network
        self.orders_by_id = {o.id: o for o in orders}
        self.weights = weights or obj.DEFAULT_WEIGHTS
        self.road_extra = road_extra
        self.pop_size, self.generations = pop_size, generations
        self.cx_rate, self.mut_rate = cx_rate, mut_rate
        self.elite, self.tournament = elite, tournament
        self.rng = np.random.default_rng(seed)
        self.by_fleet = {f: [o.id for o in orders if o.flow == f] for f in cfg.FLEETS}

    # ----- genome helpers -------------------------------------------------- #
    def _random_individual(self):
        ind = {}
        for fleet, ids in self.by_fleet.items():
            perm = list(ids)
            self.rng.shuffle(perm)
            ind[fleet] = perm
        return ind

    def _evaluate(self, ind):
        rbf = {f: obj.split_by_capacity(seq, self.orders_by_id, f)
               for f, seq in ind.items()}
        return obj.evaluate_solution(rbf, self.orders_by_id, self.net,
                                     self.weights, self.road_extra)

    # ----- operateurs ------------------------------------------------------ #
    def _ox(self, p1, p2):
        """Order Crossover sur une permutation."""
        n = len(p1)
        if n < 3:
            return list(p1)
        a, b = sorted(self.rng.integers(0, n, size=2))
        child = [None] * n
        child[a:b + 1] = p1[a:b + 1]
        fill = [g for g in p2 if g not in child]
        idx = 0
        for i in range(n):
            if child[i] is None:
                child[i] = fill[idx]
                idx += 1
        return child

    def _mutate(self, perm):
        perm = list(perm)
        if len(perm) >= 2 and self.rng.random() < self.mut_rate:
            i, j = self.rng.integers(0, len(perm), size=2)
            perm[i], perm[j] = perm[j], perm[i]
        if len(perm) >= 3 and self.rng.random() < self.mut_rate / 2:
            i, j = sorted(self.rng.integers(0, len(perm), size=2))
            perm[i:j + 1] = perm[i:j + 1][::-1]
        return perm

    def _crossover(self, i1, i2):
        child = {}
        for fleet in self.by_fleet:
            if self.rng.random() < self.cx_rate:
                child[fleet] = self._ox(i1[fleet], i2[fleet])
            else:
                child[fleet] = list(i1[fleet])
            child[fleet] = self._mutate(child[fleet])
        return child

    def _select(self, pop, costs):
        idx = self.rng.integers(0, len(pop), size=self.tournament)
        best = min(idx, key=lambda i: costs[i])
        return pop[best]

    # ----- boucle ---------------------------------------------------------- #
    def run(self, progress=None):
        pop = [self._random_individual() for _ in range(self.pop_size)]
        results = [self._evaluate(ind) for ind in pop]
        costs = [r["cost"] for r in results]

        best_i = int(np.argmin(costs))
        best_sol, best_cost = results[best_i], costs[best_i]
        history = [best_cost]

        for gen in range(self.generations):
            order = np.argsort(costs)
            new_pop = [pop[i] for i in order[:self.elite]]
            while len(new_pop) < self.pop_size:
                p1 = self._select(pop, costs)
                p2 = self._select(pop, costs)
                new_pop.append(self._crossover(p1, p2))
            pop = new_pop
            results = [self._evaluate(ind) for ind in pop]
            costs = [r["cost"] for r in results]
            gi = int(np.argmin(costs))
            if costs[gi] < best_cost:
                best_sol, best_cost = results[gi], costs[gi]
            history.append(best_cost)
            if progress:
                progress(gen + 1, self.generations, best_cost)

        best_sol["history"] = history
        best_sol["algo"] = "AG"
        return best_sol
