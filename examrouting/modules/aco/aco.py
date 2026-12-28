"""
Ant Colony Optimization (ACO) pour le routage multi-flotte.

Implementation reelle (Ant System) resolvant un CVRP par flotte :

  - Initialisation : pheromone uniforme sur les aretes pharmacie<->pharmacie.
  - Construction   : chaque fourmi construit une sequence de visites en
    choisissant la prochaine pharmacie selon une regle probabiliste combinant
    pheromone (tau^alpha) et visibilite 1/distance (eta^beta).
  - Decoupage      : la sequence est segmentee en tournees respectant la
    capacite (objective.split_by_capacity).
  - Evaluation     : fonction objectif commune (distance, SLA, cout, froid...).
  - Mise a jour    : evaporation + depot de pheromone proportionnel a 1/cout
    des meilleures fourmis.
  - Arret          : nombre d'iterations fixe ; conservation de la meilleure
    solution (elitisme).

La contrainte flux<->flotte est structurelle : chaque flotte ne traite que les
commandes de son flux. Les contraintes capacite/froid passent par le cout.
"""
from __future__ import annotations

import numpy as np

from config import settings as cfg
from modules.routing import objective as obj


class ACORouter:
    def __init__(self, network, orders, weights=None, road_extra=None,
                 n_ants=15, n_iter=40, alpha=1.0, beta=3.0, rho=0.5, q=1.0,
                 seed=cfg.RANDOM_SEED):
        self.net = network
        self.orders = orders
        self.orders_by_id = {o.id: o for o in orders}
        self.weights = weights or obj.DEFAULT_WEIGHTS
        self.road_extra = road_extra
        self.n_ants, self.n_iter = n_ants, n_iter
        self.alpha, self.beta, self.rho, self.q = alpha, beta, rho, q
        self.rng = np.random.default_rng(seed)
        # commandes groupees par flux (= flotte)
        self.by_fleet = {f: [o.id for o in orders if o.flow == f] for f in cfg.FLEETS}
        self.pher = {}  # pheromone par flotte

    def _dist(self, a_id, b_id):
        return self.net.dist(a_id, b_id, self.road_extra) + 1e-6

    def _init_pher(self, ids):
        tau = {}
        for a in ids:
            for b in ids:
                if a != b:
                    tau[(a, b)] = 1.0
        return tau

    def _construct(self, ids, tau):
        """Construit une sequence de visites (une fourmi) pour une flotte."""
        unvisited = set(ids)
        # depart : pharmacie la plus "centrale" tiree au hasard
        start = self.rng.choice(ids)
        seq = [start]
        unvisited.discard(start)
        cur = self.orders_by_id[start].pharmacy_id
        cur_id = start
        while unvisited:
            cands = list(unvisited)
            probs = []
            for oid in cands:
                ph = self.orders_by_id[oid].pharmacy_id
                t = tau[(cur_id, oid)] ** self.alpha
                eta = (1.0 / self._dist(cur, ph)) ** self.beta
                probs.append(t * eta)
            probs = np.array(probs)
            probs = probs / probs.sum() if probs.sum() > 0 else None
            nxt = self.rng.choice(cands, p=probs)
            seq.append(nxt)
            unvisited.discard(nxt)
            cur = self.orders_by_id[nxt].pharmacy_id
            cur_id = nxt
        return seq

    def _solution_from_seqs(self, seqs):
        routes_by_fleet = {}
        for fleet, seq in seqs.items():
            routes_by_fleet[fleet] = obj.split_by_capacity(seq, self.orders_by_id, fleet)
        return routes_by_fleet

    def run(self, progress=None):
        for fleet, ids in self.by_fleet.items():
            self.pher[fleet] = self._init_pher(ids) if len(ids) > 1 else {}

        best_sol, best_cost = None, float("inf")
        history = []
        for it in range(self.n_iter):
            iter_best, iter_best_cost = None, float("inf")
            ants = []
            for _ in range(self.n_ants):
                seqs = {}
                for fleet, ids in self.by_fleet.items():
                    if not ids:
                        seqs[fleet] = []
                    elif len(ids) == 1:
                        seqs[fleet] = list(ids)
                    else:
                        seqs[fleet] = self._construct(ids, self.pher[fleet])
                rbf = self._solution_from_seqs(seqs)
                res = obj.evaluate_solution(rbf, self.orders_by_id, self.net,
                                            self.weights, self.road_extra)
                ants.append((seqs, res["cost"], res))
                if res["cost"] < iter_best_cost:
                    iter_best, iter_best_cost = seqs, res["cost"]
                if res["cost"] < best_cost:
                    best_sol, best_cost = res, res["cost"]

            # mise a jour pheromone : evaporation + depot (elitisme sur iter_best)
            for fleet, ids in self.by_fleet.items():
                if len(ids) <= 1:
                    continue
                tau = self.pher[fleet]
                for key in tau:
                    tau[key] *= (1 - self.rho)
                # depot par les meilleures fourmis de l'iteration
                for seqs, cost, _ in sorted(ants, key=lambda a: a[1])[:3]:
                    seq = seqs[fleet]
                    deposit = self.q / (cost + 1e-6)
                    for a, b in zip(seq[:-1], seq[1:]):
                        tau[(a, b)] += deposit
            history.append(best_cost)
            if progress:
                progress(it + 1, self.n_iter, best_cost)

        best_sol = best_sol or dict(cost=best_cost, components={}, routes=[], n_vehicles=0)
        best_sol["history"] = history
        best_sol["algo"] = "ACO"
        return best_sol
