"""
Reseau logistique d'El Jadida (mode hors ligne, donnees SIMULEES).

Construit le graphe entrepots + pharmacies, la matrice de distances routieres
(haversine x facteur de sinuosite urbain) et le temps de parcours par flotte.
Genere egalement les commandes a livrer a partir des previsions (onglet 3) ou
d'un tirage reproductible.

Aucune dependance reseau : OSMnx/Folium ne sont pas requis. Un facteur de
sinuosite (``ROAD_FACTOR``) approxime la distance routiere reelle a partir de
la distance a vol d'oiseau.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from config import settings as cfg

ROAD_FACTOR = 1.30  # distance routiere ~ 1.3 x distance a vol d'oiseau


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class Order:
    id: str
    pharmacy_id: str
    flow: str              # urgent | refrigere | classique
    quantity: int
    lat: float
    lon: float


@dataclass
class LogisticsNetwork:
    warehouses: list = field(default_factory=list)
    pharmacies: list = field(default_factory=list)
    nodes: list = field(default_factory=list)       # liste ordonnee (id, lat, lon)
    dist_km: np.ndarray = None                       # matrice distances routieres
    index: dict = field(default_factory=dict)        # id -> indice

    @classmethod
    def build(cls):
        net = cls(warehouses=[dict(w) for w in cfg.WAREHOUSES],
                  pharmacies=[dict(p) for p in cfg.PHARMACIES])
        net.nodes = ([(w["id"], w["lat"], w["lon"]) for w in net.warehouses]
                     + [(p["id"], p["lat"], p["lon"]) for p in net.pharmacies])
        net.index = {nid: i for i, (nid, _, _) in enumerate(net.nodes)}
        n = len(net.nodes)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    _, la1, lo1 = net.nodes[i]
                    _, la2, lo2 = net.nodes[j]
                    D[i, j] = haversine_km(la1, lo1, la2, lo2) * ROAD_FACTOR
        net.dist_km = D
        return net

    def dist(self, a_id, b_id, extra=None):
        extra = extra or {}
        key = (a_id, b_id)
        base = self.dist_km[self.index[a_id], self.index[b_id]]
        return base * extra.get(key, 1.0)

    def travel_minutes(self, a_id, b_id, speed_kmh, extra=None):
        return self.dist(a_id, b_id, extra) / speed_kmh * 60.0


def orders_from_forecast(forecast_row: dict, seed=cfg.RANDOM_SEED) -> list[Order]:
    """Construit des commandes a partir d'une ligne de prevision {flow: qty}.

    Les quantites previsionnelles (par flux) sont reparties sur les pharmacies
    de maniere reproductible (poids aleatoires fixes par pharmacie).
    """
    rng = np.random.default_rng(seed)
    pharmacies = cfg.PHARMACIES
    weights = rng.dirichlet(np.ones(len(pharmacies)))
    orders = []
    oid = 0
    for flow in cfg.FLOWS:
        total = int(round(max(0, forecast_row.get(flow, 0))))
        if total <= 0:
            continue
        alloc = np.random.default_rng(seed + hash(flow) % 1000).multinomial(total, weights)
        cap = cfg.FLEETS[flow]["capacity"]
        for ph, q in zip(pharmacies, alloc):
            q = int(q)
            if q <= 0:
                continue
            # une commande superieure a la capacite d'un vehicule est scindee
            # en plusieurs livraisons (unites livrables) vers la meme pharmacie
            while q > 0:
                chunk = min(q, cap)
                oid += 1
                orders.append(Order(id=f"O{oid:03d}", pharmacy_id=ph["id"],
                                    flow=flow, quantity=chunk,
                                    lat=ph["lat"], lon=ph["lon"]))
                q -= chunk
    return orders
