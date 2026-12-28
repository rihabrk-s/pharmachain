"""
Fonction objectif commune a l'ACO et a l'AG.

Evalue une solution multi-flotte en agregeant, avec des poids configurables :
  - distance totale (km),
  - temps de livraison total (min),
  - penalites de retard SLA,
  - cout operationnel (fixe par vehicule + cout/km),
  - penalites de capacite,
  - penalites de temperature (duree > duree max chaine du froid).

Les contraintes "dures" (flux<->flotte, capacite, froid) sont penalisees tres
fortement : une solution non conforme obtient un cout prohibitif et ne peut
donc pas etre retenue par les algorithmes. Un validateur independant
(utils.validators) verifie en plus la conformite finale.
"""
from __future__ import annotations

from config import settings as cfg

DEFAULT_WEIGHTS = dict(distance=1.0, time=0.3, sla=5.0, cost=1.0,
                       capacity=1000.0, temperature=1000.0)

BIG_PENALTY = 1e6


def nearest_depot(network, pharmacy_id):
    """Entrepot le plus proche d'une pharmacie."""
    best, bestd = None, float("inf")
    for w in cfg.WAREHOUSES:
        d = network.dist(w["id"], pharmacy_id)
        if d < bestd:
            best, bestd = w["id"], d
    return best


def evaluate_fleet(fleet, vehicle_routes, orders_by_id, network, weights,
                   road_extra=None):
    """Evalue les tournees d'une flotte.

    ``vehicle_routes`` : liste de listes d'order_id (une par vehicule utilise).
    Retourne (components, route_records).
    """
    fc = cfg.FLEETS[fleet]
    comp = dict(distance=0.0, time=0.0, sla=0.0, cost=0.0,
                capacity=0.0, temperature=0.0)
    records = []
    for v, stops in enumerate(vehicle_routes):
        if not stops:
            continue
        depot = nearest_depot(network, orders_by_id[stops[0]].pharmacy_id)
        prev = depot
        minutes = 0.0
        dist = 0.0
        load = 0
        late = 0
        temp_violation = 0.0
        for oid in stops:
            o = orders_by_id[oid]
            leg_km = network.dist(prev, o.pharmacy_id, road_extra)
            dist += leg_km
            minutes += leg_km / fc["speed_kmh"] * 60.0
            load += o.quantity
            if minutes > fc["sla_minutes"]:
                comp["sla"] += (minutes - fc["sla_minutes"])
                late += 1
            if fleet == "refrigere":
                maxmin = fc.get("max_transport_minutes", 1e9)
                if minutes > maxmin:
                    temp_violation += (minutes - maxmin)
            prev = o.pharmacy_id
        # retour au depot
        back = network.dist(prev, depot, road_extra)
        dist += back
        minutes += back / fc["speed_kmh"] * 60.0

        comp["distance"] += dist
        comp["time"] += minutes
        comp["cost"] += fc["fixed_cost"] + fc["cost_per_km"] * dist
        if load > fc["capacity"]:
            comp["capacity"] += (load - fc["capacity"])
        comp["temperature"] += temp_violation
        records.append(dict(fleet=fleet, vehicle=f"{fleet}-{v+1}", depot=depot,
                            stops=list(stops), distance_km=round(dist, 2),
                            minutes=round(minutes, 1), load=load, late=late))
    return comp, records


def total_cost(components, weights=None):
    w = weights or DEFAULT_WEIGHTS
    return sum(w.get(k, 1.0) * components.get(k, 0.0) for k in components)


def split_by_capacity(order_ids, orders_by_id, fleet):
    """Decoupe une sequence de commandes en tournees respectant la capacite.

    Approche "split" classique du VRP : on remplit un vehicule jusqu'a la
    capacite puis on en ouvre un nouveau. Retourne une liste de tournees.
    """
    cap = cfg.FLEETS[fleet]["capacity"]
    routes, cur, load = [], [], 0
    for oid in order_ids:
        q = orders_by_id[oid].quantity
        if cur and load + q > cap:
            routes.append(cur)
            cur, load = [], 0
        cur.append(oid)
        load += q
    if cur:
        routes.append(cur)
    return routes


def vehicle_overflow_penalty(routes_by_fleet):
    """Penalite si le nombre de tournees depasse la flotte disponible.

    Interpretee comme le cout de mobilisation d'un vehicule de reserve
    (proportionnel au cout fixe du vehicule, majore). Reste assez forte pour
    etre dissuasive mais ne masque pas les composantes distance/temps.
    """
    pen = 0.0
    for fleet, vroutes in routes_by_fleet.items():
        used = len([r for r in vroutes if r])
        avail = cfg.FLEETS[fleet]["count"]
        if used > avail:
            pen += (used - avail) * cfg.FLEETS[fleet]["fixed_cost"] * 3.0
    return pen


def reserve_available(fleet):
    """Nombre de vehicules disponibles hors reserve (urgent & frigo).

    La reserve (CAPACITY_RESERVE_RATIO, 15-20 %) est conservee en secours pour
    les periodes d'alerte ; en routage nominal, utiliser ces vehicules est
    penalise (cout de mobilisation anticipee de la reserve).
    """
    count = cfg.FLEETS[fleet]["count"]
    if fleet in ("urgent", "refrigere"):
        import math
        reserved = math.ceil(count * cfg.CAPACITY_RESERVE_RATIO)
        return max(1, count - reserved)
    return count


def reserve_penalty(routes_by_fleet):
    """Penalite douce si le plan nominal entame la reserve urgent/frigo."""
    pen = 0.0
    for fleet in ("urgent", "refrigere"):
        used = len([r for r in routes_by_fleet.get(fleet, []) if r])
        avail = reserve_available(fleet)
        if used > avail:
            pen += (used - avail) * cfg.FLEETS[fleet]["fixed_cost"] * 1.0
    return pen


def reserve_status(routes_by_fleet):
    """Indicateur lisible de respect de la reserve (pour l'IHM)."""
    out = {}
    for fleet in ("urgent", "refrigere"):
        used = len([r for r in routes_by_fleet.get(fleet, []) if r])
        avail = reserve_available(fleet)
        out[fleet] = dict(used=used, available_hors_reserve=avail,
                          total=cfg.FLEETS[fleet]["count"],
                          reserve_respectee=used <= avail)
    return out


def evaluate_solution(routes_by_fleet, orders_by_id, network, weights=None,
                      road_extra=None):
    """Evalue une solution complete (toutes flottes)."""
    weights = weights or DEFAULT_WEIGHTS
    total = dict(distance=0.0, time=0.0, sla=0.0, cost=0.0,
                 capacity=0.0, temperature=0.0)
    all_records = []
    for fleet, vroutes in routes_by_fleet.items():
        comp, recs = evaluate_fleet(fleet, vroutes, orders_by_id, network,
                                    weights, road_extra)
        for k in total:
            total[k] += comp[k]
        all_records.extend(recs)
    cost = (total_cost(total, weights) + vehicle_overflow_penalty(routes_by_fleet)
            + reserve_penalty(routes_by_fleet))
    n_vehicles = len(all_records)
    return dict(cost=cost, components=total, routes=all_records,
                n_vehicles=n_vehicles,
                reserve=reserve_status(routes_by_fleet))
