"""
Validateur INDEPENDANT des solutions de routage.

Verifie, hors des algorithmes d'optimisation, qu'une solution respecte toutes
les contraintes metier du sujet :

* Affectation stricte flux <-> flotte (une commande refrigeree ne peut JAMAIS
  etre sur une moto ou un fourgon non frigorifique ; une urgente sur la flotte
  express ; une classique sur la flotte standard).
* Capacite des vehicules.
* Duree de transport maximale pour la chaine du froid.
* Couverture complete des commandes (aucune commande oubliee ou dupliquee).

Toute solution non conforme est rejetee (``valid = False``).
"""
from __future__ import annotations

from config import settings as cfg


def validate_solution(solution: dict, orders: list, network) -> dict:
    """Valide une solution de routage.

    ``solution`` : {"routes": [ {fleet, vehicle, stops:[order_id...]} ... ]}
    ``orders``   : liste d'objets Order.
    """
    errors = []
    orders_by_id = {o.id: o for o in orders}
    served = []

    for route in solution.get("routes", []):
        fleet = route["fleet"]
        fleet_cfg = cfg.FLEETS[fleet]
        load = 0
        # duree de parcours cumulee (pour contrainte froid)
        prev = route.get("depot", cfg.WAREHOUSES[0]["id"])
        minutes = 0.0
        for oid in route["stops"]:
            o = orders_by_id.get(oid)
            if o is None:
                errors.append(f"Commande inconnue {oid}")
                continue
            served.append(oid)
            # 1) correspondance stricte flux <-> flotte
            if o.flow != fleet:
                errors.append(
                    f"Commande {oid} ({o.flow}) affectee a la flotte {fleet} "
                    f"-> INTERDIT")
            # 2) vehicule frigorifique obligatoire pour le refrigere
            if o.flow == "refrigere" and not fleet_cfg["refrigerated"]:
                errors.append(f"Commande froide {oid} sur vehicule non frigo")
            load += o.quantity
            minutes += network.travel_minutes(prev, o.pharmacy_id,
                                               fleet_cfg["speed_kmh"])
            prev = o.pharmacy_id
            # 3) contrainte duree chaine du froid
            if fleet == "refrigere":
                maxmin = fleet_cfg.get("max_transport_minutes", 1e9)
                if minutes > maxmin:
                    errors.append(
                        f"Commande froide {oid} livree a {minutes:.0f} min "
                        f"> {maxmin} min (rupture chaine du froid)")
        # 4) capacite
        if load > fleet_cfg["capacity"]:
            errors.append(f"Capacite depassee flotte {fleet} vehicule "
                          f"{route.get('vehicle')}: {load}>{fleet_cfg['capacity']}")

    # 5) couverture complete
    expected = set(orders_by_id)
    served_set = set(served)
    missing = expected - served_set
    duplicated = [x for x in served if served.count(x) > 1]
    if missing:
        errors.append(f"Commandes non servies : {sorted(missing)}")
    if duplicated:
        errors.append(f"Commandes dupliquees : {sorted(set(duplicated))}")

    return dict(valid=len(errors) == 0, errors=errors,
                n_served=len(served_set), n_total=len(expected))
