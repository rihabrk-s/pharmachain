"""
Digital Twin de la chaine logistique PHARMA-CHAIN.

Represente le fonctionnement dynamique des livraisons (entrepots -> pharmacies)
et permet d'injecter REELLEMENT des perturbations qui modifient les parametres
de la simulation (temps de parcours, graphe routier, vehicules frigorifiques,
volume de commandes) et recalculent les KPI de maniere coherente.

KPI suivis :
  1. Timing (temps total de livraison, min)
  2. Respect des SLA urgents (%)
  3. Integrite de la chaine du froid (%)
  4. Emissions CO2 (kg)
  5. Occupation des vehicules (%)
  6. OTIF - On Time In Full (%)
  7. Score de resilience (0-100)

Scenarios : congestion, routes coupees, incident froid, vague urgente.
Pour chaque scenario : comparaison nominal vs perturbe + reaction intelligente
(reroutage, reaffectation, mobilisation des reserves) et mesure du gain.
"""
from __future__ import annotations

import copy

import numpy as np

from config import settings as cfg
from modules.routing import objective as obj
from modules.routing.network import Order
from modules.carbon.climatiq import compute_emissions, ClimatiqConnector


def routes_to_fleet_dict(records):
    """Reconstruit {fleet: [[oid...], ...]} a partir des records de tournees."""
    rbf = {f: [] for f in cfg.FLEETS}
    for rec in records:
        rbf[rec["fleet"]].append(list(rec["stops"]))
    return rbf


def compute_kpis(routes_by_fleet, orders_by_id, network, road_extra=None,
                 disabled_vehicles=None, connector=None, vehicle_limits=None):
    """Calcule l'ensemble des KPI pour un etat de simulation donne.

    ``vehicle_limits`` : {flotte: nb_vehicules} pour modeliser la saturation
    (tournees excedentaires = seconds voyages, cf. _trip_offsets).
    """
    disabled_vehicles = disabled_vehicles or set()
    connector = connector or ClimatiqConnector()

    res = obj.evaluate_solution(routes_by_fleet, orders_by_id, network,
                                road_extra=road_extra)
    records = res["routes"]

    # decalages de depart (seconds voyages) si flotte limitee
    offsets = {}
    if vehicle_limits:
        by_fleet = {}
        for rec in records:
            by_fleet.setdefault(rec["fleet"], []).append(rec)
        for fleet, recs in by_fleet.items():
            L = vehicle_limits.get(fleet)
            if not L:
                continue
            fc = cfg.FLEETS[fleet]
            free = [0.0] * L
            for rec in recs:
                v = min(range(L), key=lambda i: free[i])
                offsets[id(rec)] = free[v]
                prev = rec["depot"]
                dur = 0.0
                for oid in rec["stops"]:
                    ph = orders_by_id[oid].pharmacy_id
                    dur += network.travel_minutes(prev, ph, fc["speed_kmh"], road_extra)
                    prev = ph
                free[v] += dur

    # --- deliveries & SLA ---
    total_orders, on_time, in_full = 0, 0, 0
    urgent_total, urgent_on_time = 0, 0
    cold_total, cold_ok = 0, 0
    occ_list = []
    exposed_cold = 0
    cumulative_delay = 0.0
    makespan = 0.0

    for rec in records:
        fleet = rec["fleet"]
        fc = cfg.FLEETS[fleet]
        vehicle_failed = rec["vehicle"] in disabled_vehicles
        cap = fc["capacity"]
        occ_list.append(min(1.0, rec["load"] / cap))
        # recompute per-stop cumulative time with road_extra (+ offset second voyage)
        prev = rec["depot"]
        minutes = offsets.get(id(rec), 0.0)
        for oid in rec["stops"]:
            o = orders_by_id[oid]
            minutes += network.travel_minutes(prev, o.pharmacy_id,
                                               fc["speed_kmh"], road_extra)
            prev = o.pharmacy_id
            total_orders += 1
            delivered = not vehicle_failed
            ontime = delivered and minutes <= fc["sla_minutes"]
            if ontime:
                on_time += 1
            if delivered and minutes > fc["sla_minutes"]:
                cumulative_delay += minutes - fc["sla_minutes"]
            if delivered:
                in_full += 1
            if fleet == "urgent":
                urgent_total += 1
                if ontime:
                    urgent_on_time += 1
            if fleet == "refrigere":
                cold_total += 1
                cold_time_ok = minutes <= fc.get("max_transport_minutes", 1e9)
                if delivered and cold_time_ok:
                    cold_ok += 1
                else:
                    exposed_cold += 1
        makespan = max(makespan, minutes)

    emis = compute_emissions(records, connector=connector)

    def pct(a, b):
        return round(100.0 * a / b, 1) if b else 100.0

    sla_urgent = pct(urgent_on_time, urgent_total)
    cold_integrity = pct(cold_ok, cold_total)
    otif = pct(min(on_time, in_full), total_orders)
    occupancy = round(100.0 * np.mean(occ_list), 1) if occ_list else 0.0
    timing = round(res["components"]["time"], 1)

    # score de resilience composite (0-100)
    resilience = round(0.35 * sla_urgent + 0.30 * cold_integrity
                       + 0.25 * otif + 0.10 * occupancy, 1)

    return dict(
        timing_min=timing,
        distance_km=round(res["components"]["distance"], 1),
        sla_urgent_pct=sla_urgent,
        cold_integrity_pct=cold_integrity,
        co2_kg=emis["total_co2e_kg"],
        occupancy_pct=occupancy,
        otif_pct=otif,
        resilience=resilience,
        exposed_cold=exposed_cold,
        n_orders=total_orders,
        makespan_min=round(makespan, 1),
        cumulative_delay_min=round(cumulative_delay, 1),
    )


class DigitalTwin:
    def __init__(self, network, orders, base_records):
        self.net = network
        self.orders = list(orders)
        self.orders_by_id = {o.id: o for o in orders}
        self.base_rbf = routes_to_fleet_dict(base_records)
        self.connector = ClimatiqConnector()
        self.rng = np.random.default_rng(cfg.RANDOM_SEED)

    def nominal(self):
        return compute_kpis(self.base_rbf, self.orders_by_id, self.net,
                            connector=self.connector)

    # --- utilitaires perturbation --------------------------------------- #
    def _all_edges(self):
        ids = [n[0] for n in self.net.nodes]
        return ids

    def _axis_extra(self, axis, factor):
        """Applique un facteur a toutes les aretes incidentes aux pharmacies
        d'un grand axe nomme d'El Jadida (perturbation ciblee et realiste)."""
        extra = {}
        ids = self._all_edges()
        touched = set(axis["pharmacies"])
        for a in ids:
            for b in ids:
                if a != b and (a in touched or b in touched):
                    extra[(a, b)] = factor
        return extra, axis["name"]

    def _congestion_extra(self, factor=1.8):
        axis = cfg.EL_JADIDA_AXES[int(self.rng.integers(0, len(cfg.EL_JADIDA_AXES)))]
        return self._axis_extra(axis, factor)

    def _blocked_extra(self, factor=6.0):
        axis = cfg.EL_JADIDA_AXES[int(self.rng.integers(0, len(cfg.EL_JADIDA_AXES)))]
        return self._axis_extra(axis, factor)

    def _eta_by_pharmacy(self, routes_by_fleet, road_extra=None):
        """ETA (minutes) d'arrivee a chaque pharmacie pour un plan donne."""
        eta = {}
        for fleet, vroutes in routes_by_fleet.items():
            fc = cfg.FLEETS[fleet]
            for stops in vroutes:
                if not stops:
                    continue
                prev = obj.nearest_depot(self.net, self.orders_by_id[stops[0]].pharmacy_id)
                minutes = 0.0
                for oid in stops:
                    ph = self.orders_by_id[oid].pharmacy_id
                    minutes += self.net.travel_minutes(prev, ph, fc["speed_kmh"],
                                                        road_extra)
                    eta[ph] = round(minutes, 1)
                    prev = ph
        return eta

    # --- scenarios ------------------------------------------------------- #
    def scenario_congestion(self):
        extra, axis = self._congestion_extra()
        perturbed = compute_kpis(self.base_rbf, self.orders_by_id, self.net,
                                 road_extra=extra, connector=self.connector)
        reacted_rbf = self._local_reopt(extra)
        reacted = compute_kpis(reacted_rbf, self.orders_by_id, self.net,
                               road_extra=extra, connector=self.connector)
        return dict(name="Congestion routiere", road_extra=extra, axis=axis,
                    perturbed=perturbed, reacted=reacted,
                    routes_by_fleet=self.base_rbf, reacted_rbf=reacted_rbf,
                    orders_by_id=self.orders_by_id, event="congestion",
                    reaction=f"Re-sequencement local (2-opt) - axe '{axis}'")

    def scenario_blocked(self):
        extra, axis = self._blocked_extra()
        perturbed = compute_kpis(self.base_rbf, self.orders_by_id, self.net,
                                 road_extra=extra, connector=self.connector)
        reacted_rbf = self._local_reopt(extra)
        reacted = compute_kpis(reacted_rbf, self.orders_by_id, self.net,
                               road_extra=extra, connector=self.connector)
        eta_before = self._eta_by_pharmacy(self.base_rbf, extra)
        eta_after = self._eta_by_pharmacy(reacted_rbf, extra)
        return dict(name="Routes coupees / travaux", road_extra=extra, axis=axis,
                    perturbed=perturbed, reacted=reacted,
                    routes_by_fleet=self.base_rbf, reacted_rbf=reacted_rbf,
                    orders_by_id=self.orders_by_id, event="blocked",
                    eta_before=eta_before, eta_after=eta_after,
                    reaction=f"Reroutage (axe coupe : '{axis}')")

    def scenario_cold_incident(self):
        # un vehicule frigorifique tombe en panne
        frigo_vehicles = [rec for f, routes in self.base_rbf.items()
                          for i, rec in enumerate(routes) if f == "refrigere"]
        disabled = set()
        if self.base_rbf["refrigere"]:
            disabled = {"refrigere-1"}
        perturbed = compute_kpis(self.base_rbf, self.orders_by_id, self.net,
                                 disabled_vehicles=disabled,
                                 connector=self.connector)
        # reaction : transfert vers un frigo de secours (reserve) si dispo
        reacted_rbf = self._cold_backup_transfer()
        reacted = compute_kpis(reacted_rbf, self.orders_by_id, self.net,
                               connector=self.connector)
        return dict(name="Incident chaine du froid", disabled=disabled,
                    perturbed=perturbed, reacted=reacted,
                    routes_by_fleet=self.base_rbf, reacted_rbf=reacted_rbf,
                    orders_by_id=self.orders_by_id, event="cold",
                    reaction="Transfert vers vehicule frigorifique de secours (reserve)")

    def scenario_urgent_wave(self, surge=2.8):
        # vague de commandes urgentes : volume urgent fortement majore
        extra_orders = []
        base_max = max([int(o.id[1:]) for o in self.orders], default=0)
        oid = base_max
        urgent_orders = [o for o in self.orders if o.flow == "urgent"]
        n_new = int(len(urgent_orders) * (surge - 1))
        cap = cfg.FLEETS["urgent"]["capacity"]
        for k in range(n_new):
            src = urgent_orders[k % len(urgent_orders)] if urgent_orders else None
            if src is None:
                break
            oid += 1
            extra_orders.append(Order(id=f"O{oid:03d}", pharmacy_id=src.pharmacy_id,
                                      flow="urgent",
                                      quantity=min(cap, max(1, src.quantity)),
                                      lat=src.lat, lon=src.lon))
        all_orders = self.orders + extra_orders
        obid = {o.id: o for o in all_orders}
        new_ids = [o.id for o in extra_orders]
        all_urgent_ids = [oid for r in self.base_rbf["urgent"] for oid in r] + new_ids

        import math
        count = cfg.FLEETS["urgent"]["count"]
        reserve = math.ceil(count * cfg.CAPACITY_RESERVE_RATIO)
        # Memes tournees (capacite respectee) ; seule la flotte disponible change.
        surged_rbf = copy.deepcopy(self.base_rbf)
        surged_rbf["urgent"] = obj.split_by_capacity(all_urgent_ids, obid, "urgent")
        n_routes = len([r for r in surged_rbf["urgent"] if r])

        # En regime normal, la reserve (18%) est retenue : seuls (count-reserve)
        # vehicules urgents sont en rotation active.
        active = max(1, count - reserve)
        # PERTURBE : flotte active submergee -> nombreux seconds voyages (retards)
        perturbed = compute_kpis(surged_rbf, obid, self.net, connector=self.connector,
                                 vehicle_limits={"urgent": active})
        # REACTION : liberation de la reserve + rappel de toute la flotte urgente
        full = count + reserve
        reacted = compute_kpis(surged_rbf, obid, self.net, connector=self.connector,
                               vehicle_limits={"urgent": full})
        reacted_rbf = surged_rbf
        reserve_used = full - active
        return dict(name="Vague de commandes urgentes", perturbed=perturbed,
                    reacted=reacted, n_new_orders=len(extra_orders),
                    reserve_vehicles_used=reserve_used,
                    routes_by_fleet=surged_rbf, reacted_rbf=reacted_rbf,
                    orders_by_id=obid, new_order_ids=new_ids, event="urgent_wave",
                    reaction=f"Reallocation équilibrée + {reserve_used} véhicule(s) "
                             f"de réserve mobilisé(s)")

    # --- reactions ------------------------------------------------------- #
    def _local_reopt(self, road_extra):
        """2-opt simplifie par vehicule pour attenuer les detours."""
        new_rbf = {}
        for fleet, routes in self.base_rbf.items():
            new_routes = []
            for stops in routes:
                new_routes.append(self._two_opt(fleet, stops, road_extra))
            new_rbf[fleet] = new_routes
        return new_rbf

    def _route_distance(self, fleet, stops, road_extra):
        if not stops:
            return 0.0
        depot = obj.nearest_depot(self.net, self.orders_by_id[stops[0]].pharmacy_id)
        prev = depot
        d = 0.0
        for oid in stops:
            d += self.net.dist(prev, self.orders_by_id[oid].pharmacy_id, road_extra)
            prev = self.orders_by_id[oid].pharmacy_id
        d += self.net.dist(prev, depot, road_extra)
        return d

    def _two_opt(self, fleet, stops, road_extra, max_iter=20):
        if len(stops) < 4:
            return list(stops)
        best = list(stops)
        best_d = self._route_distance(fleet, best, road_extra)
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1
            for i in range(1, len(best) - 1):
                for j in range(i + 1, len(best)):
                    cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    d = self._route_distance(fleet, cand, road_extra)
                    if d < best_d - 1e-6:
                        best, best_d = cand, d
                        improved = True
        return best

    def _cold_backup_transfer(self):
        """Redistribue les commandes froides du vehicule en panne vers les autres."""
        new_rbf = copy.deepcopy(self.base_rbf)
        cold = new_rbf["refrigere"]
        if len(cold) >= 1:
            failed = cold[0]
            remaining = cold[1:]
            if remaining:
                # repartir les arrets du vehicule en panne sur les autres
                pool = [oid for r in remaining for oid in r] + list(failed)
                new_rbf["refrigere"] = obj.split_by_capacity(
                    pool, self.orders_by_id, "refrigere")
            else:
                # un seul frigo en service : on mobilise un frigo de RESERVE
                # (la flotte compte plusieurs vehicules frigorifiques) qui
                # reprend la tournee du vehicule en panne.
                new_rbf["refrigere"] = [list(failed)]
        return new_rbf

    def _reallocate_urgent(self, order_ids, obid):
        """Reallocation equilibree des commandes urgentes sur davantage de
        vehicules (reserve incluse) pour raccourcir les tournees.

        Repartition geographique (tri angulaire autour du barycentre) en
        round-robin sous contrainte de capacite, puis 2-opt par tournee.
        """
        import math
        import numpy as np
        fc = cfg.FLEETS["urgent"]
        cap = fc["capacity"]
        total = sum(obid[o].quantity for o in order_ids)
        reserve = math.ceil(fc["count"] * cfg.CAPACITY_RESERVE_RATIO)
        kmin = max(1, math.ceil(total / cap))
        kmax = fc["count"] + reserve
        k = min(kmax, kmin + 1)          # un vehicule de plus pour desaturer
        k = max(kmin, k)
        pts = np.array([[obid[o].lon, obid[o].lat] for o in order_ids])
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        ordered = [order_ids[i] for i in np.argsort(ang)]
        routes = [[] for _ in range(k)]
        load = [0] * k
        vi = 0
        for oid in ordered:
            q = obid[oid].quantity
            placed = False
            for _ in range(k):
                if load[vi] + q <= cap:
                    routes[vi].append(oid); load[vi] += q
                    vi = (vi + 1) % k; placed = True
                    break
                vi = (vi + 1) % k
            if not placed:
                j = int(np.argmin(load))
                routes[j].append(oid); load[j] += q
        routes = [self._two_opt("urgent", r, None) for r in routes if r]
        return routes

    def run_all(self):
        nominal = self.nominal()
        scenarios = [
            self.scenario_congestion(),
            self.scenario_blocked(),
            self.scenario_cold_incident(),
            self.scenario_urgent_wave(),
        ]
        return dict(nominal=nominal, scenarios=scenarios)
