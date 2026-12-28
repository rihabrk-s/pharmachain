"""
Utilitaires geographiques pour les cartes et l'animation du Digital Twin.

Construit, a partir des tournees REELLES (sorties ACO/AG ou jumeau numerique),
la geometrie geographique de chaque tournee (depot -> pharmacies -> depot) et
les positions interpolees des vehicules le long de cette geometrie.

La geometrie peut suivre les VRAIES RUES d'El Jadida (via OSRM, cf.
modules.routing.street_router) ou, en mode hors ligne, des lignes droites
entre points. Chaque tournee conserve la correspondance geometrie <-> troncon
inter-noeuds pour colorer les perturbations routieres (congestion, coupure).
"""
from __future__ import annotations

import numpy as np

from config import settings as cfg
from modules.routing import objective as obj

FLEET_COLORS = dict(urgent="#d62728", refrigere="#1f77b4", classique="#2ca02c")


def _node_pos(network):
    """id -> (lon, lat)."""
    return {nid: (lon, lat) for (nid, lat, lon) in network.nodes}


def _straight_geom(a_lonlat, b_lonlat):
    return [tuple(a_lonlat), tuple(b_lonlat)]


def _street_geom(a_lonlat, b_lonlat):
    from modules.routing import street_router
    return street_router.route_geometry(a_lonlat[1], a_lonlat[0],
                                         b_lonlat[1], b_lonlat[0])


def _finalize(fleet, vehicle, node_ids, pos, stops, street):
    geom_func = _street_geom if street else _straight_geom
    pts = []
    segments = []           # (node_a, node_b, i0, i1)
    stop_end_idx = []       # index de fin de chaque troncon menant a une pharmacie
    for leg in range(len(node_ids) - 1):
        a, b = node_ids[leg], node_ids[leg + 1]
        g = geom_func(pos[a], pos[b])
        i0 = len(pts)
        if pts and g and tuple(g[0]) == tuple(pts[-1]):
            g = g[1:]                      # eviter doublon a la jonction
        for p in g:
            pts.append(tuple(p))
        i1 = len(pts) - 1
        segments.append(dict(node_a=a, node_b=b, i0=max(0, i0 - 1), i1=i1))
        # le troncon 'leg' mene au noeud node_ids[leg+1] ; si c'est une pharmacie
        # (i.e. leg < len(stops)) on enregistre son index d'arrivee
        if leg < len(stops):
            stop_end_idx.append(i1)

    pts = np.array(pts, dtype=float)
    if len(pts) < 2:
        pts = np.array([pos[node_ids[0]], pos[node_ids[-1]]], dtype=float)
        stop_end_idx = [len(pts) - 1] * len(stops)
    seg = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(axis=1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1] if cum[-1] > 0 else 1.0
    frac = cum / total
    stop_fracs = [float(frac[min(i, len(frac) - 1)]) for i in stop_end_idx]
    return dict(fleet=fleet, vehicle=vehicle, color=FLEET_COLORS[fleet],
                node_ids=node_ids, stops=list(stops), pts=pts, frac=frac,
                total=total, segments=segments, stop_fracs=stop_fracs)


def build_paths_from_fleet_dict(routes_by_fleet, orders_by_id, network, street=False):
    pos = _node_pos(network)
    paths = []
    for fleet, vroutes in routes_by_fleet.items():
        for v, stops in enumerate(vroutes):
            if not stops:
                continue
            depot = obj.nearest_depot(network, orders_by_id[stops[0]].pharmacy_id)
            node_ids = [depot] + [orders_by_id[o].pharmacy_id for o in stops] + [depot]
            paths.append(_finalize(fleet, f"{fleet}-{v+1}", node_ids, pos, stops, street))
    return paths


def build_paths_from_records(records, orders_by_id, network, street=False):
    pos = _node_pos(network)
    paths = []
    for rec in records:
        stops = rec["stops"]
        depot = rec.get("depot") or obj.nearest_depot(
            network, orders_by_id[stops[0]].pharmacy_id)
        node_ids = [depot] + [orders_by_id[o].pharmacy_id for o in stops] + [depot]
        paths.append(_finalize(rec["fleet"], rec["vehicle"], node_ids, pos, stops, street))
    return paths


def position_at(path, p):
    """Position (lon, lat) du vehicule pour une avancee p in [0,1]."""
    frac = path["frac"]
    pts = path["pts"]
    p = min(max(p, 0.0), 1.0)
    if p <= 0:
        return pts[0]
    if p >= 1:
        return pts[-1]
    j = int(np.searchsorted(frac, p))
    j = max(1, min(j, len(pts) - 1))
    f0, f1 = frac[j - 1], frac[j]
    t = 0.0 if f1 == f0 else (p - f0) / (f1 - f0)
    return pts[j - 1] + t * (pts[j] - pts[j - 1])


def delivered_stops(path, p):
    """Pharmacies deja livrees a l'avancee p (node_ids)."""
    done = []
    for k, sf in enumerate(path["stop_fracs"]):
        if p >= sf:
            done.append(path["node_ids"][k + 1])
    return done


def segment_factor(segment, road_extra):
    """Facteur de perturbation applique a un troncon (node_a, node_b)."""
    if not road_extra:
        return 1.0
    a, b = segment["node_a"], segment["node_b"]
    return max(road_extra.get((a, b), 1.0), road_extra.get((b, a), 1.0))


# compat : ancienne API par indice de sommet (ligne droite uniquement)
def leg_is_affected(path, k, road_extra, threshold=1.0):
    if not road_extra or k >= len(path["segments"]):
        return 1.0
    return segment_factor(path["segments"][k], road_extra)
