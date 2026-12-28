"""
Composant carte OpenStreetMap interactif (tkintermapview) pour PHARMA-CHAIN.

Affiche un vrai fond OSM centre sur le centre-ville d'El Jadida, les entrepots
et pharmacies (SIMULES), et les tournees REELLES issues des optimiseurs ACO/AG
ou du jumeau numerique. Sert aussi de support a l'animation du Digital Twin.

Note : les tuiles OSM necessitent Internet au premier chargement (mise en cache
ensuite). Hors ligne, les marqueurs et trajets restent visibles sur fond neutre.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from config import settings as cfg
from ui.theme import FLEET_COLORS, PALETTE

try:
    from tkintermapview import TkinterMapView
    MAP_AVAILABLE = True
except Exception:  # pragma: no cover
    TkinterMapView = None
    MAP_AVAILABLE = False

# couleurs d'etat (perturbations)
STATE_COLORS = dict(
    fluide="#95a5a6", congestion="#e67e22", coupee="#c0392b",
    froid="#e74c3c", livree="#27ae60", nouvelle="#f39c12",
)


def _latlon(pt):
    """geo_anim stocke (lon, lat) ; tkintermapview attend (lat, lon)."""
    return (pt[1], pt[0])


class OSMMap(ttk.Frame):
    def __init__(self, master, height=520):
        super().__init__(master)
        self.available = MAP_AVAILABLE
        self._markers = []
        self._paths = []
        self.pharm_markers = {}
        self.vehicle_markers = {}
        if not self.available:
            msg = ("tkintermapview indisponible.\n"
                   "Installez-le : pip install tkintermapview")
            tk.Label(self, text=msg, fg=PALETTE["bad"], bg=PALETTE["panel"],
                     font=("Segoe UI", 11)).pack(fill="both", expand=True)
            self.map = None
            return
        self.map = TkinterMapView(self, corner_radius=0, height=height)
        self.map.pack(fill="both", expand=True)
        self.center()

    # --- base ------------------------------------------------------------- #
    def center(self):
        if self.map:
            self.map.set_position(*cfg.ELJADIDA_CENTER)
            self.map.set_zoom(14)

    def reset(self):
        if not self.map:
            return
        self.map.delete_all_marker()
        self.map.delete_all_path()
        self._markers, self._paths = [], []
        self.pharm_markers, self.vehicle_markers = {}, {}

    def base_layer(self):
        """Entrepots + pharmacies (etat initial 'non livree')."""
        if not self.map:
            return
        for w in cfg.WAREHOUSES:
            m = self.map.set_marker(w["lat"], w["lon"], text=w["id"],
                                    marker_color_circle="#000000",
                                    marker_color_outside="#2c3e50",
                                    text_color="#2c3e50")
            self._markers.append(m)
        for p in cfg.PHARMACIES:
            m = self.map.set_marker(p["lat"], p["lon"], text=p["id"],
                                    marker_color_circle=STATE_COLORS["fluide"],
                                    marker_color_outside="#7f8c8d",
                                    text_color="#34495e")
            self.pharm_markers[p["id"]] = m
            self._markers.append(m)

    # --- tournees statiques (onglet 4) ----------------------------------- #
    def draw_routes(self, paths, road_extra=None, disabled=None):
        """Trace les tournees en suivant la geometrie (rues reelles ou droites),
        une polyligne par troncon inter-noeuds, couleur selon l'etat."""
        if not self.map:
            return
        disabled = disabled or set()
        from ui import geo_anim
        for path in paths:
            failed = path["vehicle"] in disabled
            pts = path["pts"]
            for seg in path["segments"]:
                factor = geo_anim.segment_factor(seg, road_extra)
                if failed:
                    color = STATE_COLORS["froid"]
                elif factor >= 5.0:
                    color = STATE_COLORS["coupee"]
                elif factor > 1.0:
                    color = STATE_COLORS["congestion"]
                else:
                    color = path["color"]
                sub = pts[seg["i0"]:seg["i1"] + 1]
                if len(sub) < 2:
                    continue
                line = [_latlon(p) for p in sub]
                pline = self.map.set_path(line, color=color, width=3)
                self._paths.append(pline)

    # --- animation (onglet 6) -------------------------------------------- #
    def setup_vehicles(self, paths, disabled=None):
        """Cree un marqueur vehicule par tournee (position initiale = depot)."""
        if not self.map:
            return
        disabled = disabled or set()
        self.vehicle_markers = {}
        from ui import geo_anim
        for path in paths:
            pos = geo_anim.position_at(path, 0.0)
            failed = path["vehicle"] in disabled
            color = STATE_COLORS["froid"] if failed else path["color"]
            m = self.map.set_marker(pos[1], pos[0], text=path["vehicle"],
                                    marker_color_circle=color,
                                    marker_color_outside="#000000",
                                    text_color=color)
            self.vehicle_markers[path["vehicle"]] = m

    def update_vehicles(self, paths, p, disabled=None):
        """Deplace les marqueurs vehicules a l'avancee p et met a jour les livraisons."""
        if not self.map:
            return
        disabled = disabled or set()
        from ui import geo_anim
        delivered, exposed = set(), set()
        for path in paths:
            m = self.vehicle_markers.get(path["vehicle"])
            if m is None:
                continue
            pos = geo_anim.position_at(path, p)
            m.set_position(pos[1], pos[0])
            failed = path["vehicle"] in disabled
            for n in geo_anim.delivered_stops(path, p):
                (exposed if failed else delivered).add(n)
        # mise a jour des couleurs de pharmacies
        for pid, pm in self.pharm_markers.items():
            if pid in exposed:
                col = STATE_COLORS["froid"]
            elif pid in delivered:
                col = STATE_COLORS["livree"]
            else:
                col = STATE_COLORS["fluide"]
            try:
                pm.marker_color_circle = col
                pm.draw()
            except Exception:
                pass

    def mark_new_orders(self, pharm_ids):
        """Surligne les pharmacies de nouvelles commandes urgentes (etoile)."""
        if not self.map:
            return
        for pid in pharm_ids:
            ph = next((x for x in cfg.PHARMACIES if x["id"] == pid), None)
            if ph:
                m = self.map.set_marker(ph["lat"], ph["lon"], text="★ " + pid,
                                        marker_color_circle=STATE_COLORS["nouvelle"],
                                        marker_color_outside="#b9770e",
                                        text_color="#b9770e")
                self._markers.append(m)
