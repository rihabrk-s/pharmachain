"""Onglet 4 - Routage multi-flotte et optimisation ACO / AG."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

from config import settings as cfg
from modules.routing.network import LogisticsNetwork, orders_from_forecast
from modules.routing import objective as obj
from modules.aco.aco import ACORouter
from modules.genetic_algorithm.ga import GARouter
from utils.validators import validate_solution
from ui.widgets import MplCanvas, Console, Table, KpiCard, COLORS, run_async


class RoutingTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master)
        self.state = state
        self.network = LogisticsNetwork.build()
        self.state.network = self.network
        self.orders = None
        self._build()
        self.state.subscribe("orders_ready", self._on_orders)

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Onglet 4 - Routage multi-flotte (ACO / AG)",
                  font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Button(top, text="Importer commandes (onglet 3)",
                   command=self._on_orders).pack(side="left", padx=8)
        ttk.Button(top, text="Optimiser ACO + AG",
                   command=self.on_optimize).pack(side="left")
        self.prog = ttk.Progressbar(top, length=160, mode="determinate")
        self.prog.pack(side="left", padx=8)
        ttk.Label(top, text="Carte (Plot 4.2) :").pack(side="left", padx=(12, 2))
        self.map_src = tk.StringVar(value="best")
        cb = ttk.Combobox(top, textvariable=self.map_src,
                          values=["best", "ACO", "AG"], width=7, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self._plot_selected_map())

        w = ttk.LabelFrame(self, text="Pondération objectif & pilotage agentique", padding=6)
        w.pack(fill="x", padx=8)
        self.wvars = {}
        for i, (k, lbl) in enumerate([("distance", "Distance"), ("time", "Temps"),
                                      ("sla", "SLA"), ("cost", "Coût")]):
            ttk.Label(w, text=lbl).grid(row=0, column=2 * i, padx=3)
            v = tk.StringVar(value=str(obj.DEFAULT_WEIGHTS[k]))
            ttk.Entry(w, textvariable=v, width=6).grid(row=0, column=2 * i + 1)
            self.wvars[k] = v
        self.alert_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(w, text="Période d'alerte (essaim intensif + réserve)",
                        variable=self.alert_var).grid(row=0, column=8, padx=12)

        kpis = ttk.Frame(self, padding=6)
        kpis.pack(fill="x", padx=8)
        self.kpi_aco = KpiCard(kpis, "Cout ACO")
        self.kpi_ga = KpiCard(kpis, "Cout AG")
        self.kpi_best = KpiCard(kpis, "Meilleur algo")
        self.kpi_valid = KpiCard(kpis, "Solution valide")
        for k in (self.kpi_aco, self.kpi_ga, self.kpi_best, self.kpi_valid):
            k.pack(side="left", padx=6)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True)
        from ui.osm_map import OSMMap
        self.osm = OSMMap(self.nb)
        self.canvas_conv = MplCanvas(self.nb)
        self.canvas_cost = MplCanvas(self.nb)
        self.nb.add(self.osm, text="Plot 4.2 - Carte OSM & itinéraires")
        self.nb.add(self.canvas_conv, text="Plot 4.1 - Convergence ACO/AG")
        self.nb.add(self.canvas_cost, text="Comparaison des coûts")

        right = ttk.Frame(body, width=380)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        ttk.Label(right, text="Tournees generees :",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=6)
        self.table = Table(right, ["vehicule", "flotte", "arrets", "km", "min", "charge"])
        self.table.pack(fill="x", padx=6, pady=4)
        self.console = Console(right, height=14)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)
        self._plot_map(None)

    def _weights(self):
        w = dict(obj.DEFAULT_WEIGHTS)
        for k, v in self.wvars.items():
            try:
                w[k] = float(v.get())
            except ValueError:
                pass
        return w

    def _on_orders(self):
        sel = self.state.selected_orders
        if not sel:
            # fallback : demande moyenne pour pouvoir tester le module seul
            demand = {"urgent": 60, "refrigere": 35, "classique": 120}
            self.console.log("Aucune commande de l'onglet 3 : demande type utilisee.")
        else:
            demand = sel["demand"]
            self.console.log(f"Commandes importees (jour {sel['day']} "
                             f"creneau {sel['slot']}).")
        self.orders = orders_from_forecast(demand)
        counts = {f: sum(1 for o in self.orders if o.flow == f) for f in cfg.FLOWS}
        self.console.log(f"{len(self.orders)} commandes : {counts}")
        self._plot_map(None)

    def on_optimize(self):
        if self.orders is None:
            self._on_orders()
        weights = self._weights()
        self.console.clear()
        # L'essaim agentique regle les parametres ACO/AG (fin du hardcode)
        from modules.agents.routing_agents import RoutingSwarm
        alert = bool(self.alert_var.get())
        swarm = RoutingSwarm().decide(len(self.orders), alert=alert)
        self.state.routing_swarm = swarm
        self.console.section("Pilotage agentique du routage")
        for line in swarm["logs"]:
            self.console.log(line)
        aco_p, ga_p = swarm["aco"], swarm["ga"]
        self.console.log(f"Profil retenu : {swarm['level']} | reserve "
                         f"{swarm['reserve']:.0%} (urgent & frigo)")
        self.state.set_status(f"Routage ({swarm['level']}) : ACO + AG en cours...", 0.0)

        def work():
            aco = ACORouter(self.network, self.orders, weights=weights, **aco_p)
            aco_res = aco.run(progress=lambda i, n, c: self.after(
                0, lambda: (self._set_prog(0.5 * i / n),
                            self.state.set_status(f"ACO {i}/{n}", 0.5 * i / n))))
            ga = GARouter(self.network, self.orders, weights=weights, **ga_p)
            ga_res = ga.run(progress=lambda i, n, c: self.after(
                0, lambda: (self._set_prog(0.5 + 0.5 * i / n),
                            self.state.set_status(f"AG {i}/{n}", 0.5 + 0.5 * i / n))))
            # pre-chargement des itineraires rues reelles (cache OSRM) hors UI
            self.after(0, lambda: self.state.set_status("Calcul des itinéraires "
                                                        "(rues réelles)...", 0.99))
            from ui import geo_anim
            obid = {o.id: o for o in self.orders}
            for r in (aco_res, ga_res):
                try:
                    geo_anim.build_paths_from_records(r["routes"], obid,
                                                      self.network, street=True)
                except Exception:
                    pass
            return aco_res, ga_res

        def done(res):
            aco_res, ga_res = res
            self.state.routes = dict(ACO=aco_res, AG=ga_res)
            v_aco = validate_solution({"routes": aco_res["routes"]}, self.orders, self.network)
            v_ga = validate_solution({"routes": ga_res["routes"]}, self.orders, self.network)
            best = "ACO" if aco_res["cost"] <= ga_res["cost"] else "AG"
            self.state.routes["best"] = best
            self.kpi_aco.set(f"{aco_res['cost']:.0f}")
            self.kpi_ga.set(f"{ga_res['cost']:.0f}")
            self.kpi_best.set(best)
            self.kpi_valid.set("OUI" if (v_aco["valid"] and v_ga["valid"]) else "NON")
            self.console.log(f"ACO: cout={aco_res['cost']:.1f} "
                             f"dist={aco_res['components']['distance']:.1f}km "
                             f"veh={aco_res['n_vehicles']} valide={v_aco['valid']}")
            self.console.log(f"AG : cout={ga_res['cost']:.1f} "
                             f"dist={ga_res['components']['distance']:.1f}km "
                             f"veh={ga_res['n_vehicles']} valide={v_ga['valid']}")
            if v_aco["errors"]:
                self.console.log(f"Validateur ACO: {v_aco['errors'][:2]}")
            self.console.log(f"-> Meilleur algorithme : {best}")
            # etat de la reserve de capacite (urgent & frigo)
            rstatus = self.state.routes[best].get("reserve", {})
            self.console.section("Réserve de capacité (15-20%)")
            for fleet, d in rstatus.items():
                flag = "OK" if d["reserve_respectee"] else "ENTAMÉE"
                self.console.kv(fleet, f"{d['used']} utilisés / "
                                f"{d['available_hors_reserve']} hors réserve "
                                f"(total {d['total']}) -> {flag}",
                                tag="ok" if d["reserve_respectee"] else "warn")
            self.state.status_done("Routage terminé.")
            # tableau des tournees du meilleur
            best_routes = self.state.routes[best]["routes"]
            rows = [(r["vehicle"], r["fleet"], len(r["stops"]),
                     r["distance_km"], r["minutes"], r["load"]) for r in best_routes]
            self.table.set_rows(rows)
            self.map_src.set("best")
            self._plot_selected_map()          # rafraichit la carte (Plot 4.2)
            self._plot_conv(aco_res, ga_res)
            self._plot_cost(aco_res, ga_res)
            self._set_prog(0)
            self.state.emit("routes_ready")

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: self.console.log(f"ERREUR: {e}\n{tb}"))

    def _set_prog(self, frac):
        self.prog["value"] = frac * 100
        self.update_idletasks()

    # --- Plot 4.2 : carte OSM --------------------------------------------- #
    def _plot_selected_map(self):
        """Plot 4.2 : carte OSM des itineraires pour l'algo choisi."""
        if not self.state.routes:
            self._plot_map(None, "")
            return
        src = self.map_src.get()
        key = self.state.routes.get("best", "ACO") if src == "best" else src
        sol = self.state.routes.get(key)
        self._plot_map(sol, key)
        try:
            self.nb.select(self.osm)
        except Exception:
            pass

    def _plot_map(self, solution, algo_label=""):
        from ui.geo_anim import build_paths_from_records
        if not getattr(self.osm, "available", False):
            return
        self.osm.reset()
        self.osm.base_layer()
        if solution and self.orders:
            obid = {o.id: o for o in self.orders}
            paths = build_paths_from_records(solution["routes"], obid,
                                             self.network, street=True)
            self.osm.draw_routes(paths)
        self.osm.center()

    def _plot_conv(self, aco, ga):
        c = self.canvas_conv
        c.clear()
        ax = c.fig.add_subplot(111)
        ax.plot(aco["history"], color="#8e44ad", label="ACO")
        ax.plot(ga["history"], color="#16a085", label="AG")
        ax.set_title("Courbes de convergence")
        ax.set_xlabel("Iteration / Generation"); ax.set_ylabel("Meilleur cout")
        ax.legend()
        c.draw()

    def _plot_cost(self, aco, ga):
        c = self.canvas_cost
        c.clear()
        ax = c.fig.add_subplot(111)
        keys = ["distance", "time", "sla", "cost"]
        x = np.arange(len(keys))
        ax.bar(x - 0.2, [aco["components"][k] for k in keys], 0.4, label="ACO",
               color="#8e44ad")
        ax.bar(x + 0.2, [ga["components"][k] for k in keys], 0.4, label="AG",
               color="#16a085")
        ax.set_xticks(x); ax.set_xticklabels(keys)
        ax.set_title("Comparaison des composantes de cout")
        ax.legend()
        c.draw()
