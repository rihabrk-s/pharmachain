"""Onglet 6 - Digital Twin & simulation d'aleas (temps reel).

Plot 6.1 : simulation ANIMEE en temps reel. Les livreurs suivent les VRAIES
rues d'El Jadida (OSRM, cf. street_router) et avancent en continu (~100 ms).
Horloge simulee 08:00 -> 16:00 (vitesse reglable). Les perturbations se
declenchent pendant l'animation : la carte et les vehicules reagissent
(reroutage, congestion, route coupee, incident froid, frigo de secours, vague
urgente). Cartes KPI et historique des evenements mis a jour en direct.

Plot 6.2 : tableau comparatif Nominal/Perturbe/Reaction + courbe de resilience.

Toutes les positions et KPI proviennent des sorties REELLES du jumeau numerique.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

from config import settings as cfg
from modules.digital_twin.twin import DigitalTwin
from ui.widgets import MplCanvas, Console, Table, KpiCard, COLORS, run_async
from ui import geo_anim

# KPI affiches (conformes au Plot 6.2 du sujet)
KPI_LABELS = [
    ("makespan_min", "Fin livraisons (min)"),
    ("cumulative_delay_min", "Retard cumulé (min)"),
    ("sla_urgent_pct", "SLA urgent %"),
    ("cold_integrity_pct", "Chaîne du froid %"),
    ("co2_kg", "CO2 (kg)"),
    ("occupancy_pct", "Occupation %"),
    ("otif_pct", "OTIF %"),
    ("resilience", "Résilience"),
]

SCENARIO_CHOICES = ["Nominal", "Congestion routiere", "Routes coupees / travaux",
                    "Incident chaine du froid", "Vague de commandes urgentes"]


class TwinTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master)
        self.state = state
        self.twin = None
        self.results = None
        self.nominal_kpi = None
        self.street = True
        self.anim_running = False
        self.anim_p = 0.0
        self.anim_job = None
        self.anim_paths = []
        self.anim_ctx = {}
        self._building = False
        self._build()
        self.state.subscribe("routes_ready", self._on_routes)

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Onglet 6 - Digital Twin & simulation d'aléas",
                  style="Title.TLabel").pack(side="left")
        ttk.Button(top, text="Initialiser le jumeau (onglet 4)",
                   command=self._on_routes).pack(side="left", padx=8)
        ttk.Button(top, text="Simuler tous les scénarios",
                   command=self.on_simulate, style="Accent.TButton").pack(side="left")
        self.clock_lbl = ttk.Label(top, text="⏱ 08:00", font=("Segoe UI", 13, "bold"))
        self.clock_lbl.pack(side="right", padx=10)

        anim = ttk.LabelFrame(self, text="Plot 6.1 - Simulation temps réel", padding=6)
        anim.pack(fill="x", padx=8)
        ttk.Label(anim, text="Scénario :").pack(side="left")
        self.scn_var = tk.StringVar(value="Nominal")
        cb = ttk.Combobox(anim, textvariable=self.scn_var, values=SCENARIO_CHOICES,
                          width=24, state="readonly")
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_scenario_change())
        ttk.Label(anim, text="État :").pack(side="left", padx=(8, 2))
        self.st_var = tk.StringVar(value="perturbe")
        cb2 = ttk.Combobox(anim, textvariable=self.st_var,
                           values=["perturbe", "apres reaction"], width=14,
                           state="readonly")
        cb2.pack(side="left")
        cb2.bind("<<ComboboxSelected>>", lambda e: self._on_scenario_change())
        ttk.Button(anim, text="▶ Lecture", command=self.anim_play).pack(side="left", padx=(8, 2))
        ttk.Button(anim, text="⏸ Pause", command=self.anim_pause).pack(side="left")
        ttk.Button(anim, text="⟲ Reset", command=self.anim_reset).pack(side="left", padx=2)
        ttk.Label(anim, text="Vitesse :").pack(side="left", padx=(8, 2))
        self.speed = tk.DoubleVar(value=0.012)
        ttk.Scale(anim, from_=0.004, to=0.05, variable=self.speed,
                  orient="horizontal", length=110).pack(side="left")
        self.anim_lbl = ttk.Label(anim, text="—", style="Sub.TLabel")
        self.anim_lbl.pack(side="left", padx=10)

        kpis = ttk.Frame(self, padding=6)
        kpis.pack(fill="x", padx=8)
        self.cards = {}
        for key, lbl in KPI_LABELS:
            card = KpiCard(kpis, lbl, width=132)
            card.pack(side="left", padx=3)
            self.cards[key] = card

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True)
        from ui.osm_map import OSMMap
        self.osm = OSMMap(self.nb)
        self.canvas_kpi = MplCanvas(self.nb)
        self.canvas_res = MplCanvas(self.nb)
        self.nb.add(self.osm, text="Plot 6.1 - Simulation animée (OSM)")
        self.nb.add(self.canvas_kpi, text="Plot 6.2 - KPI nominal vs perturbé")
        self.nb.add(self.canvas_res, text="Plot 6.2 - Score de résilience")

        right = ttk.Frame(body, width=440)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        ttk.Label(right, text="Tableau Nominal vs Perturbé vs Réaction :",
                  style="Sub.TLabel").pack(anchor="w", padx=6)
        self.table = Table(right, ["scénario", "KPI", "nominal", "perturbé", "réaction"])
        self.table.pack(fill="both", expand=False, padx=6, pady=4)
        ttk.Label(right, text="Historique des événements :",
                  style="Sub.TLabel").pack(anchor="w", padx=6)
        self.console = Console(right, height=12)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)

    # --- initialisation --------------------------------------------------- #
    def _on_routes(self):
        if not self.state.routes or "best" not in self.state.routes:
            messagebox.showwarning("Routage", "Optimisez les tournées (onglet 4).")
            return
        best = self.state.routes["best"]
        records = self.state.routes[best]["routes"]
        from modules.routing.network import orders_from_forecast
        if self.state.selected_orders:
            demand = self.state.selected_orders["demand"]
        else:
            demand = {"urgent": 60, "refrigere": 35, "classique": 120}
        orders = orders_from_forecast(demand)
        self.twin = DigitalTwin(self.state.network, orders, records)
        self.nominal_kpi = self.twin.nominal()
        self._update_cards(self.nominal_kpi)
        self.console.section("Jumeau numérique initialisé")
        self.console.log(f"Solution {best} importée. KPI nominal calculés.")
        self.scn_var.set("Nominal")
        self._prepare_animation()

    def on_simulate(self):
        if self.twin is None:
            self._on_routes()
        if self.twin is None:
            return
        self.console.clear()
        self.console.section("Simulation des 4 scénarios d'aléas")
        self.state.busy("Simulation des scénarios...")

        def work():
            return self.twin.run_all()

        def done(res):
            self.results = res
            self.state.twin_results = res
            nominal = res["nominal"]
            self.nominal_kpi = nominal
            rows = []
            for sc in res["scenarios"]:
                label = sc["name"][:16]
                axis = sc.get("axis")
                self.console.section(sc["name"] + (f" — axe {axis}" if axis else ""))
                self.console.log(f"Réaction : {sc['reaction']}")
                for key, lbl in KPI_LABELS:
                    rows.append((label, lbl, nominal.get(key), sc["perturbed"].get(key),
                                 sc["reacted"].get(key)))
                dr = sc["reacted"]["resilience"] - sc["perturbed"]["resilience"]
                self.console.kv("Résilience P→R",
                                f"{sc['perturbed']['resilience']} → "
                                f"{sc['reacted']['resilience']} ({dr:+.1f})",
                                tag="ok" if dr >= 0 else "warn")
                if "eta_after" in sc:
                    worst = sorted(sc["eta_before"].items(), key=lambda x: -x[1])[:3]
                    self.console.kv("ETA max (coupure)", ", ".join(
                        f"{p}={m:.0f}min" for p, m in worst))
                if "reserve_vehicles_used" in sc:
                    self.console.kv("Réserve mobilisée",
                                    f"{sc['reserve_vehicles_used']} véhicule(s)")
            self.table.set_rows(rows)
            self._plot_kpi(res)
            self._plot_resilience(res)
            self.console.log("\nChoisissez un scénario puis ▶ Lecture (Plot 6.1).")
            self.state.status_done("Scénarios simulés.")

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: (self.console.log(f"ERREUR: {e}\n{tb}"),
                                          self.state.status_done("Erreur.")))

    # --- animation temps reel -------------------------------------------- #
    def _scenario_dict(self, name):
        if self.results is None:
            return None
        for sc in self.results["scenarios"]:
            if sc["name"] == name:
                return sc
        return None

    def _on_scenario_change(self):
        """Changement de scenario/etat PENDANT l'animation : on garde l'avancee."""
        clock = self._clock_str(self.anim_p)
        self.console.log(f"[{clock}] Déclenchement : {self.scn_var.get()} "
                         f"[{self.st_var.get()}]", tag="warn")
        was_running = self.anim_running
        self._prepare_animation(auto_play=was_running, keep_p=True)

    def _build_context(self):
        name = self.scn_var.get()
        use_reacted = self.st_var.get() == "apres reaction"
        if name == "Nominal" or self.twin is None:
            return (self.twin.base_rbf if self.twin else {}), \
                   (self.twin.orders_by_id if self.twin else {}), \
                   dict(road_extra=None, disabled=set(), new_ids=[], event="nominal",
                        caption="État nominal (aucune perturbation)", final=self.nominal_kpi)
        sc = self._scenario_dict(name)
        if sc is None:
            return self.twin.base_rbf, self.twin.orders_by_id, \
                   dict(road_extra=None, disabled=set(), new_ids=[], event="nominal",
                        caption="(scénarios non calculés — lancez la simulation)",
                        final=self.nominal_kpi)
        obid = sc.get("orders_by_id", self.twin.orders_by_id)
        rbf = sc["reacted_rbf"] if use_reacted else sc["routes_by_fleet"]
        disabled = set() if use_reacted else set(sc.get("disabled", set()))
        ctx = dict(road_extra=sc.get("road_extra"), disabled=disabled,
                   new_ids=sc.get("new_order_ids", []), event=sc.get("event"),
                   caption=(sc["reaction"] if use_reacted else f"Perturbation : {name}"),
                   final=sc["reacted"] if use_reacted else sc["perturbed"],
                   axis=sc.get("axis"))
        return rbf, obid, ctx

    def _prepare_animation(self, auto_play=False, keep_p=False):
        self.anim_pause()
        if not keep_p:
            self.anim_p = 0.0
        if self.twin is None:
            return
        rbf, obid, ctx = self._build_context()
        net = self.state.network
        self._building = True
        self.state.busy("Calcul des itinéraires (rues réelles)...")

        def work():
            return geo_anim.build_paths_from_fleet_dict(rbf, obid, net,
                                                        street=self.street)

        def done(paths):
            self._building = False
            new_pharm = set()
            for pth in paths:
                for k, oid in enumerate(pth["stops"]):
                    if oid in set(ctx.get("new_ids", [])):
                        new_pharm.add(pth["node_ids"][k + 1])
            ctx["new_pharm"] = new_pharm
            self.anim_ctx = ctx
            self.anim_paths = paths
            self._setup_osm_scene()
            self._update_live()
            from modules.routing import street_router
            self.state.status_done(f"Itinéraires prêts ({street_router.last_mode}).")
            if auto_play:
                self.anim_play()

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: (self.console.log(f"ERREUR carte: {e}"),
                                          setattr(self, "_building", False)))

    def _setup_osm_scene(self):
        if not getattr(self.osm, "available", False) or not self.anim_paths:
            return
        ctx = self.anim_ctx
        self.osm.reset()
        self.osm.base_layer()
        self.osm.draw_routes(self.anim_paths, road_extra=ctx.get("road_extra"),
                             disabled=ctx.get("disabled", set()))
        self.osm.mark_new_orders(ctx.get("new_pharm", set()))
        self.osm.setup_vehicles(self.anim_paths, disabled=ctx.get("disabled", set()))
        self.osm.update_vehicles(self.anim_paths, self.anim_p,
                                 disabled=ctx.get("disabled", set()))
        self.osm.center()
        try:
            self.nb.select(self.osm)
        except Exception:
            pass

    def _clock_str(self, p):
        total_min = int(8 * 60 * min(max(p, 0.0), 1.0))  # 08:00 -> 16:00
        h, m = 8 + total_min // 60, total_min % 60
        return f"{h:02d}:{m:02d}"

    def _update_live(self):
        self.clock_lbl.config(text=f"⏱ {self._clock_str(self.anim_p)}")
        self.anim_lbl.config(text=f"{self.scn_var.get()} [{self.st_var.get()}] — "
                             f"{self.anim_p*100:.0f}% — {self.anim_ctx.get('caption','')}")
        self._update_cards(self._live_kpis(self.anim_p))

    def _live_kpis(self, p):
        """KPI progressifs derives de l'avancee reelle des tournees."""
        ctx = self.anim_ctx
        final = ctx.get("final") or (self.nominal_kpi or {})
        if p >= 1.0:
            return final
        disabled = ctx.get("disabled", set())
        total = delivered = cold_tot = cold_ok = urg_tot = urg_ok = 0
        for path in self.anim_paths:
            failed = path["vehicle"] in disabled
            reached = set(geo_anim.delivered_stops(path, p))
            for k, oid in enumerate(path["stops"]):
                total += 1
                nid = path["node_ids"][k + 1]
                done = (nid in reached) and not failed
                if path["fleet"] == "refrigere":
                    cold_tot += 1
                    if done:
                        cold_ok += 1
                if path["fleet"] == "urgent":
                    urg_tot += 1
                    if done:
                        urg_ok += 1
                if done:
                    delivered += 1
        def pct(a, b):
            return round(100.0 * a / b, 1) if b else 100.0
        otif = pct(delivered, total)
        cold = pct(cold_ok, cold_tot)
        occ = final.get("occupancy_pct", 0)
        return dict(
            makespan_min=round(final.get("makespan_min", 0) * p, 1),
            cumulative_delay_min=round(final.get("cumulative_delay_min", 0) * p, 1),
            sla_urgent_pct=pct(urg_ok, urg_tot),
            cold_integrity_pct=cold,
            co2_kg=round(final.get("co2_kg", 0) * p, 2),
            occupancy_pct=occ,
            otif_pct=otif,
            resilience=round(0.35 * pct(urg_ok, urg_tot) + 0.30 * cold
                             + 0.25 * otif + 0.10 * occ, 1),
        )

    def _update_cards(self, k):
        if not k:
            return
        self.cards["makespan_min"].set(k.get("makespan_min", "-"))
        self.cards["cumulative_delay_min"].set_threshold(
            k.get("cumulative_delay_min", 0), good_below=1, bad_above=30)
        self.cards["sla_urgent_pct"].set_threshold(k.get("sla_urgent_pct", 0),
                                                   good_above=95, bad_below=80)
        self.cards["cold_integrity_pct"].set_threshold(k.get("cold_integrity_pct", 0),
                                                       good_above=99, bad_below=90)
        self.cards["co2_kg"].set(k.get("co2_kg", "-"))
        self.cards["occupancy_pct"].set(k.get("occupancy_pct", "-"))
        self.cards["otif_pct"].set_threshold(k.get("otif_pct", 0),
                                            good_above=95, bad_below=80)
        self.cards["resilience"].set_threshold(k.get("resilience", 0),
                                              good_above=90, bad_below=70)

    def anim_play(self):
        if self._building:
            return
        if not self.anim_paths:
            self._prepare_animation(auto_play=True)
            return
        if self.anim_running:
            return
        self.anim_running = True
        if self.anim_p >= 1.0:
            self.anim_p = 0.0
            self._setup_osm_scene()
        self._tick()

    def anim_pause(self):
        self.anim_running = False
        if self.anim_job is not None:
            try:
                self.after_cancel(self.anim_job)
            except Exception:
                pass
            self.anim_job = None

    def anim_reset(self):
        self.anim_pause()
        self.anim_p = 0.0
        self._setup_osm_scene()
        self._update_live()

    def _tick(self):
        if not self.anim_running:
            return
        self.anim_p = min(1.0, self.anim_p + float(self.speed.get()))
        if getattr(self.osm, "available", False):
            self.osm.update_vehicles(self.anim_paths, self.anim_p,
                                     disabled=self.anim_ctx.get("disabled", set()))
        self._update_live()
        if self.anim_p >= 1.0:
            self.anim_running = False
            self.console.log(f"[{self._clock_str(1.0)}] Livraisons terminées — "
                             f"{self.scn_var.get()} [{self.st_var.get()}].", tag="ok")
            return
        self.anim_job = self.after(100, self._tick)

    # --- Plot 6.2 --------------------------------------------------------- #
    def _plot_kpi(self, res):
        c = self.canvas_kpi
        c.clear()
        ax = c.fig.add_subplot(111)
        scenarios = res["scenarios"]
        names = [s["name"][:12] for s in scenarios]
        x = np.arange(len(scenarios))
        ax.axhline(res["nominal"]["otif_pct"], color="green", ls=":", label="OTIF nominal")
        ax.bar(x - 0.2, [s["perturbed"]["otif_pct"] for s in scenarios], 0.4,
               label="perturbé", color="#e74c3c")
        ax.bar(x + 0.2, [s["reacted"]["otif_pct"] for s in scenarios], 0.4,
               label="après réaction", color="#27ae60")
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
        ax.set_title("Plot 6.2 - OTIF : nominal vs perturbé vs réaction")
        ax.set_ylabel("OTIF (%)"); ax.legend(fontsize=8)
        c.draw()

    def _plot_resilience(self, res):
        c = self.canvas_res
        c.clear()
        ax = c.fig.add_subplot(111)
        scenarios = res["scenarios"]
        names = [s["name"][:12] for s in scenarios]
        x = np.arange(len(scenarios))
        ax.axhline(res["nominal"]["resilience"], color="green", ls=":", label="nominal")
        ax.plot(x, [s["perturbed"]["resilience"] for s in scenarios], "o-",
                color="#e74c3c", label="perturbé")
        ax.plot(x, [s["reacted"]["resilience"] for s in scenarios], "s-",
                color="#27ae60", label="après réaction")
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
        ax.set_title("Plot 6.2 - Score de résilience par scénario")
        ax.set_ylabel("Résilience (0-100)"); ax.legend()
        c.draw()
