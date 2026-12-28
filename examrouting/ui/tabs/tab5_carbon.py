"""Onglet 5 - Ecologie CO2 et API Climatiq."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

from config import settings as cfg
from modules.carbon.climatiq import (ClimatiqConnector, compute_emissions,
                                     compare_referentials)
from ui.widgets import MplCanvas, Console, Table, KpiCard, COLORS, run_async


class CarbonTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master)
        self.state = state
        self.connector = ClimatiqConnector()
        self._build()
        self.state.subscribe("routes_ready", self._on_routes)

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Onglet 5 - Ecologie CO2 (Climatiq)",
                  font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Label(top, text="Référentiel :").pack(side="left", padx=(12, 2))
        self.ref_var = tk.StringVar(value=cfg.SELECTED_REFERENTIAL)
        ttk.Combobox(top, textvariable=self.ref_var,
                     values=list(cfg.EMISSION_REFERENTIALS), width=10,
                     state="readonly").pack(side="left")
        self.agentic_ref = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Choix par l'essaim", variable=self.agentic_ref
                        ).pack(side="left", padx=6)
        ttk.Button(top, text="Calculer les émissions",
                   command=self.on_compute).pack(side="left", padx=8)
        self.mode_lbl = ttk.Label(top, text=self.connector.status(),
                                  foreground="#2980b9")
        self.mode_lbl.pack(side="left", padx=8)

        kpis = ttk.Frame(self, padding=6)
        kpis.pack(fill="x", padx=8)
        self.kpi_total = KpiCard(kpis, "CO2e total", unit=" kg")
        self.kpi_urgent = KpiCard(kpis, "Urgent", unit=" kg")
        self.kpi_frigo = KpiCard(kpis, "Refrigere", unit=" kg")
        self.kpi_class = KpiCard(kpis, "Classique", unit=" kg")
        for k in (self.kpi_total, self.kpi_urgent, self.kpi_frigo, self.kpi_class):
            k.pack(side="left", padx=6)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True)
        self.canvas_bar = MplCanvas(self.nb)
        self.canvas_ref = MplCanvas(self.nb)
        self.canvas_wf = MplCanvas(self.nb)
        self.nb.add(self.canvas_ref, text="Plot 5.1 - Référentiels × flotte")
        self.nb.add(self.canvas_wf, text="Plot 5.2 - Waterfall par facteur")
        self.nb.add(self.canvas_bar, text="Émissions par flotte")

        right = ttk.Frame(body, width=340)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.table = Table(right, ["referentiel", "CO2e (kg)"])
        self.table.pack(fill="x", padx=6, pady=4)
        self.console = Console(right, height=18)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)

    def _on_routes(self):
        self.console.log("Tournees recues de l'onglet 4. "
                         "Cliquez sur 'Calculer les emissions'.")

    def on_compute(self):
        if not self.state.routes or "best" not in self.state.routes:
            messagebox.showwarning("Routage", "Optimisez les tournees (onglet 4).")
            return
        best = self.state.routes["best"]
        routes = self.state.routes[best]["routes"]
        agentic = bool(self.agentic_ref.get())
        manual_ref = self.ref_var.get()
        self.console.clear()

        def work():
            comp = compare_referentials(routes, self.connector)
            swarm_logs = []
            if agentic:
                from modules.agents.routing_agents import CarbonSwarm
                dec = CarbonSwarm().decide(comp["table"])
                ref = dec["selected"]
                comp["selected"] = ref
                comp["justification"] = dec["justification"]
                swarm_logs = dec["logs"]
            else:
                ref = manual_ref
                comp["selected"] = ref
            emis = compute_emissions(routes, ref, self.connector)
            # matrice referentiel x flotte (pour Plot 5.1)
            matrix = {}
            for rr in cfg.EMISSION_REFERENTIALS:
                e = compute_emissions(routes, rr, self.connector)
                matrix[rr] = {f: e["per_fleet"].get(f, {}).get("co2e_kg", 0.0)
                              for f in cfg.FLOWS}
            return emis, comp, ref, swarm_logs, matrix

        def done(res):
            emis, comp, ref, swarm_logs, matrix = res
            self._matrix = matrix
            self.ref_var.set(ref)
            self.state.emissions = dict(emis=emis, compare=comp)
            if swarm_logs:
                self.console.section("Choix agentique du référentiel CO2")
                for line in swarm_logs:
                    self.console.log(line)
            self.kpi_total.set(f"{emis['total_co2e_kg']:.2f}")
            pf = emis["per_fleet"]
            self.kpi_urgent.set(f"{pf.get('urgent', {}).get('co2e_kg', 0):.2f}")
            self.kpi_frigo.set(f"{pf.get('refrigere', {}).get('co2e_kg', 0):.2f}")
            self.kpi_class.set(f"{pf.get('classique', {}).get('co2e_kg', 0):.2f}")
            self.mode_lbl.config(text=emis["mode"])
            self.console.log(f"Mode: {emis['mode']}")
            self.console.log(f"Source facteur: {emis['source']}")
            self.console.log(f"Referentiel actif: {ref}")
            self.console.log(f"CO2e total: {emis['total_co2e_kg']:.3f} kg")
            self.console.log(f"\n{comp['justification']}")
            self.table.set_rows([(k, round(v, 3)) for k, v in comp["table"].items()])
            self._plot_bar(emis)
            self._plot_ref(comp)
            self._plot_wf(emis)
            self.state.emit("emissions_ready")

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: self.console.log(f"ERREUR: {e}\n{tb}"))

    def _plot_bar(self, emis):
        c = self.canvas_bar
        c.clear()
        ax = c.fig.add_subplot(111)
        pf = emis["per_fleet"]
        flows = [f for f in cfg.FLOWS if f in pf]
        vals = [pf[f]["co2e_kg"] for f in flows]
        ax.bar(flows, vals, color=[COLORS[f] for f in flows])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
        ax.set_title(f"Emissions CO2e par flotte ({emis['referential']})")
        ax.set_ylabel("kg CO2e")
        c.draw()

    def _plot_ref(self, comp):
        """Plot 5.1 : barres groupées référentiel × flotte, retenu mis en évidence."""
        c = self.canvas_ref
        c.clear()
        ax = c.fig.add_subplot(111)
        matrix = getattr(self, "_matrix", {})
        refs = list(cfg.EMISSION_REFERENTIALS)
        x = np.arange(len(refs))
        w = 0.25
        for i, f in enumerate(cfg.FLOWS):
            vals = [matrix.get(r, {}).get(f, 0.0) for r in refs]
            ax.bar(x + (i - 1) * w, vals, w, color=COLORS[f],
                   label=cfg.FLEETS[f]["name"].split("(")[0].strip())
        for xi, r in enumerate(refs):
            if r == comp["selected"]:
                ax.axvspan(xi - 0.45, xi + 0.45, color="#27ae60", alpha=0.12)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r}\n(retenu)" if r == comp["selected"] else r
                            for r in refs], fontsize=8)
        ax.set_title("Plot 5.1 - Émissions CO2e par référentiel et par flotte")
        ax.set_ylabel("kg CO2e"); ax.legend(fontsize=7)
        c.draw()

    def _plot_wf(self, emis):
        """Plot 5.2 : waterfall par facteur + aléas carbone + panneau d'avis."""
        c = self.canvas_wf
        c.clear()
        ax = c.fig.add_subplot(111)
        pf = emis["per_fleet"]
        overhead = cfg.COLD_CHAIN_OVERHEAD
        # decomposition par FACTEUR
        urgent = pf.get("urgent", {}).get("co2e_kg", 0.0)
        classique = pf.get("classique", {}).get("co2e_kg", 0.0)
        frigo_tot = pf.get("refrigere", {}).get("co2e_kg", 0.0)
        frigo_base = frigo_tot / overhead if overhead else frigo_tot
        cold_extra = frigo_tot - frigo_base
        factors = [("Courses express\n(urgent)", urgent, COLORS["urgent"]),
                   ("Tournées classiques", classique, COLORS["classique"]),
                   ("Réfrigéré\n(combustion)", frigo_base, COLORS["refrigere"]),
                   ("Surcoût froid", cold_extra, "#5dade2")]

        # aléas carbone issus du Digital Twin (REELS) si disponibles
        hazards = []
        tw = self.state.twin_results
        if tw and tw.get("scenarios"):
            nom = tw["nominal"]["co2_kg"]
            hz_map = {"Congestion routiere": "Déviations (congestion)",
                      "Incident chaine du froid": "Canicule / incident froid",
                      "Vague de commandes urgentes": "Crise sanitaire (vague urgente)"}
            for sc in tw["scenarios"]:
                if sc["name"] in hz_map:
                    delta = max(0.0, sc["perturbed"]["co2_kg"] - nom)
                    if delta > 1e-6:
                        hazards.append((hz_map[sc["name"]], delta, "#e67e22"))

        cum = 0.0
        labels = []
        for i, (lbl, v, col) in enumerate(factors + hazards):
            ax.bar(i, v, bottom=cum, color=col)
            ax.text(i, cum + v, f"+{v:.2f}", ha="center", va="bottom", fontsize=7)
            cum += v
            labels.append(lbl)
        ax.bar(len(labels), cum, color="#2c3e50")
        ax.text(len(labels), cum, f"{cum:.2f}", ha="center", va="bottom", fontsize=8)
        labels.append("TOTAL")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=15)
        title = "Plot 5.2 - Waterfall par facteur"
        if hazards:
            title += " (+ aléas carbone du Digital Twin)"
        ax.set_title(title)
        ax.set_ylabel("kg CO2e cumulé")
        c.draw()

        # panneau d'avis (console)
        dominant = max(factors, key=lambda x: x[1])
        self.console.section("Avis carbone")
        self.console.kv("Facteur dominant", f"{dominant[0].strip()} ({dominant[1]:.2f} kg)")
        self.console.kv("Surcoût froid", f"{cold_extra:.2f} kg "
                        f"({100*cold_extra/max(cum,1e-6):.0f}% du total)")
        if not hazards:
            self.console.log("Astuce : lancez l'onglet 6 pour intégrer les aléas "
                             "carbone (congestion, canicule, vague urgente).")
        else:
            self.console.log("Aléas carbone intégrés depuis le Digital Twin.")
            self.console.log("Recommandation : mutualiser les tournées réfrigérées "
                             "et pré-router hors des axes congestionnés pour réduire "
                             "le surcoût froid et les déviations.")
