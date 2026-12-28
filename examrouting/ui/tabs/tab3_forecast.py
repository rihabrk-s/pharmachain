"""Onglet 3 - Prevision et selection de la demande."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

from config import settings as cfg
from modules.forecasting import forecaster as F
from ui.widgets import MplCanvas, Console, Table, KpiCard, COLORS, run_async


class ForecastTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master)
        self.state = state
        self._build()
        self.state.subscribe("models_ready", self._on_models)

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Onglet 3 - Prevision & Selection de la demande",
                  font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Button(top, text="Lancer le forecasting (3 flux)",
                   command=self.on_forecast).pack(side="left", padx=8)

        sel = ttk.LabelFrame(self, text="Selection", padding=6)
        sel.pack(fill="x", padx=8)
        ttk.Label(sel, text="Jour cible :").grid(row=0, column=0)
        self.day_var = tk.IntVar(value=600)
        self.day_spin = ttk.Spinbox(sel, from_=0, to=729, textvariable=self.day_var,
                                    width=6, command=self._refresh_selection)
        self.day_spin.grid(row=0, column=1, padx=4)
        ttk.Label(sel, text="Creneau :").grid(row=0, column=2)
        self.slot_var = tk.IntVar(value=0)
        self.slot_spin = ttk.Spinbox(sel, from_=0, to=7, textvariable=self.slot_var,
                                     width=4, command=self._refresh_selection)
        self.slot_spin.grid(row=0, column=3, padx=4)
        ttk.Button(sel, text="Extraire commandes -> Onglet 4",
                   command=self.on_extract).grid(row=0, column=4, padx=8)

        kpis = ttk.Frame(self, padding=6)
        kpis.pack(fill="x", padx=8)
        self.kpi_rmse = KpiCard(kpis, "RMSE moyen")
        self.kpi_mae = KpiCard(kpis, "MAE moyen")
        self.kpi_mape = KpiCard(kpis, "MAPE moyen", unit="%")
        for k in (self.kpi_rmse, self.kpi_mae, self.kpi_mape):
            k.pack(side="left", padx=6)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True)
        self.canvas_dist = MplCanvas(self.nb)
        self.canvas_fc = MplCanvas(self.nb)
        self.nb.add(self.canvas_dist, text="Plot 3.1 - Distribution par catégorie")
        self.nb.add(self.canvas_fc, text="Plot 3.2 - Historique + prévision")

        right = ttk.Frame(body, width=360)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        ttk.Label(right, text="Demande journaliere prevue :",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=6)
        self.table = Table(right, ["creneau", "urgent", "refrigere", "classique"])
        self.table.pack(fill="x", padx=6, pady=4)
        self.console = Console(right, height=14)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)

    def _on_models(self):
        self.console.log("Modeles disponibles depuis l'onglet 2. "
                         "Lancez le forecasting.")

    # --- forecasting ------------------------------------------------------ #
    def on_forecast(self):
        if self.state.data is None:
            messagebox.showwarning("Donnees", "Generez les donnees (onglet 1).")
            return
        self.console.clear()
        self.console.log("Forecasting des 3 flux (LSTM, prevision par blocs "
                         "journaliers sur l'horizon de test)...")

        config = dict(cfg.DL_DEFAULTS)
        if self.state.best_config:
            config.update({k: v for k, v in self.state.best_config.items()
                           if k in config})
        df = self.state.data

        def work():
            results = {}
            errors = {}
            for flow in cfg.FLOWS:
                series = df[flow].values.astype(float)
                data = F.prepare_data(series, config["seq_len"], config["horizon"],
                                      config["train_ratio"], config["val_ratio"])
                # reutilise le modele de l'onglet 2 si entraine sur ce flux,
                # sinon entraine un LSTM compact pour ce flux
                model = None
                if (self.state.best_config.get("flow") == flow
                        and "LSTM" in self.state.models):
                    model = self.state.models["LSTM"]
                if model is None:
                    model, _, _ = F.train_model("LSTM", data, config)
                i_tr, i_va = data["splits"]
                preds, trues = F.block_forecast_region(
                    model, series, data["scaler"], config["seq_len"],
                    config["horizon"], start_idx=i_va)
                from utils.metrics import all_metrics
                met = all_metrics(trues, preds)
                # erreur historique de prevision (pour marge de securite)
                resid_std = float(np.std(trues - preds))
                results[flow] = dict(preds=preds, trues=trues, metrics=met,
                                     start=i_va, resid_std=resid_std)
            return results, config

        def done(res):
            results, config = res
            # construit un DataFrame de prevision indexe par (day, slot)
            start = min(results[f]["start"] for f in cfg.FLOWS)
            n = min(len(results[f]["preds"]) for f in cfg.FLOWS)
            rows = []
            margins = {}
            metrics_avg = dict(RMSE=[], MAE=[], MAPE=[])
            for f in cfg.FLOWS:
                for m in metrics_avg:
                    metrics_avg[m].append(results[f]["metrics"][m])
                margins[f] = 1.64 * results[f]["resid_std"]  # ~95% unilateral
            for k in range(n):
                gidx = start + k
                day = gidx // cfg.SLOTS_PER_DAY
                slot = gidx % cfg.SLOTS_PER_DAY
                row = dict(day=day, slot=slot)
                for f in cfg.FLOWS:
                    row[f] = max(0, float(results[f]["preds"][k]))
                    row[f + "_real"] = float(results[f]["trues"][k])
                rows.append(row)
            fc = pd.DataFrame(rows)
            self.state.forecast = fc
            self.state.forecast_metrics = {f: results[f]["metrics"] for f in cfg.FLOWS}
            self.state.safety_margins = margins

            self.kpi_rmse.set(f"{np.mean(metrics_avg['RMSE']):.2f}")
            self.kpi_mae.set(f"{np.mean(metrics_avg['MAE']):.2f}")
            self.kpi_mape.set(f"{np.mean(metrics_avg['MAPE']):.1f}")
            self.console.log("Forecasting termine.")
            for f in cfg.FLOWS:
                m = results[f]["metrics"]
                self.console.log(f"{f}: RMSE={m['RMSE']:.2f} MAPE={m['MAPE']:.1f}% "
                                 f"| marge securite=+{margins[f]:.1f}")
            self.console.log("\nRecommandations operationnelles :")
            self.console.log("- Appliquer la marge de securite aux urgents "
                             "(eviter rupture medicaments vitaux).")
            self.console.log("- Surveiller la saturation frigo les jours de pic "
                             "refrigere.")
            self.console.log("- Lisser les commandes classiques pour eviter "
                             "l'accumulation.")
            # borne le spinbox au domaine disponible
            self.day_spin.config(from_=int(fc["day"].min()), to=int(fc["day"].max()))
            self.day_var.set(int(fc["day"].min()))
            self._plot_forecast()
            self._refresh_selection()
            self.state.emit("forecast_ready")

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: self.console.log(f"ERREUR: {e}\n{tb}"))

    def _plot_forecast(self):
        """Plot 3.2 : historique Train + réel Test + prévision, jour surligné."""
        if self.state.forecast is None or self.state.data is None:
            return
        fc = self.state.forecast
        df = self.state.data
        flow = "urgent"  # flux de reference pour la lisibilite (le plus critique)
        c = self.canvas_fc
        c.clear()
        ax = c.fig.add_subplot(111)
        slots = cfg.SLOTS_PER_DAY
        n = len(df)
        split_idx = int(fc["day"].min()) * slots      # debut de la zone de test
        gidx = (fc["day"] * slots + fc["slot"]).values

        # historique Train (reel) en gris, Test (reel) colore, prevision pointillee
        ax.plot(np.arange(split_idx), df[flow].values[:split_idx],
                color="#95a5a6", lw=0.5, label="historique (Train)")
        ax.plot(gidx, fc[flow + "_real"].values, color=COLORS[flow], lw=0.7,
                label="réel (Test)")
        ax.plot(gidx, fc[flow].values, color="#111111", lw=0.9, ls="--",
                label="prévision")
        ax.axvline(split_idx, color="#2980b9", ls=":", lw=1,
                   label="séparation Train/Test")

        # surbrillance du jour selectionne
        day = self.day_var.get()
        d0, d1 = day * slots, (day + 1) * slots
        ax.axvspan(d0, d1, color="#f1c40f", alpha=0.35, label=f"jour {day}")

        ax.set_title(f"Plot 3.2 - {flow} : historique Train + réel Test + prévision")
        ax.set_xlabel("Créneau global (0 → 5840)")
        ax.set_ylabel("Commandes / créneau")
        ax.legend(fontsize=7, loc="upper left")
        c.draw()

    def _refresh_selection(self):
        if self.state.forecast is None:
            return
        fc = self.state.forecast
        day = self.day_var.get()
        sub = fc[fc["day"] == day]
        if sub.empty:
            self.table.set_rows([])
            return
        rows = []
        for _, r in sub.iterrows():
            rows.append((int(r["slot"]), round(r["urgent"], 1),
                         round(r["refrigere"], 1), round(r["classique"], 1)))
        self.table.set_rows(rows)
        # distribution par categorie (barres)
        c = self.canvas_dist
        c.clear()
        ax = c.fig.add_subplot(111)
        totals = [sub[f].sum() for f in cfg.FLOWS]
        ax.bar(cfg.FLOWS, totals, color=[COLORS[f] for f in cfg.FLOWS])
        ax.set_title(f"Plot 3.1 - Distribution des commandes - jour {day}")
        ax.set_ylabel("Commandes prévues (jour)")
        for i, v in enumerate(totals):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom")
        c.draw()
        self._plot_forecast()   # met a jour la surbrillance du jour (Plot 3.2)

    def on_extract(self):
        if self.state.forecast is None:
            messagebox.showwarning("Prevision", "Lancez le forecasting d'abord.")
            return
        day = self.day_var.get()
        slot = self.slot_var.get()
        fc = self.state.forecast
        sub = fc[(fc["day"] == day) & (fc["slot"] == slot)]
        if sub.empty:
            messagebox.showwarning("Selection", "Jour/creneau hors horizon.")
            return
        r = sub.iloc[0]
        margins = self.state.safety_margins
        orders_row = {f: max(0, r[f] + margins.get(f, 0)) for f in cfg.FLOWS}
        self.state.selected_orders = dict(day=day, slot=slot, demand=orders_row)
        self.console.log(f"\nCommandes extraites pour jour {day} creneau {slot} "
                         f"(marge incluse):")
        self.console.log(str({k: round(v, 1) for k, v in orders_row.items()}))
        self.console.log("-> transmises a l'onglet 4 (routage).")
        self.state.emit("orders_ready")
        messagebox.showinfo("Transmis",
                            f"Commandes du jour {day} creneau {slot} transmises "
                            f"a l'onglet 4.")
