"""Onglet 1 - Données pharmaceutiques & analyse exploratoire."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from config import settings as cfg
from modules.data_generation import generator as gen
from modules.exploratory_analysis import eda as E
from ui.widgets import MplCanvas, Console, COLORS, run_async

# couleurs par type d'aléa (zones de perturbation differenciees)
HAZARD_COLORS = {"sanitaire": "#e67e22", "climatique": "#16a085",
                 "geopolitique": "#8e44ad"}


class DataTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master)
        self.state = state
        self.meta = {}
        self._build()

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Onglet 1 - Données & analyse exploratoire",
                  style="Title.TLabel").pack(side="left")
        ttk.Button(top, text="Générer les séries (5840 obs)",
                   command=self.on_generate, style="Accent.TButton").pack(side="left", padx=6)
        ttk.Button(top, text="Charger un CSV...",
                   command=self.on_load_csv).pack(side="left")
        ttk.Button(top, text="Lancer l'analyse (EDA)",
                   command=self.on_eda).pack(side="left", padx=6)
        self.status = ttk.Label(top, text="Aucune donnée chargée",
                                foreground="#c0392b")
        self.status.pack(side="left", padx=10)

        # --- simulateur de chocs ---
        shock = ttk.LabelFrame(self, text="Simulateur de chocs (indices réglables)",
                               padding=6)
        shock.pack(fill="x", padx=8)
        self.shock_vars = {}
        specs = [("sanitaire", "Indice sanitaire", 0.0, 3.0, 1.0),
                 ("meteo", "Météo / thermique", 0.0, 3.0, 1.0),
                 ("geopolitique", "Tension géopolitique", 0.0, 3.0, 1.0),
                 ("overstock", "Coef. sur-stockage", 1.0, 3.0, 1.0),
                 ("latency_days", "Latence d'impact (j)", 0, 30, 0)]
        for i, (k, lbl, lo, hi, dflt) in enumerate(specs):
            ttk.Label(shock, text=lbl).grid(row=0, column=2 * i, padx=3, sticky="e")
            v = tk.DoubleVar(value=dflt)
            ttk.Spinbox(shock, from_=lo, to=hi, increment=0.1 if k != "latency_days" else 1,
                        textvariable=v, width=6).grid(row=0, column=2 * i + 1)
            self.shock_vars[k] = v

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        self.nb = ttk.Notebook(left)
        self.nb.pack(fill="both", expand=True)
        self.canvas_raw = MplCanvas(self.nb)
        self.canvas_out = MplCanvas(self.nb)
        self.canvas_dec = MplCanvas(self.nb)
        self.canvas_cmp = MplCanvas(self.nb)
        self.nb.add(self.canvas_raw, text="Plot 1.1 - Série, aléas & outliers")
        self.nb.add(self.canvas_out, text="Plot 1.2 - Transformations")
        self.nb.add(self.canvas_dec, text="Plot 1.3 - Décomposition")
        self.nb.add(self.canvas_cmp, text="Plot 1.4 - Comparaison flux")

        right = ttk.Frame(body, width=400)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        sel = ttk.LabelFrame(right, text="Affichage", padding=6)
        sel.pack(fill="x", padx=6, pady=4)
        ttk.Label(sel, text="Flux :").grid(row=0, column=0, sticky="w")
        self.flow_var = tk.StringVar(value="urgent")
        fr = ttk.Frame(sel)
        fr.grid(row=0, column=1, columnspan=3, sticky="w")
        for f in cfg.FLOWS:
            ttk.Radiobutton(fr, text=f, value=f, variable=self.flow_var,
                            command=self._refresh_plots).pack(side="left")
        ttk.Label(sel, text="Transformation :").grid(row=1, column=0, sticky="w")
        self.transform_var = tk.StringVar(value="brute")
        ttk.Combobox(sel, textvariable=self.transform_var,
                     values=["brute", "log", "diff", "winsor"], width=10,
                     state="readonly").grid(row=1, column=1, sticky="w")
        self.transform_var.trace_add("write", lambda *a: self._refresh_plots())
        ttk.Label(right, text="Résultats EDA :", style="Sub.TLabel").pack(anchor="w", padx=6)
        self.console = Console(right, height=20)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)

    def _shocks(self):
        return {k: float(v.get()) for k, v in self.shock_vars.items()}

    # --- actions ---------------------------------------------------------- #
    def on_generate(self):
        shocks = self._shocks()
        df, meta = gen.generate_series(shocks=shocks)
        gen.save_series(df)
        self.state.data = df
        self.state.data_source = "genere"
        self.meta = meta
        rep = gen.validate_series(df)
        self.status.config(text=f"Généré : {rep['n']} obs - valide={rep['valid']}",
                           foreground=COLORS["ok"])
        self.console.clear()
        self.console.section("Génération")
        self.console.kv("Observations", rep["n"])
        self.console.kv("Chocs appliqués", shocks)
        self.console.log("Séries sauvegardées dans data/synthetic/.")
        self._refresh_plots()
        self.state.set_status("Données générées.", 1.0)
        self.state.emit("data_ready")

    def on_load_csv(self):
        path = filedialog.askopenfilename(
            title="Charger un CSV de séries",
            filetypes=[("CSV", "*.csv")], initialdir=str(cfg.SYNTHETIC_DIR))
        if not path:
            return
        try:
            df = gen.load_series(path)
            if not all(f in df.columns for f in cfg.FLOWS):
                messagebox.showerror("Erreur", "Colonnes urgent/refrigere/classique absentes.")
                return
            self.state.data = df
            self.state.data_source = f"csv:{path}"
            self.meta = dict(zones={f: [] for f in cfg.FLOWS})
            self.status.config(text=f"CSV chargé : {len(df)} obs", foreground=COLORS["ok"])
            self._refresh_plots()
            self.state.emit("data_ready")
        except Exception as exc:
            messagebox.showerror("Erreur", str(exc))

    def on_eda(self):
        if self.state.data is None:
            messagebox.showwarning("Données", "Générez ou chargez des données d'abord.")
            return
        self.console.clear()
        self.console.log("Analyse en cours...")
        self.state.busy("Analyse exploratoire...")

        def work():
            return E.full_eda(self.state.data, self.meta)

        def done(res):
            self.state.eda_results = res
            self.console.clear()
            self.console.section("Statistiques descriptives")
            self.console.log(res["stats"].to_string())
            for f in cfg.FLOWS:
                r = res["flows"][f]
                self.console.section(f.upper())
                self.console.kv("Outliers Z-score / IQR",
                                f"{r['outliers_zscore']} / {r['outliers_iqr']}")
                adf = r["adf"]
                self.console.kv("ADF p-value",
                                f"{adf['pvalue']:.4f} "
                                f"({'stationnaire' if adf['stationnaire'] else 'non stat.'})")
                self.console.kv("Tendance normalisée", f"{r['trend']:.4f}")
                self.console.kv("Régime", r["regime"]["regime"])
                rs = r["resilience"]
                self.console.kv("Score résilience", rs["score"])
            self._refresh_plots()
            self.state.status_done("EDA terminée.")
            self.state.emit("eda_ready")

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: (self.console.log(f"ERREUR: {e}"),
                                          self.state.status_done("Erreur.")))

    # --- plots ------------------------------------------------------------ #
    def _refresh_plots(self):
        if self.state.data is None:
            return
        df = self.state.data
        flow = self.flow_var.get()
        s = df[flow]

        # Plot 1.1 : serie brute + zones d'aléas differenciees + outliers rouges
        c = self.canvas_raw
        c.clear()
        ax = c.fig.add_subplot(111)
        ax.plot(df.index, s, color=COLORS[flow], lw=0.6, label=f"{flow}")
        seen = set()
        for (a, b, name, kind) in self.meta.get("zones", {}).get(flow, []):
            col = HAZARD_COLORS.get(kind, "orange")
            lbl = kind if kind not in seen else None
            seen.add(kind)
            ax.axvspan(df.index[a], df.index[min(b, len(df) - 1)], color=col,
                       alpha=0.18, label=lbl)
        zmask = E.detect_outliers_zscore(s)
        ax.scatter(df.index[zmask], s[zmask], c="red", s=12, zorder=5,
                   label="outliers (Z)")
        # volume cumule sur axe secondaire
        ax2 = ax.twinx()
        ax2.plot(df.index, s.cumsum(), color="#34495e", lw=0.8, ls=":",
                 label="volume cumulé")
        ax2.set_ylabel("Volume cumulé (commandes)")
        ax.set_title(f"Plot 1.1 - {flow} : série brute, aléas (couleur=type) & outliers")
        ax.set_ylabel("Commandes / créneau"); ax.set_xlabel("Date")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
        c.draw()

        # Plot 1.2 : transformation (log / diff / winsor) + ADF
        c = self.canvas_out
        c.clear()
        ax = c.fig.add_subplot(111)
        kind = self.transform_var.get()
        st = E.transform_series(s, kind)
        ax.plot(st.index, st.values, color=COLORS[flow], lw=0.6)
        try:
            adf = E.adf_test(st)
            txt = (f"ADF p={adf['pvalue']:.4f} "
                   f"({'stationnaire' if adf['stationnaire'] else 'non stat.'})")
        except Exception:
            txt = ""
        ax.set_title(f"Plot 1.2 - Transformation '{kind}' — {txt}")
        ax.set_ylabel("Valeur transformée"); ax.set_xlabel("Date")
        c.draw()

        # Plot 1.3 : decomposition (4 composantes)
        c = self.canvas_dec
        c.clear()
        reg = (self.state.eda_results.get("flows", {}).get(flow, {})
               .get("regime", {}).get("regime", "additive"))
        try:
            dec = E.decompose(s, model=reg)
            axes = c.fig.subplots(4, 1, sharex=True)
            axes[0].plot(df.index, dec.observed, color=COLORS[flow], lw=0.5)
            axes[0].set_ylabel("Observé")
            axes[1].plot(df.index, dec.trend, color="black", lw=0.8)
            axes[1].set_ylabel("Tendance")
            axes[2].plot(df.index, dec.seasonal, color="green", lw=0.5)
            axes[2].set_ylabel("Saison")
            axes[3].plot(df.index, dec.resid, color="purple", lw=0.4)
            axes[3].set_ylabel("Résidu")
            c.fig.suptitle(f"Plot 1.3 - Décomposition {reg} — {flow}")
        except Exception as exc:
            ax = c.fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Décomposition indisponible:\n{exc}", ha="center")
        c.draw()

        # Plot 1.4 : comparaison des 3 flux
        c = self.canvas_cmp
        c.clear()
        ax = c.fig.add_subplot(111)
        for f in cfg.FLOWS:
            ax.plot(df.index, df[f].rolling(16).mean(), color=COLORS[f], label=f, lw=0.8)
        ax.set_title("Plot 1.4 - Comparaison des 3 flux (moyenne glissante 16)")
        ax.set_ylabel("Commandes (lissées)"); ax.legend()
        c.draw()
