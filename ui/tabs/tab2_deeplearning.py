"""Onglet 2 - Modelisation (SimpleRNN/LSTM) & politiques de reglage."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

from config import settings as cfg
from modules.forecasting import forecaster as F
from modules.hyperparameter_tuning import tuning as T
from ui.widgets import MplCanvas, Console, KpiCard, COLORS, run_async


class DeepLearningTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master)
        self.state = state
        self.stop_event = threading.Event()
        self._build()

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Onglet 2 - Modélisation & politiques de réglage",
                  style="Title.TLabel").pack(side="left")
        self.split_lbl = ttk.Label(top, text="Split Train/Val/Test : —",
                                    style="Sub.TLabel")
        self.split_lbl.pack(side="right")

        cfgfr = ttk.LabelFrame(self, text="Hyperparamètres (politique manuelle)", padding=6)
        cfgfr.pack(fill="x", padx=8)
        self.vars = {}
        fields = [("flow", "Flux", "urgent"),
                  ("seq_len", "Fenêtre", cfg.DL_DEFAULTS["seq_len"]),
                  ("horizon", "Horizon", cfg.DL_DEFAULTS["horizon"]),
                  ("hidden_size", "Neurones", cfg.DL_DEFAULTS["hidden_size"]),
                  ("num_layers", "Couches réc.", cfg.DL_DEFAULTS["num_layers"]),
                  ("dense_layers", "Couches denses", cfg.DL_DEFAULTS["dense_layers"]),
                  ("dense_units", "Unités denses", cfg.DL_DEFAULTS["dense_units"]),
                  ("activation", "Activation", cfg.DL_DEFAULTS["activation"]),
                  ("dropout", "Dropout", cfg.DL_DEFAULTS["dropout"]),
                  ("learning_rate", "LR", cfg.DL_DEFAULTS["learning_rate"]),
                  ("batch_size", "Batch", cfg.DL_DEFAULTS["batch_size"]),
                  ("epochs", "Époques", cfg.DL_DEFAULTS["epochs"])]
        for i, (k, label, default) in enumerate(fields):
            r, col = divmod(i, 6)
            ttk.Label(cfgfr, text=label).grid(row=r, column=2 * col, padx=2,
                                              pady=2, sticky="e")
            if k == "flow":
                v = tk.StringVar(value=default)
                ttk.Combobox(cfgfr, textvariable=v, values=list(cfg.FLOWS),
                             width=9, state="readonly").grid(row=r, column=2 * col + 1)
            elif k == "activation":
                v = tk.StringVar(value=default)
                ttk.Combobox(cfgfr, textvariable=v,
                             values=["relu", "tanh", "sigmoid"], width=8,
                             state="readonly").grid(row=r, column=2 * col + 1)
            else:
                v = tk.StringVar(value=str(default))
                ttk.Entry(cfgfr, textvariable=v, width=8).grid(row=r, column=2 * col + 1)
            self.vars[k] = v

        srch = ttk.LabelFrame(self, text="Recherche d'hyperparamètres (rapide)", padding=6)
        srch.pack(fill="x", padx=8)
        ttk.Label(srch, text="Nb essais").pack(side="left")
        self.n_trials = tk.IntVar(value=10)
        ttk.Spinbox(srch, from_=3, to=50, textvariable=self.n_trials,
                    width=5).pack(side="left", padx=4)
        ttk.Label(srch, text="Époques/essai").pack(side="left")
        self.trial_epochs = tk.IntVar(value=5)
        ttk.Spinbox(srch, from_=2, to=20, textvariable=self.trial_epochs,
                    width=5).pack(side="left", padx=4)
        ttk.Label(srch, text="(early stopping + MedianPruner + sous-échantillonnage)",
                  style="Sub.TLabel").pack(side="left", padx=8)

        btns = ttk.Frame(self, padding=6)
        btns.pack(fill="x", padx=8)
        ttk.Button(btns, text="Entraîner SimpleRNN + LSTM (manuel)",
                   command=self.on_train_both, style="Accent.TButton").pack(side="left")
        ttk.Button(btns, text="Politique classique (Optuna)",
                   command=lambda: self.on_policy("classique")).pack(side="left", padx=6)
        ttk.Button(btns, text="Politique agentique",
                   command=lambda: self.on_policy("agentique")).pack(side="left")
        ttk.Button(btns, text="Comparer les 3 politiques",
                   command=self.on_compare_policies).pack(side="left", padx=6)
        ttk.Button(btns, text="⏹ Arrêter", command=self.on_stop).pack(side="left")
        self.prog = ttk.Progressbar(btns, length=180, mode="determinate")
        self.prog.pack(side="left", padx=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True)
        self.canvas_loss = MplCanvas(self.nb)
        self.canvas_cmp = MplCanvas(self.nb)
        self.canvas_pol = MplCanvas(self.nb)
        self.nb.add(self.canvas_loss, text="Courbes de perte")
        self.nb.add(self.canvas_cmp, text="RNN vs LSTM")
        self.nb.add(self.canvas_pol, text="Comparaison politiques")

        right = ttk.Frame(body, width=380)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.console = Console(right, height=26)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)

    # --- helpers ---------------------------------------------------------- #
    def _manual_config(self):
        c = dict(cfg.DL_DEFAULTS)
        for k in ("seq_len", "horizon", "hidden_size", "num_layers",
                  "batch_size", "epochs", "dense_layers", "dense_units"):
            c[k] = int(float(self.vars[k].get()))
        for k in ("dropout", "learning_rate"):
            c[k] = float(self.vars[k].get())
        c["activation"] = self.vars["activation"].get()
        return c

    def _get_data(self, config):
        if self.state.data is None:
            messagebox.showwarning("Données", "Générez les données (onglet 1).")
            return None
        flow = self.vars["flow"].get()
        series = self.state.data[flow].values.astype(float)
        data = F.prepare_data(series, config["seq_len"], config["horizon"],
                              config["train_ratio"], config["val_ratio"])
        i_tr, i_va = data["splits"]
        n = len(series)
        self.split_lbl.config(
            text=f"Split (flux {flow}) : Train={i_tr} | Val={i_va - i_tr} | "
                 f"Test={n - i_va} créneaux")
        return data, flow, series

    def _log(self, msg, tag=None):
        self.after(0, lambda: self.console.log(msg, tag))

    def _prog(self, i, n, extra=None):
        def upd():
            self.prog["value"] = 100 * i / max(1, n)
            self.state.set_status(f"Essai {i}/{n}" +
                                  (f" (RMSE={extra:.3f})" if extra else ""),
                                  i / max(1, n))
        self.after(0, upd)

    def on_stop(self):
        self.stop_event.set()
        self._log("⏹ Arrêt demandé : conservation du meilleur résultat trouvé...",
                  "warn")

    # --- actions ---------------------------------------------------------- #
    def on_train_both(self):
        config = self._manual_config()
        got = self._get_data(config)
        if got is None:
            return
        data, flow, series = got
        self.stop_event.clear()
        self.console.clear()
        self.console.section(f"Entraînement manuel SimpleRNN & LSTM (flux {flow})")
        self.state.busy("Entraînement SimpleRNN + LSTM...")

        def work():
            out = {}
            for kind in ("SimpleRNN", "LSTM"):
                def prog(e, tot, tl, vl, kind=kind):
                    self._log(f"[{kind}] époque {e}/{tot} train={tl:.4f} val={vl:.4f}")
                m, h, met = F.train_model(kind, data, config, progress=prog,
                                          stop_event=self.stop_event)
                out[kind] = dict(model=m, history=h, metrics=met)
            return out, flow, data, series, config

        def done(res):
            out, flow, data, series, config = res
            for kind in out:
                self.state.models[kind] = out[kind]["model"]
                self.state.train_histories[kind] = out[kind]["history"]
            self.state.scalers[flow] = data["scaler"]
            self.state.best_config = dict(config); self.state.best_config["flow"] = flow
            self.state.hpo_results.setdefault("manuelle", {})
            for kind in out:
                self.state.hpo_results["manuelle"][kind] = out[kind]["metrics"]
            self.console.section("Métriques (test)")
            for kind in out:
                m = out[kind]["metrics"]
                self.console.kv(kind, f"RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}  "
                                f"MAPE={m['MAPE']:.2f}%")
            self._plot_loss(out)
            self._plot_cmp(out, data, series, config)
            self.state.emit("models_ready")
            self.state.status_done("Entraînement terminé.")
            self.prog["value"] = 0

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: (self._log(f"ERREUR: {e}", "bad"),
                                          self.state.status_done("Erreur.")))

    def on_policy(self, policy):
        config = self._manual_config()
        got = self._get_data(config)
        if got is None:
            return
        data, flow, series = got
        kind = "LSTM"
        self.stop_event.clear()
        self.console.clear()
        n_tr = int(self.n_trials.get()); ep = int(self.trial_epochs.get())
        self.console.section(f"Politique {policy} — {kind} (flux {flow})")
        self.state.busy(f"Recherche {policy} en cours...")

        def work():
            if policy == "classique":
                return T.policy_optuna(kind, data, n_trials=n_tr, epochs=ep,
                                       progress=self._prog, log_cb=self._log,
                                       stop_event=self.stop_event)
            return T.policy_agentic(kind, data, epochs=ep, log_cb=self._log,
                                    stop_event=self.stop_event)

        def done(res):
            self.state.hpo_results[policy] = dict(LSTM=res["metrics"], full=res)
            self.console.section("Configuration retenue")
            self.console.log(str(res["config"]))
            m = res["metrics"]
            self.console.kv("RMSE / MAE / MAPE",
                            f"{m['RMSE']:.3f} / {m['MAE']:.3f} / {m['MAPE']:.2f}%",
                            tag="ok")
            if policy == "classique" and "n_pruned" in res["extra"]:
                self.console.kv("Essais élagués (pruner)", res["extra"]["n_pruned"])
            self.state.models[kind] = res["model"]
            self.state.scalers[flow] = data["scaler"]
            self.state.best_config = dict(res["config"]); self.state.best_config["flow"] = flow
            self.state.emit("models_ready")
            self.state.status_done(f"Politique {policy} terminée.")
            self.prog["value"] = 0

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: (self._log(f"ERREUR: {e}\n{tb}", "bad"),
                                          self.state.status_done("Erreur.")))

    def on_compare_policies(self):
        config = self._manual_config()
        got = self._get_data(config)
        if got is None:
            return
        data, flow, series = got
        kind = "LSTM"
        self.stop_event.clear()
        self.console.clear()
        n_tr = int(self.n_trials.get()); ep = int(self.trial_epochs.get())
        self.console.section(f"Comparaison des 3 politiques — {kind} (flux {flow})")
        self.state.busy("Comparaison des 3 politiques...")

        def work():
            man = T.policy_manual(kind, data, config)
            self._log(f"manuelle: RMSE={man['metrics']['RMSE']:.3f}")
            cla = T.policy_optuna(kind, data, n_trials=n_tr, epochs=ep,
                                  progress=self._prog, log_cb=self._log,
                                  stop_event=self.stop_event)
            self._log(f"classique: RMSE={cla['metrics']['RMSE']:.3f}")
            age = T.policy_agentic(kind, data, epochs=ep, log_cb=self._log,
                                   stop_event=self.stop_event)
            self._log(f"agentique: RMSE={age['metrics']['RMSE']:.3f}")
            return dict(manuelle=man, classique=cla, agentique=age)

        def done(res):
            rows = []
            self.console.section("Résultats comparés (LSTM)")
            for pol, r in res.items():
                m = r["metrics"]
                self.console.kv(pol, f"RMSE={m['RMSE']:.3f} MAE={m['MAE']:.3f} "
                                f"MAPE={m['MAPE']:.2f}%")
                rows.append((pol, m["RMSE"], m["MAE"], m["MAPE"]))
                self.state.hpo_results[pol] = dict(LSTM=m, full=r)
            self._plot_policies(rows)
            best = min(res.values(), key=lambda r: r["metrics"]["RMSE"])
            self.state.models["LSTM"] = best["model"]
            self.state.scalers[flow] = data["scaler"]
            self.state.best_config = dict(best["config"]); self.state.best_config["flow"] = flow
            self.state.emit("models_ready")
            self.state.status_done("Comparaison terminée.")
            self.prog["value"] = 0

        run_async(self, work, on_done=done,
                  on_error=lambda e, tb: (self._log(f"ERREUR: {e}\n{tb}", "bad"),
                                          self.state.status_done("Erreur.")))

    # --- plots ------------------------------------------------------------ #
    def _plot_loss(self, out):
        c = self.canvas_loss
        c.clear()
        ax = c.fig.add_subplot(111)
        for kind, color in (("SimpleRNN", "#e67e22"), ("LSTM", "#2980b9")):
            h = out[kind]["history"]
            ax.plot(h["train_loss"], color=color, label=f"{kind} entraînement")
            ax.plot(h["val_loss"], color=color, ls="--", label=f"{kind} validation")
        ax.set_title("Plot 2.1 - Convergence (perte MSE)")
        ax.set_xlabel("Époque"); ax.set_ylabel("Perte MSE"); ax.legend()
        c.draw()

    def _plot_cmp(self, out, data, series, config):
        c = self.canvas_cmp
        c.clear()
        ax = c.fig.add_subplot(111)
        Xte, Yte = data["test"]
        scaler = data["scaler"]
        import torch
        n_show = min(200, len(Yte))
        ytrue = scaler.inverse(Yte[:n_show, 0])
        ax.plot(ytrue, color="black", label="réel", lw=1)
        for kind, color in (("SimpleRNN", "#e67e22"), ("LSTM", "#2980b9")):
            m = out[kind]["model"]
            m.eval()
            with torch.no_grad():
                pred = m(torch.from_numpy(Xte[:n_show])).numpy()[:, 0]
            ax.plot(scaler.inverse(pred), color=color, label=kind, lw=0.9)
        ax.set_title("Plot 2.2 - Prédictions vs réel (1er pas du bloc test)")
        ax.set_xlabel("Bloc test"); ax.set_ylabel("Commandes"); ax.legend()
        c.draw()

    def _plot_policies(self, rows):
        c = self.canvas_pol
        c.clear()
        ax = c.fig.add_subplot(111)
        pols = [r[0] for r in rows]
        x = np.arange(len(pols))
        ax.bar(x - 0.2, [r[1] for r in rows], 0.2, label="RMSE")
        ax.bar(x, [r[2] for r in rows], 0.2, label="MAE")
        ax.bar(x + 0.2, [r[3] for r in rows], 0.2, label="MAPE")
        ax.set_xticks(x); ax.set_xticklabels(pols)
        ax.set_title("Plot 2.3 - Comparaison des 3 politiques (LSTM)")
        ax.set_ylabel("Erreur"); ax.legend()
        c.draw()
