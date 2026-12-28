"""
Systeme multi-agents pour l'optimisation agentique des hyperparametres.

Orchestration REELLE basee sur des regles et des criteres mathematiques
(aucun LLM requis -> fonctionne hors ligne). Chaque agent a un role, des
entrees et des sorties identifiables :

* ScholarAgent      : propose un ensemble de configurations candidates
                      (exploration de l'espace de recherche) et evalue
                      rapidement chacune.
* ReasonerAgent     : raisonne sur les resultats (compromis biais/variance,
                      stabilite de la convergence) et attribue un score.
* MoroccoDataAgent  : applique le contexte local (perturbations El Jadida,
                      chaine du froid, SLA urgents) pour ponderer les configs.
* OrchestratorAgent : coordonne les 3 agents et rend le verdict final.

Chaque agent journalise ses decisions (``log``) pour la tracabilite affichee
dans l'interface.
"""
from __future__ import annotations

import numpy as np

from config import settings as cfg
from modules.forecasting import forecaster as F


class BaseAgent:
    def __init__(self, name):
        self.name = name
        self.log = []
        self.emit_cb = None   # callback live (ex: console UI)

    def say(self, msg):
        line = f"[{self.name}] {msg}"
        self.log.append(line)
        if self.emit_cb is not None:
            try:
                self.emit_cb(line)
            except Exception:
                pass


class ScholarAgent(BaseAgent):
    """Propose et evalue un ensemble de configurations candidates."""

    def __init__(self):
        super().__init__("Scholar")

    def propose(self, n=5):
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        grid = []
        hidden_choices = [16, 32, 48, 64]
        layer_choices = [1, 2]
        lr_choices = [5e-3, 1e-3, 5e-4]
        drop_choices = [0.0, 0.1, 0.2]
        for i in range(n):
            c = dict(cfg.DL_DEFAULTS)
            c.update(
                hidden_size=int(rng.choice(hidden_choices)),
                num_layers=int(rng.choice(layer_choices)),
                learning_rate=float(rng.choice(lr_choices)),
                dropout=float(rng.choice(drop_choices)),
                epochs=6,
            )
            grid.append(c)
        self.say(f"{n} configurations candidates generees (exploration).")
        return grid

    def evaluate(self, kind, data, configs, stop_event=None, train_kwargs=None):
        train_kwargs = train_kwargs or {}
        results = []
        for i, c in enumerate(configs):
            if stop_event is not None and stop_event.is_set():
                self.say("Arret demande : evaluation interrompue.")
                break
            _, hist, met = F.train_model(kind, data, c, stop_event=stop_event,
                                         **train_kwargs)
            results.append(dict(config=c, metrics=met, history=hist))
            self.say(f"config #{i}: RMSE={met['RMSE']:.2f} "
                     f"(hidden={c['hidden_size']}, layers={c['num_layers']}, "
                     f"lr={c['learning_rate']:.0e}, drop={c['dropout']}).")
        return results


class ReasonerAgent(BaseAgent):
    """Raisonne sur la precision ET la stabilite de la convergence."""

    def __init__(self):
        super().__init__("Reasoner/Academic")

    def score(self, results):
        for r in results:
            rmse = r["metrics"]["RMSE"]
            val = r["history"]["val_loss"]
            # stabilite : faible variance sur la derniere moitie des epoques
            tail = val[len(val) // 2:]
            stability = np.std(tail) / (np.mean(tail) + 1e-9)
            # penalise les modeles qui n'ont pas converge (val remonte)
            overfit = max(0.0, val[-1] - min(val)) / (min(val) + 1e-9)
            r["reason_score"] = rmse * (1 + 0.5 * stability + 0.5 * overfit)
            r["stability"] = float(stability)
            r["overfit"] = float(overfit)
        best = min(results, key=lambda r: r["reason_score"])
        self.say(f"Meilleure config sur critere precision+stabilite : "
                 f"RMSE={best['metrics']['RMSE']:.2f}, "
                 f"stabilite={best['stability']:.3f}.")
        return results


class MoroccoDataAgent(BaseAgent):
    """Pondere selon le contexte logistique marocain / El Jadida."""

    def __init__(self):
        super().__init__("MoroccoData")

    def adjust(self, kind, results):
        # Contexte : fortes perturbations saisonnieres (canicule, campagnes
        # de vaccination) -> on favorise les modeles un peu plus capacitaires
        # (LSTM, couches >1) et un dropout non nul pour la robustesse.
        for r in results:
            c = r["config"]
            bonus = 1.0
            if kind.lower() == "lstm":
                bonus *= 0.97  # LSTM mieux adapte aux longues dependances locales
            if c["dropout"] > 0:
                bonus *= 0.98  # robustesse face aux pics de demande
            if c["num_layers"] >= 2:
                bonus *= 0.99
            r["context_score"] = r["reason_score"] * bonus
        self.say("Contexte El Jadida applique : bonus robustesse (dropout, "
                 "profondeur) et dependances longues (LSTM).")
        return results


class OrchestratorAgent(BaseAgent):
    """Coordonne les agents et rend le verdict final."""

    def __init__(self):
        super().__init__("Orchestrator")
        self.scholar = ScholarAgent()
        self.reasoner = ReasonerAgent()
        self.morocco = MoroccoDataAgent()

    def run(self, kind, data, n_candidates=5, progress=None, log_cb=None,
            stop_event=None, train_kwargs=None):
        # branche le callback live sur tous les agents
        for ag in (self.scholar, self.reasoner, self.morocco, self):
            ag.emit_cb = log_cb
        self.say(f"Lancement de l'optimisation agentique pour {kind}.")
        configs = self.scholar.propose(n_candidates)
        results = self.scholar.evaluate(kind, data, configs, stop_event=stop_event,
                                        train_kwargs=train_kwargs)
        if progress:
            progress("Scholar", 1.0)
        if not results:
            return dict(best=None, all=[], logs=self.scholar.log + self.log)
        results = self.reasoner.score(results)
        if progress:
            progress("Reasoner", 1.0)
        results = self.morocco.adjust(kind, results)
        if progress:
            progress("MoroccoData", 1.0)

        best = min(results, key=lambda r: r["context_score"])
        self.say(f"VERDICT : config retenue -> hidden={best['config']['hidden_size']}, "
                 f"layers={best['config']['num_layers']}, "
                 f"lr={best['config']['learning_rate']:.0e}, "
                 f"dropout={best['config']['dropout']} "
                 f"(RMSE={best['metrics']['RMSE']:.2f}).")
        logs = (self.scholar.log + self.reasoner.log + self.morocco.log + self.log)
        return dict(best=best, all=results, logs=logs)
