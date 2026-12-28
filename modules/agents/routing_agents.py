"""
Essaim agentique de PILOTAGE du routage et de l'evaluation carbone.

Orchestration reelle, a base de regles et de criteres mathematiques (hors ligne),
avec des roles identifiables, des entrees et des sorties. Deux decisions :

1) Parametres ACO / AG (fin des valeurs codees en dur) :
   - Scholar     : propose plusieurs profils de parametres (leger/standard/intensif)
                   dimensionnes selon la taille du probleme (nb de commandes).
   - Reasoner    : arbitre precision vs budget de calcul et score les profils.
   - MoroccoData : renforce l'exploration en periode d'alerte (perturbations
                   El Jadida) et active la reserve de capacite.
   - Orchestrator: rend le profil final + les parametres ACO et AG.

2) Referentiel CO2 (ADEME/DEFRA/EPA/EXIOBASE/IEA) :
   - Scholar     : collecte les totaux CO2e des 5 referentiels.
   - Reasoner    : identifie le referentiel median (robustesse statistique).
   - MoroccoData : recommande ADEME (contexte reglementaire francophone/marocain).
   - Orchestrator: retient ADEME s'il est proche du median, sinon le median.
"""
from __future__ import annotations

import numpy as np

from config import settings as cfg


class _Agent:
    def __init__(self, name):
        self.name = name
        self.log = []

    def say(self, msg):
        self.log.append(f"[{self.name}] {msg}")


class RoutingSwarm:
    """Essaim qui regle les hyperparametres ACO et AG."""

    def __init__(self):
        self.scholar = _Agent("Scholar")
        self.reasoner = _Agent("Reasoner/Academic")
        self.morocco = _Agent("Morocco Data")
        self.orch = _Agent("Orchestrator")

    def decide(self, n_orders: int, alert: bool = False):
        # 1) Scholar : profils candidats dimensionnes par la taille du probleme
        profiles = {
            "leger": dict(aco=dict(n_ants=8, n_iter=18, alpha=1.0, beta=3.0, rho=0.5),
                          ga=dict(pop_size=16, generations=20, cx_rate=0.8, mut_rate=0.3)),
            "standard": dict(aco=dict(n_ants=12, n_iter=30, alpha=1.0, beta=3.5, rho=0.5),
                             ga=dict(pop_size=25, generations=35, cx_rate=0.85, mut_rate=0.3)),
            "intensif": dict(aco=dict(n_ants=20, n_iter=50, alpha=1.0, beta=4.0, rho=0.4),
                             ga=dict(pop_size=40, generations=60, cx_rate=0.9, mut_rate=0.25)),
        }
        self.scholar.say(f"{len(profiles)} profils proposes pour {n_orders} commandes.")

        # 2) Reasoner : choisit le niveau selon la taille (budget de calcul)
        if n_orders <= 20:
            level = "leger"
        elif n_orders <= 45:
            level = "standard"
        else:
            level = "intensif"
        self.reasoner.say(f"Taille={n_orders} -> profil de base '{level}' "
                          f"(compromis precision/temps de calcul).")

        # 3) Morocco Data : en alerte, on monte d'un cran + reserve de capacite
        order = ["leger", "standard", "intensif"]
        if alert and order.index(level) < 2:
            level = order[order.index(level) + 1]
            self.morocco.say(f"Periode d'ALERTE : montee au profil '{level}' "
                             f"et activation de la reserve ({cfg.CAPACITY_RESERVE_RATIO:.0%}).")
        else:
            self.morocco.say(f"Contexte nominal : profil '{level}', reserve "
                             f"{cfg.CAPACITY_RESERVE_RATIO:.0%} maintenue en secours.")

        chosen = profiles[level]
        self.orch.say(f"VERDICT routage : profil '{level}' -> "
                      f"ACO(n_ants={chosen['aco']['n_ants']}, n_iter={chosen['aco']['n_iter']}), "
                      f"AG(pop={chosen['ga']['pop_size']}, gen={chosen['ga']['generations']}).")
        logs = self.scholar.log + self.reasoner.log + self.morocco.log + self.orch.log
        return dict(level=level, aco=chosen["aco"], ga=chosen["ga"],
                    reserve=cfg.CAPACITY_RESERVE_RATIO, logs=logs)


class CarbonSwarm:
    """Essaim qui choisit le referentiel CO2."""

    def __init__(self):
        self.scholar = _Agent("Scholar")
        self.reasoner = _Agent("Reasoner/Academic")
        self.morocco = _Agent("Morocco Data")
        self.orch = _Agent("Orchestrator")

    def decide(self, totals_by_ref: dict, tol: float = 0.10):
        refs = list(totals_by_ref.keys())
        vals = np.array([totals_by_ref[r] for r in refs], dtype=float)
        self.scholar.say("Totaux CO2e collectes : "
                         + ", ".join(f"{r}={v:.2f}" for r, v in zip(refs, vals)))

        median_val = float(np.median(vals))
        median_ref = refs[int(np.argmin(np.abs(vals - median_val)))]
        self.reasoner.say(f"Referentiel median = {median_ref} "
                          f"({median_val:.2f} kg) : robustesse statistique.")

        ademe = totals_by_ref.get("ADEME")
        self.morocco.say("Recommandation contexte francophone/marocain : ADEME.")

        if ademe is not None and abs(ademe - median_val) <= tol * median_val:
            selected = "ADEME"
            reason = (f"ADEME retenu : proche du median (ecart "
                      f"{abs(ademe-median_val)/median_val:.0%} <= {tol:.0%}) et "
                      f"coherent avec le contexte reglementaire marocain.")
        else:
            selected = median_ref
            reason = (f"{median_ref} retenu : ADEME trop eloigne du median "
                      f"-> choix de la valeur mediane (robustesse).")
        self.orch.say(f"VERDICT CO2 : referentiel {selected}. {reason}")
        logs = self.scholar.log + self.reasoner.log + self.morocco.log + self.orch.log
        return dict(selected=selected, justification=reason,
                    median_ref=median_ref, logs=logs)
