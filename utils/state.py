"""
Etat partage de l'application PHARMA-CHAIN.

Un unique objet ``AppState`` est cree au demarrage et transmis a tous les
onglets. Il transporte les resultats d'un module vers le suivant :

  Onglet 1 (donnees)  -> dataframe des series temporelles
  Onglet 2 (DL/HPO)   -> modeles entraines + historiques + meilleure config
  Onglet 3 (prevision)-> commandes previsionnelles par jour/creneau
  Onglet 4 (routing)  -> tournees ACO/AG
  Onglet 5 (CO2)      -> emissions par flotte
  Onglet 6 (twin)     -> resultats de simulation

Chaque attribut vaut ``None`` tant que le module amont n'a pas produit son
resultat : les onglets avals affichent alors un message explicite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class AppState:
    # Onglet 1
    data: Any = None                      # pandas.DataFrame des 3 series
    data_source: str = "non charge"       # "genere" | "csv:<path>"
    eda_results: dict = field(default_factory=dict)

    # Onglet 2
    models: dict = field(default_factory=dict)        # {"SimpleRNN": ..., "LSTM": ...}
    train_histories: dict = field(default_factory=dict)
    hpo_results: dict = field(default_factory=dict)   # par politique
    best_config: dict = field(default_factory=dict)
    scalers: dict = field(default_factory=dict)

    # Onglet 3
    forecast: Any = None                  # DataFrame previsions sur l'horizon
    forecast_metrics: dict = field(default_factory=dict)
    safety_margins: dict = field(default_factory=dict)
    selected_orders: Any = None           # commandes extraites -> onglet 4

    # Onglet 4
    routes: dict = field(default_factory=dict)        # {"ACO": {...}, "AG": {...}}
    network: Any = None
    routing_comparison: Any = None

    # Onglet 5
    emissions: dict = field(default_factory=dict)

    # Onglet 6
    twin_results: dict = field(default_factory=dict)

    # Barre d'etat globale (branchee par la fenetre principale)
    status_bar: Any = None

    # Bus d'evenements simple : les onglets s'abonnent pour se rafraichir
    _listeners: dict = field(default_factory=dict)

    def set_status(self, text: str, frac=None) -> None:
        if self.status_bar is not None:
            try:
                self.status_bar.status(text, frac)
            except Exception:
                pass

    def busy(self, text: str) -> None:
        if self.status_bar is not None:
            try:
                self.status_bar.busy(text)
            except Exception:
                pass

    def status_done(self, text: str = "Prêt.") -> None:
        if self.status_bar is not None:
            try:
                self.status_bar.done(text)
            except Exception:
                pass

    def subscribe(self, event: str, callback: Callable) -> None:
        self._listeners.setdefault(event, []).append(callback)

    def emit(self, event: str) -> None:
        for cb in self._listeners.get(event, []):
            try:
                cb()
            except Exception as exc:  # pragma: no cover - robustesse UI
                print(f"[AppState] listener error on '{event}': {exc}")
