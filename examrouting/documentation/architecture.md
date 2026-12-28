# Architecture logicielle — PHARMA-CHAIN

## Vue en couches

```
┌───────────────────────────────────────────────────────────────┐
│                    INTERFACE (ui/)                              │
│   main_window.py  ──  Notebook à 6 onglets (Tkinter)            │
│   tab1_data · tab2_deeplearning · tab3_forecast                 │
│   tab4_routing · tab5_carbon · tab6_twin                        │
└───────────────┬───────────────────────────────────────────────┘
                │  AppState (utils/state.py) — bus d'événements
                │  data_ready → models_ready → forecast_ready →
                │  orders_ready → routes_ready → emissions_ready → twin_ready
┌───────────────┴───────────────────────────────────────────────┐
│                    LOGIQUE MÉTIER (modules/)                    │
│  data_generation → exploratory_analysis → forecasting           │
│  hyperparameter_tuning → agents                                 │
│  routing (network + objective) → aco / genetic_algorithm        │
│  carbon (climatiq) → digital_twin                               │
└───────────────┬───────────────────────────────────────────────┘
                │
┌───────────────┴───────────────────────────────────────────────┐
│   MODÈLES (models/)      UTILITAIRES (utils/)   CONFIG (config/)│
│   SimpleRNN / LSTM       metrics · validators    settings.py    │
└───────────────────────────────────────────────────────────────┘
```

## Chaînage des données entre onglets

1. **Onglet 1** produit `state.data` (DataFrame 5 840 × 3 flux).
2. **Onglet 2** entraîne les modèles → `state.models`, `state.best_config`, `state.scalers`.
3. **Onglet 3** produit `state.forecast`, `state.safety_margins`, puis `state.selected_orders`.
4. **Onglet 4** construit `state.network` + `state.routes` (ACO/AG) à partir des commandes.
5. **Onglet 5** calcule `state.emissions` à partir des tournées.
6. **Onglet 6** simule les perturbations → `state.twin_results`.

Chaque transition est signalée par un événement sur le bus `AppState`, auquel les onglets avals s'abonnent pour se rafraîchir.

## Séparation des responsabilités

- **Interface** : affichage, interactions, threads non bloquants (`run_async`).
- **Logique métier** : indépendante de l'UI, testable isolément (cf. `tests/`).
- **Modèles** : réseaux PyTorch purs (pas de logique métier).
- **Optimisation** : ACO et AG partagent la même `objective.evaluate_solution`.
- **Validation** : `utils/validators.py` est indépendant des algorithmes.
