"""
Trois politiques de reglage des hyperparametres :

  1. Manuelle  : l'utilisateur fournit la configuration (DL_DEFAULTS par defaut).
  2. Classique : recherche par Optuna (TPE) + MedianPruner, minimisant la RMSE.
  3. Agentique : orchestration multi-agents (modules.agents).

Accelerations : nombre d'essais et d'epoques par essai reglables, early
stopping, pruning Optuna (MedianPruner), sous-echantillonnage des donnees
pendant la recherche puis reentrainement complet du meilleur modele. Toutes
les fonctions acceptent un ``stop_event`` (threading.Event) pour une
interruption propre conservant le meilleur resultat, et des callbacks
``progress``/``log_cb`` pour l'affichage en direct.
"""
from __future__ import annotations

import numpy as np
import optuna

from config import settings as cfg
from modules.forecasting import forecaster as F
from modules.agents.agents import OrchestratorAgent

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEARCH_SUBSAMPLE = 0.4    # fraction des fenetres d'entrainement pendant la recherche
SEARCH_PATIENCE = 2       # early stopping pendant la recherche


def policy_manual(kind: str, data: dict, config: dict | None = None,
                  progress=None, stop_event=None):
    config = config or dict(cfg.DL_DEFAULTS)
    model, history, metrics = F.train_model(kind, data, config, progress=progress,
                                            stop_event=stop_event)
    return dict(policy="manuelle", config=config, metrics=metrics,
                history=history, model=model, extra={})


def policy_optuna(kind: str, data: dict, n_trials: int = 10, epochs: int = 5,
                  progress=None, log_cb=None, stop_event=None,
                  final_epochs: int | None = None):
    """Recherche classique via Optuna (TPE + MedianPruner)."""
    trials_log = []
    best_so_far = {"rmse": float("inf")}

    def objective(trial):
        c = dict(cfg.DL_DEFAULTS)
        c.update(
            hidden_size=trial.suggest_categorical("hidden_size", [16, 32, 48, 64]),
            num_layers=trial.suggest_int("num_layers", 1, 2),
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
            learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            dense_layers=trial.suggest_int("dense_layers", 0, 2),
            activation=trial.suggest_categorical("activation", ["relu", "tanh", "sigmoid"]),
            epochs=epochs,
        )

        def epoch_cb(epoch, vloss):
            trial.report(vloss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        _, _, metrics = F.train_model(kind, data, c, patience=SEARCH_PATIENCE,
                                      sample_frac=SEARCH_SUBSAMPLE,
                                      stop_event=stop_event, epoch_cb=epoch_cb)
        rmse = metrics["RMSE"]
        best_so_far["rmse"] = min(best_so_far["rmse"], rmse)
        trials_log.append(dict(number=trial.number, config=c, metrics=metrics))
        if log_cb:
            log_cb(f"Essai {trial.number + 1}/{n_trials}: RMSE={rmse:.3f} "
                   f"(hidden={c['hidden_size']}, L={c['num_layers']}, "
                   f"dense={c['dense_layers']}, act={c['activation']}, "
                   f"drop={c['dropout']:.2f}, lr={c['learning_rate']:.1e}) "
                   f"| meilleur={best_so_far['rmse']:.3f}")
        if progress:
            progress(trial.number + 1, n_trials, rmse)
        return rmse

    def stop_cb(study, trial):
        if stop_event is not None and stop_event.is_set():
            study.stop()

    sampler = optuna.samplers.TPESampler(seed=cfg.RANDOM_SEED)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=1)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, callbacks=[stop_cb])

    # reentrainement complet du meilleur modele (donnees completes)
    best_c = dict(cfg.DL_DEFAULTS)
    best_c.update(study.best_params)
    best_c["epochs"] = final_epochs or max(10, epochs * 2)
    if log_cb:
        log_cb(f"Reentrainement du meilleur modele (donnees completes, "
               f"{best_c['epochs']} epoques)...")
    model, history, metrics = F.train_model(kind, data, best_c,
                                            patience=4, stop_event=stop_event)
    return dict(policy="classique (Optuna)", config=best_c, metrics=metrics,
                history=history, model=model,
                extra=dict(trials=trials_log, best_value=study.best_value,
                           n_pruned=len([t for t in study.trials
                                         if t.state == optuna.trial.TrialState.PRUNED])))


def policy_agentic(kind: str, data: dict, epochs: int = 5, n_candidates: int = 5,
                   progress=None, log_cb=None, stop_event=None,
                   final_epochs: int | None = None):
    """Politique agentique (orchestration multi-agents) avec recherche rapide."""
    orch = OrchestratorAgent()
    # on impose des epoques reduites pour l'exploration
    import modules.agents.agents as A
    train_kwargs = dict(patience=SEARCH_PATIENCE, sample_frac=SEARCH_SUBSAMPLE)
    # surcharge des epoques des configs proposees
    orig_propose = orch.scholar.propose

    def fast_propose(n=n_candidates):
        cfgs = orig_propose(n)
        for c in cfgs:
            c["epochs"] = epochs
        return cfgs
    orch.scholar.propose = fast_propose

    res = orch.run(kind, data, n_candidates=n_candidates, log_cb=log_cb,
                   stop_event=stop_event, train_kwargs=train_kwargs)
    if res["best"] is None:
        # interruption precoce : repli sur la config par defaut
        best_c = dict(cfg.DL_DEFAULTS)
    else:
        best_c = dict(res["best"]["config"])
    best_c["epochs"] = final_epochs or max(10, epochs * 2)
    if log_cb:
        log_cb(f"Reentrainement de la config retenue (donnees completes, "
               f"{best_c['epochs']} epoques)...")
    model, history, metrics = F.train_model(kind, data, best_c, patience=4,
                                            stop_event=stop_event)
    return dict(policy="agentique", config=best_c, metrics=metrics,
                history=history, model=model,
                extra=dict(logs=res["logs"], all=res["all"]))


def run_all_policies(kind: str, data: dict, manual_config: dict | None = None,
                     epochs: int = 5, n_trials: int = 8):
    """Execute les 3 politiques et retourne un dict comparatif."""
    return dict(
        manuelle=policy_manual(kind, data, manual_config),
        classique=policy_optuna(kind, data, n_trials=n_trials, epochs=epochs),
        agentique=policy_agentic(kind, data, epochs=epochs),
    )
