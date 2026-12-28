"""
Script d'experimentation reproductible de PHARMA-CHAIN.

Execute l'ensemble de la chaine (donnees -> DL -> HPO -> routage -> CO2 ->
digital twin), sauvegarde les figures dans outputs/figures et les resultats
mesures dans outputs/results/experiment_results.json. Ces resultats alimentent
le rapport technique (resultats EFFECTIVEMENT mesures, non inventes).

    python run_experiments.py
"""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import settings as cfg
from modules.data_generation import generator as gen
from modules.exploratory_analysis import eda as E
from modules.forecasting import forecaster as F
from modules.hyperparameter_tuning import tuning as T
from modules.routing.network import LogisticsNetwork, orders_from_forecast
from modules.aco.aco import ACORouter
from modules.genetic_algorithm.ga import GARouter
from utils.validators import validate_solution
from modules.carbon.climatiq import compute_emissions, compare_referentials
from modules.digital_twin.twin import DigitalTwin

FIG = cfg.FIGURES_DIR
RES = cfg.RESULTS_DIR


def savefig(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  figure:", path.name)
    return str(path.relative_to(cfg.BASE_DIR))


def main():
    results = {}
    F.set_seed()
    print("[1] Donnees + EDA")
    df, meta = gen.generate_series()
    gen.save_series(df)
    eda = E.full_eda(df, meta)
    results["data"] = dict(
        n_obs=len(df),
        stats={f: dict(df[f].describe().round(2)) for f in cfg.FLOWS},
        regimes={f: eda["flows"][f]["regime"]["regime"] for f in cfg.FLOWS},
        adf={f: round(eda["flows"][f]["adf"]["pvalue"], 4) for f in cfg.FLOWS},
        outliers={f: dict(z=eda["flows"][f]["outliers_zscore"],
                          iqr=eda["flows"][f]["outliers_iqr"]) for f in cfg.FLOWS},
        resilience={f: eda["flows"][f]["resilience"]["score"] for f in cfg.FLOWS},
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    for f in cfg.FLOWS:
        ax.plot(df.index, df[f].rolling(16).mean(), label=f)
    ax.legend(); ax.set_title("Comparaison des 3 flux (moyenne glissante 16)")
    results["fig_series"] = savefig(fig, "01_series.png")

    print("[2] Deep Learning SimpleRNN vs LSTM (flux urgent)")
    series = df["urgent"].values.astype(float)
    config = dict(cfg.DL_DEFAULTS); config["epochs"] = 12
    data = F.prepare_data(series, config["seq_len"], config["horizon"],
                          config["train_ratio"], config["val_ratio"])
    dl = {}
    fig, ax = plt.subplots(figsize=(8, 4))
    for kind, color in (("SimpleRNN", "#e67e22"), ("LSTM", "#2980b9")):
        t0 = time.time()
        model, hist, met = F.train_model(kind, data, config)
        dl[kind] = dict(metrics={k: round(v, 3) for k, v in met.items()},
                        train_time_s=round(time.time() - t0, 1))
        ax.plot(hist["train_loss"], color=color, label=f"{kind} train")
        ax.plot(hist["val_loss"], color=color, ls="--", label=f"{kind} val")
    ax.legend(); ax.set_title("Convergence SimpleRNN vs LSTM"); ax.set_xlabel("epoque")
    results["deep_learning"] = dl
    results["fig_loss"] = savefig(fig, "02_loss.png")

    print("[3] HPO : 3 politiques (LSTM)")
    pol = T.run_all_policies("LSTM", data, manual_config=config)
    results["hpo"] = {p: dict(metrics={k: round(v, 3) for k, v in r["metrics"].items()},
                              config={k: r["config"][k] for k in
                                      ("hidden_size", "num_layers", "dropout",
                                       "learning_rate")})
                      for p, r in pol.items()}
    fig, ax = plt.subplots(figsize=(7, 4))
    ps = list(pol.keys()); x = np.arange(len(ps))
    ax.bar(x - 0.2, [pol[p]["metrics"]["RMSE"] for p in ps], 0.2, label="RMSE")
    ax.bar(x, [pol[p]["metrics"]["MAE"] for p in ps], 0.2, label="MAE")
    ax.bar(x + 0.2, [pol[p]["metrics"]["MAPE"] for p in ps], 0.2, label="MAPE")
    ax.set_xticks(x); ax.set_xticklabels(ps); ax.legend()
    ax.set_title("Comparaison des 3 politiques HPO (LSTM)")
    results["fig_hpo"] = savefig(fig, "03_hpo.png")

    print("[4] Routage ACO vs AG")
    net = LogisticsNetwork.build()
    orders = orders_from_forecast({"urgent": 60, "refrigere": 35, "classique": 120})
    t0 = time.time(); aco = ACORouter(net, orders, n_ants=12, n_iter=30).run()
    aco_t = round(time.time() - t0, 1)
    t0 = time.time(); ga = GARouter(net, orders, pop_size=25, generations=35).run()
    ga_t = round(time.time() - t0, 1)
    v_aco = validate_solution({"routes": aco["routes"]}, orders, net)
    v_ga = validate_solution({"routes": ga["routes"]}, orders, net)
    results["routing"] = dict(
        n_orders=len(orders),
        ACO=dict(cost=round(aco["cost"], 1), distance=round(aco["components"]["distance"], 1),
                 time=round(aco["components"]["time"], 1), sla=round(aco["components"]["sla"], 1),
                 vehicles=aco["n_vehicles"], valid=v_aco["valid"], time_s=aco_t),
        AG=dict(cost=round(ga["cost"], 1), distance=round(ga["components"]["distance"], 1),
                time=round(ga["components"]["time"], 1), sla=round(ga["components"]["sla"], 1),
                vehicles=ga["n_vehicles"], valid=v_ga["valid"], time_s=ga_t),
        best="ACO" if aco["cost"] <= ga["cost"] else "AG")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(aco["history"], label="ACO", color="#8e44ad")
    ax.plot(ga["history"], label="AG", color="#16a085")
    ax.legend(); ax.set_title("Convergence ACO vs AG"); ax.set_xlabel("iteration")
    results["fig_conv"] = savefig(fig, "04_convergence.png")

    best = results["routing"]["best"]
    best_routes = (aco if best == "ACO" else ga)["routes"]

    print("[5] Emissions CO2")
    emis = compute_emissions(best_routes)
    comp = compare_referentials(best_routes)
    results["carbon"] = dict(total_co2e_kg=emis["total_co2e_kg"], mode=emis["mode"],
                             referentials=comp["table"], selected=comp["selected"],
                             per_fleet={f: round(d["co2e_kg"], 3)
                                        for f, d in emis["per_fleet"].items()})
    fig, ax = plt.subplots(figsize=(7, 4))
    refs = list(comp["table"].keys())
    colors = ["#27ae60" if r == comp["selected"] else "#95a5a6" for r in refs]
    ax.bar(refs, list(comp["table"].values()), color=colors)
    ax.set_title("CO2e total par referentiel (vert = retenu)")
    results["fig_co2"] = savefig(fig, "05_co2.png")

    print("[6] Digital Twin")
    twin = DigitalTwin(net, orders, best_routes)
    tw = twin.run_all()
    results["twin"] = dict(nominal=tw["nominal"],
                           scenarios=[dict(name=s["name"], perturbed=s["perturbed"],
                                           reacted=s["reacted"], reaction=s["reaction"])
                                      for s in tw["scenarios"]])
    fig, ax = plt.subplots(figsize=(9, 4))
    names = [s["name"][:14] for s in tw["scenarios"]]
    x = np.arange(len(names))
    ax.axhline(tw["nominal"]["resilience"], color="green", ls=":", label="nominal")
    ax.plot(x, [s["perturbed"]["resilience"] for s in tw["scenarios"]], "o-",
            color="#e74c3c", label="perturbe")
    ax.plot(x, [s["reacted"]["resilience"] for s in tw["scenarios"]], "s-",
            color="#27ae60", label="apres reaction")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.legend()
    ax.set_title("Score de resilience par scenario")
    results["fig_resilience"] = savefig(fig, "06_resilience.png")

    out = RES / "experiment_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print("\nResultats sauvegardes:", out)
    return results


if __name__ == "__main__":
    main()
