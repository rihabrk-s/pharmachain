"""
Tests automatises de PHARMA-CHAIN.

Couvre : donnees, deep learning (fuite temporelle, metriques, horizon),
routage (conformite, capacite, chaine du froid), ecologie, digital twin.

Lancement :
    python -m unittest tests.test_pharma_chain -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from config import settings as cfg
from modules.data_generation import generator as gen
from modules.forecasting import forecaster as F
from modules.routing.network import LogisticsNetwork, orders_from_forecast
from modules.aco.aco import ACORouter
from modules.genetic_algorithm.ga import GARouter
from utils.validators import validate_solution
from modules.carbon.climatiq import compute_emissions, ClimatiqConnector
from modules.digital_twin.twin import DigitalTwin


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.meta = gen.generate_series()

    def test_three_flows(self):
        for f in cfg.FLOWS:
            self.assertIn(f, self.df.columns)

    def test_5840_observations(self):
        self.assertEqual(len(self.df), 5840)

    def test_no_invalid_values(self):
        sub = self.df[list(cfg.FLOWS)]
        self.assertTrue(sub.notna().all().all())
        self.assertTrue((sub >= 0).all().all())

    def test_dates_and_slots(self):
        self.assertEqual(self.df["slot"].nunique(), cfg.SLOTS_PER_DAY)
        self.assertEqual(self.df["day"].max(), cfg.N_YEARS * cfg.DAYS_PER_YEAR - 1)


class TestDeepLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df, _ = gen.generate_series()
        cls.series = df["urgent"].values.astype(float)
        cls.config = dict(cfg.DL_DEFAULTS); cls.config["epochs"] = 3
        cls.data = F.prepare_data(cls.series, cls.config["seq_len"],
                                  cls.config["horizon"], cls.config["train_ratio"],
                                  cls.config["val_ratio"])

    def test_no_temporal_leakage(self):
        # le scaler ne doit etre ajuste que sur le train
        i_tr, _ = self.data["splits"]
        train_mean = np.mean(self.series[:i_tr])
        self.assertAlmostEqual(self.data["scaler"].mean_, train_mean, places=3)

    def test_horizon_distinct_from_window(self):
        Xtr, Ytr = self.data["train"]
        self.assertEqual(Xtr.shape[1], self.config["seq_len"])
        self.assertEqual(Ytr.shape[1], self.config["horizon"])

    def test_training_and_metrics(self):
        for kind in ("SimpleRNN", "LSTM"):
            _, hist, met = F.train_model(kind, self.data, self.config)
            self.assertEqual(len(hist["train_loss"]), self.config["epochs"])
            for m in ("RMSE", "MAE", "MAPE"):
                self.assertIn(m, met)
                self.assertFalse(np.isnan(met[m]))

    def test_full_horizon_forecast(self):
        model, _, _ = F.train_model("LSTM", self.data, self.config)
        fc = F.recursive_forecast(model, self.series[:5000], self.data["scaler"],
                                  self.config["seq_len"], self.config["horizon"],
                                  n_steps=5840)
        self.assertEqual(len(fc), 5840)  # horizon complet atteignable


class TestRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = LogisticsNetwork.build()
        cls.orders = orders_from_forecast({"urgent": 60, "refrigere": 35,
                                           "classique": 120})

    def test_aco_solution_valid(self):
        sol = ACORouter(self.net, self.orders, n_ants=8, n_iter=12).run()
        v = validate_solution({"routes": sol["routes"]}, self.orders, self.net)
        self.assertTrue(v["valid"], v["errors"])
        self.assertEqual(v["n_served"], v["n_total"])

    def test_ga_solution_valid(self):
        sol = GARouter(self.net, self.orders, pop_size=15, generations=15).run()
        v = validate_solution({"routes": sol["routes"]}, self.orders, self.net)
        self.assertTrue(v["valid"], v["errors"])

    def test_no_incompatible_vehicle(self):
        # une commande refrigeree ne doit jamais etre sur une flotte non frigo
        sol = ACORouter(self.net, self.orders, n_ants=8, n_iter=10).run()
        for rec in sol["routes"]:
            fleet = rec["fleet"]
            for oid in rec["stops"]:
                o = next(o for o in self.orders if o.id == oid)
                self.assertEqual(o.flow, fleet)

    def test_capacity_respected(self):
        sol = ACORouter(self.net, self.orders, n_ants=8, n_iter=10).run()
        for rec in sol["routes"]:
            self.assertLessEqual(rec["load"], cfg.FLEETS[rec["fleet"]]["capacity"])

    def test_invalid_solution_rejected(self):
        # on fabrique volontairement une solution non conforme
        bad = {"routes": [dict(fleet="urgent", vehicle="urgent-1",
                               depot=cfg.WAREHOUSES[0]["id"],
                               stops=[o.id for o in self.orders if o.flow == "refrigere"][:1])]}
        v = validate_solution(bad, self.orders, self.net)
        self.assertFalse(v["valid"])


class TestCarbon(unittest.TestCase):
    def test_emissions_coherent(self):
        net = LogisticsNetwork.build()
        orders = orders_from_forecast({"urgent": 40, "refrigere": 20, "classique": 80})
        sol = ACORouter(net, orders, n_ants=8, n_iter=10).run()
        emis = compute_emissions(sol["routes"])
        self.assertGreater(emis["total_co2e_kg"], 0)
        # distinction donnees reelles / demonstration
        self.assertIn("DEMONSTRATION", emis["mode"])

    def test_api_error_handling(self):
        # sans cle, le connecteur reste en mode local sans lever d'exception
        conn = ClimatiqConnector(api_key=None)
        self.assertFalse(conn.online)
        factor, source = conn.emission_factor("moto", "ADEME")
        self.assertGreater(factor, 0)
        self.assertIn("DEMONSTRATION", source)


class TestDigitalTwin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = LogisticsNetwork.build()
        cls.orders = orders_from_forecast({"urgent": 60, "refrigere": 35,
                                           "classique": 120})
        sol = ACORouter(cls.net, cls.orders, n_ants=8, n_iter=12).run()
        cls.twin = DigitalTwin(cls.net, cls.orders, sol["routes"])
        cls.res = cls.twin.run_all()

    def test_four_scenarios(self):
        self.assertEqual(len(self.res["scenarios"]), 4)

    def test_perturbation_changes_kpi(self):
        # au moins un scenario doit degrader un KPI par rapport au nominal
        nominal = self.res["nominal"]
        degraded = False
        for sc in self.res["scenarios"]:
            if (sc["perturbed"]["otif_pct"] < nominal["otif_pct"] or
                    sc["perturbed"]["co2_kg"] > nominal["co2_kg"] or
                    sc["perturbed"]["resilience"] < nominal["resilience"]):
                degraded = True
        self.assertTrue(degraded)

    def test_cold_incident_recovery(self):
        cold = next(s for s in self.res["scenarios"]
                    if "froid" in s["name"].lower())
        # la reaction (secours) doit ameliorer la resilience vs perturbe
        self.assertGreaterEqual(cold["reacted"]["resilience"],
                                cold["perturbed"]["resilience"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
