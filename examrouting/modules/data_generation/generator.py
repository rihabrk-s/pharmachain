"""
Generateur de series temporelles de commandes pharmaceutiques.

Produit 3 series (urgent, refrigere, classique) de 5840 observations chacune
(2 ans x 365 jours x 8 creneaux), chaque serie integrant :

  - une tendance lineaire,
  - une saisonnalite annuelle et hebdomadaire,
  - une variation journaliere (creneaux),
  - un bruit aleatoire gaussien,
  - des pics de commandes aleatoires,
  - des perturbations sanitaires / climatiques / geopolitiques (cf. settings).

Reproductible via ``RANDOM_SEED``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings as cfg


def _time_index() -> pd.DatetimeIndex:
    """Index horodate : 8 creneaux par jour sur 730 jours."""
    base = pd.Timestamp(cfg.START_DATE)
    stamps = []
    for day in range(cfg.N_YEARS * cfg.DAYS_PER_YEAR):
        for hour in cfg.SLOT_HOURS:
            stamps.append(base + pd.Timedelta(days=day, hours=hour))
    return pd.DatetimeIndex(stamps)


# intensites par defaut du simulateur de chocs (multiplicateurs par categorie)
DEFAULT_SHOCKS = dict(sanitaire=1.0, meteo=1.0, geopolitique=1.0,
                      overstock=1.0, latency_days=0)

_KIND_TO_SHOCK = {"sanitaire": "sanitaire", "climatique": "meteo",
                  "geopolitique": "geopolitique"}


def _disturbance_multiplier(flow: str, n: int, rng: np.random.Generator,
                            shocks: dict | None = None):
    """Vecteur multiplicatif (len=n) encodant les perturbations sur un flux.

    ``shocks`` permet de regler l'intensite par categorie d'aléa et d'ajouter
    une latence d'impact (decalage en jours entre l'evenement et son effet).
    Retourne aussi la liste des zones (start, end, nom, type) pour l'affichage.
    """
    shocks = {**DEFAULT_SHOCKS, **(shocks or {})}
    mult = np.ones(n)
    zones = []
    slots = cfg.SLOTS_PER_DAY
    latency = int(shocks.get("latency_days", 0)) * slots
    for dist in cfg.DISTURBANCES:
        if flow not in dist["flows"]:
            continue
        intensity = shocks.get(_KIND_TO_SHOCK.get(dist["kind"], ""), 1.0)
        s = dist["start_day"] * slots + latency
        e = min(n, s + dist["duration_days"] * slots)
        if s >= n:
            continue
        length = e - s
        if length <= 0:
            continue
        ramp = np.sin(np.linspace(0, np.pi, length))
        # l'intensite amplifie (ou attenue) l'ecart au niveau de base
        target = (dist["factor"] - 1.0) * intensity
        mult[s:e] *= 1.0 + target * ramp
        zones.append((s, e, dist["name"], dist["kind"]))
    return mult, zones


def generate_series(seed: int | None = None,
                    shocks: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Genere le DataFrame des 3 flux et un dictionnaire de metadonnees.

    ``shocks`` : dict optionnel du simulateur de chocs
    (sanitaire, meteo, geopolitique, overstock, latency_days).

    Returns
    -------
    df : DataFrame indexe par horodate, colonnes = FLOWS.
    meta : dict avec 'zones' (zones de perturbation par flux), 'params', 'shocks'.
    """
    seed = cfg.RANDOM_SEED if seed is None else seed
    shocks = {**DEFAULT_SHOCKS, **(shocks or {})}
    rng = np.random.default_rng(seed)
    idx = _time_index()
    n = len(idx)
    assert n == cfg.N_OBSERVATIONS, f"{n} != {cfg.N_OBSERVATIONS}"

    slots = cfg.SLOTS_PER_DAY
    t = np.arange(n)
    day_of_series = t // slots
    slot_of_day = t % slots
    day_of_week = (day_of_series % 7)

    columns = {}
    meta_zones = {}
    for flow in cfg.FLOWS:
        p = cfg.FLOW_PARAMS[flow]
        # tendance lineaire (sur 2 ans)
        trend = p["base"] + p["trend"] * (day_of_series / cfg.DAYS_PER_YEAR)
        # saisonnalite annuelle
        yearly = p["yearly_amp"] * np.sin(2 * np.pi * day_of_series / cfg.DAYS_PER_YEAR)
        # saisonnalite hebdomadaire (week-end plus faible)
        weekly = p["weekly_amp"] * np.cos(2 * np.pi * day_of_week / 7)
        # profil journalier (pics en milieu de journee)
        daily = p["daily_amp"] * np.sin(np.pi * slot_of_day / (slots - 1))
        # bruit
        noise = rng.normal(0, p["noise"], n)
        # pics aleatoires (le sur-stockage augmente l'amplitude des pics :
        # commandes d'anticipation des pharmacies)
        overstock = shocks.get("overstock", 1.0)
        spikes = np.where(rng.random(n) < p["spike_prob"] * overstock,
                          rng.exponential(p["spike_scale"] * p["base"] / 5 * overstock,
                                          n), 0.0)
        # perturbations (reglees par le simulateur de chocs)
        mult, zones = _disturbance_multiplier(flow, n, rng, shocks)
        meta_zones[flow] = zones

        # leger surcroit de niveau lie au sur-stockage
        base_uplift = 1.0 + 0.15 * (overstock - 1.0)
        series = (trend + yearly + weekly + daily + noise + spikes) * mult * base_uplift
        series = np.clip(np.round(series), 0, None)
        columns[flow] = series

    df = pd.DataFrame(columns, index=idx)
    df.index.name = "datetime"
    df["day"] = day_of_series
    df["slot"] = slot_of_day
    df["dow"] = day_of_week

    meta = dict(zones=meta_zones, params=cfg.FLOW_PARAMS, seed=seed, n=n,
                shocks=shocks)
    return df, meta


def save_series(df: pd.DataFrame, path=None) -> str:
    path = path or (cfg.SYNTHETIC_DIR / "pharma_series.csv")
    df.to_csv(path)
    return str(path)


def load_series(path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "datetime"
    return df


def validate_series(df: pd.DataFrame) -> dict:
    """Validation des contraintes du sujet (utilisee par les tests)."""
    report = {}
    report["has_three_flows"] = all(f in df.columns for f in cfg.FLOWS)
    report["n_observations_ok"] = len(df) == cfg.N_OBSERVATIONS
    report["no_negative"] = bool((df[list(cfg.FLOWS)] >= 0).all().all())
    report["no_nan"] = bool(df[list(cfg.FLOWS)].notna().all().all())
    report["n"] = len(df)
    report["valid"] = all(v for k, v in report.items() if isinstance(v, bool))
    return report


if __name__ == "__main__":
    df, meta = generate_series()
    print(df.head())
    print("Observations:", len(df))
    print(validate_series(df))
    save_series(df)
