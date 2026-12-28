"""
Analyse exploratoire des series pharmaceutiques.

Fournit : statistiques descriptives, detection d'outliers (Z-score et IQR),
test de stationnarite ADF, decompositions additive et multiplicative avec
selection de regime, et un score de resilience.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose

from config import settings as cfg


def transform_series(series: pd.Series, kind: str = "brute",
                     winsor_limit: float = 0.01) -> pd.Series:
    """Applique une transformation a une serie.

    kind : 'brute' | 'log' | 'diff' | 'winsor'
      - log    : log(1+x) (stabilise la variance, regimes multiplicatifs)
      - diff   : differenciation d'ordre 1 (retire la tendance -> stationnarite)
      - winsor : winsorisation aux quantiles (ecrete les valeurs extremes)
    """
    s = series.astype(float)
    if kind == "log":
        return np.log1p(s.clip(lower=0))
    if kind == "diff":
        return s.diff().dropna()
    if kind == "winsor":
        lo, hi = s.quantile(winsor_limit), s.quantile(1 - winsor_limit)
        return s.clip(lower=lo, upper=hi)
    return s


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for flow in cfg.FLOWS:
        s = df[flow]
        rows[flow] = dict(
            moyenne=s.mean(), mediane=s.median(), variance=s.var(),
            ecart_type=s.std(), minimum=s.min(), maximum=s.max(),
            cv=s.std() / s.mean() if s.mean() else np.nan,
            asymetrie=stats.skew(s), aplatissement=stats.kurtosis(s),
        )
    return pd.DataFrame(rows).T.round(3)


def detect_outliers_zscore(series: pd.Series, thresh: float = 3.0) -> np.ndarray:
    z = np.abs(stats.zscore(series))
    return z > thresh


def detect_outliers_iqr(series: pd.Series, k: float = 1.5) -> np.ndarray:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def adf_test(series: pd.Series) -> dict:
    """Test ADF de stationnarite."""
    res = adfuller(series.dropna(), autolag="AIC")
    return dict(statistic=res[0], pvalue=res[1], n_lags=res[2],
                stationnaire=res[1] < 0.05,
                critical=res[4])


def trend_strength(series: pd.Series) -> float:
    """Pente normalisee de la tendance lineaire (indicateur simple)."""
    x = np.arange(len(series))
    slope = np.polyfit(x, series.values, 1)[0]
    return slope / (series.mean() + 1e-9)


def decompose(series: pd.Series, model: str = "additive", period: int | None = None):
    """Decomposition saisonniere en tendance / saison / residu."""
    period = period or (cfg.SLOTS_PER_DAY * 7)  # periode hebdomadaire
    s = series.copy()
    if model == "multiplicative":
        s = s.replace(0, 1e-3)  # eviter zeros pour le multiplicatif
    return seasonal_decompose(s, model=model, period=period, extrapolate_trend="freq")


def select_regime(series: pd.Series, period: int | None = None) -> dict:
    """Selectionne additif vs multiplicatif selon la variance residuelle.

    On compare la force de saisonnalite des residus des deux decompositions :
    le regime retenu est celui dont les residus sont les plus "plats"
    (variance residuelle normalisee la plus faible).
    """
    period = period or (cfg.SLOTS_PER_DAY * 7)
    out = {}
    for model in ("additive", "multiplicative"):
        try:
            dec = decompose(series, model=model, period=period)
            resid = dec.resid.dropna()
            if model == "multiplicative":
                var = np.var(resid - 1.0)
            else:
                var = np.var(resid) / (np.var(series) + 1e-9)
            out[model] = float(var)
        except Exception:
            out[model] = np.inf
    regime = "additive" if out["additive"] <= out["multiplicative"] else "multiplicative"
    return dict(scores=out, regime=regime,
                justification=(
                    "Regime additif retenu : amplitude saisonniere "
                    "approximativement constante dans le temps."
                    if regime == "additive" else
                    "Regime multiplicatif retenu : amplitude saisonniere "
                    "croissant avec le niveau de la serie."))


def resilience_score(series: pd.Series, zones) -> dict:
    """Score de resilience : capacite de la serie a revenir a la normale.

    Pour chaque zone de perturbation, on mesure l'ecart max au niveau de base
    et le temps de retour (en creneaux) a +/-10 % du niveau pre-perturbation.
    """
    vals = series.values
    events = []
    for (s, e, name, kind) in zones:
        pre = vals[max(0, s - cfg.SLOTS_PER_DAY * 7):s]
        baseline = pre.mean() if len(pre) else vals[:s].mean()
        window = vals[s:min(len(vals), e + cfg.SLOTS_PER_DAY * 14)]
        if not len(window) or baseline == 0:
            continue
        peak_dev = np.max(np.abs(window - baseline)) / baseline
        # temps de retour apres la fin de la zone
        post = vals[e:min(len(vals), e + cfg.SLOTS_PER_DAY * 21)]
        recovery = len(post)
        for i, v in enumerate(post):
            if abs(v - baseline) <= 0.10 * baseline:
                recovery = i
                break
        events.append(dict(name=name, kind=kind, deviation_max=float(peak_dev),
                           recovery_slots=int(recovery)))
    if events:
        avg_dev = np.mean([ev["deviation_max"] for ev in events])
        avg_rec = np.mean([ev["recovery_slots"] for ev in events])
        # score 0..100 : faible deviation + retour rapide -> score eleve
        score = 100 * np.exp(-avg_dev) * np.exp(-avg_rec / (cfg.SLOTS_PER_DAY * 14))
    else:
        score, avg_dev, avg_rec = 100.0, 0.0, 0.0
    return dict(events=events, score=float(round(score, 1)),
                deviation_moyenne=float(avg_dev), retour_moyen_slots=float(avg_rec))


def full_eda(df: pd.DataFrame, meta: dict | None = None) -> dict:
    """Execute l'ensemble de l'analyse et retourne un dictionnaire de resultats."""
    zones_all = (meta or {}).get("zones", {})
    results = dict(stats=descriptive_stats(df), flows={})
    for flow in cfg.FLOWS:
        s = df[flow]
        zones = zones_all.get(flow, [])
        results["flows"][flow] = dict(
            outliers_zscore=int(detect_outliers_zscore(s).sum()),
            outliers_iqr=int(detect_outliers_iqr(s).sum()),
            adf=adf_test(s),
            trend=float(trend_strength(s)),
            regime=select_regime(s),
            resilience=resilience_score(s, zones),
        )
    return results
