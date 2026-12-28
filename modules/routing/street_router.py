"""
Itineraires routiers reels via l'API publique OSRM (Open Source Routing Machine).

Pour un couple (origine, destination), renvoie la geometrie de l'itineraire
suivant les VRAIES rues (liste de points lon/lat). Les resultats sont mis en
cache sur disque (data/processed/osrm_cache.json) pour limiter les appels
reseau et fonctionner ensuite hors ligne.

En cas d'echec reseau ou de serveur indisponible, repli sur une ligne droite
(segment origine->destination) : l'application reste fonctionnelle hors ligne,
le mode est clairement signale via ``last_mode``.
"""
from __future__ import annotations

import json
import threading

import requests

from config import settings as cfg

_CACHE_PATH = cfg.PROCESSED_DIR / "osrm_cache.json"
_OSRM_URL = "http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
_TIMEOUT = 4.0
_lock = threading.Lock()

# etat partage
STREET_ENABLED = True       # tenter OSRM (desactivable pour forcer le hors-ligne)
last_mode = "inconnu"       # "OSRM (rues reelles)" | "hors ligne (ligne droite)"


def _load_cache():
    if _CACHE_PATH.exists():
        try:
            return json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


_CACHE = _load_cache()


def _save_cache():
    try:
        _CACHE_PATH.write_text(json.dumps(_CACHE), encoding="utf-8")
    except Exception:
        pass


def _key(lat1, lon1, lat2, lon2):
    return f"{lat1:.5f},{lon1:.5f};{lat2:.5f},{lon2:.5f}"


def route_geometry(lat1, lon1, lat2, lon2):
    """Geometrie (liste de (lon, lat)) de l'itineraire routier reel.

    Utilise le cache, puis OSRM, puis repli ligne droite.
    """
    global last_mode
    straight = [(lon1, lat1), (lon2, lat2)]
    k = _key(lat1, lon1, lat2, lon2)
    with _lock:
        if k in _CACHE:
            last_mode = "OSRM (cache)"
            return [tuple(p) for p in _CACHE[k]]
    if not STREET_ENABLED:
        last_mode = "hors ligne (ligne droite)"
        return straight
    url = _OSRM_URL.format(lon1=lon1, lat1=lat1, lon2=lon2, lat2=lat2)
    try:
        r = requests.get(url, params={"overview": "full", "geometries": "geojson"},
                         timeout=_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        coords = data["routes"][0]["geometry"]["coordinates"]  # [[lon,lat],...]
        geom = [(float(c[0]), float(c[1])) for c in coords]
        if len(geom) < 2:
            geom = straight
        with _lock:
            _CACHE[k] = geom
            _save_cache()
        last_mode = "OSRM (rues reelles)"
        return geom
    except requests.exceptions.RequestException:
        last_mode = "hors ligne (ligne droite)"
        return straight


def prefetch(pairs):
    """Pre-charge une liste de couples ((lat1,lon1),(lat2,lon2)) dans le cache."""
    for (a, b) in pairs:
        route_geometry(a[0], a[1], b[0], b[1])
