"""
Configuration centrale de PHARMA-CHAIN.

Toutes les constantes du projet (chemins, paramètres de simulation, données
géographiques d'El Jadida, flottes, référentiels CO2) sont définies ici afin
d'éviter les valeurs codées en dur dans le reste du code.

Les chemins sont gérés avec ``pathlib`` et sont relatifs à la racine du projet
(aucun chemin absolu Windows codé en dur).
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Chemins du projet
# --------------------------------------------------------------------------- #
BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
RESULTS_DIR = OUTPUTS_DIR / "results"

for _d in (RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR, FIGURES_DIR, REPORTS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproductibilité
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = 42

# --------------------------------------------------------------------------- #
# Horizon temporel : 2 ans x 365 jours x 8 creneaux = 5840 observations
# --------------------------------------------------------------------------- #
N_YEARS: int = 2
DAYS_PER_YEAR: int = 365
SLOTS_PER_DAY: int = 8
N_OBSERVATIONS: int = N_YEARS * DAYS_PER_YEAR * SLOTS_PER_DAY  # 5840

# Heure de debut de chaque creneau (plage horaire de livraison 8h -> 24h)
SLOT_HOURS = [8, 10, 12, 14, 16, 18, 20, 22]
START_DATE = "2024-01-01"

# --------------------------------------------------------------------------- #
# Les trois flux / categories de commandes
# --------------------------------------------------------------------------- #
FLOWS = ("urgent", "refrigere", "classique")

FLOW_LABELS = {
    "urgent": "Commandes urgentes (medicaments vitaux)",
    "refrigere": "Commandes refrigerees (chaine du froid 2-8C)",
    "classique": "Commandes classiques (generiques)",
}

# Parametres de generation par flux : niveau de base, tendance annuelle,
# amplitudes saisonnieres, niveau de bruit.
FLOW_PARAMS = {
    "urgent": dict(base=40, trend=6.0, yearly_amp=10, weekly_amp=8,
                   daily_amp=12, noise=5, spike_prob=0.03, spike_scale=3.0),
    "refrigere": dict(base=25, trend=4.0, yearly_amp=14, weekly_amp=4,
                      daily_amp=6, noise=3, spike_prob=0.015, spike_scale=2.5),
    "classique": dict(base=90, trend=10.0, yearly_amp=18, weekly_amp=20,
                      daily_amp=10, noise=8, spike_prob=0.01, spike_scale=2.0),
}

# --------------------------------------------------------------------------- #
# Perturbations injectees dans les series (jours de debut, duree, intensite)
# Elles servent a la fois a la generation et a l'analyse (zones de perturbation)
# --------------------------------------------------------------------------- #
DISTURBANCES = [
    dict(name="Vague sanitaire (epidemie grippale)", kind="sanitaire",
         start_day=40, duration_days=25, flows=("urgent", "refrigere"),
         factor=1.6),
    dict(name="Canicule (rupture froid)", kind="climatique",
         start_day=200, duration_days=15, flows=("refrigere",), factor=1.8),
    dict(name="Tension approvisionnement (geopolitique)", kind="geopolitique",
         start_day=430, duration_days=30, flows=("classique", "urgent"),
         factor=0.6),
    dict(name="Campagne de vaccination", kind="sanitaire",
         start_day=560, duration_days=20, flows=("refrigere",), factor=2.0),
    dict(name="Inondations / routes coupees", kind="climatique",
         start_day=650, duration_days=10, flows=("urgent", "classique"),
         factor=1.4),
]

# --------------------------------------------------------------------------- #
# Geographie : centre-ville d'El Jadida, Maroc (coordonnees reelles du centre).
# Les pharmacies et entrepots sont SIMULES mais geographiquement coherents
# (positions plausibles autour du centre-ville). Cf. README section Donnees.
# --------------------------------------------------------------------------- #
ELJADIDA_CENTER = (33.2316, -8.5007)  # (lat, lon) place Mohammed V / centre

# Entrepots pharmaceutiques (simules) - en peripherie du centre
WAREHOUSES = [
    dict(id="W1", name="Entrepot Central El Jadida", lat=33.2450, lon=-8.5150),
    dict(id="W2", name="Entrepot Sud (Route Marrakech)", lat=33.2180, lon=-8.4850),
]

# Pharmacies simulees du centre-ville d'El Jadida (positions plausibles).
# DONNEES SIMULEES - ne correspondent pas a des officines reelles.
PHARMACIES = [
    dict(id="P01", name="Pharmacie Place Mohammed V", lat=33.2316, lon=-8.5007),
    dict(id="P02", name="Pharmacie El Jadida Centre", lat=33.2340, lon=-8.4980),
    dict(id="P03", name="Pharmacie de la Cite Portugaise", lat=33.2560, lon=-8.5030),
    dict(id="P04", name="Pharmacie Hassan II", lat=33.2290, lon=-8.5060),
    dict(id="P05", name="Pharmacie El Qods", lat=33.2250, lon=-8.4950),
    dict(id="P06", name="Pharmacie Al Jadida", lat=33.2380, lon=-8.5090),
    dict(id="P07", name="Pharmacie du Marche", lat=33.2360, lon=-8.4930),
    dict(id="P08", name="Pharmacie Avenue Jamia", lat=33.2200, lon=-8.5010),
    dict(id="P09", name="Pharmacie Ennasr", lat=33.2420, lon=-8.4990),
    dict(id="P10", name="Pharmacie El Massira", lat=33.2270, lon=-8.5130),
    dict(id="P11", name="Pharmacie Lalla Zahra", lat=33.2500, lon=-8.4960),
    dict(id="P12", name="Pharmacie du Phare", lat=33.2590, lon=-8.5090),
]

# --------------------------------------------------------------------------- #
# Flottes specialisees (3) - correspondance stricte flux <-> flotte
# --------------------------------------------------------------------------- #
FLEETS = {
    "urgent": dict(
        name="Flotte urgente (motos rapides)", vehicle_type="moto",
        count=4, capacity=15, speed_kmh=45, refrigerated=False,
        cost_per_km=1.2, sla_minutes=45, fixed_cost=30,
    ),
    "refrigere": dict(
        name="Flotte refrigeree (vehicules frigorifiques)",
        vehicle_type="camion_frigo", count=3, capacity=40, speed_kmh=30,
        refrigerated=True, cost_per_km=3.5, sla_minutes=120, fixed_cost=90,
        max_transport_minutes=90, temp_min=2, temp_max=8,
    ),
    "classique": dict(
        name="Flotte classique (fourgons standards)", vehicle_type="fourgon",
        count=4, capacity=80, speed_kmh=35, refrigerated=False,
        cost_per_km=2.0, sla_minutes=240, fixed_cost=60,
    ),
}

# Reserve de capacite (%) a conserver en periode d'alerte pour urgent/frigo
CAPACITY_RESERVE_RATIO = 0.18  # 18 % (dans la fourchette 15-20 %)

# Grands axes nommes d'El Jadida (pour les perturbations ciblees du twin).
# Chaque axe regroupe les pharmacies desservies le long du corridor.
EL_JADIDA_AXES = [
    dict(name="Avenue Mohammed V (centre)", pharmacies=["P01", "P02", "P04"]),
    dict(name="Boulevard de Suez / Corniche", pharmacies=["P03", "P11", "P12"]),
    dict(name="Route de Marrakech (sortie sud)", pharmacies=["P08", "P10"]),
    dict(name="Avenue Al Jamia Al Arabia", pharmacies=["P05", "P07", "P09"]),
]

# --------------------------------------------------------------------------- #
# Facteurs d'emission CO2e (kg CO2e / km) - MODE DEMONSTRATION LOCAL.
# Valeurs documentees, ordre de grandeur coherent avec les referentiels publics
# (ADEME, DEFRA, EPA, EXIOBASE, IEA). Identifiees comme donnees de demonstration.
# Utilisees uniquement si l'API Climatiq n'est pas disponible (pas de cle).
# --------------------------------------------------------------------------- #
EMISSION_FACTORS_DEMO = {
    # kg CO2e / km par type de vehicule et par referentiel
    "moto":         {"ADEME": 0.072, "DEFRA": 0.080, "EPA": 0.085, "EXIOBASE": 0.090, "IEA": 0.078},
    "camion_frigo": {"ADEME": 0.320, "DEFRA": 0.350, "EPA": 0.370, "EXIOBASE": 0.390, "IEA": 0.340},
    "fourgon":      {"ADEME": 0.210, "DEFRA": 0.230, "EPA": 0.245, "EXIOBASE": 0.260, "IEA": 0.220},
}
# Surconsommation liee au froid (facteur multiplicatif sur l'emission frigo)
COLD_CHAIN_OVERHEAD = 1.15
EMISSION_REFERENTIALS = ("ADEME", "DEFRA", "EPA", "EXIOBASE", "IEA")
SELECTED_REFERENTIAL = "ADEME"  # choix par defaut (contexte europeen/marocain)

# --------------------------------------------------------------------------- #
# Deep Learning - valeurs par defaut (politique manuelle)
# --------------------------------------------------------------------------- #
DL_DEFAULTS = dict(
    seq_len=48,          # fenetre d'entree (6 jours x 8 creneaux)
    horizon=8,           # horizon de bloc (1 journee) - extensible par recursion
    hidden_size=32,
    num_layers=1,
    dropout=0.1,
    learning_rate=1e-3,
    batch_size=64,
    epochs=12,
    dense_layers=1,      # couches denses de la tete MLP (reglable dans l'IHM)
    dense_units=32,      # neurones par couche dense
    activation="tanh",   # ReLU / Tanh / Sigmoid
    train_ratio=0.7,
    val_ratio=0.15,      # test = 0.15
)

# Climatiq
CLIMATIQ_API_URL = "https://api.climatiq.io/data/v1/estimate"
CLIMATIQ_TIMEOUT = 10  # secondes
