"""
PHARMA-CHAIN - Point d'entree de l'application.

Plateforme intelligente et resiliente d'approvisionnement des pharmacies
depuis les entrepots pharmaceutiques (centre-ville d'El Jadida, Maroc).

Lancement :
    python main.py

L'application ouvre une interface a 6 onglets :
    1. Donnees pharmaceutiques & analyse exploratoire
    2. Deep Learning RNN/LSTM + Hyperparameter tuning (3 politiques)
    3. Prevision et selection de la demande
    4. Routage multi-flotte & optimisation ACO/AG
    5. Ecologie CO2 & API Climatiq
    6. Digital Twin & simulation des perturbations
"""
from __future__ import annotations

import sys
from pathlib import Path

# garantit que la racine du projet est dans le PYTHONPATH
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    from ui.main_window import launch
    launch()


if __name__ == "__main__":
    main()
