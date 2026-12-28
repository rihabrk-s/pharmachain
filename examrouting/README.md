# PHARMA-CHAIN

**Plateforme intelligente et résiliente d'approvisionnement des pharmacies depuis les entrepôts pharmaceutiques — Centre-ville d'El Jadida (Maroc).**

Application Python (interface à 6 onglets) couvrant l'analyse de séries temporelles, le Deep Learning (SimpleRNN/LSTM), l'optimisation de tournées multi-flotte (ACO & Algorithme Génétique), le calcul d'émissions CO₂ (API Climatiq) et un Digital Twin de simulation des perturbations.

> ⚠️ **Données simulées.** Les pharmacies, entrepôts, distances et séries de commandes sont **synthétiques mais géographiquement cohérents** autour des coordonnées réelles du centre-ville d'El Jadida. Elles ne correspondent pas à des officines réelles. L'application fonctionne **entièrement hors ligne**.

---

## 1. Installation

```powershell
cd C:\Users\kroum\Downloads\examrouting

# Environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Dépendances
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Les bibliothèques lourdes (PyTorch, Optuna, statsmodels, scikit-learn) sont déjà présentes dans l'environnement de développement. `osmnx/folium/geopy` sont **optionnels** : non requis pour le mode hors ligne.

## 2. Lancement

```powershell
python main.py
```

Reproduire toutes les expériences et régénérer les figures/résultats :

```powershell
python run_experiments.py
```

Lancer les tests :

```powershell
python -m unittest tests.test_pharma_chain -v
```

## 3. Clé API Climatiq (optionnelle)

```powershell
$env:CLIMATIQ_API_KEY = "votre_cle"   # sinon : MODE DÉMONSTRATION LOCAL
python main.py
```

Sans clé, l'onglet 5 utilise des **facteurs d'émission documentés** (ADEME/DEFRA/EPA/EXIOBASE/IEA) clairement identifiés comme **données de démonstration** — aucune réponse d'API n'est inventée.

---

## 4. Les 6 onglets

| # | Onglet | Contenu |
|---|--------|---------|
| 1 | **Données & EDA** | Génération des 3 flux (urgent/réfrigéré/classique), **5 840 observations** (2 ans × 365 j × 8 créneaux), statistiques, outliers (Z-score + IQR), test ADF, décomposition additive/multiplicative, score de résilience. |
| 2 | **Deep Learning / HPO** | SimpleRNN & LSTM (PyTorch), 3 politiques de réglage : **manuelle**, **classique (Optuna)**, **agentique (multi-agents)**. Métriques RMSE/MAE/MAPE. |
| 3 | **Prévision** | Forecasting des 3 flux, sélection jour/créneau, marge de sécurité (erreur historique), extraction des commandes → onglet 4. |
| 4 | **Routage ACO/AG** | Réseau El Jadida, 3 flottes spécialisées, **ACO** et **Algorithme Génétique**, validateur indépendant, comparaison coût/distance/SLA/temps. |
| 5 | **Écologie CO₂** | Connecteur Climatiq (HTTP réel + cache + repli local), comparaison des 5 référentiels, sélection justifiée, waterfall. |
| 6 | **Digital Twin** | Simulation dynamique, 4 scénarios de perturbation, KPI (timing, SLA, froid, CO₂, occupation, OTIF, résilience), réaction intelligente mesurée. |

Le flux de données est chaîné : **1 → 2 → 3 → 4 → 5 → 6**.

---

## 5. Architecture

```
examrouting/
├── main.py                      # point d'entrée (lance l'UI)
├── run_experiments.py           # pipeline reproductible -> figures + résultats
├── config/settings.py           # constantes (géo El Jadida, flottes, CO₂...)
├── models/                      # SimpleRNN & LSTM (PyTorch)
├── modules/
│   ├── data_generation/         # générateur des séries
│   ├── exploratory_analysis/    # EDA (ADF, décomposition, résilience)
│   ├── forecasting/             # fenêtrage, split sans fuite, multi-pas
│   ├── hyperparameter_tuning/   # 3 politiques (manuel/Optuna/agentique)
│   ├── agents/                  # Scholar / Reasoner / MoroccoData / Orchestrator
│   ├── routing/                 # réseau + fonction objectif commune
│   ├── aco/                     # Ant Colony Optimization
│   ├── genetic_algorithm/       # Algorithme génétique
│   ├── carbon/                  # connecteur Climatiq + calcul CO₂
│   └── digital_twin/            # simulation + perturbations + KPI
├── ui/                          # interface Tkinter (main_window + 6 tabs)
├── utils/                       # state partagé, metrics, visualisation, validateurs
├── tests/                       # tests unittest
└── outputs/{figures,reports,results}
```

---

## 6. Choix techniques (documentés)

- **Interface Tkinter + matplotlib embarqué** : fiabilité et absence de dépendance lourde (PySide6 est présent mais Tkinter garantit le lancement). Conforme à l'alternative prévue par le sujet.
- **Horizon de prévision 5 840 pas** : atteint par une **stratégie récursive / par blocs** (le modèle prédit un bloc d'une journée = 8 créneaux, réinjecté pour le bloc suivant). *Limite documentée* : accumulation d'erreur sur les horizons lointains ; pour la comparaison réel/prévu, une prévision **Direct Multi-Horizon journalière** (fenêtre d'entrée réelle) est utilisée sur la zone de test afin d'éviter toute fuite temporelle.
- **Entraînement court** (≈12 époques) : priorité à une application exécutable dans le temps imparti. Tous les hyperparamètres restent configurables.
- **Agents sans LLM** : orchestration **réelle basée sur des règles et critères mathématiques** (explorés, raisonnés, pondérés par le contexte marocain), clairement identifiée comme locale.
- **Contraintes métier dans l'optimisation** : la correspondance flux↔flotte est **structurelle** (chaque flotte ne traite que son flux) ; capacité, SLA et chaîne du froid sont pénalisés dans la fonction objectif ; un **validateur indépendant** rejette toute solution non conforme.
- **Réseau géographique** : mode hors ligne (distance haversine × facteur de sinuosité urbain ≈ 1.3). OSMnx peut être branché ultérieurement.

---

## 7. Limites connues

- Entraînement DL volontairement léger (pas de GPU requis) : les métriques sont réelles mais non optimisées au maximum.
- Distances routières approximées (pas de graphe OSM réel en mode hors ligne).
- Facteurs CO₂ en mode démonstration si aucune clé Climatiq (valeurs documentées, non issues de l'API).

## 8. Rapport technique

Voir `outputs/reports/rapport_technique.md` (résultats **mesurés** par `run_experiments.py`, figures dans `outputs/figures/`).
