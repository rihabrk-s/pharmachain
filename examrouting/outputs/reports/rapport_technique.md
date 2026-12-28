# Rapport technique — PHARMA-CHAIN
## Plateforme intelligente et résiliente d'approvisionnement des pharmacies depuis les entrepôts pharmaceutiques — Centre-ville d'El Jadida (Maroc)

> **Reproductibilité.** Tous les résultats chiffrés proviennent de l'exécution `python run_experiments.py` (graine = 42). Les figures citées sont dans `outputs/figures/`, les résultats bruts dans `outputs/results/experiment_results.json`. Les captures d'écran de l'application se prennent depuis `python main.py`.
>
> **Données simulées.** Pharmacies, entrepôts, distances et séries de commandes sont **synthétiques mais géographiquement cohérents** autour des coordonnées réelles du centre-ville d'El Jadida. Ils ne désignent pas d'officines réelles. Les fonds de carte proviennent d'OpenStreetMap ; les itinéraires suivent les vraies rues via OSRM (avec repli hors ligne documenté).

---

## 1. Introduction et problématique

La logistique pharmaceutique de dernier kilomètre doit concilier des objectifs contradictoires : livrer des **médicaments vitaux** sous forte contrainte de délai (SLA), préserver la **chaîne du froid** (2–8 °C) pour les vaccins et insulines, et écouler un volume important de **produits classiques**, tout en maîtrisant le **coût**, l'**empreinte carbone** et la **résilience** face aux aléas (épidémies, canicules, travaux, tensions d'approvisionnement).

PHARMA-CHAIN modélise cette chaîne entre deux entrepôts pharmaceutiques et douze pharmacies du centre-ville d'El Jadida, et couvre l'intégralité du cycle décisionnel :

1. analyse exploratoire des séries de commandes et simulation d'aléas ;
2. prévision de la demande par apprentissage profond (SimpleRNN / LSTM) et réglage d'hyperparamètres (manuel / Optuna / agentique) ;
3. extraction de la demande d'une journée/créneau ;
4. optimisation des tournées multi-flotte (ACO & Algorithme Génétique), pilotée par un essaim agentique, sous contraintes métier strictes et réserve de capacité ;
5. évaluation de l'empreinte CO₂e (API Climatiq) avec sélection agentique du référentiel ;
6. jumeau numérique temps réel simulant les perturbations et la réaction opérationnelle.

La **problématique** est double : produire des décisions opérationnelles exploitables (quelles commandes, quels véhicules, quels itinéraires) et quantifier la **robustesse** du système face aux perturbations, avec des indicateurs mesurés et reproductibles.

## 2. Architecture générale du système

L'application est **modulaire** et sépare strictement interface, logique métier, modèles et données (cf. `documentation/architecture.md`).

- **Interface** (`ui/`, Tkinter + matplotlib embarqué + `tkintermapview`) : six onglets correspondant aux six étapes, un thème ttk sobre (Segoe UI), des cartes KPI colorées par seuil, une barre d'état globale avec progression, et une fenêtre maximisée.
- **Logique métier** (`modules/`) : génération de données, EDA, prévision, réglage d'hyperparamètres, agents, routage (réseau + fonction objectif), ACO, AG, carbone, jumeau numérique.
- **Modèles** (`models/`) : réseaux PyTorch SimpleRNN et LSTM avec tête MLP configurable (couches denses, activation).
- **Utilitaires** (`utils/`) : état partagé (`AppState`), métriques, validateurs, barre d'état.

**Chaînage des données.** Un objet `AppState` et un bus d'événements propagent les résultats : onglet 1 → `data` ; onglet 2 → `models`/`best_config` ; onglet 3 → `forecast`/`selected_orders` ; onglet 4 → `routes` ; onglet 5 → `emissions` ; onglet 6 → `twin_results`. Les calculs lourds (entraînement, Optuna, ACO/AG, simulation, requêtes OSRM) s'exécutent dans des **threads séparés** (`run_async`) pour ne jamais figer l'interface ; les mises à jour reviennent sur le thread Tk via `after`.

**Choix techniques documentés.** Tkinter a été retenu (plutôt que PySide6) pour fiabiliser le lancement ; le sujet autorise explicitement cette alternative. Les cartes utilisent un **vrai fond OpenStreetMap** interactif (`tkintermapview`) ; les tuiles nécessitent Internet au premier chargement puis sont mises en cache. Les itinéraires suivent les **vraies rues** via l'API publique **OSRM**, avec mise en cache disque (`data/processed/osrm_cache.json`) et **repli hors ligne** (ligne droite) clairement signalé.

## 3. Analyse des données pharmaceutiques et simulation d'aléas

Trois séries de **5 840 observations** (2 ans × 365 jours × 8 créneaux) sont générées avec tendance, saisonnalités annuelle et hebdomadaire, profil journalier, bruit, pics, et **perturbations** paramétrables.

**Simulateur de chocs (onglet 1).** Quatre indices réglables pilotent les aléas : **indice sanitaire**, **météo/thermique**, **tension géopolitique**, **coefficient de sur-stockage**, ainsi qu'une **latence d'impact** (décalage en jours entre l'événement et son effet). Chaque aléa est modélisé par une enveloppe en cloche (montée/descente progressive) dont l'intensité et le décalage dépendent de ces indices. Le sur-stockage accroît la probabilité et l'amplitude des pics (commandes d'anticipation) et relève légèrement le niveau de base.

**Transformations.** L'onglet propose la série **brute**, la **transformation logarithmique** `log(1+x)` (stabilisation de variance, régimes multiplicatifs), la **différenciation d'ordre 1** (élimination de tendance → stationnarité) et la **winsorisation** aux quantiles 1 %/99 % (écrêtage des extrêmes). Le test ADF est recalculé sur la série transformée pour visualiser l'effet sur la stationnarité.

**Statistiques descriptives mesurées** (sans choc, graine 42) : moyennes ≈ 53 (urgent), 34 (réfrigéré), 105 (classique) ; écarts-types ≈ 13 / 12 / 21. Les outliers sont détectés par **Z-score** (seuil 3) et **IQR** (1,5) et affichés en rouge sur la série (Plot 1.1), avec les **zones d'aléas différenciées par type** (sanitaire, climatique, géopolitique) et le **volume cumulé** sur un axe secondaire.

**Sélection de régime.** Pour chaque flux, les décompositions additive et multiplicative sont comparées par variance résiduelle normalisée ; le régime **multiplicatif** est retenu (amplitude saisonnière croissant avec le niveau). Un **score de résilience** par flux mesure la déviation maximale et le temps de retour à la normale après chaque aléa. *Figures : `01_series.png`, Plots 1.1 à 1.4.*

## 4. Modélisation RNN/LSTM et comparaison des politiques HPO

**Dispositif anti-fuite.** Fenêtre d'entrée de 48 créneaux (6 jours), horizon de bloc de 8 créneaux (1 journée). Découpage **chronologique** 70 % / 15 % / 15 % affiché dans l'IHM ; le `StandardScaler` est ajusté **uniquement sur le train** (vérifié par test unitaire). L'horizon complet (jusqu'à 5 840 pas) est atteignable par **stratégie récursive par blocs** ; pour la comparaison réel/prévu, une prévision **Direct Multi-Horizon journalière** (fenêtre d'entrée réelle) est utilisée sur la zone de test, sans fuite.

**Architectures.** SimpleRNN et LSTM (PyTorch) partagent une **tête MLP configurable** : nombre de **couches denses**, **unités** par couche et **activation** (ReLU / Tanh / Sigmoid), tous exposés dans l'IHM, en plus des hyperparamètres classiques (neurones récurrents, couches, dropout, learning rate, batch, époques).

**SimpleRNN vs LSTM (flux urgent, 12 époques) — mesuré :**

| Modèle | RMSE | MAE | MAPE | Temps |
|--------|-----:|----:|-----:|------:|
| SimpleRNN | 8,40 | 5,70 | 11,0 % | 14,9 s |
| LSTM | 9,05 | 6,24 | 12,3 % | 8,4 s |

**Trois politiques de réglage (LSTM) — mesuré :**

| Politique | RMSE | MAE | MAPE |
|-----------|-----:|----:|-----:|
| Manuelle | 9,05 | 6,24 | 12,3 % |
| Classique (Optuna) | **8,31** | 5,55 | 10,7 % |
| Agentique | 8,34 | 5,57 | 10,8 % |

Les deux politiques automatiques améliorent le manuel de ≈ 8 % sur la RMSE. *Figures : `02_loss.png`, `03_hpo.png`, Plots 2.1–2.3.*

**Accélérations de la recherche.** La politique classique utilise **Optuna (TPE)** avec **MedianPruner** (élagage des essais non prometteurs), un nombre d'essais et d'époques/essai réglables (défauts 10 et 5), de l'**early stopping**, un **sous-échantillonnage** des fenêtres pendant la recherche, puis un **ré-entraînement complet** du meilleur modèle. Toute la recherche s'exécute en thread, avec **progression en direct** (barre « essai k/N », une ligne console par essai : hyperparamètres, val loss, meilleur score) et un bouton **Arrêter** conservant le meilleur résultat trouvé.

**Système agentique (orchestration réelle, sans LLM).** Quatre agents à rôles identifiables coopèrent, chacun journalisant ses décisions en direct :
- **Scholar** explore et évalue des configurations candidates ;
- **Reasoner/Academic** score en combinant précision, stabilité de la convergence et sur-apprentissage ;
- **Morocco Data** applique le contexte local (robustesse aux pics, dépendances longues favorisant le LSTM) ;
- **Orchestrator** rend le verdict final.

## 5. Optimisation multi-flotte ACO/AG et pilotage agentique

**Modèle.** Trois flottes spécialisées, correspondance **flux ↔ flotte structurelle** : moto rapide (urgent, capacité 15, SLA 45 min), camion frigorifique (réfrigéré, capacité 40, durée max 90 min, 2–8 °C), fourgon (classique, capacité 80). La **fonction objectif commune** agrège distance, temps, pénalités SLA, coût opérationnel, et pénalise fortement les violations de capacité et de chaîne du froid ; un **validateur indépendant** (`utils/validators.py`) rejette toute solution non conforme (vérifié par tests).

**Pilotage agentique des algorithmes.** L'essaim (`RoutingSwarm`) remplace les paramètres codés en dur : *Scholar* propose des profils (léger/standard/intensif) dimensionnés par le nombre de commandes, *Reasoner* arbitre précision vs budget de calcul, *Morocco Data* intensifie l'exploration et active la réserve en **période d'alerte**, *Orchestrator* fixe les paramètres ACO (`n_ants`, `n_iter`, α, β, ρ) et AG (`pop_size`, `generations`, `cx_rate`, `mut_rate`). La courbe de convergence (Plot 4.1) reflète ce pilotage.

**Réserve de capacité.** Une réserve de **18 %** (fourchette 15–20 %) de véhicules urgents et frigorifiques est maintenue hors rotation en régime nominal ; la fonction objectif pénalise toute entame de cette réserve, et l'IHM affiche son état (respectée/entamée). La réserve est mobilisée lors des scénarios d'alerte (onglet 6).

**Comparaison ACO vs AG (28 commandes) — mesuré :**

| Algorithme | Coût | Distance (km) | Temps (min) | SLA | Véhicules | Valide | Temps calcul |
|-----------|-----:|-------------:|-----------:|----:|---:|:---:|---:|
| **ACO** | **729,8** | **64,2** | 102,3 | 0,0 | 8 | ✅ | 0,8 s |
| AG | 738,6 | 65,4 | 105,6 | 0,0 | 8 | ✅ | 0,3 s |

L'**ACO** fournit la meilleure solution (coût et distance inférieurs) ; l'**AG** converge plus vite. Les deux solutions sont **100 % conformes** (aucune commande réfrigérée sur un véhicule non frigorifique, capacités respectées, aucun retard SLA). La carte (Plot 4.2) trace les tournées sur fond OSM, colorées par flotte (urgent rouge, réfrigéré bleu, classique vert), avec bascule ACO/AG. *Figure : `04_convergence.png`.*

## 6. Évaluation écologique CO₂ et API Climatiq

Le connecteur Climatiq (`modules/carbon/climatiq.py`) effectue de **vraies requêtes HTTP** (gestion des erreurs, timeouts, cache disque, clé via variable d'environnement `CLIMATIQ_API_KEY`). En l'absence de clé, un **mode démonstration local** utilise des facteurs documentés **explicitement identifiés** comme données de démonstration — aucune réponse d'API n'est inventée.

**Sélection agentique du référentiel.** L'essaim `CarbonSwarm` choisit le référentiel parmi ADEME/DEFRA/EPA/EXIOBASE/IEA : *Scholar* collecte les totaux, *Reasoner* identifie le référentiel médian, *Morocco Data* recommande l'ADEME (contexte francophone/marocain), *Orchestrator* retient l'ADEME s'il est proche du médian, sinon le médian.

**Émissions de la meilleure tournée (ACO, ADEME) — mesuré :** total **11,46 kg CO₂e**. Comparaison des référentiels (kg) : ADEME 11,46 · DEFRA 12,58 · EPA 13,35 · EXIOBASE 14,11 · IEA 12,16. La flotte réfrigérée reste le premier poste, du fait de la surconsommation liée au froid (+15 %).

**Visualisations.** Plot 5.1 : barres groupées **référentiel × flotte**, le référentiel retenu étant mis en évidence. Plot 5.2 : **waterfall par facteur** (courses express urgentes, tournées classiques, combustion réfrigérée, surcoût froid) complété — lorsque le jumeau numérique a été exécuté — par les **aléas carbone réels** (déviations de congestion, canicule/incident froid, crise sanitaire/vague urgente), avec un **panneau d'avis** identifiant le facteur dominant et des recommandations. *Figure : `05_co2.png`.*

## 7. Digital Twin temps réel et analyse des perturbations

Le jumeau numérique rejoue les livraisons sur un **fond OSM** où chaque livreur suit les **vraies rues** d'El Jadida (OSRM, cache) et avance en **continu** (rafraîchissement ~100 ms) avec une **horloge simulée 08:00 → 16:00** à vitesse réglable. Les véhicules sont colorés par flotte et par état ; les pharmacies passent au vert une fois livrées. Les **cartes KPI** et l'**historique des événements** se mettent à jour en direct.

**KPI mesurés** (makespan = fin des livraisons ; retard cumulé ; SLA urgent ; chaîne du froid ; CO₂ ; occupation ; OTIF ; résilience). **État nominal :** OTIF 100 %, résilience 98, makespan 24,1 min.

**Scénarios (nominal → perturbé → réaction) — mesuré :**

| Scénario | Indicateur clé | Nominal | Perturbé | Réaction | Mécanisme de réaction |
|----------|---------------|------:|---------:|---------:|---|
| Congestion (axe nommé) | makespan (min) | 24,1 | 32,3 | 29,3 | Re-séquencement local (2-opt) sur l'axe congestionné |
| Routes coupées / travaux | makespan (min) | 24,1 | 62,1 | 43,4 | Reroutage ; ETA par pharmacie recalculée |
| Incident chaîne du froid | OTIF / Résilience | 100 / 98 | **67,9 / 59,9** | **100 / 98** | Transfert vers frigo de **secours** (réserve) |
| Vague de commandes urgentes | makespan (min) | 24,1 | 28,9 | 24,1 | **Réallocation** + mobilisation de la **réserve** urgente |

Chaque perturbation **modifie réellement** les paramètres : les scénarios de congestion et de coupure ciblent des **grands axes nommés d'El Jadida** (Avenue Mohammed V, Boulevard de Suez/Corniche, Route de Marrakech, Avenue Al Jamia) et dégradent distance/temps/CO₂ ; la coupure fournit l'**ETA par pharmacie** avant/après reroutage ; l'incident froid expose les livraisons du véhicule en panne (OTIF 100 → 67,9 %, résilience 98 → 59,9) puis la mobilisation d'un **frigo de secours** restaure intégralement les KPI ; la vague urgente sature la flotte nominale (seconds voyages) puis la **libération de la réserve** réduit le makespan (28,9 → 24,1 min). Les perturbations peuvent être **déclenchées pendant l'animation**, la carte et les véhicules réagissant immédiatement (reroutage, ralentissement, apparition du véhicule de secours). *Figure : `06_resilience.png`, Plots 6.1–6.2.*

## 8. Résultats expérimentaux et comparaison des KPI

Synthèse des résultats **mesurés** (graine 42) :

- **Données** : 3 × 5 840 observations valides ; régimes multiplicatifs ; simulateur de chocs et transformations (log/diff/winsor) opérationnels.
- **Prévision** : HPO automatique ≈ −8 % de RMSE vs manuel (8,31 Optuna / 8,34 agentique contre 9,05) ; recherche accélérée (pruning, early stopping, sous-échantillonnage) avec progression live et arrêt.
- **Routage** : ACO domine l'AG en qualité (729,8 vs 738,6), AG plus rapide ; **100 % conforme** ; réserve 18 % appliquée ; paramètres fixés par l'essaim.
- **CO₂** : 11,46 kg (ADEME, sélection agentique) ; flotte froide = premier poste.
- **Résilience** : nominal très robuste (98) ; seule la chaîne du froid chute fortement sous incident (59,9) et se rétablit entièrement via la réserve ; les perturbations routières dégradent surtout le makespan, atténué par le reroutage.

Ces résultats sont reproductibles et couverts par **18 tests automatisés** (3 catégories et 5 840 observations, absence de fuite temporelle, métriques, conformité des tournées, gestion des erreurs API, injection effective des perturbations, récupération de l'incident froid).

## 9. Conclusion et perspectives

PHARMA-CHAIN démontre une **chaîne décisionnelle complète, intégrée et vérifiable**, de la donnée brute au jumeau numérique temps réel, avec des algorithmes réellement implémentés (SimpleRNN/LSTM, Optuna, essaim agentique, ACO, AG), des contraintes métier intégrées à l'optimisation et contrôlées indépendamment, une évaluation carbone multi-référentiels, et une simulation d'aléas aux effets mesurables sur fond cartographique réel.

**Limites.** Entraînement profond volontairement léger (CPU, quelques époques) : métriques réelles mais non optimisées au maximum. Itinéraires OSRM dépendant d'Internet au premier chargement (cache + repli hors ligne). Facteurs CO₂ en mode démonstration sans clé Climatiq. KPI « live » de l'animation calculés de façon progressive à partir de l'avancée réelle des tournées et convergeant vers les valeurs finales du jumeau. Ces simplifications sont documentées et sans incidence sur la validité méthodologique.

**Perspectives.** (i) Graphe routier OSM complet via OSMnx avec contraintes de sens et horaires ; (ii) prévision Sequence-to-Sequence multi-flux conjointe ; (iii) optimisation ACO/AG multi-objectif (coût vs CO₂, front de Pareto) ; (iv) agents enrichis par un LLM local pour l'analyse contextuelle ; (v) jumeau numérique événementiel couplé à des données de trafic temps réel ; (vi) persistance des scénarios et export automatique des rapports.
