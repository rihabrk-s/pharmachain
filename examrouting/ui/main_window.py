"""Fenetre principale de PHARMA-CHAIN : assemble les 6 onglets."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from ui.theme import apply_mpl_style, apply_ttk_theme, maximize, PALETTE, FONT
apply_mpl_style()

from utils.state import AppState
from ui.widgets import StatusBar
from ui.tabs.tab1_data import DataTab
from ui.tabs.tab2_deeplearning import DeepLearningTab
from ui.tabs.tab3_forecast import ForecastTab
from ui.tabs.tab4_routing import RoutingTab
from ui.tabs.tab5_carbon import CarbonTab
from ui.tabs.tab6_twin import TwinTab

# Titres d'onglets exactement conformes au sujet
TAB_TITLES = [
    "1. Données & analyse exploratoire",
    "2. Modélisation & politiques de réglage",
    "3. Exécution & sélection de la demande",
    "4. Flotte à 3 types de livreurs & routage agentique",
    "5. Écolo CO2 via Climatiq",
    "6. Digital Twin & simulation d'aléas",
]


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PHARMA-CHAIN - Approvisionnement intelligent des pharmacies "
                   "(centre-ville d'El Jadida - données simulées)")
        apply_ttk_theme(self)
        self.state_obj = AppState()

        header = ttk.Frame(self, padding=(10, 8))
        header.pack(fill="x")
        ttk.Label(header, text="PHARMA-CHAIN", style="Header.TLabel").pack(side="left")
        ttk.Label(header, text="   Plateforme intelligente et résiliente "
                  "d'approvisionnement des pharmacies — centre-ville d'El Jadida "
                  "(données géographiques simulées)",
                  style="Sub.TLabel").pack(side="left")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=(4, 6))

        # Barre d'etat partagee (etape courante + progression)
        status = StatusBar(self)
        status.pack(fill="x", side="bottom")
        self.state_obj.status_bar = status

        st = self.state_obj
        self.tabs = [DataTab(nb, st), DeepLearningTab(nb, st), ForecastTab(nb, st),
                     RoutingTab(nb, st), CarbonTab(nb, st), TwinTab(nb, st)]
        for tab, title in zip(self.tabs, TAB_TITLES):
            nb.add(tab, text=title)

        status.status("Prêt. Flux de travail : onglet 1 → 2 → 3 → 4 → 5 → 6")
        maximize(self)


def launch():
    app = MainWindow()
    app.mainloop()
