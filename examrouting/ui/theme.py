"""
Theme visuel central de PHARMA-CHAIN.

Source unique des couleurs de flotte, du style matplotlib harmonise et de la
configuration ttk (palette sobre, police Segoe UI, espacements reguliers).
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import matplotlib

# --- Couleurs fixes par type de livreur (utilisees PARTOUT) --------------- #
FLEET_COLORS = {
    "urgent": "#d62728",      # rouge
    "refrigere": "#1f77b4",   # bleu
    "classique": "#2ca02c",   # vert
}

# Palette interface
PALETTE = dict(
    bg="#f4f6f9", panel="#ffffff", accent="#2c3e50", accent2="#2980b9",
    ok="#27ae60", warn="#e67e22", bad="#e74c3c", muted="#7f8c8d",
    text="#222c36", grid="#dfe4ea",
)

FONT = "Segoe UI"


def apply_mpl_style():
    """Harmonise le style matplotlib (grille legere, polices, FR)."""
    matplotlib.rcParams.update({
        "figure.facecolor": PALETTE["panel"],
        "axes.facecolor": PALETTE["panel"],
        "axes.edgecolor": PALETTE["muted"],
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.7,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "font.family": "DejaVu Sans",
        "axes.titlecolor": PALETTE["accent"],
        "figure.autolayout": True,
    })


def apply_ttk_theme(root):
    """Applique un theme ttk 'clam' personnalise, sobre et coherent."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    p = PALETTE
    root.configure(bg=p["bg"])
    style.configure(".", font=(FONT, 10), background=p["bg"], foreground=p["text"])
    style.configure("TFrame", background=p["bg"])
    style.configure("TLabelframe", background=p["bg"], bordercolor=p["grid"],
                    relief="groove")
    style.configure("TLabelframe.Label", background=p["bg"],
                    foreground=p["accent"], font=(FONT, 9, "bold"))
    style.configure("TLabel", background=p["bg"], foreground=p["text"])
    style.configure("Header.TLabel", font=(FONT, 16, "bold"), foreground=p["accent"])
    style.configure("Sub.TLabel", font=(FONT, 9), foreground=p["muted"])
    style.configure("Title.TLabel", font=(FONT, 13, "bold"), foreground=p["accent"])
    style.configure("TButton", font=(FONT, 9), padding=(10, 5))
    style.map("TButton",
              background=[("active", p["accent2"]), ("!active", "#ecf0f1")],
              foreground=[("active", "#ffffff")])
    style.configure("Accent.TButton", background=p["accent2"], foreground="#ffffff",
                    font=(FONT, 9, "bold"), padding=(12, 6))
    style.map("Accent.TButton", background=[("active", p["accent"])])
    style.configure("TNotebook", background=p["bg"], borderwidth=0)
    style.configure("TNotebook.Tab", padding=(14, 8), font=(FONT, 10, "bold"))
    style.map("TNotebook.Tab",
              background=[("selected", p["panel"]), ("!selected", "#dfe6ec")],
              foreground=[("selected", p["accent2"])])
    style.configure("Treeview", font=(FONT, 9), rowheight=22,
                    fieldbackground=p["panel"], background=p["panel"])
    style.configure("Treeview.Heading", font=(FONT, 9, "bold"),
                    background=p["accent"], foreground="#ffffff")
    style.configure("Horizontal.TProgressbar", background=p["accent2"])
    return style


def maximize(root):
    """Maximise la fenetre au demarrage (Windows) avec repli propre."""
    try:
        root.state("zoomed")
    except tk.TclError:
        try:
            root.attributes("-zoomed", True)
        except tk.TclError:
            root.geometry("1366x860")
