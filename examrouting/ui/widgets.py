"""Composants reutilisables pour l'interface Tkinter de PHARMA-CHAIN."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ui.theme import FLEET_COLORS, PALETTE, FONT

# Palette compatible avec l'existant + couleurs de flotte centralisees
COLORS = dict(FLEET_COLORS)
COLORS.update(bg=PALETTE["bg"], accent=PALETTE["accent"], ok=PALETTE["ok"],
              warn=PALETTE["warn"], bad=PALETTE["bad"])


class MplCanvas(ttk.Frame):
    """Zone de dessin matplotlib embarquee avec barre d'outils."""

    def __init__(self, master, figsize=(7, 4.5)):
        super().__init__(master)
        self.fig = Figure(figsize=figsize, dpi=100)
        self.fig.patch.set_facecolor(PALETTE["panel"])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")

    def clear(self):
        self.fig.clear()

    def draw(self):
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw()


class KpiCard(tk.Frame):
    """Indicateur KPI visuel : grande valeur + libelle + couleur selon seuil."""

    def __init__(self, master, title, value="-", unit="", width=120):
        super().__init__(master, bg=PALETTE["panel"], highlightbackground=PALETTE["grid"],
                         highlightthickness=1, width=width, height=70)
        self.pack_propagate(False)
        self.unit = unit
        self.title_lbl = tk.Label(self, text=title, bg=PALETTE["panel"],
                                  fg=PALETTE["muted"], font=(FONT, 8))
        self.title_lbl.pack(pady=(6, 0))
        self.var = tk.StringVar(value=value)
        self.value_lbl = tk.Label(self, textvariable=self.var, bg=PALETTE["panel"],
                                  fg=PALETTE["accent"], font=(FONT, 17, "bold"))
        self.value_lbl.pack()
        self.bar = tk.Frame(self, bg=PALETTE["accent2"] if "accent2" in PALETTE
                            else PALETTE["accent"], height=4)
        self.bar.pack(side="bottom", fill="x")

    def set(self, value, unit=None, level=None):
        u = self.unit if unit is None else unit
        self.var.set(f"{value}{u}")
        color = {"ok": PALETTE["ok"], "warn": PALETTE["warn"],
                 "bad": PALETTE["bad"]}.get(level, PALETTE["accent"])
        self.value_lbl.config(fg=color)
        self.bar.config(bg=color)

    def set_threshold(self, value, unit=None, good_above=None, bad_below=None,
                      good_below=None, bad_above=None):
        """Colore selon des seuils (ex: OTIF% good_above=95, bad_below=80)."""
        level = None
        try:
            v = float(value)
            if good_above is not None and v >= good_above:
                level = "ok"
            elif bad_below is not None and v < bad_below:
                level = "bad"
            elif good_below is not None and v <= good_below:
                level = "ok"
            elif bad_above is not None and v > bad_above:
                level = "bad"
            elif (good_above is not None) or (bad_below is not None):
                level = "warn"
        except (TypeError, ValueError):
            level = None
        self.set(value, unit, level)


class Console(ttk.Frame):
    """Zone de texte pour logs / messages, avec sections titrees alignees."""

    def __init__(self, master, height=8):
        super().__init__(master)
        self.text = tk.Text(self, height=height, wrap="word",
                            font=("Consolas", 9), bg="#1e1e2e", fg="#e6e6e6",
                            insertbackground="#e6e6e6", relief="flat")
        sb = ttk.Scrollbar(self, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.tag_configure("section", foreground="#8be9fd",
                                font=("Consolas", 9, "bold"))
        self.text.tag_configure("ok", foreground="#50fa7b")
        self.text.tag_configure("warn", foreground="#f1fa8c")
        self.text.tag_configure("bad", foreground="#ff6e6e")
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def log(self, msg, tag=None):
        self.text.insert("end", str(msg) + "\n", tag or ())
        self.text.see("end")
        self.update_idletasks()

    def section(self, title):
        self.text.insert("end", f"\n=== {title} ===\n", "section")
        self.text.see("end")
        self.update_idletasks()

    def kv(self, key, value, tag=None):
        self.text.insert("end", f"  {str(key):<26}: {value}\n", tag or ())
        self.text.see("end")
        self.update_idletasks()

    def clear(self):
        self.text.delete("1.0", "end")


class Table(ttk.Frame):
    """Tableau (Treeview) simple a partir d'un DataFrame ou de lignes."""

    def __init__(self, master, columns):
        super().__init__(master)
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=10)
        for c in columns:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=110, anchor="center", stretch=True, minwidth=70)
        sb = ttk.Scrollbar(self, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def set_rows(self, rows):
        self.tree.delete(*self.tree.get_children())
        for r in rows:
            self.tree.insert("", "end", values=list(r))

    def from_dataframe(self, df, max_rows=200):
        self.tree.delete(*self.tree.get_children())
        cols = list(df.columns)
        self.tree["columns"] = cols
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=90, anchor="center")
        for _, row in df.head(max_rows).iterrows():
            self.tree.insert("", "end", values=[row[c] for c in cols])


class StatusBar(ttk.Frame):
    """Barre d'etat bas de fenetre : etape courante + barre de progression."""

    def __init__(self, master):
        super().__init__(master)
        self.var = tk.StringVar(value="Pret.")
        self.label = ttk.Label(self, textvariable=self.var, anchor="w",
                               relief="sunken")
        self.label.pack(side="left", fill="x", expand=True)
        self.prog = ttk.Progressbar(self, length=220, mode="determinate")
        self.prog.pack(side="right", padx=6, pady=2)

    def status(self, text, frac=None):
        self.var.set(text)
        if frac is not None:
            self.prog.config(mode="determinate")
            self.prog["value"] = max(0, min(100, frac * 100))
        self.update_idletasks()

    def busy(self, text):
        self.var.set(text)
        self.prog.config(mode="indeterminate")
        self.prog.start(12)
        self.update_idletasks()

    def done(self, text="Pret."):
        try:
            self.prog.stop()
        except Exception:
            pass
        self.prog.config(mode="determinate")
        self.prog["value"] = 0
        self.var.set(text)
        self.update_idletasks()


def run_async(widget, func, on_done=None, on_error=None):
    """Execute ``func`` dans un thread et renvoie le resultat dans l'UI."""
    def worker():
        try:
            result = func()
            if on_done:
                widget.after(0, lambda: on_done(result))
        except Exception as exc:  # pragma: no cover
            import traceback
            tb = traceback.format_exc()
            if on_error:
                widget.after(0, lambda: on_error(exc, tb))
            else:
                widget.after(0, lambda: print(tb))
    threading.Thread(target=worker, daemon=True).start()
