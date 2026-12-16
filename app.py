"""
IoT Guard - Intrusion detection GUI for CICIoT2023 (Decision Tree)
------------------------------------------------------------------
Run:      python app.py
Needs:    pip install customtkinter matplotlib joblib pandas scikit-learn pyarrow
Layout:   put this file next to the folder  app_data/  created by the export cell
          of notebook 04 (clf_binary / clf_y8 / clf_y34 .joblib, metrics.json,
          meta.json, test_sample.parquet).
"""
import copy
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure

APP_DIR = Path(__file__).resolve().parent / "app_data"

BG, PANEL, PANEL2, LINE = "#0b0b0f", "#15151c", "#1c1c24", "#2a2a33"
TEXT, MUTED = "#f6f5f8", "#acaab7"
RED, RED_DK, GREEN = "#ff4d70", "#be123c", "#38d58a"

LEVELS = {"Binary (2)": "binary", "8 families": "y8", "34 classes": "y34"}
LABEL_COL = {"binary": "ybin", "y8": "y8", "y34": "y34"}

# Real numbers taken from notebooks 01 and 02 (cleaning / preprocessing outputs)
RAW_SPLITS = {"train": 5_491_971, "validation": 1_176_851, "test": 1_176_851}
CLEAN_SPLITS = {"train": 5_357_406, "validation": 1_112_810, "test": 1_100_198}
GROUPS_TRAIN = {"DDoS": 3_900_616, "DoS": 927_204, "Mirai": 302_263, "Benign": 126_395,
                "Spoofing": 56_096, "Recon": 40_576, "Web-based": 2_768, "BruteForce": 1_488}


def is_benign(name):
    return str(name).lower().startswith("benign")


def short(text, n=22):
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def norm(col):
    return re.sub(r"[\s_]+", "", str(col)).lower()


# ----------------------------------------------------------------- data layer
class Store:
    def __init__(self):
        for name in ("metrics.json", "meta.json", "test_sample.parquet"):
            if not (APP_DIR / name).exists():
                raise FileNotFoundError(
                    f"Missing file: {APP_DIR / name}\n\nRun the export cell of notebook 04 first "
                    f"and keep the app_data folder next to app.py.")
        with open(APP_DIR / "metrics.json", encoding="utf-8") as f:
            self.metrics = json.load(f)
        with open(APP_DIR / "meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.feat = self.meta["feat"]
        self.sample = pd.read_parquet(APP_DIR / "test_sample.parquet").reset_index(drop=True)
        self.median = self.sample[self.feat].median()
        self._models, self._preds = {}, {}

    def classes(self, level):
        return self.metrics[level]["classes"]

    def model(self, level):
        if level not in self._models:
            self._models[level] = joblib.load(APP_DIR / f"clf_{level}.joblib")
        return self._models[level]

    def predict(self, level, X):
        clf = self.model(level)
        proba = clf.predict_proba(X[self.feat])
        idx = proba.argmax(axis=1)
        return clf.classes_[idx].astype(int), proba.max(axis=1)

    def sample_preds(self, level):
        if level not in self._preds:
            self._preds[level] = self.predict(level, self.sample)
        return self._preds[level]

    def true_ids(self, level):
        return self.sample[LABEL_COL[level]].astype(int).values


# ------------------------------------------------------------------ UI pieces
def setup_ttk():
    s = ttk.Style()
    s.theme_use("clam")
    s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT,
                rowheight=26, borderwidth=0, font=("Segoe UI", 10),
                bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL)
    s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    s.configure("Treeview.Heading", background=PANEL2, foreground=MUTED, relief="flat",
                font=("Segoe UI", 10, "bold"))
    s.map("Treeview", background=[("selected", "#3a1d29")], foreground=[("selected", "#ff9bb0")])
    s.map("Treeview.Heading", background=[("active", PANEL2)])
    s.configure("Vertical.TScrollbar", background=PANEL2, troughcolor=PANEL,
                bordercolor=PANEL, arrowcolor=MUTED)


def card(parent, **kw):
    return ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=12, border_width=1,
                        border_color=LINE, **kw)


def title_label(parent, text, size=15):
    return ctk.CTkLabel(parent, text=text, text_color=TEXT,
                        font=ctk.CTkFont(size=size, weight="bold"))


class StatCard(ctk.CTkFrame):
    def __init__(self, parent, title):
        super().__init__(parent, fg_color=PANEL, corner_radius=12, border_width=1, border_color=LINE)
        ctk.CTkLabel(self, text=title, text_color=MUTED, font=ctk.CTkFont(size=12)).pack(
            anchor="w", padx=14, pady=(10, 0))
        self.value = ctk.CTkLabel(self, text="-", font=ctk.CTkFont(family="Consolas", size=24, weight="bold"))
        self.value.pack(anchor="w", padx=14)
        self.sub = ctk.CTkLabel(self, text="", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.sub.pack(anchor="w", padx=14, pady=(0, 10))

    def set(self, value, sub="", color=TEXT):
        self.value.configure(text=value, text_color=color)
        self.sub.configure(text=sub)


class Table(ctk.CTkFrame):
    def __init__(self, parent, columns, widths=None):
        super().__init__(parent, fg_color=PANEL, corner_radius=8)
        self.tree = ttk.Treeview(self, columns=columns, show="headings", selectmode="browse")
        for i, c in enumerate(columns):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=widths[i] if widths else 120, anchor="w", stretch=True)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.tag_configure("attack", foreground="#ff8197")
        self.tree.tag_configure("benign", foreground="#65dfa0")
        self.tree.tag_configure("weak", foreground="#ffb86b")

    def clear(self):
        self.tree.delete(*self.tree.get_children())

    def add(self, values, tag="", top=False):
        self.tree.insert("", 0 if top else "end", values=values, tags=(tag,) if tag else ())

    def trim(self, keep):
        rows = self.tree.get_children()
        for r in rows[keep:]:
            self.tree.delete(r)


class Plot(ctk.CTkFrame):
    def __init__(self, parent, figsize=(5, 3.2)):
        super().__init__(parent, fg_color=PANEL, corner_radius=8)
        self.fig = Figure(figsize=figsize, dpi=100, facecolor=PANEL)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg=PANEL, highlightthickness=0)
        widget.pack(fill="both", expand=True)

    def axes(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_color(LINE)
        return ax

    @staticmethod
    def log_x(ax, label):
        from matplotlib.ticker import NullFormatter
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="both", which="both", colors=MUTED, labelsize=8)
        ax.set_xlabel(label, color=MUTED, fontsize=8)

    def draw(self):
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()


# ---------------------------------------------------------------- Dashboard
class Dashboard(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app = app
        self.running, self.after_id = False, None
        self.pos = self.n = self.attacks = self.correct = 0
        self.order = np.random.RandomState(42).permutation(len(app.store.sample))

        self.grid_columnconfigure((0, 1), weight=1, uniform="d")
        self.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        top.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="c")
        self.c_acc, self.c_f1 = StatCard(top, "Test accuracy"), StatCard(top, "Test macro-F1")
        self.c_n, self.c_att = StatCard(top, "Flows in test sample"), StatCard(top, "Attacks in sample")
        for i, c in enumerate((self.c_acc, self.c_f1, self.c_n, self.c_att)):
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))

        left = card(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        title_label(left, "Class distribution (test sample)").pack(anchor="w", padx=14, pady=(12, 4))
        self.plot = Plot(left)
        self.plot.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        right = card(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        head = ctk.CTkFrame(right, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(12, 0))
        title_label(head, "Live replay (simulation)").pack(side="left")
        self.b_reset = ctk.CTkButton(head, text="Reset", width=60, fg_color=PANEL2, hover_color=LINE,
                                     command=self.reset)
        self.b_reset.pack(side="right")
        self.b_start = ctk.CTkButton(head, text="Start", width=70, fg_color=RED_DK, hover_color=RED,
                                     command=self.toggle)
        self.b_start.pack(side="right", padx=6)
        ctk.CTkLabel(right, text="Flows from the test sample are replayed one by one and classified by the model.\n"
                                 "The dataset has no timestamps or IP addresses, so this is a simulation.",
                     text_color=MUTED, justify="left", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14, pady=(2, 6))
        self.counter = ctk.CTkLabel(right, text="", font=ctk.CTkFont(family="Consolas", size=12))
        self.counter.pack(anchor="w", padx=14, pady=(0, 6))
        self.table = Table(right, ("Time (sim.)", "Flow", "True", "Predicted", "Conf.", "Status"),
                           (80, 60, 130, 130, 60, 70))
        self.table.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def refresh(self):
        s, lv = self.app.store, self.app.level
        m = s.metrics[lv]
        classes = s.classes(lv)
        self.c_acc.set(f"{m['test']['accuracy'] * 100:.2f}%", "final evaluation on test")
        self.c_f1.set(f"{m['test']['macro_f1'] * 100:.2f}%", "macro average", GREEN)
        true = s.true_ids(lv)
        benign_ids = [i for i, c in enumerate(classes) if is_benign(c)]
        att = int((~np.isin(true, benign_ids)).sum())
        self.c_n.set(f"{len(true):,}", "random sample of test")
        self.c_att.set(f"{att:,}", f"{100 * att / len(true):.1f}% of the sample", RED)
        counts = np.bincount(true, minlength=len(classes))
        ax = self.plot.axes()
        order = np.argsort(counts)
        colors = [GREEN if is_benign(classes[i]) else RED for i in order]
        ax.barh([short(classes[i], 24) for i in order], counts[order], color=colors)
        Plot.log_x(ax, "flows (log scale)")
        ax.tick_params(axis="y", labelsize=8 if len(classes) < 12 else 6)
        self.plot.draw()
        self._update_counter()

    def _update_counter(self):
        if self.n:
            self.counter.configure(
                text=f"Processed {self.n:,}   Attacks {self.attacks:,} ({100 * self.attacks / self.n:.1f}%)   "
                     f"Correct {100 * self.correct / self.n:.1f}%")
        else:
            self.counter.configure(text="Press Start to replay flows.")

    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.running = True
            self.b_start.configure(text="Pause")
            self.app.store.sample_preds(self.app.level)
            self._tick()

    def stop(self):
        self.running = False
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        self.b_start.configure(text="Start")

    def reset(self):
        self.stop()
        self.pos = self.n = self.attacks = self.correct = 0
        self.table.clear()
        self._update_counter()

    def _tick(self):
        if not self.running:
            return
        s, lv = self.app.store, self.app.level
        pred, conf = s.sample_preds(lv)
        true, classes = s.true_ids(lv), s.classes(lv)
        i = int(self.order[self.pos % len(self.order)])
        p, t = int(pred[i]), int(true[i])
        benign = is_benign(classes[p])
        self.n += 1
        self.attacks += int(not benign)
        self.correct += int(p == t)
        self.table.add((time.strftime("%H:%M:%S"), f"#{i}", short(classes[t], 18), short(classes[p], 18),
                        f"{conf[i] * 100:.0f}%", "Benign" if benign else "Attack"),
                       "benign" if benign else "attack", top=True)
        self.table.trim(60)
        self.pos += 1
        self._update_counter()
        self.after_id = self.after(250, self._tick)


# ------------------------------------------------------------ Analyze traffic
class Analyze(ctk.CTkFrame):
    MAX_ROWS = 300_000
    SHOW_ROWS = 1000

    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app, self.path, self.results = app, None, None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        box = card(self)
        box.grid(row=0, column=0, sticky="ew")
        title_label(box, "Upload traffic data").pack(anchor="w", padx=14, pady=(12, 0))
        ctk.CTkLabel(box, text=f"CSV with the {len(app.store.feat)} feature columns of the dataset (extra columns are "
                               f"ignored, up to {self.MAX_ROWS:,} rows). Runs locally.",
                     text_color=MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14)
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=12)
        ctk.CTkButton(row, text="Choose CSV…", width=120, fg_color=PANEL2, hover_color=LINE,
                      command=self.choose).pack(side="left")
        self.file_lbl = ctk.CTkLabel(row, text="No file selected", text_color=MUTED)
        self.file_lbl.pack(side="left", padx=12)
        ctk.CTkButton(row, text="Create example CSV", width=150, fg_color=PANEL2, hover_color=LINE,
                      command=self.example).pack(side="right")
        self.b_export = ctk.CTkButton(row, text="Export results", width=120, fg_color=PANEL2, hover_color=LINE,
                                      state="disabled", command=self.export)
        self.b_export.pack(side="right", padx=8)
        self.b_run = ctk.CTkButton(row, text="Run detection", width=130, fg_color=RED_DK, hover_color=RED,
                                   state="disabled", command=self.run)
        self.b_run.pack(side="right")

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", pady=10)
        self.summary = ctk.CTkLabel(bar, text="Choose a CSV and run detection.", text_color=MUTED)
        self.summary.pack(side="left")
        self.filter = ctk.CTkOptionMenu(bar, values=["All"], width=200, fg_color=PANEL2, button_color=LINE,
                                        command=lambda _v: self.render())
        self.filter.pack(side="right")
        ctk.CTkLabel(bar, text="Filter by predicted class:", text_color=MUTED).pack(side="right", padx=8)
        self.table = Table(self, ("Flow", "Predicted class", "Confidence", "Status"), (100, 280, 120, 120))
        self.table.grid(row=2, column=0, sticky="nsew")

    def refresh(self):
        if self.results is not None:  # level changed: re-run on the same file
            self.run(silent=True)

    def choose(self):
        p = filedialog.askopenfilename(title="Choose a CSV file", filetypes=[("CSV files", "*.csv")])
        if p:
            self.path = Path(p)
            self.file_lbl.configure(text=self.path.name, text_color=TEXT)
            self.b_run.configure(state="normal")
            self.results = None
            self.b_export.configure(state="disabled")

    def example(self):
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="iot_guard_example.csv",
                                         filetypes=[("CSV files", "*.csv")])
        if p:
            s = self.app.store
            s.sample[s.feat].sample(200, random_state=1).to_csv(p, index=False)
            messagebox.showinfo("IoT Guard", "Example CSV created (200 flows, features only).")

    def run(self, silent=False):
        if not self.path:
            return
        s, lv = self.app.store, self.app.level
        try:
            df = pd.read_csv(self.path, nrows=self.MAX_ROWS)
            cols = {norm(c): c for c in df.columns}
            missing = [f for f in s.feat if norm(f) not in cols]
            if missing:
                raise ValueError(f"{len(missing)} required column(s) missing, e.g.: {', '.join(missing[:6])}")
            X = df[[cols[norm(f)] for f in s.feat]].copy()
            X.columns = s.feat
            X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            bad = int(X.isna().any(axis=1).sum())
            X = X.dropna()
            if X.empty:
                raise ValueError("No valid rows (all rows contain missing or non-numeric values).")
            self.configure(cursor="watch")
            self.update_idletasks()
            ids, conf = s.predict(lv, X)
        except Exception as e:
            self.configure(cursor="")
            self.results = None
            self.b_export.configure(state="disabled")
            self.table.clear()
            self.summary.configure(text="Error", text_color=RED)
            messagebox.showerror("IoT Guard", str(e))
            return
        self.configure(cursor="")
        classes = s.classes(lv)
        names = np.array([classes[i] for i in ids])
        self.results = pd.DataFrame({"flow": X.index + 1, "predicted_class": names,
                                     "confidence": conf.round(4),
                                     "status": np.where([is_benign(n) for n in names], "Benign", "Attack")})
        n, a = len(self.results), int((self.results["status"] == "Attack").sum())
        extra = f" · {bad:,} invalid rows skipped" if bad else ""
        self.summary.configure(text=f"{n:,} flows classified · {a:,} attacks ({100 * a / n:.1f}%){extra}",
                               text_color=TEXT)
        present = sorted(self.results["predicted_class"].unique())
        self.filter.configure(values=["All"] + present)
        self.filter.set("All")
        self.b_export.configure(state="normal")
        self.render()

    def render(self):
        self.table.clear()
        if self.results is None:
            return
        r = self.results
        if self.filter.get() != "All":
            r = r[r["predicted_class"] == self.filter.get()]
        for _, row in r.head(self.SHOW_ROWS).iterrows():
            self.table.add((f"#{row.flow}", row.predicted_class, f"{row.confidence * 100:.1f}%", row.status),
                           "benign" if row.status == "Benign" else "attack")

    def export(self):
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="iot_guard_results.csv",
                                         filetypes=[("CSV files", "*.csv")])
        if p and self.results is not None:
            self.results.to_csv(p, index=False)


# ---------------------------------------------------------- Single flow check
class Single(ctk.CTkFrame):
    N_FIELDS = 8

    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app = app
        self.base = app.store.median.astype(float).copy()
        self.loaded = None
        self.entries = {}
        self.built_level = None
        self.grid_columnconfigure(0, weight=3, uniform="s")
        self.grid_columnconfigure(1, weight=2, uniform="s")
        self.grid_rowconfigure(0, weight=1)

        self.form = card(self)
        self.form.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        title_label(self.form, "Flow features").pack(anchor="w", padx=14, pady=(12, 0))
        ctk.CTkLabel(self.form, text="The most important features of the selected model are editable. The other "
                                     "features keep the values of the loaded flow.", text_color=MUTED,
                     wraplength=560, justify="left", font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14)
        self.grid_frame = ctk.CTkFrame(self.form, fg_color="transparent")
        self.grid_frame.pack(fill="x", padx=14, pady=12)
        self.grid_frame.grid_columnconfigure((0, 1), weight=1, uniform="f")
        btns = ctk.CTkFrame(self.form, fg_color="transparent")
        btns.pack(anchor="w", padx=14, pady=(0, 14))
        ctk.CTkButton(btns, text="Random flow from test", fg_color=PANEL2, hover_color=LINE,
                      command=self.random_flow).pack(side="left")
        ctk.CTkButton(btns, text="Predict", fg_color=RED_DK, hover_color=RED,
                      command=self.predict).pack(side="left", padx=8)

        self.res = card(self)
        self.res.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        title_label(self.res, "Prediction result").pack(anchor="w", padx=14, pady=(12, 0))
        self.pred_lbl = ctk.CTkLabel(self.res, text="-", font=ctk.CTkFont(size=26, weight="bold"), wraplength=330)
        self.pred_lbl.pack(anchor="w", padx=14, pady=(18, 4))
        self.badge = ctk.CTkLabel(self.res, text="", corner_radius=6, width=80, font=ctk.CTkFont(weight="bold"))
        self.badge.pack(anchor="w", padx=14)
        self.conf_lbl = ctk.CTkLabel(self.res, text="", text_color=MUTED)
        self.conf_lbl.pack(anchor="w", padx=14, pady=(18, 2))
        self.bar = ctk.CTkProgressBar(self.res, progress_color=RED)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=14)
        self.true_lbl = ctk.CTkLabel(self.res, text="Load a random flow to compare with its true label.",
                                     text_color=MUTED, wraplength=330, justify="left")
        self.true_lbl.pack(anchor="w", padx=14, pady=18)

    def refresh(self):
        if self.built_level == self.app.level:
            return
        self.built_level = self.app.level
        for w in self.grid_frame.winfo_children():
            w.destroy()
        self.entries = {}
        imp = list(self.app.store.metrics[self.app.level]["importance"].keys())[: self.N_FIELDS]
        for i, f in enumerate(imp):
            cell = ctk.CTkFrame(self.grid_frame, fg_color="transparent")
            cell.grid(row=i // 2, column=i % 2, sticky="ew", padx=6, pady=5)
            ctk.CTkLabel(cell, text=f, font=ctk.CTkFont(family="Consolas", size=12)).pack(anchor="w")
            e = ctk.CTkEntry(cell, fg_color=PANEL2, border_color=LINE)
            e.insert(0, f"{self.base[f]:.6g}")
            e.pack(fill="x")
            self.entries[f] = e
        self.pred_lbl.configure(text="-")
        self.badge.configure(text="", fg_color="transparent")
        self.conf_lbl.configure(text="")
        self.bar.set(0)
        self._show_true()

    def _show_true(self):
        if self.loaded is None:
            self.true_lbl.configure(text="Load a random flow to compare with its true label.")
        else:
            lv = self.app.level
            t = self.app.store.classes(lv)[int(self.loaded[LABEL_COL[lv]])]
            self.true_lbl.configure(text=f"True label of the loaded flow: {t}\n(before any edit)")

    def random_flow(self):
        s = self.app.store
        row = s.sample.sample(1).iloc[0]
        self.loaded = row
        self.base = row[s.feat].astype(float).copy()
        for f, e in self.entries.items():
            e.delete(0, "end")
            e.insert(0, f"{self.base[f]:.6g}")
        self._show_true()
        self.predict()

    def predict(self):
        s, lv = self.app.store, self.app.level
        vec = self.base.copy()
        try:
            for f, e in self.entries.items():
                vec[f] = float(e.get())
        except ValueError:
            messagebox.showerror("IoT Guard", "Every field must contain a valid number.")
            return
        X = pd.DataFrame([vec.values], columns=s.feat)
        ids, conf = s.predict(lv, X)
        name = s.classes(lv)[int(ids[0])]
        benign = is_benign(name)
        self.pred_lbl.configure(text=name)
        self.badge.configure(text="Benign" if benign else "Attack", fg_color="#142b20" if benign else "#351a24",
                             text_color=GREEN if benign else "#ff8197")
        self.conf_lbl.configure(text=f"Confidence (leaf purity): {conf[0] * 100:.1f}%")
        self.bar.configure(progress_color=GREEN if benign else RED)
        self.bar.set(float(conf[0]))


# --------------------------------------------------------- Model performance
class Performance(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app = app
        self.grid_columnconfigure(0, weight=3, uniform="p")
        self.grid_columnconfigure(1, weight=2, uniform="p")
        self.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        top.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="c")
        self.cards = [StatCard(top, t) for t in ("Test accuracy", "Test macro-F1",
                                                 "Validation accuracy", "Validation macro-F1")]
        for i, c in enumerate(self.cards):
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))
        left = card(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        title_label(left, "Confusion matrix (test, % of each actual class; colour scale boosts small values)").pack(anchor="w", padx=14, pady=(12, 4))
        self.plot = Plot(left, figsize=(6, 5))
        self.plot.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        right = card(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        title_label(right, "Per-class report (test)").pack(anchor="w", padx=14, pady=(12, 4))
        ctk.CTkLabel(right, text="Orange rows: F1 below 0.90", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14)
        self.table = Table(right, ("Class", "Prec.", "Recall", "F1", "Support"), (150, 55, 55, 55, 75))
        self.table.pack(fill="both", expand=True, padx=8, pady=8)

    def refresh(self):
        s, lv = self.app.store, self.app.level
        m = s.metrics[lv]
        classes = s.classes(lv)
        vals = (m["test"]["accuracy"], m["test"]["macro_f1"], m["val"]["accuracy"], m["val"]["macro_f1"])
        for c, v in zip(self.cards, vals):
            c.set(f"{v * 100:.2f}%", "")
        self.cards[0].sub.configure(text="final evaluation")
        self.cards[2].sub.configure(text="used to choose settings")
        cm = np.array(m["confusion"], dtype=float)
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax = self.plot.axes()
        ax.imshow(pct, cmap="magma", norm=PowerNorm(gamma=0.35, vmin=0, vmax=1), aspect="auto")
        n = len(classes)
        fs = 8 if n <= 10 else 5.5
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([short(c, 14) for c in classes], rotation=60 if n <= 10 else 90, ha="right" if n <= 10 else "center", fontsize=fs)
        ax.set_yticklabels([short(c, 14) for c in classes], fontsize=fs)
        ax.set_xlabel("Predicted", color=MUTED, fontsize=8)
        ax.set_ylabel("Actual", color=MUTED, fontsize=8)
        if n <= 10:
            for i in range(n):
                for j in range(n):
                    if cm[i, j]:
                        ax.text(j, i, f"{pct[i, j] * 100:.1f}", ha="center", va="center", fontsize=7,
                                color="white" if pct[i, j] < 0.6 else "black")
        self.plot.draw()
        self.table.clear()
        rep = m["report"]
        for c in classes:
            r = rep.get(c)
            if not r:
                continue
            tag = "weak" if r["f1-score"] < 0.9 else ""
            self.table.add((short(c, 24), f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                            f"{r['f1-score']:.3f}", f"{int(r['support']):,}"), tag)
        if "macro avg" in rep:
            r = rep["macro avg"]
            self.table.add(("macro avg", f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                            f"{r['f1-score']:.3f}", f"{int(r['support']):,}"))


# ------------------------------------------------------------ Decision tree
class TreeView(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app = app
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure((0, 1), weight=1, uniform="t")
        a = card(self)
        a.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        title_label(a, "First 3 levels of the trained tree").pack(anchor="w", padx=14, pady=(12, 0))
        self.tree_plot = Plot(a, figsize=(10, 3.6))
        self.tree_plot.pack(fill="both", expand=True, padx=8, pady=8)
        b = card(self)
        b.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        title_label(b, "Top 10 feature importances").pack(anchor="w", padx=14, pady=(12, 0))
        self.imp_plot = Plot(b, figsize=(10, 3))
        self.imp_plot.pack(fill="both", expand=True, padx=8, pady=8)

    def refresh(self):
        s, lv = self.app.store, self.app.level
        root = copy.deepcopy(s.metrics[lv]["tree"])
        counter = [0]

        def layout(node, depth):
            node["_d"] = depth
            if "left" in node:
                layout(node["left"], depth + 1)
                layout(node["right"], depth + 1)
                node["_x"] = (node["left"]["_x"] + node["right"]["_x"]) / 2
            else:
                node["_x"] = counter[0]
                counter[0] += 1

        layout(root, 0)
        ax = self.tree_plot.axes()
        ax.axis("off")

        def draw(node):
            x, y = node["_x"], -node["_d"]
            if "left" in node:
                for child, lab in ((node["left"], "True"), (node["right"], "False")):
                    cx, cy = child["_x"], -child["_d"]
                    ax.plot([x, cx], [y - 0.14, cy + 0.14], color="#766573", lw=1, zorder=1)
                    ax.text((x + cx) / 2, (y + cy) / 2 + 0.02, lab, color=MUTED, fontsize=6, ha="center")
                    draw(child)
                txt = f"{short(node['feature'], 16)} ≤ {node['threshold']:.4g}\nsamples {node['samples']:,}\n{short(node['class'], 18)}"
                edge = "#de486b" if node["_d"] == 0 else "#766573"
            else:
                txt = f"{short(node['class'], 18)}\nsamples {node['samples']:,}"
                edge = GREEN if is_benign(node["class"]) else RED
            ax.text(x, y, txt, ha="center", va="center", fontsize=7.5, color=TEXT, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.35", fc=PANEL2, ec=edge, lw=1))

        draw(root)
        ax.set_xlim(-0.7, max(counter[0] - 0.3, 1))
        ax.set_ylim(-3.5, 0.5)
        self.tree_plot.canvas.draw_idle()

        imp = list(s.metrics[lv]["importance"].items())[:10][::-1]
        ax2 = self.imp_plot.axes()
        ax2.barh([k for k, _ in imp], [v * 100 for _, v in imp], color=[RED if i >= len(imp) - 3 else "#a29db5" for i in range(len(imp))])
        ax2.set_xlabel("importance (%)", color=MUTED, fontsize=8)
        self.imp_plot.draw()


# ----------------------------------------------------------------- About page
class About(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.grid_columnconfigure((0, 1), weight=1, uniform="a")
        self.grid_rowconfigure(1, weight=1)
        head = card(self)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        title_label(head, "CIC IoT Dataset 2023", 18).pack(anchor="w", padx=16, pady=(14, 0))
        ctk.CTkLabel(head, justify="left", wraplength=1000, text_color=MUTED, text=(
            "Canadian Institute for Cybersecurity, University of New Brunswick. Traffic of an IoT testbed with "
            "33 attack types plus benign traffic (34 labels), grouped into 8 families. This project uses a derived "
            "Kaggle version already split into train / validation / test (46 features + label). Two constant "
            "features (Telnet, IRC) were removed, leaving 44 features.")).pack(anchor="w", padx=16, pady=(4, 14))

        left = card(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        title_label(left, "Train class distribution (8 families, after cleaning)").pack(anchor="w", padx=14, pady=(12, 4))
        plot = Plot(left)
        plot.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        ax = plot.axes()
        names = list(GROUPS_TRAIN)[::-1]
        ax.barh(names, [GROUPS_TRAIN[n] for n in names], color=[GREEN if n == "Benign" else RED for n in names])
        Plot.log_x(ax, "flows (log scale)")
        plot.draw()

        right = card(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        title_label(right, "Cleaning and splits").pack(anchor="w", padx=14, pady=(12, 6))
        t = Table(right, ("Split", "Raw rows", "After cleaning"), (120, 130, 130))
        t.pack(fill="x", padx=8)
        t.tree.configure(height=3)
        for k in RAW_SPLITS:
            t.add((k, f"{RAW_SPLITS[k]:,}", f"{CLEAN_SPLITS[k]:,}"))
        notes = ("• Duplicates removed: 134,565 (train), 6,297 (validation), 6,384 (test).\n"
                 "• Leakage removed: 57,744 validation rows and 57,847 test rows that already appear in train.\n"
                 "• 12,422 test rows that also appear in validation were removed.\n"
                 "• Benign is rare (about 2.4% of train): look at per-class recall and macro-F1, not only accuracy.")
        ctk.CTkLabel(right, text=notes, justify="left", wraplength=460, text_color=MUTED).pack(
            anchor="w", padx=14, pady=14)

    def refresh(self):
        pass


# ---------------------------------------------------------------------- App
class App(ctk.CTk):
    NAV = [("Dashboard", Dashboard), ("Analyze Traffic", Analyze), ("Single Flow Check", Single),
           ("Model Performance", Performance), ("Decision Tree View", TreeView), ("About Dataset", About)]

    def __init__(self, store):
        super().__init__()
        self.store, self.level, self.current = store, "y8", 0
        self.title("IoT Guard - Intrusion Detection (Decision Tree)")
        self.geometry("1320x800")
        self.minsize(1100, 680)
        self.configure(fg_color=BG)
        setup_ttk()
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        side = ctk.CTkFrame(self, fg_color="#101015", corner_radius=0, width=220)
        side.grid(row=0, column=0, sticky="nsw")
        side.grid_propagate(False)
        ctk.CTkLabel(side, text="IoT Guard", font=ctk.CTkFont(size=22, weight="bold")).pack(
            anchor="w", padx=20, pady=(22, 0))
        ctk.CTkLabel(side, text="INTRUSION DETECTION", text_color=MUTED,
                     font=ctk.CTkFont(family="Consolas", size=10)).pack(anchor="w", padx=20, pady=(0, 22))
        self.nav_btns = []
        for i, (name, _cls) in enumerate(self.NAV):
            b = ctk.CTkButton(side, text=name, anchor="w", height=40, corner_radius=8, fg_color="transparent",
                              hover_color=PANEL2, text_color=MUTED, command=lambda i=i: self.show(i))
            b.pack(fill="x", padx=12, pady=2)
            self.nav_btns.append(b)

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=16)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)
        bar = ctk.CTkFrame(main, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.page_title = ctk.CTkLabel(bar, text="", font=ctk.CTkFont(size=26, weight="bold"))
        self.page_title.pack(side="left")
        self.seg = ctk.CTkSegmentedButton(bar, values=list(LEVELS), command=self.set_level,
                                          selected_color=RED_DK, selected_hover_color=RED)
        self.seg.pack(side="right")
        self.seg.set("8 families")
        ctk.CTkLabel(bar, text="Classification level:", text_color=MUTED).pack(side="right", padx=10)

        box = ctk.CTkFrame(main, fg_color="transparent")
        box.grid(row=1, column=0, sticky="nsew")
        box.grid_columnconfigure(0, weight=1)
        box.grid_rowconfigure(0, weight=1)
        self.pages = []
        for _name, cls in self.NAV:
            p = cls(box, self)
            p.grid(row=0, column=0, sticky="nsew")
            self.pages.append(p)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, lambda: self.show(0))

    def show(self, i):
        self.current = i
        self.pages[i].tkraise()
        self.pages[i].refresh()
        self.page_title.configure(text=self.NAV[i][0])
        for j, b in enumerate(self.nav_btns):
            b.configure(fg_color="#321b26" if j == i else "transparent",
                        text_color="#ff8ca3" if j == i else MUTED)

    def set_level(self, label):
        self.level = LEVELS[label]
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            self.store.sample_preds(self.level)
        finally:
            self.configure(cursor="")
        self.pages[0].reset()
        self.show(self.current)

    def on_close(self):
        self.pages[0].stop()
        self.destroy()


def main():
    ctk.set_appearance_mode("dark")
    try:
        store = Store()
    except Exception as e:  # missing files, version problems...
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("IoT Guard", str(e))
        return
    print("Loading model, please wait...")
    store.sample_preds("y8")
    App(store).mainloop()


if __name__ == "__main__":
    main()
