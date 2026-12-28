"""
IoT Guard - web version (Streamlit) of the intrusion detection app.
Model: Decision Tree (criterion='entropy', max_depth=15) trained on the
CIC IoT Dataset 2023, at three levels: binary, 8 families, 34 classes.

Run locally :  streamlit run streamlit_app.py
Needs       :  the folder  app_data/  next to this file, containing
               clf_binary.joblib, clf_y8.joblib, clf_y34.joblib,
               metrics.json, meta.json, test_sample.parquet
               (created by notebook 04_test_final).
"""
import copy
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

st.set_page_config(page_title="IoT Guard", page_icon="🛡️", layout="wide")

APP_DIR = Path(__file__).resolve().parent / "app_data"

# ------------------------------------------------------------------ constants
BG, PANEL, PANEL2, LINE = "#0b0b0f", "#15151c", "#1c1c24", "#2a2a33"
TEXT, MUTED = "#f6f5f8", "#acaab7"
RED, RED_DK, GREEN = "#ff4d70", "#be123c", "#38d58a"

LEVELS = {"Binary (2)": "binary", "8 families": "y8", "34 classes": "y34"}
LABEL_COL = {"binary": "ybin", "y8": "y8", "y34": "y34"}
PAGES = ["Dashboard", "Analyze Traffic", "Single Flow Check",
         "Model Performance", "Decision Tree View", "About Dataset"]

# Real numbers copied from notebooks 01 and 02 (cleaning / preprocessing outputs)
RAW_SPLITS = {"train": 5_491_971, "validation": 1_176_851, "test": 1_176_851}
CLEAN_SPLITS = {"train": 5_357_406, "validation": 1_112_810, "test": 1_100_198}
GROUPS_TRAIN = {"DDoS": 3_900_616, "DoS": 927_204, "Mirai": 302_263, "Benign": 126_395,
                "Spoofing": 56_096, "Recon": 40_576, "Web-based": 2_768, "BruteForce": 1_488}

# Real numbers copied from notebook 03 (validation set)
DEPTH_TABLE = pd.DataFrame({
    "max_depth": [3, 5, 10, 15, 20],
    "Train accuracy": [0.987814, 0.994177, 0.996527, 0.997448, 0.998278],
    "Validation accuracy": [0.987828, 0.994082, 0.996363, 0.997054, 0.997102],
    "Validation F1 (Benign)": [0.648574, 0.882590, 0.922895, 0.938568, 0.939196],
})
EXPERIMENTS = pd.DataFrame({
    "Setting (8 families, max_depth=15)": ["entropy (chosen)", "gini", "entropy + class_weight='balanced'"],
    "Accuracy": [0.9959, 0.9959, 0.9934],
    "Macro F1": [0.8825, 0.8824, 0.7579],
})

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap');
html, body, [class*="st-"], .stApp, button, input {{ font-family: 'Roboto', 'Segoe UI', sans-serif; }}
/* keep Streamlit's icon font (otherwise icons show as the words 'upload', 'arrow_drop_down'...) */
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] *, span[class*="material" i] {{
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important; }}

/* ---- chrome removed: look like a desktop window ---- */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarHeader"],
[data-testid="stSidebarResizeHandle"], footer {{ display: none !important; }}
.stApp {{ background: {BG}; }}
.block-container, [data-testid="stMainBlockContainer"] {{
    max-width: 100% !important; padding: 18px 22px 12px 22px !important; }}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {{ gap: 12px; }}
[data-testid="stHorizontalBlock"] {{ gap: 12px; }}

/* ---- sidebar ---- */
section[data-testid="stSidebar"] {{
    width: 220px !important; min-width: 220px !important; max-width: 220px !important;
    background: #101015; border-right: none; }}
section[data-testid="stSidebar"] > div {{ width: 220px !important; }}
[data-testid="stSidebarUserContent"] {{ padding: 0 12px !important; }}
.brand {{ font-size: 1.65rem; font-weight: 700; margin: 22px 0 0 8px; line-height: 1.15; }}
.brand-sub {{ font-family: Consolas, 'Courier New', monospace; font-size: .66rem;
             color: {MUTED}; margin: 0 0 22px 8px; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px !important; width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div {{ width: 100%; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div {{ width: 100%; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
    width: 100%; height: 40px; padding: 0 12px; border-radius: 8px; margin: 0;
    display: flex; align-items: center; cursor: pointer; background: transparent; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none !important; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
    color: {MUTED}; font-size: .93rem; margin: 0; white-space: nowrap; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: {PANEL2}; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{ background: #321b26; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{ color: #ff8ca3; }}

/* ---- title row + segmented level selector ---- */
.page-title {{ font-size: 1.95rem; font-weight: 700; line-height: 1.2; margin: 0 0 10px 0; }}
.lvl-label {{ color: {MUTED}; text-align: right; font-size: .9rem; }}
.st-key-lvl {{ display: flex; justify-content: flex-end; }}
.st-key-lvl [role="radiogroup"] {{ background: #3a3a40; border-radius: 8px; padding: 3px; gap: 0; border: none; }}
.st-key-lvl button {{ background: transparent !important; border: none !important; color: #dcdce4;
                     border-radius: 6px; padding: 4px 14px; }}
.st-key-lvl button[aria-checked="true"], .st-key-lvl button[data-selected="true"] {{
    background: {RED_DK} !important; color: #fff !important; }}

/* ---- panels / stat cards ---- */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {PANEL}; border: 1px solid {LINE} !important; border-radius: 12px; }}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {{ gap: 8px; }}
.stat {{ margin-bottom: 14px; background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; padding: 10px 16px 12px 16px; }}
.stat .t {{ color: {MUTED}; font-size: .78rem; }}
.stat .v {{ font-family: Consolas, 'Courier New', monospace; font-size: 1.85rem; font-weight: 700; line-height: 1.25; }}
.stat .s {{ color: {MUTED}; font-size: .72rem; }}
.ptitle {{ font-size: 1.0rem; font-weight: 700; white-space: nowrap; margin: 0; }}
.pdesc {{ color: {MUTED}; font-size: .74rem; line-height: 1.35; margin: 0 0 6px 0; }}
.counter {{ font-family: Consolas, 'Courier New', monospace; font-size: .8rem; margin: 6px 0 2px 0; }}
[data-testid="stHeading"] h3 {{ font-size: 1.0rem !important; font-weight: 700; padding: 0; }}

/* ---- buttons ---- */
button[data-testid="stBaseButton-primary"] {{ background: {RED_DK}; border: none; color: #fff; height: 36px; }}
button[data-testid="stBaseButton-primary"]:hover {{ background: {RED}; }}
button[data-testid="stBaseButton-secondary"] {{ background: {PANEL2}; border: none; color: {TEXT}; height: 36px; }}
button[data-testid="stBaseButton-secondary"]:hover {{ background: {LINE}; }}

/* ---- replay table (html, same colours as the desktop Treeview) ---- */
.rt-wrap {{ height: 450px; overflow-y: auto; background: {PANEL}; border-radius: 8px; }}
table.rt {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: .8rem; }}
table.rt th {{ position: sticky; top: 0; background: {PANEL2}; color: {MUTED}; text-align: left;
              padding: 6px 8px; font-weight: 700; }}
table.rt th, table.rt td {{ border: none !important; }}
table.rt tr {{ border: none !important; }}
table.rt td {{ padding: 0 8px; height: 26px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
table.rt tr.attack td {{ color: #ff8197; }}
table.rt tr.benign td {{ color: #65dfa0; }}

.pred {{ font-size: 1.9rem; font-weight: 700; margin: 6px 0 10px 0; line-height: 1.2; }}
.badge {{ padding: 3px 12px; border-radius: 6px; font-weight: 700; font-size: .95rem; }}
.b-ok  {{ background: #142b20; color: #65dfa0; }}
.b-att {{ background: #351a24; color: #ff8197; }}
/* ---- single flow ---- */
[data-testid="stTextInput"] label p {{ font-family: Consolas, 'Courier New', monospace; font-size: .8rem; }}
[data-testid="stTextInput"] input {{ background: {PANEL2}; border-color: {LINE}; }}
.bar {{ height: 8px; background: {PANEL2}; border-radius: 4px; margin-top: 6px; }}
.bar > div {{ height: 8px; border-radius: 4px; }}
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------------- helpers
def is_benign(name):
    return str(name).lower().startswith("benign")


def short(text, n=22):
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def norm(col):
    """Normalise a column name so 'Tot sum', 'tot_sum' and 'TotSum' match."""
    return re.sub(r"[\s_]+", "", str(col)).lower()


def stat_card(title, value, sub="", color=TEXT):
    st.markdown(f'<div class="stat"><div class="t">{title}</div>'
                f'<div class="v" style="color:{color}">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def new_fig(figsize):
    fig = Figure(figsize=figsize, dpi=110, facecolor=PANEL)
    ax = fig.add_subplot(111)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(LINE)
    return fig, ax


def show_fig(fig):
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


# ----------------------------------------------------------------- data layer
@st.cache_resource(show_spinner="Loading data...")
def get_store():
    for name in ("metrics.json", "meta.json", "test_sample.parquet"):
        if not (APP_DIR / name).exists():
            return {"error": f"Missing file: app_data/{name}"}
    with open(APP_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(APP_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    feat = meta["feat"]
    sample = pd.read_parquet(APP_DIR / "test_sample.parquet").reset_index(drop=True)
    return {"metrics": metrics, "feat": feat, "sample": sample,
            "median": sample[feat].median().astype(float)}


@st.cache_resource(show_spinner="Loading model...")
def load_model(level):
    return joblib.load(APP_DIR / f"clf_{level}.joblib")


def predict(level, X):
    """Return (class ids, confidence) for a DataFrame with the 44 feature columns."""
    s = get_store()
    clf = load_model(level)
    proba = clf.predict_proba(X[s["feat"]])
    idx = proba.argmax(axis=1)
    return clf.classes_[idx].astype(int), proba.max(axis=1)


@st.cache_data(show_spinner="Classifying the test sample...")
def sample_preds(level):
    return predict(level, get_store()["sample"])


def true_ids(level):
    return get_store()["sample"][LABEL_COL[level]].astype(int).values


@st.cache_data
def replay_order(n):
    return np.random.RandomState(42).permutation(n)


@st.cache_data
def example_csv():
    s = get_store()
    return s["sample"][s["feat"]].sample(200, random_state=1).to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------ Dashboard
def reset_replay(level=None):
    st.session_state["auto"] = False
    st.session_state["replay"] = {"rows": [], "pos": 0, "n": 0, "attacks": 0, "correct": 0}
    if level is not None:
        st.session_state["replay_level"] = level


def replay_step(level, k):
    s = get_store()
    rp = st.session_state["replay"]
    pred, conf = sample_preds(level)
    true, classes = true_ids(level), s["metrics"][level]["classes"]
    order = replay_order(len(true))
    for _ in range(k):
        i = int(order[rp["pos"] % len(order)])
        p, t = int(pred[i]), int(true[i])
        benign = is_benign(classes[p])
        rp["n"] += 1
        rp["attacks"] += int(not benign)
        rp["correct"] += int(p == t)
        rp["rows"].insert(0, {"Time (sim.)": time.strftime("%H:%M:%S"), "Flow": f"#{i}",
                              "True": short(classes[t], 18),
                              "Predicted": short(classes[p], 18),
                              "Conf.": f"{conf[i] * 100:.0f}%",
                              "Status": "Benign" if benign else "Attack"})
        rp["pos"] += 1
    rp["rows"] = rp["rows"][:60]


def _replay_body(level):
    if st.session_state.get("auto", False):
        replay_step(level, 1)
    rp = st.session_state["replay"]
    if rp["n"]:
        st.markdown(f'<div class="counter">Processed {rp["n"]:,} &nbsp; Attacks {rp["attacks"]:,} '
                    f'({100 * rp["attacks"] / rp["n"]:.1f}%) &nbsp; Correct {100 * rp["correct"] / rp["n"]:.1f}%</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="counter">Press Start to replay flows.</div>', unsafe_allow_html=True)
    cols = ["Time (sim.)", "Flow", "True", "Predicted", "Conf.", "Status"]
    widths = [17, 11, 25, 25, 10, 12]
    head = "".join(f'<th style="width:{w}%">{c}</th>' for c, w in zip(cols, widths))
    body = "".join(
        f'<tr class="{r["Status"].lower()}">' + "".join(f"<td>{r[c]}</td>" for c in cols) + "</tr>"
        for r in rp["rows"])
    st.markdown(f'<div class="rt-wrap"><table class="rt"><tr>{head}</tr>{body}</table></div>',
                unsafe_allow_html=True)


replay_live = st.fragment(run_every=0.5)(_replay_body)
replay_static = st.fragment(_replay_body)


def page_dashboard(level):
    s = get_store()
    m = s["metrics"][level]
    classes = m["classes"]
    true = true_ids(level)
    benign_ids = [i for i, c in enumerate(classes) if is_benign(c)]
    att = int((~np.isin(true, benign_ids)).sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Test accuracy", f"{m['test']['accuracy'] * 100:.2f}%", "final evaluation on test")
    with c2:
        stat_card("Test macro-F1", f"{m['test']['macro_f1'] * 100:.2f}%", "macro average", GREEN)
    with c3:
        stat_card("Flows in test sample", f"{len(true):,}", "random sample of test")
    with c4:
        stat_card("Attacks in sample", f"{att:,}", f"{100 * att / len(true):.1f}% of the sample", RED)

    left, right = st.columns(2)
    with left, st.container(border=True, height=620):
        st.markdown('<div class="ptitle">Class distribution (test sample)</div>', unsafe_allow_html=True)
        counts = np.bincount(true, minlength=len(classes))
        order = np.argsort(counts)
        fig, ax = new_fig((6.4, 5.6))
        ax.barh([short(classes[i], 24) for i in order], counts[order],
                color=[GREEN if is_benign(classes[i]) else RED for i in order])
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("flows (log scale)", color=MUTED, fontsize=8)
        ax.tick_params(axis="y", labelsize=8 if len(classes) < 12 else 6)
        show_fig(fig)
    with right, st.container(border=True, height=620):
        h1, h2, h3 = st.columns([5, 1.6, 1.4], vertical_alignment="center")
        h1.markdown('<div class="ptitle">Live replay (simulation)</div>', unsafe_allow_html=True)
        running = st.session_state.get("auto", False)
        if h2.button("Pause" if running else "Start", type="primary", width="stretch"):
            st.session_state["auto"] = not running
            st.rerun()
        h3.button("Reset", on_click=reset_replay, args=(level,), width="stretch")
        st.markdown('<div class="pdesc">Flows from the test sample are replayed one by one and classified '
                    'by the model.<br>The dataset has no timestamps or IP addresses, so this is a simulation.</div>',
                    unsafe_allow_html=True)
        (replay_live if st.session_state.get("auto", False) else replay_static)(level)


# -------------------------------------------------------------- Analyze traffic
MAX_ROWS = 300_000
SHOW_ROWS = 1000


def classify(level, X):
    s = get_store()
    classes = s["metrics"][level]["classes"]
    ids, conf = predict(level, X)
    names = np.array([classes[i] for i in ids])
    return pd.DataFrame({"flow": X.index + 1, "predicted_class": names,
                         "confidence": conf.round(4),
                         "status": np.where([is_benign(n) for n in names], "Benign", "Attack")})


def page_analyze(level):
    s = get_store()
    feat = s["feat"]
    st.write(f"Upload a CSV with the {len(feat)} feature columns of the dataset. Extra columns are ignored "
             f"(up to {MAX_ROWS:,} rows). The file is processed by this app only and is not stored.")
    uploaded = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    c1, c2 = st.columns([1, 3])
    run = c1.button("Run detection", type="primary", disabled=uploaded is None, width="stretch")
    c2.download_button("Download an example CSV (200 flows)", example_csv(),
                       file_name="iot_guard_example.csv", mime="text/csv")

    if run and uploaded is not None:
        try:
            df = pd.read_csv(uploaded, nrows=MAX_ROWS)
            cols = {norm(c): c for c in df.columns}
            missing = [f for f in feat if norm(f) not in cols]
            if missing:
                raise ValueError(f"{len(missing)} required column(s) missing, e.g.: {', '.join(missing[:6])}")
            X = df[[cols[norm(f)] for f in feat]].copy()
            X.columns = feat
            X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            bad = int(X.isna().any(axis=1).sum())
            X = X.dropna()
            if X.empty:
                raise ValueError("No valid rows (all rows contain missing or non-numeric values).")
            st.session_state["an"] = {"X": X, "bad": bad, "name": uploaded.name, "res": {}}
        except Exception as e:  # show a readable message instead of a crash
            st.session_state.pop("an", None)
            st.error(str(e))

    an = st.session_state.get("an")
    if not an:
        st.info("Choose a CSV and press “Run detection”.")
        return
    if level not in an["res"]:  # (re)classify when the level changes
        an["res"][level] = classify(level, an["X"])
    res = an["res"][level]
    n, a = len(res), int((res["status"] == "Attack").sum())
    extra = f" · {an['bad']:,} invalid rows skipped" if an["bad"] else ""
    st.success(f"{an['name']}: {n:,} flows classified · {a:,} attacks ({100 * a / n:.1f}%){extra}")

    present = sorted(res["predicted_class"].unique())
    choice = st.selectbox("Filter by predicted class", ["All"] + present)
    view = res if choice == "All" else res[res["predicted_class"] == choice]
    st.dataframe(view.head(SHOW_ROWS), hide_index=True, width="stretch", height=420)
    if len(view) > SHOW_ROWS:
        st.caption(f"Showing the first {SHOW_ROWS:,} of {len(view):,} rows. Download the full results below.")
    st.download_button("Download results (CSV)", res.to_csv(index=False).encode("utf-8"),
                       file_name="iot_guard_results.csv", mime="text/csv")


# ------------------------------------------------------------- Single flow check
def init_inputs():
    s = get_store()
    for f in s["feat"]:
        st.session_state.setdefault(f"inp_{f}", f"{s['median'][f]:.6g}")


def load_random_flow():
    s = get_store()
    row = s["sample"].sample(1).iloc[0]
    st.session_state["loaded"] = row.to_dict()
    for f in s["feat"]:
        st.session_state[f"inp_{f}"] = f"{float(row[f]):.6g}"


def predict_single(level):
    """Same as the desktop 'Predict' button: read the fields, classify, keep the result."""
    s = get_store()
    m = s["metrics"][level]
    classes, feat = m["classes"], s["feat"]
    shown = list(m["importance"].keys())[:8]
    loaded = st.session_state.get("loaded")
    vec = pd.Series({f: float(loaded[f]) for f in feat}) if loaded else s["median"].copy()
    try:
        for f in shown:
            value = float(st.session_state[f"inp_{f}"])
            if not np.isfinite(value):
                raise ValueError
            vec[f] = value
    except ValueError:
        st.session_state["single_res"] = {"level": level, "error": "Every field must contain a valid number."}
        return
    ids, conf = predict(level, pd.DataFrame([vec.values], columns=feat))
    name = classes[int(ids[0])]
    st.session_state["single_res"] = {"level": level, "name": name, "benign": is_benign(name),
                                      "conf": float(conf[0])}


def random_single(level):
    load_random_flow()
    predict_single(level)


def page_single(level):
    s = get_store()
    m = s["metrics"][level]
    classes = m["classes"]
    shown = list(m["importance"].keys())[:8]
    loaded = st.session_state.get("loaded")
    res = st.session_state.get("single_res")
    if res and res.get("level") != level:   # the desktop app clears the result when the level changes
        res = None

    form, result = st.columns([3, 2])
    with form, st.container(border=True, height=520):
        st.markdown('<div class="ptitle">Flow features</div>', unsafe_allow_html=True)
        st.markdown('<div class="pdesc">The most important features of the selected model are editable. '
                    'The other features keep the values of the loaded flow.</div>', unsafe_allow_html=True)
        grid = st.columns(2)
        for i, f in enumerate(shown):
            grid[i % 2].text_input(f, key=f"inp_{f}")
        b1, b2, _ = st.columns([2, 1.2, 2])
        b1.button("Random flow from test", on_click=random_single, args=(level,), width="stretch")
        b2.button("Predict", on_click=predict_single, args=(level,), type="primary", width="stretch")

    with result, st.container(border=True, height=520):
        st.markdown('<div class="ptitle">Prediction result</div>', unsafe_allow_html=True)
        if res and "error" in res:
            st.error(res["error"])
            res = None
        name = res["name"] if res else "-"
        st.markdown(f"<div class='pred' style='margin-top:18px'>{name}</div>", unsafe_allow_html=True)
        if res:
            benign, conf = res["benign"], res["conf"]
            st.markdown(f"<span class='badge {'b-ok' if benign else 'b-att'}'>{'Benign' if benign else 'Attack'}</span>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='pdesc' style='margin-top:18px;font-size:.9rem'>"
                        f"Confidence (leaf purity): {conf * 100:.1f}%</div>"
                        f"<div class='bar'><div style='width:{conf * 100:.1f}%;background:{GREEN if benign else RED}'></div></div>",
                        unsafe_allow_html=True)
        if loaded:
            true_name = classes[int(loaded[LABEL_COL[level]])]
            st.markdown(f"<div class='pdesc' style='margin-top:18px;font-size:.9rem'>"
                        f"True label of the loaded flow: {true_name}<br>(before any edit)</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='pdesc' style='margin-top:18px;font-size:.9rem'>"
                        "Load a random flow to compare with its true label.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------- Model performance
def confusion_figure(m, classes):
    cm = np.array(m["confusion"], dtype=float)
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(classes)
    fig, ax = new_fig((7, 6) if n <= 10 else (9, 8))
    ax.imshow(pct, cmap="magma", norm=PowerNorm(gamma=0.35, vmin=0, vmax=1), aspect="auto")
    fs = 8 if n <= 10 else 5.5
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([short(c, 14) for c in classes], rotation=60 if n <= 10 else 90,
                       ha="right" if n <= 10 else "center", fontsize=fs)
    ax.set_yticklabels([short(c, 14) for c in classes], fontsize=fs)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=8)
    ax.set_ylabel("Actual", color=MUTED, fontsize=8)
    if n <= 10:
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    label = f"{int(cm[i, j]):,}\n{pct[i, j] * 100:.1f}%" if n == 2 else f"{pct[i, j] * 100:.1f}"
                    ax.text(j, i, label, ha="center", va="center", fontsize=9 if n == 2 else 7,
                            color="white" if pct[i, j] < 0.6 else "black")
    return fig


def page_performance(level):
    s = get_store()
    m = s["metrics"][level]
    classes = m["classes"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{m['test']['accuracy'] * 100:.2f}%", "final evaluation", delta_color="off")
    c2.metric("Test macro-F1", f"{m['test']['macro_f1'] * 100:.2f}%", "macro average", delta_color="off")
    c3.metric("Validation accuracy", f"{m['val']['accuracy'] * 100:.2f}%", "used to choose settings", delta_color="off")
    c4.metric("Validation macro-F1", f"{m['val']['macro_f1'] * 100:.2f}%", delta_color="off")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Confusion matrix (test)")
        st.caption("Each row is an actual class, shown as % of that class. The colour scale boosts small values.")
        show_fig(confusion_figure(m, classes))
    with right:
        st.subheader("Per-class report (test)")
        rep = m["report"]
        rows = []
        for c in classes + ["macro avg"]:
            r = rep.get(c)
            if r:
                rows.append({"Class": short(c, 26), "Precision": r["precision"], "Recall": r["recall"],
                             "F1": r["f1-score"], "Support": int(r["support"])})
        table = pd.DataFrame(rows)
        styled = (table.style
                  .format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Support": "{:,}"})
                  .apply(lambda r: ["color: #ffb86b"] * len(r) if r["F1"] < 0.9 else [""] * len(r), axis=1))
        st.dataframe(styled, hide_index=True, width="stretch", height=470)
        st.caption("Orange rows: F1 below 0.90.")

    st.subheader("The three levels, validation vs test")
    summary = pd.DataFrame([{
        "Level": name,
        "Val accuracy": s["metrics"][key]["val"]["accuracy"], "Test accuracy": s["metrics"][key]["test"]["accuracy"],
        "Val macro-F1": s["metrics"][key]["val"]["macro_f1"], "Test macro-F1": s["metrics"][key]["test"]["macro_f1"],
    } for name, key in LEVELS.items()])
    st.dataframe(summary.style.format({c: "{:.4f}" for c in summary.columns[1:]}),
                 hide_index=True, width="stretch")

    with st.expander("Experiments run on the validation set (notebook 03)"):
        st.markdown("**Tree depth** (binary model)")
        st.dataframe(DEPTH_TABLE.style.format({c: "{:.4f}" for c in DEPTH_TABLE.columns[1:]}),
                     hide_index=True, width="stretch")
        st.markdown("**Other settings**")
        st.dataframe(EXPERIMENTS.style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}"}),
                     hide_index=True, width="stretch")


# ------------------------------------------------------------------ Decision tree
def tree_figure(root):
    root = copy.deepcopy(root)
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
    fig, ax = new_fig((12, 4.6))
    ax.axis("off")

    def draw(node):
        x, y = node["_x"], -node["_d"]
        if "left" in node:
            for child, lab in ((node["left"], "True"), (node["right"], "False")):
                cx, cy = child["_x"], -child["_d"]
                ax.plot([x, cx], [y - 0.14, cy + 0.14], color="#766573", lw=1, zorder=1)
                ax.text((x + cx) / 2, (y + cy) / 2 + 0.02, lab, color=MUTED, fontsize=6, ha="center")
                draw(child)
            txt = (f"{short(node['feature'], 16)} ≤ {node['threshold']:.4g}\n"
                   f"samples {node['samples']:,}\n{short(node['class'], 18)}")
            edge = "#de486b" if node["_d"] == 0 else "#766573"
        else:
            txt = f"{short(node['class'], 18)}\nsamples {node['samples']:,}"
            edge = GREEN if is_benign(node["class"]) else RED
        ax.text(x, y, txt, ha="center", va="center", fontsize=7.5, color=TEXT, zorder=3,
                bbox=dict(boxstyle="round,pad=0.35", fc=PANEL2, ec=edge, lw=1))

    draw(root)
    ax.set_xlim(-0.7, max(counter[0] - 0.3, 1))
    ax.set_ylim(-3.5, 0.5)
    return fig


def page_tree(level):
    m = get_store()["metrics"][level]
    st.subheader("First 3 levels of the trained tree")
    st.caption("Left branch = condition is true. The full tree has max_depth=15; only the top is drawn.")
    show_fig(tree_figure(m["tree"]))

    st.subheader("Top 10 feature importances")
    imp = list(m["importance"].items())[:10][::-1]
    fig, ax = new_fig((10, 3.4))
    ax.barh([k for k, _ in imp], [v * 100 for _, v in imp],
            color=[RED if i >= len(imp) - 3 else "#a29db5" for i in range(len(imp))])
    ax.set_xlabel("importance (%)", color=MUTED, fontsize=8)
    show_fig(fig)
    st.caption("When one feature takes almost all the importance (as IAT does in the 8-family model), the tree "
               "relies on it for most of its splits. This describes the trained model on this dataset; "
               "it does not prove the feature would be as decisive on other networks.")


# --------------------------------------------------------------------- About
def page_about():
    st.subheader("CIC IoT Dataset 2023")
    st.write("Canadian Institute for Cybersecurity, University of New Brunswick. Traffic of an IoT testbed "
             "with 33 attack types plus benign traffic (34 labels), grouped into 8 families. This project uses "
             "a derived Kaggle version already split into train / validation / test (46 features + label). "
             "Two constant features (Telnet, IRC) were removed, leaving 44 features.")
    left, right = st.columns(2)
    with left:
        st.subheader("Train class distribution")
        st.caption("8 families, after cleaning")
        names = list(GROUPS_TRAIN)[::-1]
        fig, ax = new_fig((6, 4))
        ax.barh(names, [GROUPS_TRAIN[n] for n in names], color=[GREEN if n == "Benign" else RED for n in names])
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("flows (log scale)", color=MUTED, fontsize=8)
        show_fig(fig)
    with right:
        st.subheader("Cleaning and splits")
        table = pd.DataFrame({"Split": list(RAW_SPLITS), "Raw rows": list(RAW_SPLITS.values()),
                              "After cleaning": list(CLEAN_SPLITS.values())})
        st.dataframe(table.style.format({"Raw rows": "{:,}", "After cleaning": "{:,}"}),
                     hide_index=True, width="stretch")
        st.markdown(
            "- Duplicates removed: 134,565 (train), 6,297 (validation), 6,384 (test).\n"
            "- Leakage removed: 57,744 validation rows and 57,847 test rows that already appear in train.\n"
            "- 12,422 test rows that also appear in validation were removed.\n"
            "- Benign is rare (about 2.4% of train): look at per-class recall and macro-F1, not only accuracy.")


# ----------------------------------------------------------------------- main
def main():
    store = get_store()
    if "error" in store:
        st.error(store["error"] + ". Keep the app_data folder next to streamlit_app.py "
                                  "(it is created by notebook 04_test_final).")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="brand">IoT Guard</div><div class="brand-sub">INTRUSION DETECTION</div>',
                    unsafe_allow_html=True)
        page = st.radio("Page", PAGES, label_visibility="collapsed")

    t1, t2, t3 = st.columns([5, 2, 3.6], vertical_alignment="center")
    t1.markdown(f'<div class="page-title">{page}</div>', unsafe_allow_html=True)
    t2.markdown('<div class="lvl-label">Classification level:</div>', unsafe_allow_html=True)
    with t3:
        label = st.segmented_control("Classification level", list(LEVELS), default="8 families",
                                     key="lvl", label_visibility="collapsed") or "8 families"
    level = LEVELS[label]

    if st.session_state.get("replay_level") != level or "replay" not in st.session_state:
        reset_replay(level)
    init_inputs()

    if page == "Dashboard":
        page_dashboard(level)
    elif page == "Analyze Traffic":
        page_analyze(level)
    elif page == "Single Flow Check":
        page_single(level)
    elif page == "Model Performance":
        page_performance(level)
    elif page == "Decision Tree View":
        page_tree(level)
    else:
        page_about()


main()