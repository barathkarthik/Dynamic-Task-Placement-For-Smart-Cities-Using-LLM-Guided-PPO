"""Simplified, presentation-style charts for the slide deck -> results/figures/deck/*.png
(transparent background, deck fonts and colours, direct labels instead of legends)."""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
print("zones by peak:", ) if False else None
for f in glob.glob("assets/fonts/InstrumentSans-*.ttf"): fm.fontManager.addfont(f)
from scripts.make_plots import curves
from smartcity.traffic import build_zone_traffic

OUT = "results/figures/deck"; os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1E2427", "#6B6F70", "#DCD5C7"
GREY1, GREY2, TEAL, TEAL2, CLAY = "#C8C0B2", "#A39B8E", "#2F6F73", "#7FA3A6", "#B8532B"
plt.rcParams.update({"font.family": "Instrument Sans", "font.size": 15, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": False, "xtick.major.size": 0, "ytick.major.size": 0, "savefig.transparent": True})

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.1); plt.close(fig); print("saved", name)

d = pd.read_csv("results/main_eval.csv")
a = d.groupby(["method", "seed", "scenario"]).mean(numeric_only=True).reset_index()
rush = a[a.scenario == "rush"].groupby("method").mean(numeric_only=True)
NAME = {"Static rules": "Fixed rules", "Round-robin": "Round-robin", "Greedy min-load": "Least-loaded server",
        "Greedy earliest-finish": "Greedy (fastest server)", "DQN": "DQN", "PPO (hand-crafted)": "PPO",
        "LLM-PPO (ours)": "LLM-PPO (ours)", "LLM-PPO · tuned reward": "LLM-PPO, tuned reward"}
COL = {"Static rules": GREY1, "Round-robin": GREY1, "Greedy min-load": GREY2, "Greedy earliest-finish": GREY2,
       "DQN": TEAL2, "PPO (hand-crafted)": TEAL2, "LLM-PPO (ours)": CLAY, "LLM-PPO · tuned reward": CLAY}

def hbars(ax, methods, vals, fmt, xmax):
    y = np.arange(len(methods))[::-1]
    ax.barh(y, vals, color=[COL[m] for m in methods], height=0.62)
    for yi, v, m in zip(y, vals, methods):
        ax.text(v + xmax * 0.012, yi, fmt(v), va="center", fontsize=15, color=INK, fontweight=600 if "LLM" in m else 400)
    ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in methods]); ax.set_xlim(0, xmax); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for t, m in zip(ax.get_yticklabels(), methods):
        if "LLM" in m: t.set_fontweight(600)

# 1. rush-hour on time, all methods
M = ["Static rules", "Round-robin", "Greedy min-load", "Greedy earliest-finish", "DQN", "PPO (hand-crafted)", "LLM-PPO (ours)", "LLM-PPO · tuned reward"]
fig, ax = plt.subplots(figsize=(9.5, 5.6))
hbars(ax, M, [rush.loc[m, "met"] * 100 for m in M], lambda v: f"{v:.0f}%", 112)
save(fig, "rush_ontime")

# 2. urgent tasks on time + energy, rush hour
M5 = ["Static rules", "Greedy earliest-finish", "DQN", "PPO (hand-crafted)", "LLM-PPO (ours)"]
fig, ax = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"wspace": 0.12})
hbars(ax[0], M5, [rush.loc[m, "urgent_met"] * 100 for m in M5], lambda v: f"{v:.0f}%", 118)
hbars(ax[1], M5, [rush.loc[m, "energy"] for m in M5], lambda v: f"{v:.2f} J", 1.5); ax[1].set_yticklabels([])
save(fig, "urgent_energy")

# 3. where tasks go
fig, ax = plt.subplots(figsize=(11, 4.4)); y = np.arange(len(M5))[::-1]
for yi, m in zip(y, M5):
    left = 0
    for k, c, tc in [("edge_share", "#D9CBB0", INK), ("fog_share", TEAL, "#F4F0E8"), ("cloud_share", "#9DB5B8", INK)]:
        v = rush.loc[m, k] * 100
        ax.barh(yi, v, left=left, color=c, height=0.62, edgecolor="#F4F0E8", lw=2)
        if v >= 7: ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=14, color=tc)
        left += v
ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in M5]); ax.set_xlim(0, 100); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
from matplotlib.patches import Patch
ax.legend([Patch(color=c) for c in ["#D9CBB0", TEAL, "#9DB5B8"]], ["Edge, near the street", "Fog, district server", "Cloud, far away"],
          ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=14, handlelength=1.2)
save(fig, "placement")

# 4/5. learning curves
def curve_fig(series, name, xlab):
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for lab, tags, col, dy in series:
        m, s, _ = curves(tags, "met"); x = np.arange(1, len(m) + 1)
        ax.fill_between(x, (m - s) * 100, (m + s) * 100, color=col, alpha=0.13, lw=0)
        ax.plot(x, m * 100, color=col, lw=2.6)
        ax.text(x[-1] + 6, dy, lab, color=col, fontsize=15, va="center", fontweight=600)
    ax.set_ylim(55, 101); ax.set_yticks([60, 70, 80, 90, 100]); ax.set_yticklabels([f"{v}%" for v in [60, 70, 80, 90, 100]])
    ax.tick_params(axis="y", colors=MUTED); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel(xlab, fontsize=14); ax.set_xlim(0, x[-1] * 1.3); ax.set_xticks([0, 100, 200, 300])
    save(fig, name)
curve_fig([("PPO", sorted(glob.glob("results/runs/ppo_z5_s*.json")), TEAL, 96.0),
           ("LLM-PPO", sorted(glob.glob("results/runs/llm_ppo_z5_s*.json")), CLAY, 100.5)],
          "curves_dense", "Training episodes (each one replays an hour of real traffic)")
curve_fig([("PPO", sorted(glob.glob("results/runs2/sparse_ppo_s*.json")), TEAL, 90.5),
           ("LLM-PPO", sorted(glob.glob("results/runs2/sparse_llm_s?.json")), CLAY, 95.0),
           ("LLM-PPO, 10× coach", sorted(glob.glob("results/runs2/sparse_llmk10_s*.json")), "#7A4A8C", 99.5)],
          "curves_sparse", "Training episodes, feedback only every 50 tasks")

# 6. a weekday in LA traffic
ts, dz, zone, _ = build_zone_traffic(5)
df = pd.DataFrame(dz, index=ts); wk = df[df.index.dayofweek < 5]
hw = wk.groupby(wk.index.hour + wk.index.minute / 60).mean()
busiest, quietest = hw.max().idxmax(), hw.mean().idxmin()
fig, ax = plt.subplots(figsize=(10, 4.6))
for j in hw.columns:
    if j not in (busiest, quietest): ax.plot(hw.index, hw[j], color=GREY1, lw=1.6)
ax.plot(hw.index, hw[busiest], color=CLAY, lw=3); ax.plot(hw.index, hw[quietest], color=TEAL, lw=3)
zn = "ABCDE"
pk = hw[busiest].idxmax(); ax.text(pk + 0.6, hw[busiest].max(), f"Zone {zn[busiest]}, busiest", color=CLAY, va="center", fontweight=600)
ax.text(12, hw[quietest].loc[12:13].mean() - 0.06, f"Zone {zn[quietest]}, quietest", color=TEAL, ha="center", fontweight=600)
for x0, x1, t in [(6.5, 9.5, "Morning rush"), (15.5, 19, "Evening rush")]:
    ax.axvspan(x0, x1, color="#E9E1D2", lw=0, zorder=0); ax.text((x0 + x1) / 2, 0.93, t, ha="center", color=MUTED, fontsize=14)
ax.set_xlim(0, 24); ax.set_ylim(0, 0.98); ax.set_yticks([]); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xticklabels(["midnight", "6 AM", "noon", "6 PM", "midnight"])

ax.grid(axis="y", color=GRID, lw=0.8)
save(fig, "traffic_day")
