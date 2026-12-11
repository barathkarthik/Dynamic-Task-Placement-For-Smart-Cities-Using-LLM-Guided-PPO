"""All figures for the presentation -> results/figures/*.png"""
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smartcity.traffic import build_zone_traffic, ZONE_NAMES

OUT = "results/figures"; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
METHOD_COL = {"Static rules": "#c9c8c2", "Round-robin": "#a9a8a1", "Greedy min-load": "#85847d",
              "Greedy earliest-finish": "#5f5e58", "DQN": "#6250d6", "PPO (hand-crafted)": "#2a78d6", "LLM-PPO (ours)": "#eb6834"}
ORDER = list(METHOD_COL)
SCN = {"normal": "Normal daytime", "rush": "Rush hour", "stadium": "Stadium event", "night": "Low night"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig); print("saved", name)


def fig_traffic():
    ts, d, zone, centers = build_zone_traffic(5)
    df = pd.DataFrame(d, index=ts)
    wk = df[df.index.dayofweek < 5]; we = df[df.index.dayofweek >= 5]
    hw = wk.groupby(wk.index.hour + wk.index.minute / 60).mean()
    he = we.groupby(we.index.hour + we.index.minute / 60).mean()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for j in range(5):
        ax[0].plot(hw.index, hw[j], color=SERIES[j], lw=2, label=f"Zone {ZONE_NAMES[j]}")
        ax[1].plot(he.index, he[j], color=SERIES[j], lw=2)
    for a, t in zip(ax, ["Weekdays", "Weekends"]):
        a.set_title(t, loc="left"); a.set_xlabel("Hour of day"); a.set_xticks(range(0, 25, 4)); a.set_xlim(0, 24)
    ax[0].set_ylabel("Traffic density index (0-1)")
    ax[0].axvspan(7, 9.5, color="#eda100", alpha=0.12, lw=0); ax[0].axvspan(16, 19, color="#eda100", alpha=0.12, lw=0)
    ax[0].text(8.25, 0.86, "AM rush", ha="center", color=INK2, fontsize=9)
    ax[0].text(17.5, 0.86, "PM rush", ha="center", color=INK2, fontsize=9)
    ax[0].set_ylim(0, 0.92); ax[0].legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=9)
    save(fig, "traffic_profiles")

    import h5py
    loc = pd.read_csv("data/graph_sensor_locations.csv")
    fig, a = plt.subplots(figsize=(5.2, 4.6))
    for j in range(5):
        m = zone == j
        a.scatter(loc.longitude[m], loc.latitude[m], s=26, color=SERIES[j], edgecolor=SURF, lw=0.8, label=f"Zone {ZONE_NAMES[j]}  ({m.sum()} sensors)")
    a.set_title("207 METR-LA sensors -> 5 zones (k-means)", loc="left", fontsize=11)
    a.set_xlabel("Longitude"); a.set_ylabel("Latitude"); a.legend(fontsize=8, loc="lower left")
    from matplotlib.ticker import MaxNLocator; a.xaxis.set_major_locator(MaxNLocator(4))
    save(fig, "zone_map")


def curves(tags, key="met", smooth=10):
    ys = []
    for t in tags:
        e = json.load(open(t))["episodes"]
        ys.append(pd.Series([x[key] for x in e]).rolling(smooth, min_periods=1).mean().values)
    n = min(map(len, ys)); y = np.array([v[:n] for v in ys])
    return y.mean(0), y.std(0), y


def convergence_episode(y, frac=0.95):
    final = y[-30:].mean(); start = y[:5].mean()
    thr = start + frac * (final - start)
    return int(np.argmax(y >= thr)) + 1


def fig_learning():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    res = {}
    for meth, lab in [("ppo", "PPO (hand-crafted)"), ("llm_ppo", "LLM-PPO (ours)")]:
        tags = sorted(glob.glob(f"results/runs/{meth}_z5_s*.json"))
        for a, key, yl in [(ax[0], "met", "Deadline-met rate"), (ax[1], "base_reward", "Base reward per task")]:
            m, s, all_ = curves(tags, key)
            x = np.arange(1, len(m) + 1)
            a.plot(x, m, color=METHOD_COL[lab], lw=2, label=lab)
            a.fill_between(x, m - s, m + s, color=METHOD_COL[lab], alpha=0.15, lw=0)
            a.set_xlabel("Training episode (1 episode = 1 real hour of traffic)"); a.set_ylabel(yl)
            if key == "met":
                res[lab] = [convergence_episode(v) for v in all_]
    ax[0].set_title("Learning curve: deadlines met", loc="left"); ax[1].set_title("Learning curve: reward", loc="left")
    ax[0].legend(loc="lower right"); ax[0].set_ylim(0.5, 1.0)
    save(fig, "learning_curves")
    return res


def fig_main(df):
    agg = df.groupby(["method", "seed", "scenario"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    for a, scn in zip(ax, SCN):
        sub = agg[agg.scenario == scn]
        for i, mth in enumerate(ORDER):
            v = sub[sub.method == mth]["met"]
            a.bar(i, v.mean() * 100, color=METHOD_COL[mth], width=0.8, edgecolor=SURF, lw=2)
            if len(v) > 1:
                a.errorbar(i, v.mean() * 100, yerr=v.std() * 100, color=INK, lw=1, capsize=3)
            a.text(i, v.mean() * 100 + 1.5, f"{v.mean()*100:.0f}", ha="center", fontsize=8.5, color=INK2)
        a.set_title(SCN[scn], loc="left"); a.set_xticks([]); a.set_ylim(0, 108); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Tasks meeting deadline (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=METHOD_COL[m]) for m in ORDER]
    fig.legend(handles, ORDER, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/deadline_met.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    rush = agg[agg.scenario == "rush"]
    for a, key, lab, mul in [(ax[0], "urgent_latency", "Urgent-task latency (ms)\naccident alerts + signal control", 1),
                             (ax[1], "energy", "Energy per task (J)", 1), (ax[2], "overload", "Tasks sent to an overloaded (>90%) server (%)", 100)]:
        for i, mth in enumerate(ORDER):
            v = rush[rush.method == mth][key] * mul
            a.barh(i, v.mean(), color=METHOD_COL[mth], height=0.75, edgecolor=SURF, lw=2)
            a.text(v.mean(), i, f"  {v.mean():.1f}" if mul == 100 or key == "urgent_latency" else f"  {v.mean():.2f}", va="center", fontsize=9, color=INK2)
        a.set_yticks(range(len(ORDER))); a.set_yticklabels(ORDER if a is ax[0] else [""] * len(ORDER)); a.invert_yaxis()
        a.set_title(lab, loc="left", fontsize=11); a.grid(axis="y", visible=False)
        if key == "urgent_latency":
            a.set_xscale("log"); a.set_xlim(10, 6000); a.set_xticks([10, 30, 100, 300, 1000, 3000]); a.set_xticklabels(["10", "30", "100", "300", "1000", "3000"]); a.minorticks_off(); a.set_title(lab + "  (log scale)", loc="left", fontsize=11)
        else:
            a.set_xlim(0, a.get_xlim()[1] * 1.18)
    fig.suptitle("Rush hour (held-out test days)", x=0.01, ha="left", fontweight="bold")
    save(fig, "rush_metrics")

    fig, a = plt.subplots(figsize=(8, 4))
    for i, mth in enumerate(ORDER):
        r = rush[rush.method == mth][["edge_share", "fog_share", "cloud_share"]].mean() * 100
        left = 0
        for k, c, nm in zip(r.index, ["#2a78d6", "#1baf7a", "#eda100"], ["Edge", "Fog", "Cloud"]):
            a.barh(i, r[k], left=left, color=c, height=0.7, edgecolor=SURF, lw=2, label=nm if i == 0 else None)
            if r[k] > 8: a.text(left + r[k] / 2, i, f"{r[k]:.0f}%", ha="center", va="center", fontsize=8.5, color="white")
            left += r[k]
    a.set_yticks(range(len(ORDER))); a.set_yticklabels(ORDER); a.invert_yaxis(); a.set_xlim(0, 100)
    a.set_xlabel("Share of tasks placed (%)"); a.set_title("Where each method sends tasks - rush hour", loc="left")
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.4, -0.38)); a.grid(axis="y", visible=False)
    save(fig, "placement_mix")


def table(df):
    agg = df.groupby(["method", "seed", "scenario"]).mean(numeric_only=True).reset_index()
    t = agg.groupby(["scenario", "method"])[["met", "urgent_latency", "latency", "p95_latency", "energy", "overload", "goodput"]].agg(["mean", "std"])
    t.to_csv("results/summary_by_scenario.csv")
    allscn = agg.groupby(["method", "seed"]).mean(numeric_only=True).groupby("method")[["met", "urgent_met", "urgent_latency", "latency", "energy", "overload", "goodput"]].mean().loc[ORDER]
    allscn.to_csv("results/summary_overall.csv")
    print(allscn.round(3))
    return allscn


def fig_reward_fix():
    tri = json.load(open("results/by_task_type_rush.json"))
    if "LLM-PPO · tuned reward" not in tri: return
    names = ["accident_alert", "signal_control", "video_analytics", "daily_report"]
    labels = ["Accident alert\n50 ms", "Signal control\n100 ms", "Video analytics\n500 ms", "Daily report\n5 s"]
    fig, a = plt.subplots(figsize=(10, 4.2)); w = 0.36
    for k, (m, col, lab) in enumerate([("LLM-PPO (ours)", "#eb6834", "Original reward"), ("LLM-PPO · tuned reward", "#2a78d6", "Tuned reward")]):
        v = [tri[m][n]["met"] * 100 for n in names]
        a.bar([x + (k - .5) * w for x in range(4)], v, width=w, color=col, edgecolor=SURF, lw=2, label=lab)
        for x, y in enumerate(v): a.text(x + (k - .5) * w, y + 1.2, f"{y:.0f}", ha="center", fontsize=9.5, color=INK2)
    a.set_xticks(range(4)); a.set_xticklabels(labels); a.set_ylim(0, 110); a.set_ylabel("On time in rush hour (%)")
    a.set_title("LLM-PPO by task type, before and after the reward fix", loc="left", pad=28); a.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2); a.grid(axis="x", visible=False)
    save(fig, "reward_fix")


def fig_sparse():
    tags = {"PPO · sparse reward": sorted(glob.glob("results/runs2/sparse_ppo_s*.json")), "LLM-PPO · sparse reward": sorted(glob.glob("results/runs2/sparse_llm_s?.json")),
            "LLM-PPO · sparse reward · strong teacher": sorted(glob.glob("results/runs2/sparse_llmk10_s*.json"))}
    if not all(tags.values()): tags = {k: v for k, v in tags.items() if v}
    if len(tags) < 2: return {}
    fig, a = plt.subplots(figsize=(10, 4.2)); res = {}
    for lab, col in [("PPO · sparse reward", "#2a78d6"), ("LLM-PPO · sparse reward", "#eb6834"), ("LLM-PPO · sparse reward · strong teacher", "#1baf7a")]:
        if lab not in tags: continue
        m, sd, all_ = curves(tags[lab], "met"); x = np.arange(1, len(m) + 1)
        a.plot(x, m, color=col, lw=2, label=lab.replace(" · sparse reward", "").replace(" · strong teacher", " (10× stronger teacher)")); a.fill_between(x, m - sd, m + sd, color=col, alpha=.15, lw=0)
        res[lab] = {"conv": [convergence_episode(v) for v in all_], "early": float(np.mean([v[:60].mean() for v in all_])),
                    "final": float(np.mean([v[-30:].mean() for v in all_])), "curve": [round(float(v), 4) for v in m[::5]]}
    a.set_ylim(0.5, 1.0); a.set_xlabel("Training episode"); a.set_ylabel("Deadline-met rate")
    a.set_title("Sparse reward (feedback every 50 tasks): does the LLM teacher help now?", loc="left"); a.legend(loc="lower right")
    save(fig, "sparse_test"); return res


if __name__ == "__main__":
    fig_traffic()
    if glob.glob("results/runs/ppo_z5_s*.json"):
        conv = fig_learning(); json.dump(conv, open("results/convergence.json", "w")); print("convergence", conv)
    if os.path.exists("results/main_eval.csv"):
        df = pd.read_csv("results/main_eval.csv"); fig_main(df); table(df)


def fig_ablation():
    cs = json.load(open("results/cache_study.json"))
    ab = json.load(open("results/ablation_phi_scale.json"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    bs = sorted(cs["buckets"], key=int)
    hr = [cs["buckets"][b]["hit_rate"] * 100 for b in bs]
    cols = ["#eb6834" if b == "10" else "#2a78d6" for b in bs]
    ax[0].bar(range(len(bs)), hr, color=cols, width=0.7, edgecolor=SURF, lw=2)
    for i, v in enumerate(hr):
        ax[0].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=10, color=INK2)
    ax[0].set_xticks(range(len(bs))); ax[0].set_xticklabels(bs); ax[0].set_ylim(0, 105)
    ax[0].set_xlabel("Buckets per state dimension (orange = Semester IV design)"); ax[0].set_ylabel("Cache hit rate (%)")
    ax[0].set_title("LLM cache: fewer buckets, fewer LLM calls", loc="left"); ax[0].grid(axis="x", visible=False)
    names = list(ab)
    for i, n in enumerate(names):
        c = ab[n]["conv"]
        col = "#2a78d6" if n.startswith("PPO") else "#eb6834"
        ax[1].scatter(c, [i] * len(c), s=60, color=col, edgecolor=SURF, lw=1.5, zorder=3)
        ax[1].plot([np.mean(c)] * 2, [i - 0.28, i + 0.28], color=INK, lw=2.5, zorder=4)
        ax[1].text(165, i, f"{np.mean(c):.0f} ± {np.std(c):.0f}", va="center", fontsize=10, color=INK2)
    ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names); ax[1].invert_yaxis(); ax[1].set_xlim(40, 185)
    ax[1].set_xlabel("Episodes to reach 95% of final deadline-met rate\n(dots = seeds, bar = mean)")
    ax[1].set_title("Does LLM shaping speed up learning?", loc="left"); ax[1].grid(axis="y", visible=False)
    save(fig, "ablation")


if __name__ == "__main__" and os.path.exists("results/cache_study.json"):
    fig_ablation()
if __name__ == "__main__":
    fig_reward_fix(); sp = fig_sparse()
    if sp: json.dump(sp, open("results/sparse_summary.json", "w")); print("sparse", {k: (v["conv"], round(v["early"], 3), round(v["final"], 3)) for k, v in sp.items()})
