"""Collect headline results into results/console_results.json (used by the console's Results tab)
and print the numbers quoted in the deck. Reads results/main_eval.csv (all methods, held-out hours)."""
import json, glob, os
import numpy as np, pandas as pd
from scipy import stats

d = pd.read_csv("results/main_eval.csv")
a = d.groupby(["method", "seed", "scenario"]).mean(numeric_only=True).reset_index()
MAIN = ["Static rules", "Round-robin", "Greedy min-load", "Greedy earliest-finish", "DQN", "PPO (hand-crafted)", "LLM-PPO (ours)"]
TUNED = ["PPO (hand-crafted)", "PPO · tuned reward", "LLM-PPO (ours)", "LLM-PPO · tuned reward"]
MAIN = [m for m in MAIN if m in set(a.method)]
TUNED = [m for m in TUNED if m in set(a.method)]
overall = a.groupby(["method", "seed"]).mean(numeric_only=True).groupby("method").mean()
rush = a[a.scenario == "rush"].groupby("method").mean(numeric_only=True)
by_scn = a.groupby(["scenario", "method"]).met.mean().unstack(0)
n_hours = int(d.groupby(["method", "seed", "scenario"]).size().max())


def row(df, m, cols):
    return {c: float(df.loc[m, c]) for c in cols}


def paired(m1, m2, scn, col="met"):
    x = d[(d.method == m1) & (d.scenario == scn)].groupby("episode")[col].mean()
    y = d[(d.method == m2) & (d.scenario == scn)].groupby("episode")[col].mean()
    diff = (x - y).dropna().values
    lo, hi = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(diff)),
            "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum())}


conv = json.load(open("results/convergence.json"))
cache = json.load(open("results/cache_study.json"))
tri = json.load(open("results/by_task_type_rush.json"))
z20 = pd.read_csv("results/z20_eval.csv")
sparse = json.load(open("results/sparse_summary.json")) if os.path.exists("results/sparse_summary.json") else {}
OV = ["met", "urgent_met", "urgent_latency", "latency", "energy", "overload"]
RU = ["met", "urgent_met", "urgent_latency", "energy", "overload", "edge_share", "fog_share", "cloud_share"]
out = {
    "n_hours": n_hours,
    "methods": MAIN,
    "overall": {m: row(overall, m, OV) for m in MAIN + TUNED},
    "rush": {m: {**row(rush, m, RU), "edge": float(rush.loc[m, "edge_share"]), "fog": float(rush.loc[m, "fog_share"]), "cloud": float(rush.loc[m, "cloud_share"])} for m in MAIN + TUNED},
    "by_scenario": {m: {s: float(by_scn.loc[m, s]) for s in ["normal", "rush", "stadium", "night"]} for m in MAIN + TUNED},
    "tuned": TUNED,
    "convergence": conv,
    "convergence_p": float(stats.ttest_ind(conv["PPO (hand-crafted)"], conv["LLM-PPO (ours)"], equal_var=False).pvalue),
    "cache": {b: v["hit_rate"] for b, v in cache["buckets"].items()},
    "triage": tri,
    "sparse": sparse,
    "z20": {m: {"met": float(z20[z20.method == m].met.mean()), "rush": float(z20[(z20.method == m) & (z20.scenario == "rush")].met.mean()),
                "energy": float(z20[z20.method == m].energy.mean())} for m in ["Static rules", "Greedy earliest-finish", "PPO (hand-crafted)", "LLM-PPO (ours)"]},
}
if len(sparse) >= 2:
    ks = list(sparse)
    out["sparse_p"] = float(stats.ttest_ind(sparse[ks[0]]["conv"], sparse[ks[1]]["conv"], equal_var=False).pvalue)
    if os.path.exists("results/sparse_eval.csv"):
        se = pd.read_csv("results/sparse_eval.csv").groupby(["method", "seed", "scenario"]).mean(numeric_only=True).reset_index()
        for k in ks:
            sub = se[se.method == k]
            if len(sub):
                sparse[k]["test_all"] = float(sub.groupby("seed").met.mean().mean())
                sparse[k]["test_rush"] = float(sub[sub.scenario == "rush"].met.mean())
                sparse[k]["test_energy"] = float(sub.groupby("seed").energy.mean().mean())
    out["sparse"] = sparse
    c = {k: np.mean(v["conv"]) for k, v in sparse.items()}
    out["sparse_note"] = ("With feedback only every 50 tasks, every agent needs roughly twice as many episodes to learn "
        f"(about {min(c.values()):.0f} to {max(c.values()):.0f} instead of about 80 to 90). The LLM teacher still does not make them learn "
        "faster, even at 10 times the strength. So the dense-reward explanation does not hold: the stand-in evaluator seems to "
        "carry little the agent cannot learn from its own reward. Whether a real LLM would do better is the open question "
        "for next semester.")
    if os.path.exists("results/sparse_eval.csv"):
        se2 = pd.read_csv("results/sparse_eval.csv"); rr = se2[se2.scenario == "rush"].groupby(["method", "seed"]).met.mean()
        a_, b_ = rr["LLM-PPO · sparse reward"].values, rr["PPO · sparse reward"].values
        pv = float(stats.ttest_ind(a_, b_, equal_var=False).pvalue)
        out["sparse_note"] += (f" On the {n_hours} test hours the LLM-PPO runs did a little better in rush hour ({a_.mean()*100:.1f}% vs {b_.mean()*100:.1f}%), "
            f"but most of that comes from one weak PPO run; with three runs each it is a hint, not a result (p = {pv:.2f}).")
ours = "LLM-PPO (ours)"
comps = ["Greedy earliest-finish", "PPO (hand-crafted)", "DQN", "Static rules"]
out["paired_rush"] = {f"{col} · {b}": paired(ours, b, "rush", col) for col in ["met", "urgent_met", "energy", "overload"] for b in comps if b in MAIN}
if "LLM-PPO · tuned reward" in TUNED:
    for col in ["met", "urgent_met", "energy", "overload"]:
        for b in ["Greedy earliest-finish", "DQN", ours]:
            out["paired_rush"][f"{col} · tuned vs {b}"] = paired("LLM-PPO · tuned reward", b, "rush", col)
# learned vs learned: the randomness that matters is the training run, so test across the 5 runs (Welch)
def seedtest(m1, m2, scn=None, col="met"):
    sub = d if scn is None else d[d.scenario == scn]
    x = sub[sub.method == m1].groupby("seed")[col].mean().values
    y = sub[sub.method == m2].groupby("seed")[col].mean().values
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    dfw = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = x.mean() - y.mean(); h = stats.t.ppf(0.975, dfw) * np.sqrt(vx + vy)
    return {"mean": float(diff), "lo": float(diff - h), "hi": float(diff + h), "p": float(stats.ttest_ind(x, y, equal_var=False).pvalue), "n": int(len(x))}
L = [("LLM-PPO (ours)", "DQN"), ("LLM-PPO (ours)", "PPO (hand-crafted)"), ("LLM-PPO · tuned reward", "DQN"),
     ("LLM-PPO · tuned reward", "LLM-PPO (ours)"), ("PPO · tuned reward", "PPO (hand-crafted)"), ("LLM-PPO · tuned reward", "PPO · tuned reward")]
out["seed_tests"] = {}
for a1, b1 in L:
    if a1 in set(d.method) and b1 in set(d.method):
        for col, scn in [("met", "rush"), ("urgent_met", "rush"), ("energy", None), ("met", None)]:
            out["seed_tests"][f"{col} · {scn or 'all'} · {a1} vs {b1}"] = seedtest(a1, b1, scn, col)
json.dump(out, open("results/console_results.json", "w"), separators=(",", ":"))
for k, v in out["seed_tests"].items():
    print(f"SEED {k:70s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p={v['p']:.3f}")

pd.set_option("display.width", 250)
print("hours per scenario:", n_hours)
print((overall.loc[MAIN + TUNED, OV] * [100, 100, 1, 1, 1, 100]).round(2))
print((rush.loc[MAIN + TUNED, ["met", "urgent_met", "urgent_latency", "energy", "overload"]] * [100, 100, 1, 1, 100]).round(2))
print((by_scn.loc[MAIN + TUNED] * 100).round(1))
for k, v in out["paired_rush"].items():
    print(f"{k:55s} {v['mean']:+.4f}  [{v['lo']:+.4f}, {v['hi']:+.4f}]  wins {v['wins']}/{v['n']}")
