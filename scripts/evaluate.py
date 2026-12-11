"""Evaluate baselines and trained agents on held-out test days (last 20% of
METR-LA), for each of the 4 scenarios. Writes results/<name>_eval.csv."""
import argparse, glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO
from smartcity.agents import run_policy, baseline_policy, agent_policy
from smartcity.baselines import BASELINES
from smartcity.traffic import TrafficSource

p = argparse.ArgumentParser()
p.add_argument("--runs", default="results/runs/*_z5_s*.zip")
p.add_argument("--zones", type=int, default=5)
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--name", default="main")
p.add_argument("--no-baselines", action="store_true")
a = p.parse_args()

rows = []
def add(method, seed, pol):
    for scn in TrafficSource.SCENARIOS:
        r, _ = run_policy(pol, scn, a.episodes, a.zones)
        for i, x in enumerate(r):
            rows.append(dict(method=method, seed=seed, scenario=scn, episode=i, **x))
    print("evaluated", method, seed, flush=True)

if not a.no_baselines:
    for b in BASELINES:
        add(b, 0, baseline_policy(b))
for z in sorted(glob.glob(a.runs)):
    meta = json.load(open(z[:-4] + ".json"))
    label = {"ppo": "PPO (hand-crafted)", "llm_ppo": "LLM-PPO (ours)"}[meta["method"]]
    add(label, meta["seed"], agent_policy(PPO.load(z, device="cpu")))
df = pd.DataFrame(rows)
df.to_csv(f"results/{a.name}_eval.csv", index=False)
print(df.groupby(["scenario", "method"])[["latency", "met", "energy", "overload", "goodput"]].mean().round(3))
