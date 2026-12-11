"""Evaluate one policy (baseline name or model .zip) on held-out days -> results/eval_parts/*.csv"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smartcity.agents import run_policy, baseline_policy, agent_policy
from smartcity.traffic import TrafficSource

p = argparse.ArgumentParser()
p.add_argument("target"); p.add_argument("--episodes", type=int, default=20)
p.add_argument("--zones", type=int, default=5); p.add_argument("--out", default="results/eval_parts")
p.add_argument("--label", default=None)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
if a.target.endswith(".zip"):
    from smartcity.agents import load_agent
    ag, meta = load_agent(a.target)
    base = {"ppo": "PPO (hand-crafted)", "llm_ppo": "LLM-PPO (ours)", "dqn": "DQN"}[meta["method"]]
    if meta.get("reward_mode") == "v2": base = base.replace(" (hand-crafted)", "").replace(" (ours)", "") + " · tuned reward"
    if meta.get("sparse_k"): base = base.replace(" (hand-crafted)", "").replace(" (ours)", "") + " · sparse reward"
    if meta.get("phi_scale", 1) > 1: base += " · strong teacher"
    label = a.label or base
    seed, pol = meta["seed"], agent_policy(ag)
    name = os.path.basename(a.target)[:-4]
else:
    label, seed, pol, name = a.target, 0, baseline_policy(a.target), a.target.replace(" ", "_")
rows = []
for scn in TrafficSource.SCENARIOS:
    r, _ = run_policy(pol, scn, a.episodes, a.zones)
    rows += [dict(method=label, seed=seed, scenario=scn, episode=i, **x) for i, x in enumerate(r)]
pd.DataFrame(rows).to_csv(f"{a.out}/{name}.csv", index=False)
print("done", name, flush=True)
