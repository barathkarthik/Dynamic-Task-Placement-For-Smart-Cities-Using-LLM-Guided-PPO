"""Latency per task type in rush hour (explains why RL's *mean* latency is higher:
it deliberately lets 5-second reports wait so urgent tasks stay fast)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO
from smartcity.env import SmartCityEnv, TASK_TYPES
from smartcity.agents import baseline_policy, agent_policy, load_agent

pols = {"Static rules": baseline_policy("Static rules"),
        "Greedy earliest-finish": baseline_policy("Greedy earliest-finish"),
        "PPO (hand-crafted)": agent_policy(PPO.load("results/runs/ppo_z5_s0.zip", device="cpu")),
        "LLM-PPO (ours)": agent_policy(PPO.load("results/runs/llm_ppo_z5_s0.zip", device="cpu"))}
if os.path.exists("results/runs2/llmv2_s0.zip"):
    pols["LLM-PPO · tuned reward"] = agent_policy(load_agent("results/runs2/llmv2_s0.zip")[0])
if os.path.exists("results/runs2/dqn_s0.zip"):
    pols["DQN"] = agent_policy(load_agent("results/runs2/dqn_s0.zip")[0])
out = {}
for name, pol in pols.items():
    env = SmartCityEnv(split="test", scenario="rush")
    lat = {t: [] for t in range(4)}; met = {t: [] for t in range(4)}
    for ep in range(10):
        obs, _ = env.reset(seed=10_000 + ep); done = False
        while not done:
            a = pol(env, obs); obs, r, done, _, m = env.step(a)
            lat[m["type"]].append(m["latency"]); met[m["type"]].append(m["met"])
    out[name] = {TASK_TYPES[t][0]: {"mean_ms": float(np.mean(lat[t])), "median_ms": float(np.median(lat[t])),
                 "met": float(np.mean(met[t])), "deadline_ms": TASK_TYPES[t][4]} for t in range(4)}
    print(name, {k: (round(v["mean_ms"]), round(v["met"] * 100, 1)) for k, v in out[name].items()})
json.dump(out, open("results/by_task_type_rush.json", "w"), indent=1)
