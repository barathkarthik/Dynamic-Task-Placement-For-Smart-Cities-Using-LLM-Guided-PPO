"""How many LLM calls does the cache save? Replays a trained agent's training-like
experience and counts cache hits for different bucket counts.
-> results/cache_study.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO
from smartcity.env import SmartCityEnv
from smartcity.shaping import LLMCache

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 120_000
agent = PPO.load("results/runs/llm_ppo_z5_s0.zip", device="cpu")
env = SmartCityEnv(split="train", seed=123)
B = [3, 4, 5, 6, 8, 10]
caches = {b: LLMCache(None, b) for b in B}
seen = {b: set() for b in B}
hits = {b: 0 for b in B}
curve = {b: [] for b in B}
obs, _ = env.reset()
for t in range(1, steps + 1):
    c = env.city_state()
    for b in B:
        k = caches[b].key(c, env.Z, env.F)
        if k in seen[b]: hits[b] += 1
        else: seen[b].add(k)
        if t % 5000 == 0: curve[b].append(hits[b] / t)
    a, _ = agent.predict(obs, deterministic=False)
    obs, r, done, _, _ = env.step(a)
    if done: obs, _ = env.reset()
out = {"steps": steps, "buckets": {b: {"hit_rate": hits[b] / steps, "llm_calls": steps - hits[b],
       "curve": curve[b]} for b in B}}
json.dump(out, open("results/cache_study.json", "w"), indent=1)
for b in B:
    print(f"buckets={b:2d}  hit rate {hits[b]/steps*100:5.1f}%  LLM calls {steps-hits[b]:7d} / {steps}")
