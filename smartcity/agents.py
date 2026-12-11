"""Training + evaluation helpers for PPO and LLM-PPO."""
import json
import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from .env import SmartCityEnv
from .shaping import LLMCache, LLMRewardWrapper, EpisodeLogger, SparseReward
from .evaluators import SurrogateEvaluator, OllamaEvaluator
from .baselines import BASELINES

torch.set_num_threads(1)

PPO_KW = dict(n_steps=2048, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=0.95,
              gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
              policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
DQN_KW = dict(learning_rate=1e-4, buffer_size=100_000, learning_starts=5_000, batch_size=128, gamma=0.95,
              train_freq=4, target_update_interval=2_000, exploration_fraction=0.15, exploration_final_eps=0.02,
              policy_kwargs=dict(net_arch=[64, 64]))


def make_evaluator(kind, Z, F, noise=0.0, seed=0, model="llama3.2:3b", prompt="evaluative"):
    sur = SurrogateEvaluator(Z, F, noise_std=noise, seed=seed)
    if kind == "surrogate":
        return sur
    return OllamaEvaluator(model=model, prompt=prompt, fallback=sur)


def train(method="llm_ppo", seed=0, timesteps=200_000, n_zones=5, alpha=0.7, noise=0.0,
          buckets=10, evaluator="surrogate", model="llama3.2:3b", out_dir="results/runs", tag=None,
          phi_scale=1.0, reward_mode="v1", sparse_k=0, gamma=None):
    """method: 'ppo' (hand-crafted reward), 'llm_ppo' (LLM-shaped reward) or 'dqn' (DQN baseline).
    reward_mode 'v2' = tuned lateness penalty; sparse_k > 0 = reward only every k tasks."""
    tag = tag or f"{method}_z{n_zones}_s{seed}"
    os.makedirs(out_dir, exist_ok=True)
    env = SmartCityEnv(n_zones=n_zones, split="train", seed=seed, reward_mode=reward_mode)
    log = EpisodeLogger(env)
    cache = None
    wrapped = SparseReward(log, sparse_k) if sparse_k else log
    kw = dict(PPO_KW)
    if gamma is not None:
        kw["gamma"] = gamma
    if method == "llm_ppo":
        ev = make_evaluator(evaluator, env.Z, env.F, noise, seed, model)
        cache = LLMCache(ev, buckets)
        wrapped = LLMRewardWrapper(wrapped, cache, alpha=alpha, gamma=kw["gamma"], phi_scale=phi_scale)
    vec = DummyVecEnv([lambda: wrapped])
    if method == "dqn":
        agent = DQN("MlpPolicy", vec, seed=seed, verbose=0, device="cpu", **DQN_KW)
    else:
        agent = PPO("MlpPolicy", vec, seed=seed, verbose=0, device="cpu", **kw)
    t0 = time.time()
    agent.learn(total_timesteps=timesteps)
    meta = {"tag": tag, "method": method, "seed": seed, "timesteps": timesteps, "n_zones": n_zones,
            "alpha": alpha, "phi_scale": phi_scale, "reward_mode": reward_mode, "sparse_k": sparse_k, "gamma": kw["gamma"], "noise": noise, "buckets": buckets, "evaluator": evaluator,
            "train_s": time.time() - t0, "episodes": log.episodes}
    if cache is not None:
        meta.update(cache_hits=cache.hits, cache_misses=cache.misses, cache_hit_rate=cache.hit_rate,
                    cache_size=len(cache.table), llm_calls=cache.ev.calls)
        if evaluator == "ollama":
            meta.update(ollama_failures=cache.ev.failures, ollama_total_s=cache.ev.total_s)
    agent.save(os.path.join(out_dir, tag))
    with open(os.path.join(out_dir, tag + ".json"), "w") as f:
        json.dump(meta, f)
    return agent, meta


def _summ(lat, met, en, ov, kinds, urg, urgm, sim_s):
    return {"latency": np.mean(lat), "p95_latency": np.percentile(lat, 95), "urgent_latency": np.mean(urg),
            "urgent_met": np.mean(urgm), "met": np.mean(met), "energy": np.mean(en), "overload": np.mean(ov),
            "goodput": np.sum(met) / sim_s, "edge_share": np.mean([k == "edge" for k in kinds]),
            "fog_share": np.mean([k == "fog" for k in kinds]), "cloud_share": np.mean([k == "cloud" for k in kinds])}


def run_agent_batched(agent, scenario, episodes=20, n_zones=5, base_seed=10_000):
    """Same as run_policy for a neural agent, but steps all episodes together so the
    network is called once per step for the whole batch (much faster)."""
    envs = [SmartCityEnv(n_zones=n_zones, split="test", scenario=scenario) for _ in range(episodes)]
    obs = np.stack([e.reset(seed=base_seed + k)[0] for k, e in enumerate(envs)])
    logs = [dict(lat=[], met=[], en=[], ov=[], kinds=[], urg=[], urgm=[]) for _ in envs]
    done = [False] * episodes; last = [None] * episodes
    while not all(done):
        acts, _ = agent.predict(obs, deterministic=True)
        for k, e in enumerate(envs):
            if done[k]: continue
            o, r, d, _, m = e.step(int(acts[k])); obs[k] = o; g = logs[k]
            g["lat"].append(m["latency"]); g["met"].append(m["met"]); g["en"].append(m["energy"]); g["ov"].append(m["overload"]); g["kinds"].append(m["kind"])
            if m["type"] <= 1: g["urg"].append(m["latency"]); g["urgm"].append(m["met"])
            if d: done[k] = True; last[k] = m["t_ms"] / 1000
    return [_summ(g["lat"], g["met"], g["en"], g["ov"], g["kinds"], g["urg"], g["urgm"], last[k]) for k, g in enumerate(logs)], []


def run_policy(policy, scenario, episodes=20, n_zones=5, record=False, base_seed=10_000):
    if hasattr(policy, "agent") and not record:
        return run_agent_batched(policy.agent, scenario, episodes, n_zones, base_seed)
    """Evaluate on held-out test days. Same seeds -> same traffic windows and
    task streams for every method (fair comparison)."""
    env = SmartCityEnv(n_zones=n_zones, split="test", scenario=scenario)
    rows, trace = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        lat, met, en, ov, kinds, urg, urgm = [], [], [], [], [], [], []
        while not done:
            a = policy(env, obs)
            if record and ep == 0:
                c = env.city_state()
                trace.append({"load": c["load"].round(3).tolist(), "traffic": c["traffic"].round(3).tolist(),
                              "origin": env.task["origin"], "type": env.task["type"], "action": int(a)})
            obs, r, done, _, m = env.step(a)
            if record and ep == 0:
                trace[-1].update(latency=round(m["latency"], 1), met=bool(m["met"]), energy=round(m["energy"], 3))
            lat.append(m["latency"]); met.append(m["met"]); en.append(m["energy"])
            ov.append(m["overload"]); kinds.append(m["kind"])
            if m["type"] <= 1:
                urg.append(m["latency"]); urgm.append(m["met"])
        sim_s = m["t_ms"] / 1000
        rows.append({"latency": np.mean(lat), "p95_latency": np.percentile(lat, 95), "urgent_latency": np.mean(urg),
                     "urgent_met": np.mean(urgm), "met": np.mean(met),
                     "energy": np.mean(en), "overload": np.mean(ov), "goodput": np.sum(met) / sim_s,
                     "edge_share": np.mean([k == "edge" for k in kinds]),
                     "fog_share": np.mean([k == "fog" for k in kinds]),
                     "cloud_share": np.mean([k == "cloud" for k in kinds])})
    return rows, trace


def baseline_policy(name):
    f = BASELINES[name]()
    return lambda env, obs: f(env)


def agent_policy(agent):
    f = lambda env, obs: int(agent.predict(obs, deterministic=True)[0])
    f.agent = agent
    return f


def load_agent(path):
    meta = json.load(open(path[:-4] + ".json"))
    cls = DQN if meta.get("method") == "dqn" else PPO
    return cls.load(path, device="cpu"), meta
