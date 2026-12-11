"""Real-LLM experiments - run this on a laptop with Ollama installed.

  1. Install Ollama (https://ollama.com/download), then:  ollama pull llama3.2:3b
  2. python scripts/llm_check.py                 (~15-20 min on a laptop CPU)

What it measures (all with the REAL LLM):
  * Prompt ablation: score consistency (std-dev over repeated queries at
    temperature 0.7) for the descriptive / prescriptive / evaluative prompts.
  * Parse-failure rate (LLM reply contained no usable number).
  * Mean latency per LLM call  -> projected training time with / without cache.
  * Agreement between the LLM's evaluative scores and the surrogate evaluator
    used for the large experiment grid (Pearson correlation).
Results -> results/llm_check.json and a printed table you can put on a slide.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smartcity.env import SmartCityEnv
from smartcity.text import state_to_text
from smartcity.evaluators import OllamaEvaluator, SurrogateEvaluator, PROMPTS, parse_score
from smartcity.baselines import static_rules, greedy_earliest_finish

p = argparse.ArgumentParser()
p.add_argument("--model", default="llama3.2:3b")
p.add_argument("--states", type=int, default=20)
p.add_argument("--repeats", type=int, default=5)
p.add_argument("--host", default="http://localhost:11434")
p.add_argument("--quick", action="store_true", help="8 states x 3 repeats (about 6 minutes)")
a = p.parse_args()
if a.quick:
    a.states, a.repeats = 8, 3

import requests
try:
    tags = requests.get(a.host + "/api/tags", timeout=5).json()
    print("Ollama is running. Models:", [m["name"] for m in tags.get("models", [])])
except Exception as e:
    sys.exit(f"Cannot reach Ollama at {a.host}. Start it with `ollama serve`. ({e})")

# ---- collect a diverse set of city states (healthy -> critical)
rng = np.random.default_rng(0)
states = []
scns = ["night", "normal", "rush", "stadium"]
for i in range(a.states):
    env = SmartCityEnv(split="test", scenario=scns[i % 4])
    env.reset(seed=500 + i)
    pol = static_rules if i % 2 else greedy_earliest_finish
    for _ in range(int(rng.integers(50, 550))):
        env.step(pol(env))
    states.append(env.city_state())

sur = SurrogateEvaluator(5, 2)
out = {"model": a.model, "states": a.states, "repeats": a.repeats, "prompts": {}}
print(f"\nExample state text sent to the LLM:\n{state_to_text(states[0], 5, 2)}\n")
for style in PROMPTS:
    ev = OllamaEvaluator(model=a.model, prompt=style, temperature=0.7, host=a.host)
    per_state_std, means, fails, n = [], [], 0, 0
    t0 = time.time()
    for k, c in enumerate(states):
        text = state_to_text(c, 5, 2)
        sc = []
        for r in range(a.repeats):
            n += 1
            try:
                s = parse_score(ev.ask(text))
            except Exception:
                s = None
            if s is None:
                fails += 1
            else:
                sc.append(s)
        if len(sc) >= 2:
            per_state_std.append(float(np.std(sc)))
        means.append(float(np.mean(sc)) if sc else np.nan)
        print(f"  [{style}] state {k+1}/{len(states)}  scores={np.round(sc, 2).tolist()}", flush=True)
        if k == 0:
            print("    sample reply:", ev.last_reply.strip().replace("\n", " ")[:200])
    m = np.array(means); sref = np.array([sur.score(c) for c in states]); ok = ~np.isnan(m)
    corr = float(np.corrcoef(m[ok], sref[ok])[0, 1]) if ok.sum() > 2 else None
    out["prompts"][style] = {"mean_std": float(np.mean(per_state_std)) if per_state_std else None,
                             "parse_fail_rate": fails / n, "sec_per_call": (time.time() - t0) / n,
                             "corr_with_surrogate": corr, "mean_scores": m.tolist(),
                             "surrogate_scores": sref.tolist()}

print("\n================ RESULTS (put these on the slide) ================")
print(f"Model: {a.model} | {a.states} states x {a.repeats} repeats, temperature 0.7")
print(f"{'prompt':<13}{'score std (σ)':>15}{'parse fail':>12}{'s/call':>9}{'corr w/ surrogate':>20}")
for k, v in out["prompts"].items():
    print(f"{k:<13}{v['mean_std'] if v['mean_std'] is not None else float('nan'):>15.3f}"
          f"{v['parse_fail_rate']*100:>11.1f}%{v['sec_per_call']:>9.2f}"
          f"{v['corr_with_surrogate'] if v['corr_with_surrogate'] is not None else float('nan'):>20.2f}")
spc = out["prompts"]["evaluative"]["sec_per_call"]
mr = {}
for f in ["results/runs/llm_ppo_z5_s0.json"]:
    if os.path.exists(f):
        mr = json.load(open(f))
if mr:
    steps = mr["cache_hits"] + mr["cache_misses"]
    out["projection"] = {"steps": steps, "no_cache_hours": steps * spc / 3600,
                         "with_cache_hours": mr["cache_misses"] * spc / 3600,
                         "cache_hit_rate": mr["cache_hit_rate"]}
    print(f"\nProjected LLM time for one {steps}-step training run: "
          f"{steps*spc/3600:.1f} h without cache, {mr['cache_misses']*spc/3600:.1f} h with cache "
          f"(hit rate {mr['cache_hit_rate']*100:.1f}%)")
ev_ = out["prompts"]["evaluative"]; de_ = out["prompts"]["descriptive"]; pr_ = out["prompts"]["prescriptive"]
f = lambda v: "n/a" if v is None else f"{v:.2f}"
cs = json.load(open("results/cache_study.json")) if os.path.exists("results/cache_study.json") else None
print("\n================ PASTE INTO THE DECK ================")
print(f"Slide 13 notes (predictions check), prompt consistency:  σ = {f(ev_['mean_std'])} (evaluative), "
      f"{f(de_['mean_std'])} descriptive, {f(pr_['mean_std'])} prescriptive  [{a.model}, {a.states}x{a.repeats}]")
print(f"Slide 13 notes verdict: {'Holds' if ev_['mean_std'] is not None and ev_['mean_std'] <= min(x for x in [de_['mean_std'], pr_['mean_std']] if x is not None) else 'Evaluative not most consistent'}")
print(f"Slide 6 notes: Real LLM check ({a.model}): evaluative prompt score spread σ = {f(ev_['mean_std'])}; "
      f"agreement with the stand-in evaluator r = {f(ev_['corr_with_surrogate'])}; {ev_['sec_per_call']:.1f} s per call; "
      f"{ev_['parse_fail_rate']*100:.0f}% unusable replies.")
if cs:
    b4 = cs["buckets"]["4"]["hit_rate"]
    print(f"Training-time estimate with the real LLM (200k steps, 4-level cache, {b4*100:.0f}% reuse): "
          f"{200_000*(1-b4)*ev_['sec_per_call']/3600:.0f} hours")
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/llm_check.json", "w"), indent=1)
print("\nSaved results/llm_check.json")
