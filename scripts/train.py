"""Train one agent.
Examples:
  python scripts/train.py --method ppo --seed 0
  python scripts/train.py --method llm_ppo --seed 0                       # surrogate evaluator
  python scripts/train.py --method llm_ppo --evaluator ollama --model llama3.2:3b --timesteps 50000
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smartcity.agents import train

p = argparse.ArgumentParser()
p.add_argument("--method", default="llm_ppo", choices=["ppo", "llm_ppo", "dqn"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--timesteps", type=int, default=200_000)
p.add_argument("--zones", type=int, default=5)
p.add_argument("--alpha", type=float, default=0.7)
p.add_argument("--phi-scale", type=float, default=1.0)
p.add_argument("--reward", default="v1", choices=["v1", "v2"])
p.add_argument("--sparse", type=int, default=0)
p.add_argument("--gamma", type=float, default=None)
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--buckets", type=int, default=10)
p.add_argument("--evaluator", default="surrogate", choices=["surrogate", "ollama"])
p.add_argument("--model", default="llama3.2:3b")
p.add_argument("--out", default="results/runs")
p.add_argument("--tag", default=None)
a = p.parse_args()
_, m = train(a.method, a.seed, a.timesteps, a.zones, a.alpha, a.noise, a.buckets, a.evaluator,
             a.model, a.out, a.tag, a.phi_scale, a.reward, a.sparse, a.gamma)
print(m["tag"], "done in %.0fs" % m["train_s"], "| last-10-episode deadline-met: %.3f" %
      (sum(e["met"] for e in m["episodes"][-10:]) / max(1, len(m["episodes"][-10:]))), "| cache hit rate: %s" % m.get("cache_hit_rate"))
