"""State evaluators that score a city state in [-1, +1] (the potential Phi(s)).

* OllamaEvaluator   - the real LLM teacher (Llama 3 via Ollama, runs locally).
* SurrogateEvaluator - a deterministic stand-in that applies the same rubric the
  evaluative prompt asks the LLM to apply. Used when Ollama is not available
  and for controlled experiments (optional Gaussian noise models LLM
  inconsistency, sigma = std-dev of repeated LLM scores).
"""
import re
import time
import numpy as np

PROMPTS = {
    "descriptive": (
        "You are monitoring a smart-city edge computing network.\n{state}\n\n"
        "Describe the quality of this city computing state. End with a number between -1.0 and 1.0."),
    "prescriptive": (
        "You are a task scheduler for a smart-city edge computing network.\n{state}\n\n"
        "Which server should receive the next task? Then give a number between -1.0 and 1.0 "
        "for how good the current situation is."),
    "evaluative": (
        "You are an expert evaluator of smart-city edge/fog/cloud computing networks.\n"
        "Current state:\n{state}\n\n"
        "Rate this situation from -1.0 (critical: servers overloaded, long queues, deadlines will be missed) "
        "to +1.0 (healthy: spare capacity everywhere, short queues). Penalise servers above 85% CPU, "
        "long queues, and high load in zones whose traffic is rising. Reward balanced load and headroom.\n"
        "Answer with the score on the first line (just the number), then one sentence explaining why."),
}

_NUM = re.compile(r"[-+]?\d*\.?\d+")


_SCORE = re.compile(r"(?<![\d.])[-+]?(?:0?\.\d+|1\.0+|0|1)(?![\d.])")


def parse_score(text):
    """First value in [-1, 1] the model wrote (prefers the first line). Ignores list
    numbering like '2.' and numbers outside the range such as CPU percentages."""
    for line in text.strip().splitlines():
        line = re.sub(r"^\s*\d+[.)]\s+", "", line)        # drop "1. " list markers
        for m in _SCORE.finditer(line):
            v = float(m.group())
            if -1.0 <= v <= 1.0:
                return v
    return None


class SurrogateEvaluator:
    name = "surrogate"

    def __init__(self, n_zones, n_fog, noise_std=0.0, seed=0):
        self.Z, self.F = n_zones, n_fog
        self.noise = noise_std
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def score(self, c, text=None):
        self.calls += 1
        Z, F = self.Z, self.F
        load = c["load"][:Z + F]
        wait = np.minimum(c["wait_ms"][:Z + F] / 100.0, 1.0)
        hot = np.clip((load - 0.85) / 0.15, 0, 1)                      # >85% CPU
        rising = np.clip(c["trend"] / 0.08, 0, 1) * np.clip((c["load"][:Z] - 0.6) / 0.3, 0, 1)
        risk = (0.30 * load.mean() + 0.30 * hot.mean() + 0.20 * wait.mean()
                + 0.10 * min(1.0, 2 * load[:Z].std()) + 0.10 * rising.mean())
        s = 1.0 - 2.0 * min(risk / 0.7, 1.0)
        if self.noise > 0:
            s += self.rng.normal(0, self.noise)
        return float(np.clip(s, -1, 1))


class OllamaEvaluator:
    """Calls a local Ollama server (https://ollama.com). Start it with
    `ollama serve` and pull a model, e.g. `ollama pull llama3.2:3b`."""
    name = "ollama"

    def __init__(self, model="llama3.2:3b", prompt="evaluative", temperature=0.0,
                 host="http://localhost:11434", fallback=None, timeout=60):
        import requests  # noqa: F401
        self.model, self.prompt, self.temp = model, PROMPTS[prompt], temperature
        self.host, self.timeout = host, timeout
        self.fallback = fallback
        self.calls = 0; self.failures = 0; self.total_s = 0.0
        self.last_reply = ""

    def ask(self, text):
        import requests
        t0 = time.time()
        r = requests.post(f"{self.host}/api/generate", timeout=self.timeout, json={
            "model": self.model, "prompt": self.prompt.format(state=text), "stream": False,
            "options": {"temperature": self.temp, "num_predict": 60}})
        r.raise_for_status()
        self.total_s += time.time() - t0
        self.last_reply = r.json()["response"]
        return self.last_reply

    def score(self, c, text):
        self.calls += 1
        try:
            s = parse_score(self.ask(text))
        except Exception:
            s = None
        if s is None:
            self.failures += 1
            return self.fallback.score(c, text) if self.fallback else 0.0
        return s
