"""LLM cache + potential-based reward shaping wrapper.

Total reward = alpha * base_reward + (1 - alpha) * F(s, s')
F(s, s')     = gamma * Phi(s') - Phi(s)          (Ng, Harada & Russell 1999)
Phi(s)       = k * LLM score of the city state (score in [-1, 1], k = phi_scale)
"""
import time
import numpy as np
import gymnasium as gym

from .text import state_to_text


class LLMCache:
    """Discretises the city state into buckets; identical bucket keys reuse the
    stored LLM score instead of calling the LLM again."""

    def __init__(self, evaluator, buckets=10):
        self.ev, self.b = evaluator, buckets
        self.table = {}
        self.hits = 0; self.misses = 0

    def key(self, c, Z, F):
        v = np.concatenate([c["load"][:Z], c["traffic"], np.minimum(c["wait_ms"][:Z] / 200, 1),
                            c["load"][Z:Z + F]])
        return tuple(np.minimum((v * self.b).astype(int), self.b - 1))

    def score(self, c, Z, F):
        k = self.key(c, Z, F)
        if k in self.table:
            self.hits += 1
            return self.table[k]
        self.misses += 1
        s = self.ev.score(c, state_to_text(c, Z, F))
        self.table[k] = s
        return s

    @property
    def hit_rate(self):
        n = self.hits + self.misses
        return self.hits / n if n else 0.0


class LLMRewardWrapper(gym.Wrapper):
    def __init__(self, env, cache, alpha=0.7, gamma=0.95, phi_scale=1.0):
        super().__init__(env)
        self.cache, self.alpha, self.gamma = cache, alpha, gamma
        self.k = phi_scale   # Phi(s) = k * LLM score (any scale keeps Ng et al.'s guarantee)
        u = env.unwrapped
        self.Z, self.F = u.Z, u.F

    def _phi(self):
        return self.k * self.cache.score(self.env.unwrapped.city_state(), self.Z, self.F)

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.phi = self._phi()
        return o, info

    def step(self, a):
        o, r, term, trunc, info = self.env.step(a)
        phi2 = 0.0 if (term or trunc) else self._phi()
        F = self.gamma * phi2 - self.phi
        self.phi = phi2
        info["base_reward"] = r; info["shaping"] = F; info["phi"] = phi2
        return o, self.alpha * r + (1 - self.alpha) * F, term, trunc, info


class EpisodeLogger(gym.Wrapper):
    """Records per-episode metrics computed from the *base* outcome
    (latency/deadline/energy/overload), so shaped and unshaped agents are
    compared on the same yardstick."""

    def __init__(self, env):
        super().__init__(env)
        self.episodes = []
        self._buf = []
        self.t0 = time.time()

    def reset(self, **kw):
        self._buf = []
        return self.env.reset(**kw)

    def step(self, a):
        o, r, term, trunc, info = self.env.step(a)
        self._buf.append((info["latency"], info["met"], info["energy"], info["overload"],
                          self.env.unwrapped.base_reward(info)))
        if term or trunc:
            b = np.array(self._buf, dtype=float)
            self.episodes.append({"latency": b[:, 0].mean(), "met": b[:, 1].mean(),
                                  "energy": b[:, 2].mean(), "overload": b[:, 3].mean(),
                                  "base_reward": b[:, 4].mean(), "wall_s": time.time() - self.t0})
        return o, r, term, trunc, info


class SparseReward(gym.Wrapper):
    """Delayed-feedback variant: the agent only receives the summed reward of each block
    of `k` tasks (e.g. a 5-minute service-level report), zero in between. Used to test
    whether LLM shaping helps when the base reward is sparse."""

    def __init__(self, env, k=50):
        super().__init__(env)
        self.k, self.acc, self.n = k, 0.0, 0

    def reset(self, **kw):
        self.acc, self.n = 0.0, 0
        return self.env.reset(**kw)

    def step(self, a):
        o, r, term, trunc, info = self.env.step(a)
        self.acc += r; self.n += 1
        if self.n % self.k == 0 or term or trunc:
            out, self.acc = self.acc, 0.0
        else:
            out = 0.0
        return o, out, term, trunc, info
