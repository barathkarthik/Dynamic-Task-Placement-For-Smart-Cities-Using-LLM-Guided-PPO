"""SmartCityEnv - a Gymnasium environment for edge/fog/cloud task placement.

Topology (default 5 zones):
    5 edge servers (one per zone A-E)  ->  2 fog nodes (district level)  ->  1 cloud
Each step = one task arrives from a zone; the agent picks one of the 8 servers.

One episode = one real hour of METR-LA traffic, time-compressed into
`tasks_per_episode` task arrivals (default 600).

Server model: single FIFO queue per server.
    effective speed = nominal speed x (1 - background utilisation)
    background utilisation of an edge server rises with its zone's traffic
    (camera / sensor streams that must be processed locally).
    latency = network RTT + transmission + queueing wait + compute
"""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .traffic import TrafficSource, ZONE_NAMES

# name, probability, work (ms on a 1x server), data (KB), deadline (ms)
TASK_TYPES = [
    ("accident_alert", 0.25, 6.0, 40.0, 50.0),
    ("signal_control", 0.35, 15.0, 15.0, 100.0),
    ("video_analytics", 0.28, 60.0, 400.0, 500.0),
    ("daily_report", 0.12, 250.0, 1500.0, 5000.0),
]
TASK_P = np.array([t[1] for t in TASK_TYPES])

SPEED = {"edge": 1.0, "fog": 2.0, "cloud": 8.0}
POWER_W = {"edge": 12.0, "fog": 45.0, "cloud": 150.0}         # incl. cooling (PUE)
NET_J_PER_KB = {"local": 0.0002, "edge": 0.0005, "fog": 0.0006, "cloud": 0.0015}
OVERLOAD = 0.90


class SmartCityEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n_zones=5, split="train", scenario=None, tasks_per_episode=600,
                 arrival_scale=0.025, seed=None, traffic=None, reward_mode="v1"):
        super().__init__()
        self.Z = n_zones
        self.F = max(2, int(round(n_zones / 2.5)))
        self.S = self.Z + self.F + 1
        self.cloud = self.S - 1
        self.kind = ["edge"] * self.Z + ["fog"] * self.F + ["cloud"]
        self.fog_of = np.array([z * self.F // self.Z for z in range(self.Z)])
        self.traffic = traffic or TrafficSource(n_zones, split)
        self.scenario = scenario
        self.N = tasks_per_episode
        self.reward_mode = reward_mode
        self.lam0 = arrival_scale
        self.speed = np.array([SPEED[k] for k in self.kind])
        self.power = np.array([POWER_W[k] for k in self.kind])
        self.names = [f"Edge {ZONE_NAMES[z]}" for z in range(self.Z)] + \
                     [f"Fog {f+1}" for f in range(self.F)] + ["Cloud"]
        obs_dim = 3 * self.Z + self.Z + 2 * self.F + 1 + self.Z + len(TASK_TYPES) + 2
        self.observation_space = spaces.Box(-1.0, 1.0, (obs_dim,), np.float32)
        self.action_space = spaces.Discrete(self.S)
        self._rng = np.random.default_rng(seed)
        # separate stream for network jitter, so every policy sees the identical task stream
        self._jit = np.random.default_rng(None if seed is None else seed + 7777)

    # ------------------------------------------------------------------ helpers
    def _traffic_now(self, p):
        x = 3 + 12 * p
        i = min(int(x), 14); a = x - i
        return (1 - a) * self.win[i] + a * self.win[i + 1]

    def _trend(self, p):
        x = 3 + 12 * p
        return self._traffic_now(p) - self._interp(x - 3)

    def _interp(self, x):
        i = min(max(int(x), 0), 14); a = min(max(x - i, 0), 1)
        return (1 - a) * self.win[i] + a * self.win[i + 1]

    def _bg_util(self, tr):
        u = np.empty(self.S)
        u[:self.Z] = 0.10 + 0.65 * tr
        for f in range(self.F):
            u[self.Z + f] = 0.15 + 0.35 * tr[self.fog_of == f].mean()
        u[self.cloud] = 0.40
        return u

    def _net(self, origin, s, kb):
        """(rtt_ms, tx_ms, net_energy_J) from zone `origin` to server `s`."""
        k = self.kind[s]
        if k == "edge":
            if s == origin:
                rtt, bw, e = 2.0, 400.0, NET_J_PER_KB["local"]
            elif self.fog_of[s] == self.fog_of[origin]:
                rtt, bw, e = 6.0, 200.0, NET_J_PER_KB["edge"]
            else:
                rtt, bw, e = 12.0, 200.0, NET_J_PER_KB["edge"]
        elif k == "fog":
            rtt = 10.0 if (s - self.Z) == self.fog_of[origin] else 18.0
            bw, e = 200.0, NET_J_PER_KB["fog"]
        else:
            rtt, bw, e = 100.0 + 40.0 * self._jit.random(), 80.0, NET_J_PER_KB["cloud"]
        return rtt, kb * 8.0 / bw, kb * e

    # --------------------------------------------------------------- city state
    def city_state(self):
        """Dict describing the city right now (used by baselines + LLM text)."""
        tr = self.tr
        eff = self.speed * (1 - self.u)
        wait = self.backlog / eff
        load = np.clip(self.u + (1 - self.u) * np.minimum(wait / 100.0, 1.0), 0, 1)
        return {"traffic": tr, "trend": self.trend, "load": load, "wait_ms": wait,
                "eff_speed": eff, "hour": self.hour, "task": self.task}

    def _obs(self):
        c = self.city_state()
        Z, F = self.Z, self.F
        t = self.task
        oh = np.zeros(Z); oh[t["origin"]] = 1
        th = np.zeros(len(TASK_TYPES)); th[t["type"]] = 1
        ang = 2 * math.pi * self.hour / 24
        o = np.concatenate([
            c["load"][:Z], c["traffic"], np.minimum(c["wait_ms"][:Z] / 200, 1),     # 15-number core
            np.clip(c["trend"] * 3, -1, 1),                                            # traffic trend
            c["load"][Z:Z + F], np.minimum(c["wait_ms"][Z:] / 200, 1),                 # fog + cloud
            oh, th, [math.sin(ang), math.cos(ang)],                                    # task + time
        ]).astype(np.float32)
        return o

    def _new_task(self):
        lam = self.lam0 * (0.25 + self.tr)
        origin = int(self._rng.choice(self.Z, p=lam / lam.sum()))
        ty = int(self._rng.choice(len(TASK_TYPES), p=TASK_P))
        _, _, w, kb, dl = TASK_TYPES[ty]
        w = w * self._rng.uniform(0.7, 1.3)
        self.task = {"origin": origin, "type": ty, "work": w, "kb": kb, "deadline": dl}
        return lam.sum()

    def _advance(self, dt):
        eff = self.speed * (1 - self.u)
        self.backlog = np.maximum(self.backlog - eff * dt, 0.0)
        self.t_ms += dt

    def _refresh(self):
        p = self.i / self.N
        self.tr = self._traffic_now(p)
        self.trend = self._trend(p)
        self.hour = (self.h0 + p) % 24
        self.u = self._bg_util(self.tr)

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._jit = np.random.default_rng(seed + 7777)
        scn = (options or {}).get("scenario", self.scenario)
        self.win, self.h0, self.scn = self.traffic.window(self._rng, scn)
        self.i = 0
        self.t_ms = 0.0
        self.backlog = np.zeros(self.S)
        self._refresh()
        # warm start queues: run 2 s of "default" local processing
        for _ in range(100):
            lam = self._new_task()
            self.backlog[self.task["origin"]] += self.task["work"]
            self._advance(self._rng.exponential(1.0 / lam))
        self.t_ms = 0.0
        self._new_task()
        return self._obs(), {}

    def place(self, s):
        """Process current task on server s. Returns metrics dict."""
        t = self.task
        c_load = self.city_state()["load"][s]
        eff = self.speed[s] * (1 - self.u[s])
        rtt, tx, e_net = self._net(t["origin"], s, t["kb"])
        wait = self.backlog[s] / eff
        comp = t["work"] / eff
        lat = rtt + tx + wait + comp
        self.backlog[s] += t["work"]
        energy = self.power[s] * (t["work"] / self.speed[s]) / 1000.0 + e_net
        return {"latency": lat, "deadline": t["deadline"], "met": lat <= t["deadline"],
                "energy": energy, "overload": c_load >= OVERLOAD, "server": s,
                "type": t["type"], "origin": t["origin"], "kind": self.kind[s]}

    @staticmethod
    def base_reward(m):
        """Hand-crafted reward (Semester IV design + deadline term)."""
        lat_term = min(m["latency"] / m["deadline"], 2.0)
        return (1.0 - 0.5 * lat_term - 1.0 * (not m["met"])
                - 0.3 * m["energy"] - 0.2 * m["overload"])

    @staticmethod
    def base_reward_v2(m):
        """Tuned reward (Semester V fix): a late task costs more the later it is, so the
        agent can no longer park 5-second reports indefinitely at a flat price."""
        lat_term = min(m["latency"] / m["deadline"], 2.0)
        late = 0.0 if m["met"] else 1.0 + 1.5 * min((m["latency"] - m["deadline"]) / m["deadline"], 2.0)
        return 1.0 - 0.5 * lat_term - late - 0.3 * m["energy"] - 0.2 * m["overload"]

    def reward(self, m):
        return self.base_reward_v2(m) if self.reward_mode == "v2" else self.base_reward(m)

    def step(self, action):
        m = self.place(int(action))
        r = self.reward(m)
        self.i += 1
        lam = self._new_task()
        self._advance(self._rng.exponential(1.0 / lam))
        self._refresh()
        done = self.i >= self.N
        m["t_ms"] = self.t_ms
        return self._obs(), float(r), done, False, m
