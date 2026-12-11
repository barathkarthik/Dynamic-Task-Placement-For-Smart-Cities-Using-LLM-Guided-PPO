"""Non-learning baselines. Each is a function policy(env) -> server index."""
import numpy as np
from .env import OVERLOAD


def static_rules(env):
    """What AWS Greengrass / Azure IoT Edge style static config does:
    Rule 1: tasks go to their own zone's edge server.
    Rule 2: if that server's load > 90% -> send to cloud.
    Rule 3: emergency (accident alert) tasks always stay on the edge."""
    t = env.task
    load = env.city_state()["load"]
    if t["type"] == 0:
        return t["origin"]
    if load[t["origin"]] > OVERLOAD:
        return env.cloud
    return t["origin"]


class RoundRobin:
    def __init__(self):
        self.k = 0

    def __call__(self, env):
        self.k = (self.k + 1) % env.S
        return self.k


def greedy_min_load(env):
    """Send to the least-loaded server (ignores network distance)."""
    return int(np.argmin(env.city_state()["load"]))


def greedy_earliest_finish(env):
    """Strong heuristic: estimates the latency on every server using the
    *exact* current queues and picks the fastest. Myopic: ignores energy and
    the effect on future tasks."""
    t = env.task
    c = env.city_state()
    best, bl = 0, 1e18
    for s in range(env.S):
        k = env.kind[s]
        if k == "edge":
            rtt = 2.0 if s == t["origin"] else (6.0 if env.fog_of[s] == env.fog_of[t["origin"]] else 12.0)
            bw = 400.0 if s == t["origin"] else 200.0
        elif k == "fog":
            rtt = 10.0 if (s - env.Z) == env.fog_of[t["origin"]] else 18.0
            bw = 200.0
        else:
            rtt, bw = 120.0, 80.0
        lat = rtt + t["kb"] * 8 / bw + c["wait_ms"][s] + t["work"] / c["eff_speed"][s]
        if lat < bl:
            best, bl = s, lat
    return best


BASELINES = {
    "Static rules": lambda: static_rules,
    "Round-robin": lambda: RoundRobin(),
    "Greedy min-load": lambda: greedy_min_load,
    "Greedy earliest-finish": lambda: greedy_earliest_finish,
}
