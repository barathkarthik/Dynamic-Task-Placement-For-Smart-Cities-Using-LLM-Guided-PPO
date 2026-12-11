"""Export compact replay data for the Dispatch Console prototype (demo/console.html).
One held-out episode per scenario, three policies, identical task stream."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO
from smartcity.env import SmartCityEnv, TASK_TYPES
from smartcity.agents import baseline_policy, agent_policy
from smartcity.traffic import TrafficSource, build_zone_traffic, sensor_congestion, sensor_speeds

EPISODES = [  # (key, label, scenario, test seed)
    ("rush", "Typical rush hour", "rush", 10_003),
    ("heavy", "Heaviest rush hour", "rush", 10_014),
    ("stadium", "Stadium event", "stadium", 10_003),
    ("normal", "Midday", "normal", 10_003),
    ("night", "Late night", "night", 10_003),
]
model = PPO.load("results/runs/llm_ppo_z5_s0.zip", device="cpu")
POL = {"static": baseline_policy("Static rules"),
       "greedy": baseline_policy("Greedy earliest-finish"),
       "llmppo": agent_policy(model)}

ts, dens, zone, centers = build_zone_traffic(5)
SC = sensor_congestion()
SPD, FF = sensor_speeds()
loc = pd.read_csv("data/graph_sensor_locations.csv")
out = {"servers": SmartCityEnv().names, "ff_mph": np.round(FF).astype(int).tolist(), "fog_of": [0, 0, 0, 1, 1],
       "tasks": [{"name": t[0], "deadline": t[4]} for t in TASK_TYPES],
       "sensors": [[round(a, 5), round(b, 5), int(z)] for a, b, z in zip(loc.longitude, loc.latitude, zone)],
       "scenarios": {}}
for key0, label, scn, SEED in EPISODES:
    S = {"policies": {}, "label": label}
    for key, pol in POL.items():
        env = SmartCityEnv(split="test", scenario=scn)
        obs, _ = env.reset(seed=SEED)
        if key == "static":
            t0 = pd.Timestamp(env.traffic.ts[env.traffic.last_start])
            S["when"] = t0.strftime("%a %d %b %Y · %H:%M")
            st = env.traffic.last_start
            cong = SC[st:st + 13].copy(); spd = SPD[st:st + 13].copy()
            if scn == "stadium":   # same crowd-surge overlay the simulator applies to zone C
                ramp = np.clip(np.linspace(0.1, 1.6, 16), 0, 1)[3:16]
                zc_mask = (zone == 2)
                cong[:, zc_mask] = np.maximum(cong[:, zc_mask], (ramp * 0.62)[:, None])
                spd[:, zc_mask] = np.minimum(spd[:, zc_mask], FF[zc_mask][None, :] * (1 - cong[:, zc_mask]))
                S["overlay"] = "Zone C crowd surge is simulated on top of real Sunday-evening traffic."
            S["sensor_cong"] = np.round(cong * 100).astype(int).tolist()   # 13 x 207, every 5 min
            S["sensor_mph"] = np.round(spd).astype(int).tolist()
        L, A, LAT, MET, E, TR, OR, TY, WT, TMS = [], [], [], [], [], [], [], [], [], []
        done = False
        while not done:
            c = env.city_state()
            a = pol(env, obs)
            L.append([int(round(x * 100)) for x in c["load"]]); WT.append([int(min(9999, round(x))) for x in c["wait_ms"]]); TR.append([int(round(x * 100)) for x in c["traffic"]])
            OR.append(env.task["origin"]); TY.append(env.task["type"]); A.append(int(a))
            obs, r, done, _, m = env.step(a)
            LAT.append(round(float(m["latency"]), 1)); TMS.append(int(m["t_ms"])); MET.append(int(m["met"])); E.append(int(round(m["energy"] * 1000)))
        if key == "static":
            S.update(traffic=TR, origin=OR, type=TY, t_ms=TMS)
        else:
            assert OR == S["origin"] and TY == S["type"], "task streams differ"
        S["policies"][key] = {"load": L, "wait": WT, "action": A, "latency": LAT, "met": MET, "energy_mj": E}
        print(key0, key, "met %.3f" % np.mean(MET), "urgent %.3f" % np.mean([mt for mt, t in zip(MET, TY) if t <= 1]))
    out["scenarios"][key0] = S
json.dump(out, open("results/console_data.json", "w"), separators=(",", ":"))
print("size KB", os.path.getsize("results/console_data.json") // 1024)
