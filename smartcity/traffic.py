"""Real traffic profiles from METR-LA.

METR-LA: 207 loop-detector sensors on Los Angeles highways, 5-minute speed
readings, 1 Mar 2012 - 27 Jun 2012 (34,272 intervals).

We turn it into per-zone "traffic density" signals:
  1. Group the 207 sensors into N zones by k-means on their GPS coordinates.
  2. Per sensor, congestion = 1 - speed / free_flow_speed  (free flow = 95th pct).
     Speed 0 = missing reading -> ignored.
  3. Zone density = mean congestion of its sensors, rescaled to [0, 1].
"""
import os
import numpy as np
import h5py
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
ZONE_NAMES = "ABCDEFGHIJKLMNOPQRST"


def _kmeans(xy, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    c = xy[rng.choice(len(xy), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((xy[:, None] - c[None]) ** 2).sum(-1), 1)
        new = np.array([xy[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    # order zones west -> east so labels are stable
    order = np.argsort(c[:, 1])
    remap = np.empty(k, int); remap[order] = np.arange(k)
    return remap[lab], c[order]


def build_zone_traffic(n_zones=5, seed=0):
    """Returns (timestamps[T], density[T, n_zones], zone_of_sensor[207], centers)."""
    cache = os.path.join(DATA, f"zone_traffic_{n_zones}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return pd.to_datetime(z["ts"]), z["density"], z["zone"], z["centers"]
    f = h5py.File(os.path.join(DATA, "metr-la.h5"), "r")
    speed = f["df/block0_values"][:]                      # (T, 207) mph
    ids = [s.decode() for s in f["df/block0_items"][:]]
    ts = pd.to_datetime(f["df/axis1"][:])
    loc = pd.read_csv(os.path.join(DATA, "graph_sensor_locations.csv"), dtype={"sensor_id": str})
    loc = loc.set_index("sensor_id").loc[ids]
    xy = loc[["latitude", "longitude"]].values
    zone, centers = _kmeans(xy, n_zones, seed)

    sp = speed.copy(); sp[sp <= 0] = np.nan
    ff = np.nanpercentile(sp, 95, axis=0)
    cong = np.clip(1 - sp / ff, 0, 1)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        dens = np.stack([np.nanmean(cong[:, zone == j], 1) for j in range(n_zones)], 1)
    dens = pd.DataFrame(dens).ffill().bfill().values
    # light smoothing (15 min) to remove sensor noise
    dens = pd.DataFrame(dens).rolling(3, min_periods=1, center=True).mean().values
    hi = np.nanpercentile(dens, 99.5)
    dens = np.clip(dens / hi, 0, 1).astype(np.float32)
    np.savez(cache, ts=ts.values, density=dens, zone=zone, centers=centers)
    return ts, dens, zone, centers


class TrafficSource:
    """Serves 1-hour windows (13 x 5-min points) of real zone traffic."""

    SCENARIOS = ("normal", "rush", "stadium", "night")

    def __init__(self, n_zones=5, split="train", test_frac=0.2):
        self.ts, self.dens, self.zone, self.centers = build_zone_traffic(n_zones)
        self.n_zones = n_zones
        T = len(self.ts)
        cut = int(T * (1 - test_frac))
        rng_idx = np.arange(3, cut - 13) if split == "train" else np.arange(cut, T - 13)
        self.starts = rng_idx
        hours = self.ts.hour.values + self.ts.minute.values / 60.0
        wd = self.ts.dayofweek.values < 5
        s = rng_idx
        self.by_scn = {
            "normal": s[wd[s] & (hours[s] >= 10.5) & (hours[s] < 13.5)],
            "rush": s[wd[s] & (((hours[s] >= 7) & (hours[s] < 8.5)) | ((hours[s] >= 16.5) & (hours[s] < 18)))],
            "stadium": s[(~wd[s]) & (hours[s] >= 17) & (hours[s] < 20)],
            "night": s[(hours[s] >= 21.5) | (hours[s] < 0.5)],
        }
        self.hours = hours

    def window(self, rng, scenario=None):
        """Return (density[16, Z], start_hour, scenario_name).
        Rows 0-2 are the 15 minutes of history before the hour (for trends)."""
        if scenario is None:
            st = int(rng.choice(self.starts))
            scn = "mixed"
        else:
            st = int(rng.choice(self.by_scn[scenario]))
            scn = scenario
        self.last_start = st
        w = self.dens[st - 3:st + 13].copy()
        if scenario == "stadium" or (scenario is None and rng.random() < 0.1):
            # Event overlay: METR-LA has no labelled events, so we inject a
            # stadium crowd on top of real weekend-evening traffic: one zone
            # ramps to ~0.95 density and stays there.
            z = 2 % self.n_zones if scenario == "stadium" else int(rng.integers(self.n_zones))
            ramp = np.clip(np.linspace(0.1, 1.6, 16), 0, 1)
            w[:, z] = np.maximum(w[:, z], 0.95 * ramp)
        return w, float(self.hours[st]), scn


def sensor_congestion():
    """Per-sensor congestion (1 - speed / free-flow), shape [T, 207], NaN-filled.
    Used by the console's live traffic layer."""
    cache = os.path.join(DATA, "sensor_congestion.npy")
    if os.path.exists(cache):
        return np.load(cache)
    f = h5py.File(os.path.join(DATA, "metr-la.h5"), "r")
    sp = f["df/block0_values"][:].astype(np.float32)
    sp[sp <= 0] = np.nan
    ff = np.nanpercentile(sp, 95, axis=0)
    cong = np.clip(1 - sp / ff, 0, 1)
    cong = pd.DataFrame(cong).ffill().bfill().fillna(0).rolling(3, min_periods=1, center=True).mean().values.astype(np.float32)
    np.save(cache, cong)
    return cong


def sensor_speeds():
    """Per-sensor speed in mph [T, 207] (missing readings filled) and free-flow speed [207]."""
    cache = os.path.join(DATA, "sensor_speed.npz")
    if os.path.exists(cache):
        z = np.load(cache); return z["speed"], z["ff"]
    f = h5py.File(os.path.join(DATA, "metr-la.h5"), "r")
    sp = f["df/block0_values"][:].astype(np.float32)
    sp[sp <= 0] = np.nan
    ff = np.nanpercentile(sp, 95, axis=0).astype(np.float32)
    sp = pd.DataFrame(sp).ffill().bfill().rolling(3, min_periods=1, center=True).mean().values.astype(np.float32)
    np.savez(cache, speed=sp, ff=ff)
    return sp, ff
