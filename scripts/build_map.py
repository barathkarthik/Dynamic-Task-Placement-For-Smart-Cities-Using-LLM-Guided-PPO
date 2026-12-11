"""Build the vector basemap for the Dispatch Console -> results/map_layers.json

Sources (all open data):
  * Natural Earth 1:10m land + roads (public domain)
  * LA neighbourhood boundaries (LA Times Mapping L.A., via Code for America click_that_hood)
  * METR-LA sensor locations + road-network distances (Li et al., DCRNN 2018)
Freeways that carry METR-LA sensors are drawn from the sensors themselves (exact);
other freeways come from Natural Earth (generalised) and are hidden where they
would duplicate a sensor-covered freeway.
"""
import json, os, sys, math
import numpy as np, pandas as pd
from shapely.geometry import shape, box, LineString, MultiLineString, mapping
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smartcity.traffic import build_zone_traffic

GEO = sys.argv[1] if len(sys.argv) > 1 else "data/geo"
LON0, LON1, LAT0, LAT1 = -118.62, -118.10, 33.98, 34.27
KX = math.cos(math.radians((LAT0 + LAT1) / 2))
W = 1000.0
SC = W / ((LON1 - LON0) * KX)
H = round((LAT1 - LAT0) * SC, 1)
BB = box(LON0, LAT0, LON1, LAT1)

def P(lon, lat): return (round((lon - LON0) * KX * SC, 1), round((LAT1 - lat) * SC, 1))

def path_of(geom, close):
    out = []
    polys = []
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        for pg in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
            for ring in [pg.exterior, *pg.interiors]:
                pts = [P(*c) for c in ring.coords]
                out.append("M" + "L".join(f"{x} {y}" for x, y in pts) + "Z")
    else:
        for ln in (geom.geoms if geom.geom_type == "MultiLineString" else [geom]):
            pts = [P(*c) for c in ln.coords]
            if len(pts) > 1: out.append("M" + "L".join(f"{x} {y}" for x, y in pts))
    return "".join(out)

def load(name):
    p = os.path.join(GEO, name)
    return json.load(open(p))

# ---- land
land = unary_union([shape(f["geometry"]).intersection(BB) for f in load("land.geojson")["features"]
                    if shape(f["geometry"]).intersects(BB)])
land = land.simplify(0.0004)

# ---- neighbourhoods
hoods = []
for f in load("hoods.geojson")["features"]:
    g = shape(f["geometry"]).buffer(0)
    if not g.intersects(BB): continue
    g = g.intersection(BB).simplify(0.00025)
    if g.is_empty: continue
    c = g.representative_point()
    hoods.append({"n": f["properties"]["name"], "d": path_of(g, True), "c": P(c.x, c.y)})

# ---- sensor freeway graph
loc = pd.read_csv("data/graph_sensor_locations.csv", dtype={"sensor_id": str})
ids = list(loc.sensor_id); idx = {s: i for i, s in enumerate(ids)}
dist = pd.read_csv(os.path.join(GEO, "dist.csv"), dtype={"from": str, "to": str})
dist = dist[dist["from"].isin(idx) & dist["to"].isin(idx) & (dist.cost > 0) & (dist.cost < 3500)]
edges = set()
for s, grp in dist.groupby("from"):
    j = grp.sort_values("cost").iloc[0]
    a, b = idx[s], idx[j["to"]]
    edges.add((min(a, b), max(a, b)))
edges = sorted(edges)
seg = MultiLineString([[(loc.longitude[a], loc.latitude[a]), (loc.longitude[b], loc.latitude[b])] for a, b in edges])
cover = seg.buffer(0.010)  # ~1 km

# ---- Natural Earth freeways (context)
RELABEL = {("Interstate", "215"): "210"}   # NE labels the Foothill Fwy (I-210) as 215 in this area
roads, shields = [], []
for f in load("roads.geojson")["features"]:
    g = shape(f["geometry"])
    if not g.intersects(BB): continue
    pr = f["properties"]
    lvl, name = pr.get("level"), pr.get("name")
    name = RELABEL.get((lvl, name), name)
    clipped = g.intersection(BB)
    rest = clipped.difference(cover).simplify(0.0003)
    if not rest.is_empty and rest.length > 0.004:
        roads.append({"lvl": lvl or "", "major": pr.get("type") == "Major Highway", "d": path_of(rest, False)})
    if name and lvl in ("Interstate", "Federal", "State"):
        lines = list(clipped.geoms) if clipped.geom_type == "MultiLineString" else [clipped]
        for ln in lines:
            if ln.length < 0.05: continue
            pt = ln.interpolate(0.5, normalized=True)
            shields.append({"lvl": lvl, "n": name, "p": P(pt.x, pt.y)})
# keep one shield per route, spaced out
seen, kept = {}, []
for s in shields:
    key = (s["lvl"], s["n"])
    if any(math.dist(s["p"], q) < 140 for q in seen.get(key, [])): continue
    seen.setdefault(key, []).append(s["p"]); kept.append(s)

PLACES = [("Downtown LA", 34.0522, -118.2437, 1), ("Hollywood", 34.0983, -118.3267, 1), ("Glendale", 34.1425, -118.2551, 1),
          ("Pasadena", 34.1478, -118.1445, 1), ("Burbank", 34.1808, -118.3090, 1), ("Van Nuys", 34.1867, -118.4490, 2),
          ("Sherman Oaks", 34.1490, -118.4510, 2), ("Studio City", 34.1396, -118.3871, 2), ("Beverly Hills", 34.0736, -118.4004, 1),
          ("Santa Monica", 34.0195, -118.4912, 1), ("Griffith Park", 34.1366, -118.2942, 2), ("Encino", 34.1592, -118.5012, 2),
          ("North Hollywood", 34.1870, -118.3813, 2), ("Silver Lake", 34.0869, -118.2702, 2), ("Culver City", 34.0211, -118.3965, 2),
          ("Eagle Rock", 34.1392, -118.2134, 2), ("Highland Park", 34.1115, -118.1923, 2), ("La Cañada Flintridge", 34.2067, -118.2001, 2)]
places = [{"n": n, "p": P(lo, la), "r": r} for n, la, lo, r in PLACES]

ts, dens, zone, centers = build_zone_traffic(5)
sensors = [[*P(lo, la), int(z)] for lo, la, z in zip(loc.longitude, loc.latitude, zone)]
zc = [[float(np.mean([s[0] for s in sensors if s[2] == z])), float(np.mean([s[1] for s in sensors if s[2] == z]))] for z in range(5)]
zone_polys = []
for z in range(5):
    pts = [(lo, la) for lo, la, zz in zip(loc.longitude, loc.latitude, zone) if zz == z]
    from shapely.geometry import MultiPoint
    hull = MultiPoint(pts).convex_hull.buffer(0.012, join_style=1).simplify(0.0008)
    zone_polys.append(path_of(hull, True))
zone_names = []
for z in range(5):
    best = min(places, key=lambda p: math.dist(p["p"], zc[z])); zone_names.append(best["n"])

out = {"W": W, "H": H, "bbox": [LON0, LAT0, LON1, LAT1], "land": path_of(land, True), "hoods": hoods,
       "roads": roads, "shields": kept, "places": places, "sensors": sensors, "edges": edges,
       "zone_centroids": zc, "zone_names": zone_names, "zone_polys": zone_polys,
       "attribution": "Basemap: Natural Earth; neighbourhoods: LA Times Mapping L.A.; sensors: METR-LA (Li et al. 2018)"}
json.dump(out, open("results/map_layers.json", "w"), separators=(",", ":"))
print("H", H, "hoods", len(hoods), "roads", len(roads), "shields", [(s["lvl"], s["n"]) for s in kept], "edges", len(edges))
print("zones", zone_names, "KB", os.path.getsize("results/map_layers.json") // 1024)
