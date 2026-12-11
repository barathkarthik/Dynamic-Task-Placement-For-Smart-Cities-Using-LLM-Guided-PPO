"""Download METR-LA (traffic speeds + sensor locations) into data/."""
import os, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
FILES = {
    "metr-la.h5": "https://raw.githubusercontent.com/deepkashiwa20/MegaCRN/main/METRLA/metr-la.h5",
    "graph_sensor_locations.csv": "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv",
    # basemap sources for the console (only needed to rebuild results/map_layers.json)
    "geo/dist.csv": "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/distances_la_2012.csv",
    "geo/hoods.geojson": "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/los-angeles.geojson",
    "geo/land.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson",
    "geo/roads.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_roads.geojson",
}
os.makedirs(os.path.join(DATA, "geo"), exist_ok=True)
for name, url in FILES.items():
    path = os.path.join(DATA, name)
    if os.path.exists(path):
        print("have", name); continue
    print("downloading", name, "...", flush=True)
    urllib.request.urlretrieve(url, path)
print("done. METR-LA source: Li et al., DCRNN (ICLR 2018).")
