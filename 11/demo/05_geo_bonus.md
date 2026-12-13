---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Optional Demo 5: Where should dispatch review the forecast first?

Prerequisite: [BONUS.md, Supplied geospatial machinery](https://github.com/christopherseaman/datasci_217/blob/main/11/BONUS.md#supplied-geospatial-machinery).

The dispatch planning team asks where the selected June forecast missed by the most pickups. Place the zone errors from Demo 4 on a map and show where the forecast was evaluated.

Run the cells from top to bottom.

```python
# Colab installs these here; locally, run `uv add geopandas==1.1.1 shapely==2.1.1 pyogrio==0.11.1` once. If Colab asks, restart and rerun from the top
%pip install -q --no-warn-conflicts pandas==3.0.5 matplotlib==3.11.1 geopandas==1.1.1 shapely==2.1.1 pyogrio==0.11.1
```

This supplied cell keeps any file already present and downloads the rest:

- Demo 4's zone metrics: from `output/` when Demo 4 ran in this folder, otherwise the course's committed copy, downloaded into `data/`.
- The Taxi and Limousine Commission's (TLC) official **shapefile**: a zipped set of map files holding each taxi zone's boundary as a polygon.

```python
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

REPO_RAW = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
GEO_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

summary_path = Path("output/04_zone_metrics.csv")
if not summary_path.exists():
    summary_path = Path("data/04_zone_metrics.csv")
    if not summary_path.exists():
        summary_path.parent.mkdir(exist_ok=True)
        urlretrieve(f"{REPO_RAW}/04_zone_metrics.csv", summary_path)

geo_dir = Path("output/geo")
archive = geo_dir / "taxi_zones.zip"
if not archive.exists():
    geo_dir.mkdir(parents=True, exist_ok=True)
    urlretrieve(GEO_URL, archive)

for path in (summary_path, archive):
    print(path, path.stat().st_size, "bytes")
```

**Expect:** `output/04_zone_metrics.csv 1910 bytes` when Demo 4 ran in this folder, or `data/04_zone_metrics.csv 1910 bytes` for the downloaded copy, then `output/geo/taxi_zones.zip 1022574 bytes`.

## 1. Which zones had the largest average misses?

```python
zone_errors = pd.read_csv(summary_path)
zone_errors = zone_errors[zone_errors["model"] == "ridge_pipeline"]
zone_errors = zone_errors.rename(columns={"mae": "MAE", "n": "observations"})
assert zone_errors["pickup_zone_id"].is_unique
assert len(zone_errors) == 12
print("Read", summary_path)
display(zone_errors.nlargest(3, "MAE")[["pickup_zone_id", "observations", "MAE"]].round(1))
```

**Expect:** zones 132 and 138 lead the table at 36.2 and 33.7 pickups per hour. Both estimates cover 720 June hours.

## 2. Which places do those zone IDs represent?

The supplied cell checks the shapefile archive's SHA-256 hash, as Demo 1 did, then unzips it and reads it with geopandas. The join is a one-to-one inner merge on the zone ID, which must keep all 12 zones.

```python
shapefile = geo_dir / "taxi_zones" / "taxi_zones.shp"
expected_geo_sha256 = "f6d711917bb4340f8f644d5366c51665489eb2d426dd1a4a55677721ae5adf17"
actual_geo_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
assert actual_geo_sha256 == expected_geo_sha256, "The zone archive changed: rename output/geo to preserve it, then rerun"
if not shapefile.exists():
    with ZipFile(archive) as zipped:
        zipped.extractall(geo_dir)

zones = gpd.read_file(shapefile)[["LocationID", "zone", "borough", "geometry"]]
zones["LocationID"] = zones["LocationID"].astype("int64")
mapped = zones.merge(zone_errors, left_on="LocationID", right_on="pickup_zone_id",
                     how="inner", validate="one_to_one")

assert len(mapped) == 12
assert mapped.geometry.notna().all()
display(mapped[["LocationID", "zone", "borough", "MAE"]].sort_values("MAE", ascending=False).round(1))
```

**Expect:** a 12-row table sorted by MAE, from `JFK Airport` (Queens, 36.2) and `LaGuardia Airport` (Queens, 33.7) down to `Upper West Side South` (Manhattan, 16.4).

## 3. Where does the forecast warrant closer review?

A **choropleth** colors areas by a value. Use one color scale for the 12 measured errors and gray for zones outside the evaluation.

```python
from matplotlib.patches import Patch

figure, axis = plt.subplots(figsize=(8, 7))
zones.plot(ax=axis, color="0.9", edgecolor="white", linewidth=0.4)
mapped.plot(
    column="MAE",
    cmap="YlOrRd",
    edgecolor="white",
    linewidth=0.7,
    legend=True,
    legend_kwds={"label": "June mean absolute error (pickups per zone-hour)"},
    ax=axis,
)
for row in mapped.nlargest(2, "MAE").itertuples():
    point = row.geometry.representative_point()
    axis.annotate(row.zone, (point.x, point.y), xytext=(0, 10),
                  textcoords="offset points", ha="center",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1})
axis.legend(handles=[Patch(facecolor="0.9", label="Outside the 12 evaluated zones")], loc="lower left")
axis.set_title("Where the June pickup forecast missed")
axis.set_axis_off()
figure.tight_layout()

map_path = Path("output/05_zone_error_choropleth.png")
figure.savefig(map_path, dpi=150, bbox_inches="tight")
plt.show()

assert map_path.stat().st_size > 0
print(f"Final check passed: mapped {len(mapped)} zones and saved {map_path}.")
```

**Expect:** the two largest average misses were at JFK and LaGuardia. The team can inspect busy hours at those airports before relying on the forecasts there. Gray zones have no June score in this study.
