---
notion:
  title_line: "# DLC: Optional Geography Demo"
  role: bonus
  scope: demo
  status: mapped
  page_id: "3d2d9fdd-1a1a-815e-ab78-c339d96282f1"
  url: "https://app.notion.com/p/3d2d9fdd1a1a815eab78c339d96282f1"
---

# DLC: Optional Geography Demo

`05_geo_bonus.ipynb` is a demo-only, non-graded extension.

[Open the optional geo notebook in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/05_geo_bonus.ipynb)

# Course concepts

The course concepts remain familiar: read a small results table, validate a join, choose an honest summary measure, and label a static figure clearly.

# Supplied geospatial machinery

The notebook supplies the unfamiliar mechanics: installing separately pinned geo packages, downloading official TLC taxi-zone polygons, reading a shapefile, joining on zone ID, and drawing polygon geometry.

`05_geo_bonus.ipynb` maps Demo 4's `output/04_zone_error_summary.csv`, and downloads a copy of it when Demo 4 has not run in the same folder or Colab runtime. Locally, add the geo packages first with `uv add geopandas==1.1.1 shapely==2.1.1 pyogrio==0.11.1`. The required four demos do not import geo packages and do not depend on this notebook.

## Practice after the course

- Short programming puzzles with examples and test inputs. [Advent of Code](https://adventofcode.com)
- Missions that use the Unix shell to explore and change a small game world. [GameShell](https://github.com/phyver/GameShell)
