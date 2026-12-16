#!/bin/sh
# Download the Lecture 11 demo notebooks and environment records into a new folder, ~/11-demo.
# Run it with:
#   curl -fsSL https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/setup_demo.sh | sh
# The notebooks download their data themselves the first time they run.

# Stop at the first command that fails (-e) or at an unset variable (-u).
set -eu

lecture_url="https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11"
base_url="$lecture_url/demo"

# Stop if ~/11-demo already exists, so earlier work is never overwritten.
if [ -e ~/11-demo ]; then
  echo "~/11-demo already exists. Rename or remove it, then run this script again."
  exit 1
fi
mkdir ~/11-demo
cd ~/11-demo

curl -fsSL "$base_url/.python-version" -o .python-version
curl -fsSL "$base_url/pyproject.toml" -o pyproject.toml
curl -fsSL "$base_url/uv.lock" -o uv.lock
curl -fsSL "$base_url/demo_utils.py" -o demo_utils.py
curl -fsSL "$lecture_url/assignment/project_utils.py" -o project_utils.py
curl -fsSL "$base_url/01_setup.ipynb" -o 01_setup.ipynb
curl -fsSL "$base_url/02_wrangling.ipynb" -o 02_wrangling.ipynb
curl -fsSL "$base_url/03_model_prep.ipynb" -o 03_model_prep.ipynb
curl -fsSL "$base_url/04_modeling.ipynb" -o 04_modeling.ipynb
curl -fsSL "$base_url/05_geo_bonus.ipynb" -o 05_geo_bonus.ipynb

echo "Made ~/11-demo with the notebooks, demo_utils.py, project_utils.py, pyproject.toml, and uv.lock."

# The piped script cannot change the student's shell directory, so it builds the environment here.
command -v uv >/dev/null 2>&1 || { echo "uv is not installed. Install it from https://docs.astral.sh/uv/ and run this script again."; exit 1; }
uv venv --seed
uv sync || { echo "uv sync stopped, often on a slow download. To finish: cd ~/11-demo, then run uv sync, then open the folder in VS Code."; exit 1; }

# VS Code selects the folder's .venv for notebooks.
if command -v code >/dev/null 2>&1; then
  code ~/11-demo
else
  echo "Open ~/11-demo in VS Code."
fi
