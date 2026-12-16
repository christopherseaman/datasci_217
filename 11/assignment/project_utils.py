"""File, model and presentation helpers shared by the Lecture 11 demos and final."""

import csv
from functools import cache
import json
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, Markdown, display
from sklearn.pipeline import Pipeline
from sklearn.utils import all_estimators


_SPEC_COLUMNS = ["estimator_module", "estimator_class", "parameters_json", "feature_columns", "random_state"]
_PROJECT_SEED = 217


def figure_grid(rows, cols, *, figsize=None):
    """Return a figure and a flat list of panels, ordered from left to right."""
    if figsize is None:
        figsize = (6 * cols, 4 * rows)
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=figsize)
    return fig, list(axes.flat)


def label_panel(ax, title, xlabel, ylabel):
    """Apply your title and axis labels to one panel."""
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


def _read_csv(path, **options):
    with Path(path).open(encoding="utf-8-sig") as source:
        header = next((line for line in source if line.strip()), "")
    delimiter = max([",", ";", "\t"], key=header.count)
    frame = pd.read_csv(path, sep=delimiter, decimal="," if delimiter == ";" else ".",
                        skipinitialspace=True, low_memory=False, **options)
    # pandas renames repeated headers. Keep the original names so conflicting copies are visible.
    frame.columns = [name.strip().lower() for name in next(csv.reader([header], delimiter=delimiter))]
    return frame


def _file_status(path):
    try:
        if path.stat().st_size == 0:
            return "Empty"
        suffix = path.suffix.lower()
        if suffix == ".csv":
            _read_csv(path)
        elif suffix == ".png":
            plt.imread(path)
        elif suffix == ".parquet":
            pd.read_parquet(path)
        else:
            path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "Missing"
    except (OSError, ValueError, SyntaxError, ImportError) as error:
        return f"Unreadable ({error})"
    return "Readable"


def check_files(paths):
    """List which saved files open successfully. Readability says nothing about correctness."""
    return pd.DataFrame(
        [(str(path), _file_status(Path(path))) for path in paths],
        columns=["file", "status"],
    )


@cache
def _regressors():
    # Only installed scikit-learn classes supply module names. The CSV never triggers an import.
    registry = {}
    for name, cls in all_estimators(type_filter="regressor"):
        parts = cls.__module__.split(".")
        for length in range(2, len(parts) + 1):
            module = ".".join(parts[:length])
            if getattr(sys.modules[module], name, None) is cls:
                registry[module.casefold(), name.casefold()] = cls
    return registry


def _feature_names(columns):
    if isinstance(columns, str):
        raise ValueError("Pass feature_columns as an ordered list of names.")
    names = list(columns)
    if not names or any(not isinstance(name, str) or not name.strip() or re.search(r"[|\r\n]", name)
                        for name in names):
        raise ValueError("feature_columns needs nonempty names without pipes or line breaks.")
    if len(set(names)) != len(names):
        raise ValueError("feature_columns contains duplicate names.")
    return names


def save_model_spec(path, model, feature_columns):
    """Save the regressor settings and input order, omitting preprocessing and fitted values."""
    if isinstance(model, Pipeline) and model.steps:
        model = model[-1]
    # The shortest module that exports this class is its public import path.
    module = next((mod for (mod, _), cls in _regressors().items() if cls is type(model)), None)
    if module is None:
        raise ValueError("Use a scikit-learn regressor or a Pipeline ending in one.")
    try:
        settings = json.dumps(model.get_params(deep=False), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Choose regressor settings that JSON can store. {error}") from error
    row = [module, type(model).__name__, settings, "|".join(_feature_names(feature_columns)), _PROJECT_SEED]
    pd.DataFrame([row], columns=_SPEC_COLUMNS).to_csv(path, index=False)


def load_model_spec(path):
    """Return a fresh, unfitted regressor and its ordered input names from one saved row."""
    frame = _read_csv(path, dtype=str, keep_default_na=False)
    if len(frame) != 1 or sorted(frame.columns) != sorted(_SPEC_COLUMNS):
        raise ValueError(f"{path} needs one row with these columns: {', '.join(_SPEC_COLUMNS)}.")
    row = frame.iloc[0]
    if row["random_state"].strip() != str(_PROJECT_SEED):
        raise ValueError(f"The project random_state column must contain {_PROJECT_SEED}.")
    module, name = row["estimator_module"].strip(), row["estimator_class"].strip()
    cls = _regressors().get((module.casefold(), name.casefold()))
    if cls is None:
        raise ValueError(f"{module}.{name} is not an installed scikit-learn regressor.")
    try:
        settings = json.loads(row["parameters_json"])
    except json.JSONDecodeError as error:
        raise ValueError("parameters_json must contain valid JSON.") from error
    if not isinstance(settings, dict):
        raise ValueError("parameters_json must contain a JSON object of regressor settings.")
    try:
        model = cls(**settings)
    except TypeError as error:
        raise ValueError(f"Check parameters_json for {name}. {error}") from error
    return model, _feature_names(row["feature_columns"].split("|"))


def metrics_table(validation_csv, test_csv, *, model_names=None):
    """Format two saved metrics files as Markdown, leaving the report untouched."""
    rows = [
        "| Evaluation set | Model | MAE | RMSE | R2 | n |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    names = model_names or {}
    columns = ["model", "mae", "rmse", "r2", "n"]
    for period, path in [("Validation", validation_csv), ("Test", test_csv)]:
        metrics = _read_csv(path)
        missing = [column for column in columns if column not in metrics]
        if missing:
            raise ValueError(f"{path} needs these columns: {', '.join(missing)}")
        if len(metrics) != 2:
            raise ValueError(f"Found {len(metrics)} rows in {path}. Supply one row per forecast.")
        if metrics[columns].isna().any().any():
            raise ValueError(f"{path} contains blank metric or model cells. Check the saved table.")
        for column in metrics.columns[metrics.columns.duplicated()]:
            if column in columns and (metrics[column].nunique(axis=1, dropna=False) > 1).any():
                raise ValueError(f"{path} contains conflicting copies of {column}. Check the saved table.")
        metrics = metrics.loc[:, ~metrics.columns.duplicated()]
        for column in columns[1:]:
            if not pd.api.types.is_numeric_dtype(metrics[column]):
                raise ValueError(f"Expected numbers in {path}, column {column}. Check the saved table.")
        for model, mae, rmse, r2, n in metrics[columns].itertuples(index=False, name=None):
            model = str(model).strip()
            label = names.get(model, model)
            rows.append(f"| {period} | {label} | {mae:.3f} | {rmse:.3f} | {r2:.3f} | {n} |")
    return "\n".join(rows)


def preview_report(path):
    """Display a saved Markdown report with its local figures inside a notebook."""
    report = Path(path)
    text = report.read_text(encoding="utf-8")
    # Notebook frontends resolve relative links differently. Embed each figure in place.
    start = 0
    for match in re.finditer(r"!\[.*?\]\(([^)\n]+)\)", text):
        before = text[start:match.start()].strip()
        if before:
            display(Markdown(before))
        image = report.parent / match.group(1).strip()
        status = _file_status(image)
        if status == "Readable":
            display(Image(filename=str(image)))
        else:
            print(f"{image}: {status}. Check the figure path and rerun the cell that saved it.")
        start = match.end()
    if text[start:].strip():
        display(Markdown(text[start:].strip()))
