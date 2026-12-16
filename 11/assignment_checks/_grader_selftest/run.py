"""Development self-test for the Assignment 11 (final exam) checks.

Course-side QA, not a second grading mode. It answers the exam with pandas,
NumPy, and scikit-learn from `11/assignment/data/` the way the handout asks,
writes submissions in ignored `scratch/`, and confirms what each one scores:

    uv run --isolated --project 11/assignment --locked \
        python3 11/assignment_checks/_grader_selftest/run.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


# Self-tests grade with the working copy, never the copy downloaded from GitHub.
os.environ["DS217_LOCAL_CHECKS"] = "1"

CHECKS = Path(__file__).resolve().parents[1]
HANDOUT = CHECKS.parent / "assignment"
SCRATCH = CHECKS.parents[1] / "scratch"
sys.path.insert(0, str(CHECKS))
import check_assignment  # noqa: E402
import grading  # noqa: E402

DATA = HANDOUT / "data" / "chicago_beach_sensors_2022_2024.csv"
MANIFEST = HANDOUT / "data" / "release_manifest.json"
TZ = "America/Chicago"
FEATURES = grading.FEATURES
NUMERIC = grading.NUMERIC_FEATURES
AUTOMATED = sum(points for _, points, _ in grading.CHECKS)
README = HANDOUT / "README.md"
CHECKS_DOC = HANDOUT / "CHECKS.md"


def graded_points(part) -> dict[str, int]:
    """The checks' points summed by the part of each check's name that `part` picks out."""
    totals: dict[str, int] = {}
    for name, points, _ in grading.CHECKS:
        if points:
            totals[part(name)] = totals.get(part(name), 0) + points
    return totals


def artifact_points(checks: str) -> dict[str, int]:
    """Read each file's points under its question in CHECKS.md."""
    points = {}
    heading = ""
    for line in checks.splitlines():
        if line.startswith("#"):
            heading = line
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and (name := re.fullmatch(r"`output/([^`]+)`", cells[0])) and cells[2].isdigit():
            filename = name.group(1)
            assert heading == f"### {filename.split('_')[0].upper()}", ("CHECKS.md", heading, filename)
            assert filename not in points, f"CHECKS.md repeats {filename}"
            points[filename] = int(cells[2])
    return points


def readme_questions(readme: str) -> dict[str, int]:
    """Each question's points from the README's table of questions."""
    rows = re.findall(r"^\| (Q\d) \| .* \| (\d+)(?:, human review)? \|$", readme, re.M)
    return {question: int(points) for question, points in rows}


def review_rubric(checks: str) -> tuple[int, list[str]]:
    """The human-review rubric's full credit per category and its category names."""
    assert "## Human review" in checks.splitlines(), "CHECKS.md has no human-review link target"
    table = re.search(r"^\| Category \| Full credit \((\d+)\) \|.*\n\|[- |]+\|\n((?:\|.*\n)+)",
                      checks, re.M)
    assert table, "CHECKS.md shows no human-review rubric table"
    return int(table.group(1)), [line.split("|")[1].strip() for line in table.group(2).splitlines()]


def check_notebook_files(question: str, path: Path, source: str, rendered: str) -> None:
    """Compare both notebook formats with the required CSV headers and PNG paths."""
    checkpoint = re.compile(r"^> \*\*Checkpoint: (.+)\*\*\n> (.+)$", re.M)
    blocks = checkpoint.findall(source)
    assert blocks == checkpoint.findall(rendered), f"{path.name} checkpoints differ from the notebook"
    if question == "Q9":
        first = (HANDOUT / "report.md").read_text(encoding="utf-8").splitlines()[0]
        report = [line for title, line in blocks if title == "`report.md`"]
        assert len(report) == 1 and report[0].startswith(f"First line `{first}`"), (path.name, report)
        return
    for name, (columns, task) in grading.ARTIFACTS.items():
        if task.split()[0] != question:
            continue
        lines = [line for title, line in blocks if f"`output/{name}`" in title]
        assert len(lines) == 1, f"{path.name} needs one checkpoint for {name}"
        if columns is None:
            assert lines[0] == "A PNG image.", (path.name, name, lines[0])
        else:
            assert re.fullmatch(rf"First line `{re.escape(','.join(columns))}`; .+\.", lines[0]), \
                (path.name, name, lines[0])


def check_points_documented() -> None:
    """Compare README links and notebook requirements with CHECKS.md and grading.py."""
    readme = README.read_text(encoding="utf-8")
    checks = CHECKS_DOC.read_text(encoding="utf-8")
    for name in grading.ARTIFACTS:
        link = f"[`{name}`](CHECKS.md#{name.split('_')[0]})"
        assert link in readme, f"README.md lacks {link}"
    assert "[`report.md`](CHECKS.md#human-review)" in readme, "README.md lacks the report rubric link"
    by_file = graded_points(lambda name: name.split()[1].split(":")[0].replace("train/validation/test", "*"))
    documented = artifact_points(checks)
    assert documented == by_file, ("CHECKS.md artifact check points", documented, by_file)
    credit, categories = review_rubric(checks)
    review = credit * len(categories)
    assert AUTOMATED + review == 100 and review == check_assignment.HUMAN_REVIEW_POINTS, (AUTOMATED, review)
    assert (f"{AUTOMATED} points graded from your committed files after the deadline, {review} by human review"
            in checks), "CHECKS.md states a different point split"
    by_question = {**graded_points(lambda name: name.split()[0]), "Q9": review}
    questions = readme_questions(readme)
    assert questions == by_question, ("README question points", questions, by_question)
    for question, points in by_question.items():
        stated = f"**{points} points" + (", human review**" if question == "Q9" else "**")
        source, = HANDOUT.glob(f"{question.lower()}_*.md")
        text = source.read_text(encoding="utf-8")
        assert stated in text, (source.name, stated)
        notebook = source.with_suffix(".ipynb")
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        assert not any(cell.get("outputs") or cell.get("execution_count") for cell in cells
                       if cell["cell_type"] == "code"), f"{notebook.name} has outputs"
        assert stated in "".join(cells[0]["source"]), (notebook.name, stated)
        markdown = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
        check_notebook_files(question, source, text, markdown)
        if question == "Q9":
            for path, content in ((source, text), (notebook, markdown)):
                rubric = re.findall(r"^\| (.+) \| (\d+) \|$", content, re.M)
                assert rubric == [(name, str(credit)) for name in categories], \
                    f"{path.name} differs from the CHECKS.md rubric"


def png(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(2, 2))
    axis.plot([0, 1], [0, 1])
    figure.savefig(path)
    plt.close(figure)


def check_csv_boundaries(root: Path) -> None:
    """Duplicate headers preserve contradictory evidence; decoded NUL is unusable CSV."""
    import csv
    import io
    (root / "output").mkdir(parents=True, exist_ok=True)
    path = root / "output/q7_model_spec.csv"
    header = ["estimator_module", "estimator_class", "parameters_json", "feature_columns", "random_state"]
    row = ["sklearn.linear_model", "Ridge", '{"random_state": 217}', "|".join(FEATURES), "217"]
    for label, headings, cells, expected in (
        ("equivalent duplicate", header + ["RANDOM_STATE"], row + ["217.0"], 4),
        ("conflicting duplicate", header + ["random_state"], row + ["999"], 3),
        ("NUL inside class", header, [row[0], "Ridge\x00FAKE", *row[2:]], 0),
    ):
        text = io.StringIO()
        csv.writer(text).writerows([headings, cells])
        path.write_text(text.getvalue(), encoding="utf-8")
        score, detail = grading.check_model_spec(grading.Submission(root), 4)
        assert score == expected, (label, score, detail)
        if expected < 4:
            assert ("conflicting duplicate" if expected == 3 else "NUL") in detail, detail
    summary = root / "output/q6_split_summary.csv"
    summary.write_text("split,n_rows,n_rows,target_start,target_start\n"
                       "train,2,2.0,2024-01-01T06:00:00Z,2024-01-01 00:00:00-06:00\n", encoding="utf-8")
    table, problem = grading.read_table(root, summary.name)
    assert table is not None and not problem, problem
    assert table.frame.columns.tolist() == ["split", "n_rows", "target_start"]
    assert "conflicting" not in table.frame.to_csv(index=False)
    audit = root / "output/q1_release_audit.csv"
    audit.write_text("passed,passed\nTrue,1\nyes,True\nFalse,0\nTrue,False\n", encoding="utf-8")
    table, problem = grading.read_table(root, audit.name)
    assert table is not None and not problem, problem
    assert not table.frame["passed"].iloc[:3].str.contains("conflicting").any()
    assert "conflicting" in table.frame["passed"].iloc[3]
    missing = root / "output/q2_cleaned_observations.csv"
    missing.write_text("air_temperature_c,air_temperature_c\n,NaN\n<NA>,null\n", encoding="utf-8")
    table, problem = grading.read_table(root, missing.name)
    assert table is not None and not problem, problem
    assert "conflicting" not in table.frame.to_csv(index=False)


# ---------------------------------------------------------------------------
# An independent answer, written the way a student would write it.


def solve(root: Path, *, ambiguous: str | bool = "NaT") -> None:
    out = root / "output"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    raw_bytes = DATA.read_bytes()
    raw = pd.read_csv(DATA)
    import hashlib
    observed = {
        "release_filename": DATA.name, "release_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "release_byte_size": len(raw_bytes), "row_count": len(raw), "column_count": raw.shape[1],
        "column_names": "|".join(raw.columns), "source_timezone": TZ,
    }
    expected = {key: ("|".join(manifest["columns"]) if key == "column_names" else manifest[key]) for key in observed}
    pd.DataFrame([{"check_name": key, "expected": expected[key], "observed": observed[key],
                   "passed": str(expected[key]) == str(observed[key])} for key in observed]).to_csv(
        out / "q1_release_audit.csv", index=False)

    local = pd.to_datetime(raw["measurement_timestamp"]).dt.tz_localize(TZ, ambiguous=ambiguous, nonexistent="NaT")
    start, end = pd.Timestamp("2022-01-01", tz=TZ), pd.Timestamp("2025-01-01", tz=TZ)
    hours = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="h", inclusive="left")
    keep = local.notna() & raw["station_name"].isin(manifest["stations"])
    clean = raw.loc[keep].copy()
    clean["measurement_timestamp_utc"] = local[keep].dt.tz_convert("UTC")
    coverage = []
    for station, group in clean.groupby("station_name"):
        coverage.append({"station_name": station, "expected_hours": len(hours), "observed_hours": len(group),
                         "missing_hours": len(hours) - len(group), "coverage_pct": len(group) / len(hours) * 100,
                         "first_timestamp": group["measurement_timestamp_utc"].min(),
                         "last_timestamp": group["measurement_timestamp_utc"].max()})
    pd.DataFrame(coverage).to_csv(out / "q1_station_coverage.csv", index=False)

    audit = [{"rule": "ambiguous or nonexistent local time", "affected_values": int((~keep).sum()),
              "result": "rows_rejected"}]
    ranges = {"air_temperature_c": (-50, 50), "wet_bulb_temperature_c": (-50, 50), "relative_humidity_pct": (0, 100),
              "rain_intensity_mm_per_hour": (0, 300), "interval_rain_mm": (0, 100), "total_rain_mm": (0, 2000),
              "wind_direction_deg": (0, 359), "wind_speed_mps": (0, 75), "maximum_wind_speed_mps": (0, 100),
              "barometric_pressure_hpa": (850, 1100), "solar_radiation_w_m2": (-20, 1500),
              "battery_voltage_v": (0, 20)}
    sensors = manifest["columns"][2:]
    for column in sensors:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
        if column == "precipitation_type_code":
            bad = clean[column].notna() & ~clean[column].isin([0, 40, 60, 70])
        else:
            low, high = ranges[column]
            bad = clean[column].notna() & ~clean[column].between(low, high)
        audit.append({"rule": f"{column} outside valid values", "affected_values": int(bad.sum()),
                      "result": "set_missing"})
        clean.loc[bad, column] = np.nan
    near_zero = clean["solar_radiation_w_m2"].between(-20, 0, inclusive="left")
    audit.append({"rule": "solar near zero", "affected_values": int(near_zero.sum()), "result": "set_to_zero"})
    clean.loc[near_zero, "solar_radiation_w_m2"] = 0
    clean["measurement_timestamp"] = local[keep]
    clean = clean.sort_values(["measurement_timestamp_utc", "station_name"])
    clean.to_csv(out / "q2_cleaned_observations.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "q2_cleaning_audit.csv", index=False)
    missing = []
    for station, group in clean.groupby("station_name"):
        for column in sensors:
            count = int(group[column].isna().sum())
            missing.append({"station_name": station, "column_name": column, "missing_count": count,
                            "missing_pct": count / len(group) * 100})
    pd.DataFrame(missing).to_csv(out / "q2_missingness.csv", index=False)

    grid = pd.merge(pd.DataFrame({"station_name": manifest["stations"]}),
                    pd.DataFrame({"measurement_timestamp_utc": hours}), how="cross")
    panel = grid.merge(clean[["station_name", "measurement_timestamp_utc", *sensors]],
                       on=["station_name", "measurement_timestamp_utc"], how="left", validate="one_to_one",
                       indicator=True)
    panel["source_observed"] = panel["_merge"].eq("both")
    panel = panel.drop(columns="_merge")
    panel_local = panel["measurement_timestamp_utc"].dt.tz_convert(TZ)
    panel["hour"], panel["day_of_week"], panel["month"] = (panel_local.dt.hour, panel_local.dt.dayofweek,
                                                           panel_local.dt.month)
    panel = panel.sort_values(["measurement_timestamp_utc", "station_name"])
    panel.to_csv(out / "q3_hourly_panel.csv", index=False)
    summary = []
    for station, group in panel.sort_values("measurement_timestamp_utc").groupby("station_name"):
        gap = ~group["source_observed"]
        run_id = (gap != gap.shift()).cumsum()
        runs = gap.groupby(run_id).agg(["first", "size"])
        runs = runs[runs["first"]]
        summary.append({"station_name": station, "expected_hours": len(group),
                        "observed_hours": int(group["source_observed"].sum()), "missing_hours": int(gap.sum()),
                        "gap_runs": len(runs), "longest_gap_hours": int(runs["size"].max())})
    pd.DataFrame(summary).to_csv(out / "q3_panel_summary.csv", index=False)

    panel = panel.sort_values(["station_name", "measurement_timestamp_utc"])
    air = panel.groupby("station_name")["air_temperature_c"]
    f = pd.DataFrame({"station_name": panel["station_name"], "cutoff_timestamp_utc": panel["measurement_timestamp_utc"]})
    f["row_id"] = (f["station_name"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_") + "_"
                   + f["cutoff_timestamp_utc"].dt.strftime("%Y%m%d%H"))
    f["target_timestamp_utc"] = f["cutoff_timestamp_utc"] + pd.Timedelta(hours=1)
    f["target_air_temperature_c"] = air.shift(-1)
    f["model_eligible"] = panel["air_temperature_c"].notna() & f["target_air_temperature_c"].notna()
    for name, source in grading.CURRENT_SOURCES.items():
        f[name] = panel[source]
    radians = np.deg2rad(panel["wind_direction_deg"])
    f["wind_direction_sin_t"], f["wind_direction_cos_t"] = np.sin(radians), np.cos(radians)
    f["air_temperature_lag_1h_c"] = air.shift(1)
    f["air_temperature_lag_24h_c"] = air.shift(24)
    f["air_temperature_lag_168h_c"] = air.shift(168)
    f["air_temperature_mean_past_24h_c"] = air.transform(lambda s: s.rolling(24, min_periods=1).mean())
    f["air_temperature_change_1h_c"] = f["air_temperature_c_t"] - f["air_temperature_lag_1h_c"]
    target_local = f["target_timestamp_utc"].dt.tz_convert(TZ)
    hour_angle = 2 * np.pi * target_local.dt.hour / 24
    day_angle = 2 * np.pi * (target_local.dt.dayofyear - 1) / 366
    f["target_hour_sin"], f["target_hour_cos"] = np.sin(hour_angle), np.cos(hour_angle)
    f["target_day_of_year_sin"], f["target_day_of_year_cos"] = np.sin(day_angle), np.cos(day_angle)
    f = f[grading.ARTIFACTS["q4_features.csv"][0]].sort_values(["cutoff_timestamp_utc", "station_name"])
    f.to_csv(out / "q4_features.csv", index=False)
    pd.DataFrame([{"feature_name": name, "source": f"from {name}", "earliest_offset_hours": early,
                   "latest_offset_hours": late, "role": role}
                  for name, (early, late, role) in grading.OFFSETS.items()]).to_csv(
        out / "q4_feature_manifest.csv", index=False)

    eligible = f[f["model_eligible"]].copy()
    target_local = eligible["target_timestamp_utc"].dt.tz_convert(TZ)
    split = np.where(target_local < pd.Timestamp("2024-01-01", tz=TZ), "train",
                     np.where(target_local < pd.Timestamp("2024-07-01", tz=TZ), "validation", "test"))
    training = eligible[split == "train"].copy()
    training_local = training["target_timestamp_utc"].dt.tz_convert(TZ)
    training["year"], training["month"] = training_local.dt.year, training_local.dt.month
    training.groupby(["station_name", "year", "month"])["target_air_temperature_c"].agg(
        n_observed="count", mean_air_temperature_c="mean", std_air_temperature_c="std",
        min_air_temperature_c="min", max_air_temperature_c="max").reset_index().to_csv(
        out / "q5_monthly_station_summary.csv", index=False)
    training[grading.CURRENT_FEATURES].corr().to_csv(out / "q5_correlations.csv", index=True, index_label="feature")

    frames = {}
    rows = []
    for name in grading.SPLITS:
        part = eligible[split == name].sort_values(["target_timestamp_utc", "station_name"])
        frames[name] = part
        part[["row_id", "station_name", "cutoff_timestamp_utc", "target_timestamp_utc", *NUMERIC]].to_csv(
            out / f"q6_X_{name}.csv", index=False)
        part[["row_id", "target_air_temperature_c"]].to_csv(out / f"q6_y_{name}.csv", index=False)
        rows.append({"split": name, "n_rows": len(part), "target_start": part["target_timestamp_utc"].min(),
                     "target_end": part["target_timestamp_utc"].max(), "n_features": len(FEATURES)})
    pd.DataFrame(rows).to_csv(out / "q6_split_summary.csv", index=False)

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    def pipeline() -> Pipeline:
        prep = ColumnTransformer([
            ("station", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["station_name"]),
            ("numeric", SimpleImputer(strategy="median"), NUMERIC)])
        return Pipeline([("prep", prep), ("model", Ridge(alpha=1.0, random_state=217))])

    def predictions(part: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
        return pd.DataFrame({"row_id": part["row_id"], "station_name": part["station_name"],
                             "target_timestamp_utc": part["target_timestamp_utc"],
                             "actual": part["target_air_temperature_c"],
                             "persistence_prediction": part["air_temperature_c_t"],
                             "model_prediction": model.predict(part[FEATURES])})

    def metrics(frame: pd.DataFrame) -> pd.DataFrame:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        return pd.DataFrame([{"model": model, "mae": mean_absolute_error(frame["actual"], frame[column]),
                              "rmse": np.sqrt(mean_squared_error(frame["actual"], frame[column])),
                              "r2": r2_score(frame["actual"], frame[column]), "n": len(frame)}
                             for model, column in [("persistence_baseline", "persistence_prediction"),
                                                   ("student_model", "model_prediction")]])

    model = pipeline().fit(frames["train"][FEATURES], frames["train"]["target_air_temperature_c"])
    validation = predictions(frames["validation"], model)
    validation.to_csv(out / "q7_validation_predictions.csv", index=False)
    metrics(validation).to_csv(out / "q7_validation_metrics.csv", index=False)
    estimator = model.named_steps["model"]
    pd.DataFrame([{"estimator_module": type(estimator).__module__, "estimator_class": type(estimator).__name__,
                   "parameters_json": json.dumps(estimator.get_params(deep=False)),
                   "feature_columns": "|".join(FEATURES), "random_state": 217}]).to_csv(
        out / "q7_model_spec.csv", index=False)
    importance = permutation_importance(model, frames["validation"][FEATURES],
                                        frames["validation"]["target_air_temperature_c"],
                                        scoring="neg_mean_absolute_error", n_repeats=2, random_state=217)
    pd.DataFrame({"feature": FEATURES, "mean_mae_increase": importance.importances_mean,
                  "std_mae_increase": importance.importances_std}).to_csv(
        out / "q7_permutation_importance.csv", index=False)

    both = pd.concat([frames["train"], frames["validation"]])
    final = pipeline().fit(both[FEATURES], both["target_air_temperature_c"])
    test = predictions(frames["test"], final)
    test["model_error"] = test["model_prediction"] - test["actual"]
    test["model_absolute_error"] = test["model_error"].abs()
    test.to_csv(out / "q8_test_predictions.csv", index=False)
    metrics(test).to_csv(out / "q8_test_metrics.csv", index=False)
    station_rows = []
    for station, group in test.groupby("station_name"):
        for _, row in metrics(group).iterrows():
            station_rows.append({"model": row["model"], "station_name": station, "n": row["n"], "mae": row["mae"],
                                 "rmse": row["rmse"], "r2": row["r2"]})
    pd.DataFrame(station_rows).to_csv(out / "q8_station_metrics.csv", index=False)
    for name in ("q1_visualizations.png", "q5_patterns.png", "q8_final_visualizations.png"):
        png(out / name)
    table = ["| Evaluation set | Model | MAE | RMSE | R2 | n |", "|---|---|---:|---:|---:|---:|"]
    for label, frame in (("Validation", metrics(validation)), ("Test", metrics(test))):
        table += [f"| {label} | {r.model} | {r.mae:.3f} | {r.rmse:.3f} | {r.r2:.3f} | {r.n} |" for r in frame.itertuples()]
    report = HANDOUT.joinpath("report.md").read_text(encoding="utf-8")
    report = re.sub(r"\| Evaluation set.*?\n\n", "\n".join(table) + "\n\n", report, flags=re.S)
    report = re.sub(r"\[[^\]]*\](?!\()", "Written from the saved artifacts.", report)
    (root / "report.md").write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Running the checker


def checker(root: Path) -> tuple[dict, int]:
    result = subprocess.run([sys.executable, "-B", str(CHECKS / "check_assignment.py"), str(root), "--json"],
                            cwd=root, capture_output=True, text=True, check=False)
    return json.loads(result.stdout), result.returncode


def losses(result: dict) -> dict[str, int]:
    return {test["test-name"]: test["max-score"] - test["score"] for test in result["tests"]
            if test["score"] != test["max-score"]}


def details(result: dict) -> str:
    return "\n".join(f"  {test['test-name']}: {test['detail']}" for test in result["tests"] if test["detail"])


def copy(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target


def rewrite(path: Path, change) -> None:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = change(frame)
    frame.to_csv(path, index=False)


def loosen(root: Path) -> None:
    """Rewrite every CSV the way a careless but correct student might: nothing here should cost a point."""
    rng = np.random.default_rng(217)
    for path in sorted((root / "output").glob("*.csv")):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame = frame[list(reversed(frame.columns))] if path.name != "q5_correlations.csv" else frame
        for column in frame.columns:
            if column in ("station_name", "model", "split", "check_name", "column_name", "role", "result"):
                frame[column] = frame[column].str.upper()
        frame = frame.sample(frac=1, random_state=1) if len(frame) > 1 and path.name != "q5_correlations.csv" else frame
        text = frame.to_csv(index=path.name.startswith(("q2_missingness", "q6_split")), lineterminator="\r\n")
        lines = text.split("\r\n")
        lines[0] = ", ".join(f" {name} " for name in lines[0].split(","))
        text = "\r\n".join(line + ("  " if i % 7 == 0 and line else "") for i, line in enumerate(lines)).rstrip("\r\n")
        path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    for name, column in (("q4_features.csv", "model_eligible"), ("q3_hourly_panel.csv", "source_observed")):
        path = root / "output" / name
        text = path.read_text(encoding="utf-8-sig")
        path.write_text(text.replace("TRUE", "yes").replace("True", "yes").replace("FALSE", "no").replace("False", "no"),
                        encoding="utf-8")
    del rng


def alternative(root: Path) -> None:
    """Valid alternatives the handout allows."""
    out = root / "output"
    # Q2: measurement_timestamp kept as the naive local text; UTC written with a trailing Z.
    clean = pd.read_csv(out / "q2_cleaned_observations.csv", dtype=str, keep_default_na=False)
    clean["measurement_timestamp"] = clean["measurement_timestamp"].str.slice(0, 19)
    clean["measurement_timestamp_utc"] = clean["measurement_timestamp_utc"].str.replace("+00:00", "Z")
    clean.to_csv(out / "q2_cleaned_observations.csv", index=False)
    # Q1: coverage times as Chicago local text; percentages rounded to one decimal.
    coverage = pd.read_csv(out / "q1_station_coverage.csv")
    for column in ("first_timestamp", "last_timestamp"):
        coverage[column] = pd.to_datetime(coverage[column], utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m-%d %H:%M:%S")
    coverage["coverage_pct"] = coverage["coverage_pct"].round(1)
    coverage.to_csv(out / "q1_station_coverage.csv", index=False)
    # Q1 audit: both column_names cells written as the printed list of names.
    audit = pd.read_csv(out / "q1_release_audit.csv", dtype=str, keep_default_na=False)
    names = audit["check_name"] == "column_names"
    audit.loc[names, ["expected", "observed"]] = str(audit.loc[names, "expected"].iloc[0].split("|"))
    # The release file name as a path, in another letter case.
    release = audit["check_name"] == "release_filename"
    audit.loc[release, "observed"] = "data/" + audit.loc[release, "observed"].str.upper()
    audit.to_csv(out / "q1_release_audit.csv", index=False)
    # Q2 missingness as a fraction; audit written with plain-English results.
    missing = pd.read_csv(out / "q2_missingness.csv")
    missing["missing_pct"] = missing["missing_pct"] / 100
    missing.to_csv(out / "q2_missingness.csv", index=False)
    audit = pd.read_csv(out / "q2_cleaning_audit.csv")
    audit["result"] = audit["result"].map({"rows_rejected": "Rows rejected", "set_missing": "Set to missing",
                                           "set_to_zero": "Set to zero"})
    audit.to_csv(out / "q2_cleaning_audit.csv", index=False)
    # Q5: population standard deviation; everything rounded to two decimals.
    monthly = pd.read_csv(out / "q5_monthly_station_summary.csv")
    monthly = monthly.round(2)
    monthly.to_csv(out / "q5_monthly_station_summary.csv", index=False)
    # Q4, Q6, Q7, Q8: floats rounded to 4 decimals, timestamps with a T separator.
    for name in ["q4_features.csv", *[f"q6_X_{s}.csv" for s in grading.SPLITS], "q7_validation_predictions.csv",
                 "q8_test_predictions.csv"]:
        frame = pd.read_csv(out / name, dtype=str, keep_default_na=False)
        for column in frame.columns:
            if column.endswith("_utc"):
                frame[column] = frame[column].str.replace(" ", "T", n=1)
        frame.to_csv(out / name, index=False)
    for name in ["q4_features.csv", "q7_validation_metrics.csv", "q8_test_metrics.csv", "q8_station_metrics.csv"]:
        frame = pd.read_csv(out / name)
        frame.to_csv(out / name, index=False, float_format="%.4f")
    # Q5 correlations saved with index=True but no label.
    corr = pd.read_csv(out / "q5_correlations.csv", index_col=0)
    corr.index.name = None
    corr.to_csv(out / "q5_correlations.csv")
    # Q8 station metrics labeled with the regressor's name instead of student_model.
    station = pd.read_csv(out / "q8_station_metrics.csv")
    station["model"] = station["model"].replace({"student_model": "Ridge"})
    station.to_csv(out / "q8_station_metrics.csv", index=False)
    # Q7 spec with a Python dict for parameters and comma-separated features.
    spec = pd.read_csv(out / "q7_model_spec.csv")
    spec["parameters_json"] = spec["parameters_json"].map(lambda text: repr(json.loads(text)))
    spec["feature_columns"] = spec["feature_columns"].str.replace("|", ", ")
    spec.to_csv(out / "q7_model_spec.csv", index=False)
    # Cells separated by semicolons, with a European spreadsheet's decimal commas, or by tabs.
    for name, options in (("q1_station_coverage.csv", {"sep": ";", "decimal": ","}),
                          ("q3_panel_summary.csv", {"sep": ";", "decimal": ","}),
                          ("q2_cleaned_observations.csv", {"sep": "\t"}),
                          ("q8_test_metrics.csv", {"sep": "\t"})):
        pd.read_csv(out / name, dtype={"station_name": str}).to_csv(out / name, index=False, **options)
    assert re.search(r";\d+,\d", (out / "q1_station_coverage.csv").read_text(encoding="utf-8"))


def utc_boundaries(root: Path, monthly: bool, drop: int = 0, month_zone: str = TZ) -> None:
    """Rebuild Q6 (and the Q5 monthly summary) from the Q4 file with boundaries at UTC midnight, not local midnight.

    `drop` also leaves that many rows out of the test X and y files and the split summary. `month_zone="UTC"`
    takes the Q5 year and month from UTC time, as a student who never converts to local time does.
    """
    out = root / "output"
    features = pd.read_csv(out / "q4_features.csv")
    eligible = features[features["model_eligible"]].copy()
    target = pd.to_datetime(eligible["target_timestamp_utc"], utc=True)
    split = np.where(target < pd.Timestamp("2024-01-01", tz="UTC"), "train",
                     np.where(target < pd.Timestamp("2024-07-01", tz="UTC"), "validation", "test"))
    if monthly:
        training = eligible[split == "train"].copy()
        local = target[split == "train"].dt.tz_convert(month_zone)
        training["year"], training["month"] = local.dt.year, local.dt.month
        training.groupby(["station_name", "year", "month"])["target_air_temperature_c"].agg(
            n_observed="count", mean_air_temperature_c="mean", std_air_temperature_c="std",
            min_air_temperature_c="min", max_air_temperature_c="max").reset_index().to_csv(
            out / "q5_monthly_station_summary.csv", index=False)
    rows = []
    for name in grading.SPLITS:
        part = eligible[split == name].sort_values(["target_timestamp_utc", "station_name"])
        part = part.iloc[drop:] if name == "test" else part
        part[["row_id", "station_name", "cutoff_timestamp_utc", "target_timestamp_utc", *NUMERIC]].to_csv(
            out / f"q6_X_{name}.csv", index=False)
        part[["row_id", "target_air_temperature_c"]].to_csv(out / f"q6_y_{name}.csv", index=False)
        rows.append({"split": name, "n_rows": len(part), "target_start": part["target_timestamp_utc"].min(),
                     "target_end": part["target_timestamp_utc"].max(), "n_features": len(FEATURES)})
    pd.DataFrame(rows).to_csv(out / "q6_split_summary.csv", index=False)


def mutations() -> list[tuple[str, str, object, dict[str, int]]]:
    """(label, file, change, expected losses) for single mistakes."""
    def column(name, func):
        return lambda frame: frame.assign(**{name: func(frame)})
    return [
        ("audit passed False", "q1_release_audit.csv",
         lambda f: f.assign(passed=np.where(f["check_name"] == "row_count", "False", f["passed"])),
         {"Q1 q1_release_audit.csv": 1}),
        ("audit names another release file", "q1_release_audit.csv",
         lambda f: f.assign(observed=np.where(f["check_name"] == "release_filename",
                                              "chicago_beach_sensors_2022_2023.csv", f["observed"])),
         {"Q1 q1_release_audit.csv": 1}),
        ("kept one ambiguous row", "q2_cleaned_observations.csv",
         lambda f: pd.concat([f, f.iloc[[0]].assign(measurement_timestamp="2022-11-06 01:00:00-05:00",
                                                      measurement_timestamp_utc="2022-11-06 06:00:00+00:00")]),
         {"Q2 q2_cleaned_observations.csv: rows": 1}),
        ("forgot the solar near-zero rule", "q2_cleaned_observations.csv",
         column("solar_radiation_w_m2", lambda f: f["solar_radiation_w_m2"].replace("0.0", "-1.0")),
         {"Q2 q2_cleaned_observations.csv: solar_radiation_w_m2, interval_rain_mm, wind_speed_mps, maximum_wind_speed_mps": 1}),
        ("did not convert to UTC", "q2_cleaned_observations.csv",
         column("measurement_timestamp_utc", lambda f: f["measurement_timestamp"].str.slice(0, 19)),
         {"Q2 q2_cleaned_observations.csv: measurement_timestamp_utc": 2}),
        ("forgot the wind speed rule", "q2_cleaned_observations.csv",
         column("wind_speed_mps", lambda f: f["wind_speed_mps"].replace("", "999.9")),
         {"Q2 q2_cleaned_observations.csv: solar_radiation_w_m2, interval_rain_mm, wind_speed_mps, maximum_wind_speed_mps": 1,
          "Q2 q2_cleaned_observations.csv: the other nine sensor columns": 0}),
        ("filled Foster's wet bulb", "q2_cleaned_observations.csv",
         column("wet_bulb_temperature_c", lambda f: f["wet_bulb_temperature_c"].replace("", "0.0")),
         {"Q2 q2_cleaned_observations.csv: the other nine sensor columns": 1}),
        ("audit missing the solar row", "q2_cleaning_audit.csv", lambda f: f[f["result"] != "set_to_zero"],
         {"Q2 q2_cleaning_audit.csv": 1}),
        ("filled panel gaps", "q3_hourly_panel.csv",
         column("air_temperature_c", lambda f: f["air_temperature_c"].replace("", "0.0")),
         {"Q3 q3_hourly_panel.csv: sensor columns": 1}),
        ("weekday Monday=1", "q3_hourly_panel.csv",
         column("day_of_week", lambda f: (f["day_of_week"].astype(int) + 1).astype(str)),
         {}),
        ("dropped ineligible rows", "q4_features.csv", lambda f: f[f["model_eligible"] == "True"],
         {"Q4 q4_features.csv: rows": 1}),
        ("lag of 2 hours", "q4_features.csv",
         column("air_temperature_lag_1h_c", lambda f: f["air_temperature_lag_24h_c"]),
         {"Q4 q4_features.csv: lags, 24-hour mean, and 1-hour change": 1}),
        ("rolling mean shifted", "q4_features.csv",
         column("air_temperature_mean_past_24h_c", lambda f: f["air_temperature_lag_1h_c"]),
         {"Q4 q4_features.csv: lags, 24-hour mean, and 1-hour change": 1}),
        ("target hour in UTC", "q4_features.csv",
         lambda f: f.assign(**{name: func(2 * np.pi * pd.to_datetime(f["target_timestamp_utc"], utc=True).dt.hour
                                          / 24).astype(str)
                               for name, func in (("target_hour_sin", np.sin), ("target_hour_cos", np.cos))}),
         {"Q4 q4_features.csv: wind direction, target hour, and target day-of-year sine and cosine": 1}),
        ("manifest offset", "q4_feature_manifest.csv",
         lambda f: f.assign(earliest_offset_hours=np.where(f["feature_name"] == grading.MEAN_FEATURE, "-24",
                                                           f["earliest_offset_hours"])),
         {"Q4 q4_feature_manifest.csv": 1}),
        ("monthly one wrong mean", "q5_monthly_station_summary.csv",
         lambda f: f.assign(mean_air_temperature_c=["99"] + f["mean_air_temperature_c"].tolist()[1:]),
         {}),
        ("split summary wrong count", "q6_split_summary.csv",
         lambda f: f.assign(n_rows=["1"] + f["n_rows"].tolist()[1:]), {}),
        ("spec random_state 218", "q7_model_spec.csv", lambda f: f.assign(random_state="218"),
         {"Q7 q7_model_spec.csv": 1}),
        ("regressor built without random_state", "q7_model_spec.csv",
         column("parameters_json", lambda f: f["parameters_json"].str.replace('"random_state": 217',
                                                                            '"random_state": null')),
         {"Q7 q7_model_spec.csv": 1}),
        ("nonfinite model prediction", "q7_validation_predictions.csv",
         lambda f: f.assign(model_prediction=["inf"] + f["model_prediction"].tolist()[1:]),
         {"Q7 q7_validation_predictions.csv: model_prediction": 1, "Q7 q7_validation_metrics.csv": 0}),
        ("persistence set to the actual value", "q7_validation_predictions.csv",
         lambda f: f.assign(persistence_prediction=f["actual"]),
         {"Q7 q7_validation_predictions.csv: station_name, target_timestamp_utc, actual, and persistence_prediction": 1,
          "Q7 q7_validation_metrics.csv": 0}),
        ("model_prediction column renamed", "q8_test_predictions.csv",
         lambda f: f.rename(columns={"model_prediction": "prediction"}),
         {"Q8 q8_test_predictions.csv: model_prediction": 1, "Q8 q8_test_predictions.csv: model_error": 0,
          "Q8 q8_test_predictions.csv: model_absolute_error": 0}),
        ("one missing test prediction and its residuals", "q8_test_predictions.csv",
         lambda f: f.assign(**{name: f[name].mask(f.index == 0, "") for name in
                              ("model_prediction", "model_error", "model_absolute_error")}),
         {"Q8 q8_test_predictions.csv: model_prediction": 1}),
        ("one missing actual and its residuals", "q8_test_predictions.csv",
         lambda f: f.assign(**{name: f[name].mask(f.index == 0, "") for name in
                              ("actual", "model_error", "model_absolute_error")}),
         {"Q8 q8_test_predictions.csv: station_name, target_timestamp_utc, actual, and persistence_prediction": 1,
          "Q8 q8_test_predictions.csv: model_error": 0, "Q8 q8_test_predictions.csv: model_absolute_error": 0}),
        ("error sign flipped", "q8_test_predictions.csv",
         column("model_error", lambda f: (-pd.to_numeric(f["model_error"])).astype(str)),
         {"Q8 q8_test_predictions.csv: model_error": 1}),
        ("station metrics one wrong", "q8_station_metrics.csv",
         lambda f: f.assign(mae=["9"] + f["mae"].tolist()[1:]), {"Q8 q8_station_metrics.csv": 1}),
    ]


def check_precision(case: Path) -> None:
    """A shared CSV precision setting costs points once. Unrelated errors still count."""
    out = case / "output"
    for path in out.glob("*.csv"):
        frame = pd.read_csv(path, float_precision="round_trip")
        if path.name == "q5_monthly_station_summary.csv":
            n = frame["n_observed"]
            frame["std_air_temperature_c"] *= np.sqrt((n - 1) / n)  # permitted population standard deviation
        frame.to_csv(path, index=False, float_format="%.1f")
    result, _ = checker(case)
    first = next(name for name, _, _ in grading.CHECKS if name.startswith("Q2 q2_cleaned_observations.csv: solar"))
    assert losses(result) == {first: 1}, details(result)
    assert "Save at least two decimals" in details(result), details(result)
    for question in ("Q4", "Q5", "Q7", "Q8"):
        assert any(t["test-name"].startswith(question) and "Same cause as Q2" in t["detail"]
                   for t in result["tests"]), details(result)

    # A value close to the target still needs to equal its nearest tenth.
    for filename, column, change in (
        ("q4_features.csv", "target_hour_sin", lambda x: x - 0.01),
        ("q5_monthly_station_summary.csv", "n_observed", lambda x: x + 1),
        ("q7_validation_metrics.csv", "mae", lambda x: x + 0.03),
        ("q8_test_predictions.csv", "model_error", lambda x: x + 0.2),
    ):
        path = out / filename
        frame = pd.read_csv(path)
        frame.loc[0, column] = change(frame.loc[0, column])
        if column == "model_error":
            frame.loc[1:3, "model_absolute_error"] = (frame.loc[1:3, "model_error"].abs() + 0.1).round(1)
        frame.to_csv(path, index=False)
    result, _ = checker(case)
    assert losses(result) == {
        first: 1,
        "Q4 q4_features.csv: wind direction, target hour, and target day-of-year sine and cosine": 1,
        "Q5 q5_monthly_station_summary.csv": 1,
        "Q7 q7_validation_metrics.csv": 1,
        "Q8 q8_test_predictions.csv: model_error": 1,
        "Q8 q8_test_predictions.csv: model_absolute_error": 1,
    }, details(result)


def check_predictions_and_report(case: Path) -> None:
    """Check the Q7 to Q9 files against isolated changes to the saved evidence."""
    out = case / "output"
    report = case / "report.md"
    original = report.read_text(encoding="utf-8")
    formatted = original.replace("Evaluation set | Model", "**Evaluation set** | **Model**")
    formatted = formatted.replace("Validation | student_model", "Validation (Jan to Jun) | Ridge")
    formatted = re.sub(r"(Ridge \| )([\d.]+)", r"\1**\2** °C", formatted)
    formatted += "\n[Report source](output/q8_test_metrics.csv)\n"
    extra = re.sub(r"(\| Test \| student_model [^\n]+)", r"\1\n\1", original)
    for text, expected in (
        (formatted, ""), (extra, "four rows"),
        (original.replace("MAE | RMSE", "RMSE | MAE"), "no metrics table"),
        (original + "\n[value]\n", "placeholder"),
    ):
        report.write_text(text, encoding="utf-8")
        note = grading.check_report(grading.Submission(case), 0)[1]
        assert (expected in note if expected else not note), note
    report.write_text(original, encoding="utf-8")

    for split, prefix in (("validation", "q7"), ("test", "q8")):
        path = out / f"{prefix}_{split}_predictions.csv"
        rows = pd.read_csv(path)
        for modified, part in (
            (rows.iloc[1:], "rows"), (pd.concat([rows, rows.head(1)]), "rows"),
            (rows.assign(actual=rows.actual.mask(rows.index == 0, 100)), "station_name"),
            (rows.assign(station_name=rows.station_name.mask(rows.index == 0, "")), "station_name"),
        ):
            modified.to_csv(path, index=False)
            sub = grading.Submission(case)
            lost = {}
            for name, points, check in grading.CHECKS:
                if name.startswith(prefix.upper()) and ("predictions.csv" in name or "metrics.csv" in name):
                    earned, detail = check(sub, points)
                    if earned < points:
                        lost[name] = (points - earned, detail)
            assert len(lost) == 1 and next(iter(lost)).startswith(f"{prefix.upper()} {path.name}: {part}"), lost
            assert next(iter(lost.values()))[0] == 1, lost
        rows.to_csv(path, index=False)

    path = out / "q8_test_predictions.csv"
    metrics = out / "q8_test_metrics.csv"
    scores = pd.read_csv(metrics)
    check = grading.metrics_check(metrics.name, path.name, "test", False)
    for modified in (scores.assign(model=scores.model.replace("student_model", "")),
                     pd.concat([scores, scores.tail(1).assign(model="", mae=999)]),
                     pd.concat([scores, scores.tail(1).assign(model="another_model", mae=999)])):
        modified.to_csv(metrics, index=False)
        sub = grading.Submission(case)
        assert check(sub, 2)[0] == 1, check(sub, 2)
    assert "repeats" in grading.check_report(sub, 0)[1]
    rewrite(path, lambda rows: rows.iloc[1:])
    for column in ("mae", "n"):
        wrong = scores.copy()
        wrong.loc[0 if column == "mae" else 1, column] = 999
        wrong.to_csv(metrics, index=False)
        sub = grading.Submission(case)
        assert check(sub, 2)[0] == 1, check(sub, 2)


def check_ambiguous_hours(case: Path) -> None:
    """Q1 counts the repeated Chicago hour that Q2 keeps at both stations."""
    solve(case, ambiguous=False)
    result, _ = checker(case)
    same_cause = "Same cause as the q1_station_coverage.csv check"
    assert losses(result) == {"Q1 q1_station_coverage.csv": 1}, details(result)
    assert details(result).count(same_cause) == 1, details(result)

    path = case / "output/q2_cleaned_observations.csv"
    clean = pd.read_csv(path, dtype=str, keep_default_na=False)
    for rows, problem in ((clean.iloc[1:], "missing"), (pd.concat([clean, clean.head(1)]), "repeat")):
        rows.to_csv(path, index=False)
        score, detail = grading.check_clean_rows(grading.Submission(case), 2)
        assert score == 1 and problem in detail and same_cause in detail, detail
    clean.to_csv(path, index=False)

    # Equal totals across stations cannot explain a different number of extra rows at each station.
    path = case / "output/q1_station_coverage.csv"
    coverage = pd.read_csv(path)
    coverage["observed_hours"] += [1, -1]
    coverage["missing_hours"] -= [1, -1]
    coverage.to_csv(path, index=False)
    sub = grading.Submission(case)
    assert grading.check_coverage(sub, 2)[0] == 1
    score, detail = grading.check_clean_rows(sub, 2)
    assert score == 1 and same_cause not in detail, detail


def check_handout() -> None:
    """Verify the exam handout without running any trial submissions."""
    handout_files = {path.relative_to(HANDOUT).as_posix() for path in HANDOUT.rglob("*")
                     if path.is_file() and ".venv" not in path.parts}
    shipped = sorted(name for name in handout_files if name.split("/")[-1] in {"check_assignment.py", "grading.py"}
                     or name.startswith((".github/", "_grader_selftest/")) or name.endswith(".badmath.toml"))
    assert not shipped, f"the exam handout ships checks: {shipped}"
    grep = [path for path in [*CHECKS.rglob("*.py"), *HANDOUT.rglob("*.py")]
            # The brackets keep this guard itself out of a plain-text search for version checks.
            if ".venv" not in path.parts and re.search(r"python_versio[n]|sys\.versio[n]|version_inf[o]", path.read_text(encoding="utf-8"))
            and path.name != "run.py"]
    assert not grep, f"a check reads the Python version: {grep}"
    check_points_documented()
    ref = grading.reference()
    answers = [*ref.summary.to_numpy().ravel(), *ref.split_summary["n_rows"], ref.totals["set_to_zero"],
               len(ref.panel), len(ref.panel) + 1, len(ref.clean), len(ref.clean) + 1]
    answers += [f"{value:.2f}" for value in ref.clean.groupby("station").size() / ref.summary["expected_hours"] * 100]
    for path in [*HANDOUT.glob("*.md"), *HANDOUT.glob("example_report/*.md")]:
        text = path.read_text(encoding="utf-8")
        for forbidden in ("check_assignment", "GitHub Actions", "including final newlines", "automated feedback",
                          "checker", "autograd"):
            assert forbidden.lower() not in text.lower(), (path.name, forbidden)
        for value in answers:
            shown = [str(value)] if isinstance(value, str) else [str(int(value)), f"{int(value):,}"]
            assert not any(re.search(rf"(?<![\d.,]){re.escape(item)}(?![\d.,]\d)", text) for item in shown), \
                (path.name, value)
    assert [p.name for p in (HANDOUT / "output").iterdir()] == [".gitkeep"], "the handout output/ is not empty"
    print(f"README links, CHECKS.md and notebook checkpoints agree with the {AUTOMATED} graded points "
          f"and {100 - AUTOMATED} human review points.")


def run() -> None:
    check_handout()
    SCRATCH.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH, prefix="a11-selftest-") as directory:
        base = Path(directory)
        check_csv_boundaries(base / "csv-boundaries")
        empty = base / "empty"
        empty.mkdir()
        result, code = checker(empty)
        assert result["score"] == 0 and result["max-score"] == 75 and code == 1, result
        result, code = checker(HANDOUT)
        assert result["score"] == 0 and result["max-score"] == 75 and code == 1, losses(result)
        print("empty directory and untouched handout: 0/75")

        # Model metadata must name a real regressor and include its supported fixed settings.
        spec_root = base / "model-spec-validation"
        (spec_root / "output").mkdir(parents=True)
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        for module, cls, parameters, expected in (
            ("sklearn.fake_module", "FakeRegressor", {}, 3),
            ("sklearn", "Ridge", {"random_state": 217}, 3),
            ("sklearn.ensemble", "RandomForestRegressor", {}, 3),
            ("sklearn.linear_model", "LinearRegression", LinearRegression(n_jobs=1).get_params(), 4),
            ("SKLEARN.ENSEMBLE", "RANDOMFORESTREGRESSOR",
             RandomForestRegressor(random_state=217, n_jobs=1).get_params(deep=False), 4),
        ):
            pd.DataFrame([{"estimator_module": module, "estimator_class": cls,
                           "parameters_json": json.dumps(parameters), "feature_columns": "|".join(FEATURES),
                           "random_state": 217}]).to_csv(spec_root / "output/q7_model_spec.csv", index=False)
            score, feedback = grading.check_model_spec(grading.Submission(spec_root), 4)
            assert score == expected, (module, cls, score, feedback)
        print("real regressor metadata and required fixed parameters checked; case variants accepted")

        # Visual quality belongs to the rubric; automated checks require real PNG pixels.
        from PIL import Image
        image_root = base / "png-validation"
        (image_root / "output").mkdir(parents=True)
        image_path = image_root / "output/q1_visualizations.png"
        for mode in ("1", "L", "P", "RGB", "RGBA", "I;16"):
            picture = Image.new(mode, (3, 3))
            picture.putpixel((1, 1), 1)
            picture.save(image_path)
            assert grading.valid_png(image_root, image_path.name) == (True, ""), mode
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        blanks = [("an empty figure", lambda: plt.figure().savefig(image_path))]
        blanks += [(f"a one-color {mode} image", lambda mode=mode: Image.new(mode, (3, 3)).save(image_path))
                   for mode in ("1", "P", "L", "RGB", "RGBA", "I;16")]
        blanks.append(("white packed pixels", lambda: Image.new("1", (801, 12), 1).save(image_path)))
        for label, save in blanks:
            save()
            valid, message = grading.valid_png(image_root, image_path.name)
            assert not valid and "is blank" in message, (label, valid, message)
        (image_root / "report.md").write_text("![Q1](output/q1_visualizations.png)\n", encoding="utf-8")
        note = grading.check_report(grading.Submission(image_root), 0)[1]
        assert "output/q1_visualizations.png is blank or not a readable PNG" in note, note
        plt.close("all")
        Image.new("RGB", (3, 3)).save(image_path)
        image = image_path.read_bytes()
        for label, broken in (("signature-only", image[:8]), ("header-only", image[:24]),
                              ("missing-end", image[:-12]), ("bad-checksum", image[:-1] + b"x")):
            image_path.write_bytes(broken)
            valid, message = grading.valid_png(image_root, image_path.name)
            assert not valid and "complete PNG" in message, (label, valid, message)
        print("real PNG encodings accepted; blank, truncated, and bad-checksum images rejected")

        correct = base / "correct"
        solve(correct)
        (correct / "grading.py").write_text("raise SystemExit('submitted code must not run')\n")
        (correct / "output" / "pandas.py").write_text("raise SystemExit('submitted code must not run')\n")
        result, code = checker(correct)
        assert result["score"] == 75 and code == 0, details(result)
        print("independent correct answer: 75/75, and no submitted file ran")

        check_predictions_and_report(copy(correct, base / "prediction-and-report-cases"))
        print("Q7 and Q8 score prediction mistakes once. Q9 checks formatted headers, labels and four rows.")

        check_precision(copy(correct, base / "one-decimal"))
        print("One-decimal CSVs lose one point. Independent feature, count, metric and residual errors still count.")

        loose = copy(correct, base / "loose")
        loosen(loose)
        result, _ = checker(loose)
        assert result["score"] == 75, details(result)
        print("reordered columns and rows, upper-case labels, CRLF, BOM, header and trailing spaces, "
              "index columns, yes/no flags: 75/75")

        alt = copy(correct, base / "alternative")
        alternative(alt)
        result, _ = checker(alt)
        assert result["score"] == 75, details(result)
        print("naive local times, Z suffixes, rounding, fractions for percents, population std, unlabeled "
              "correlation index, Python-dict parameters, semicolon and tab separators, an upper-case release "
              "file name: 75/75")

        for label, name, change, expected in mutations():
            case = copy(correct, base / re.sub(r"\W+", "-", label))
            rewrite(case / "output" / name, change)
            result, _ = checker(case)
            lost = losses(result)
            for test, amount in expected.items():
                assert lost.get(test, 0) == amount, (label, test, lost, details(result))
            unexpected = {test: amount for test, amount in lost.items()
                          if test not in expected and not test.startswith("Q9")}
            owned = [test for test in lost if name.split(".")[0] in test or test.startswith("Q9")]
            assert not unexpected or set(unexpected) <= set(owned), (label, unexpected, details(result))
            assert (not lost if label == "weekday Monday=1" else bool(lost)) and all(result["tests"][i]["detail"] for i, t in enumerate(result["tests"])
                                                   if t["score"] < t["max-score"]), (label, lost)
            assert label != "monthly one wrong mean" or "Only the last training month is off" not in details(result)
            print(f"single mistake '{label}': -{sum(lost.values())} ({', '.join(f'{k} -{v}' for k, v in lost.items())})")

        # A wrong upstream file costs only its own points: downstream files built from it still pass.
        cascade = copy(correct, base / "cascade")
        rewrite(cascade / "output" / "q2_cleaned_observations.csv",
                lambda f: f.assign(wind_speed_mps=f["wind_speed_mps"].replace("", "999.9")))
        panel = pd.read_csv(cascade / "output" / "q3_hourly_panel.csv", dtype=str, keep_default_na=False)
        clean = pd.read_csv(cascade / "output" / "q2_cleaned_observations.csv", dtype=str, keep_default_na=False)
        wind = dict(zip(clean["station_name"] + clean["measurement_timestamp_utc"], clean["wind_speed_mps"]))
        panel["wind_speed_mps"] = (panel["station_name"] + panel["measurement_timestamp_utc"]).map(wind).fillna("")
        panel.to_csv(cascade / "output" / "q3_hourly_panel.csv", index=False)
        result, _ = checker(cascade)
        lost = losses(result)
        assert "Q3 q3_hourly_panel.csv: sensor columns" not in lost, details(result)
        print(f"an upstream Q2 mistake carried into Q3: charged once ({lost})")

        # An audit that truthfully records a Q2 cleaning mistake is charged once, in the cleaned table.
        kept = copy(correct, base / "kept-ambiguous-with-audit")
        rewrite(kept / "output" / "q2_cleaned_observations.csv",
                lambda f: pd.concat([f, f.iloc[[0]].assign(measurement_timestamp="2022-11-06 01:00:00-05:00",
                                                             measurement_timestamp_utc="2022-11-06 06:00:00+00:00")]))
        rewrite(kept / "output" / "q2_cleaning_audit.csv",
                lambda f: f.assign(affected_values=np.where(f["result"] == "rows_rejected",
                                                            str(int(f.loc[f["result"] == "rows_rejected",
                                                                          "affected_values"].iloc[0]) - 1),
                                                            f["affected_values"])))
        result, _ = checker(kept)
        assert losses(result) == {"Q2 q2_cleaned_observations.csv: rows": 1}, details(result)
        print("a kept ambiguous row that the audit also records: -1, in the cleaned rows only")

        check_ambiguous_hours(base / "ambiguous-in-both")
        print("Q1 and Q2 count the same ambiguous hours once. Independent row errors still cost points.")

        # A panel that drops the hours without a source row (an inner join), carried into Q4: charged once, in Q3.
        dropped = copy(correct, base / "panel-without-gaps")
        panel = pd.read_csv(dropped / "output" / "q3_hourly_panel.csv", dtype=str, keep_default_na=False)
        observed = panel["source_observed"] == "True"
        gone = set(panel.loc[~observed, "station_name"] + "|" + panel.loc[~observed, "measurement_timestamp_utc"])
        panel[observed].to_csv(dropped / "output" / "q3_hourly_panel.csv", index=False)
        rewrite(dropped / "output" / "q4_features.csv",
                lambda f: f[~(f["station_name"] + "|" + f["cutoff_timestamp_utc"]).isin(gone)])
        result, _ = checker(dropped)
        assert losses(result) == {"Q3 q3_hourly_panel.csv: rows": 1}, details(result)
        assert "without a source row" in details(result), details(result)
        print("a panel without its unobserved hours, and Q4 built from it: -1, in the Q3 rows only, naming the join")

        # Splitting on cutoff time moves the boundary rows in X and y alike: charged once, in the X rows.
        cutoff = copy(correct, base / "split-on-cutoff")
        output = cutoff / "output"
        frames = {kind: {split: pd.read_csv(output / f"q6_{kind}_{split}.csv", dtype=str, keep_default_na=False)
                         for split in ("train", "validation")} for kind in ("X", "y")}
        cutoffs = pd.to_datetime(frames["X"]["validation"]["cutoff_timestamp_utc"], utc=True).dt.tz_convert(TZ)
        moved = set(frames["X"]["validation"].loc[cutoffs < pd.Timestamp("2024-01-01", tz=TZ), "row_id"])
        assert moved, "no validation row has a cutoff before the boundary"
        for kind, parts in frames.items():
            move = parts["validation"]["row_id"].isin(moved)
            pd.concat([parts["train"], parts["validation"][move]]).to_csv(output / f"q6_{kind}_train.csv", index=False)
            parts["validation"][~move].to_csv(output / f"q6_{kind}_validation.csv", index=False)
        result, _ = checker(cutoff)
        assert losses(result) == {"Q6 q6_X_train/validation/test.csv: rows": 2}, details(result)
        assert "target_timestamp_utc (not cutoff_timestamp_utc)" in details(result), details(result)
        print(f"split on cutoff time ({len(moved)} rows moved in X and y): -2, in the X rows only, naming the cause")

        # Validation predictions overwritten by the test rows: the file's own checks, not the metrics built from
        # the right rows, and the feedback names the split the rows came from.
        overwritten = copy(correct, base / "validation-predictions-overwritten")
        test_rows = pd.read_csv(overwritten / "output" / "q8_test_predictions.csv", dtype=str, keep_default_na=False)
        test_rows.drop(columns=["model_error", "model_absolute_error"]).to_csv(
            overwritten / "output" / "q7_validation_predictions.csv", index=False)
        result, _ = checker(overwritten)
        lost = losses(result)
        assert all(name.startswith("Q7 q7_validation_predictions.csv") for name in lost) and sum(lost.values()) == 4, \
            details(result)
        assert "rows are the test split's rows" in details(result), details(result)
        print("validation predictions overwritten with the test rows: -4, that file's checks only, naming the test split")

        # A wrong value in a semicolon-separated file costs only its own check.
        semicolons = copy(correct, base / "semicolon-wrong-value")
        station = pd.read_csv(semicolons / "output" / "q8_station_metrics.csv")
        station.loc[0, "mae"] = 9.0
        station.to_csv(semicolons / "output" / "q8_station_metrics.csv", sep=";", decimal=",", index=False)
        result, _ = checker(semicolons)
        assert losses(result) == {"Q8 q8_station_metrics.csv": 1}, details(result)
        print("a wrong mae in a semicolon-separated q8_station_metrics.csv: -1, that check only")

        # Feedback names a cause only for the mistake that has it. These read two checks in-process: no score changes.
        hinted = copy(correct, base / "hints")
        rewrite(hinted / "output" / "q8_test_metrics.csv",
                lambda f: f.assign(rmse=(pd.to_numeric(f["rmse"]) ** 2).astype(str)))
        score, feedback = grading.metrics_check("q8_test_metrics.csv", "q8_test_predictions.csv", "test", False)(
            grading.Submission(hinted), 2)
        assert score == 1 and "it is the MSE" in feedback, (score, feedback)
        monthly_path = hinted / "output" / "q5_monthly_station_summary.csv"
        monthly = pd.read_csv(monthly_path, dtype=str, keep_default_na=False)
        last = (monthly["year"] == "2023") & (monthly["month"] == "12")
        assert last.sum() == 2, monthly[["year", "month"]].drop_duplicates()
        for change, hint_shown in ((lambda n: str(int(n) - 6), True), (lambda n: str(int(n) + 1), False),
                                   (lambda n: "", False), (lambda n: "abc", False)):
            monthly.assign(n_observed=monthly["n_observed"].where(~last, monthly["n_observed"].map(change))).to_csv(
                monthly_path, index=False)
            score, feedback = grading.check_monthly(grading.Submission(hinted), 2)
            assert score == 1 and ("Only the last training month is off" in feedback) == hint_shown, (score, feedback)
        print("squared rmse values: feedback names the MSE; December counts 6 short: feedback names the last "
              "training month, and counts 1 too high, empty, or text do not get that cause")

        # The MSE saved as rmse in all three metrics files is one mistake: charged in the first file, and the
        # later files say "Same cause" and keep their points. A second, independent mistake still costs.
        square = lambda f: f.assign(rmse=(pd.to_numeric(f["rmse"]) ** 2).astype(str))  # noqa: E731
        metric_files = ["q7_validation_metrics.csv", "q8_test_metrics.csv", "q8_station_metrics.csv"]
        mse = copy(correct, base / "mse-everywhere")
        for name in metric_files:
            rewrite(mse / "output" / name, square)
        result, _ = checker(mse)
        assert losses(result) == {"Q7 q7_validation_metrics.csv": 1}, details(result)
        assert details(result).count("Same cause as the q7_validation_metrics.csv check") == 2, details(result)
        rewrite(mse / "output" / "q8_station_metrics.csv", lambda f: f.assign(mae=["9.0", *f["mae"][1:]]))
        result, _ = checker(mse)
        assert losses(result) == {"Q7 q7_validation_metrics.csv": 1, "Q8 q8_station_metrics.csv": 1}, details(result)
        late = copy(correct, base / "mse-in-q8-only")
        for name in metric_files[1:]:
            rewrite(late / "output" / name, square)
        result, _ = checker(late)
        assert losses(result) == {"Q8 q8_test_metrics.csv": 1}, details(result)
        assert details(result).count("Same cause as the q8_test_metrics.csv check") == 1, details(result)
        print("the MSE saved as rmse in three files: -1, in the first file only, the others say same cause; "
              "with a wrong mae as well: -1 more; in the Q8 files only: -1, in q8_test_metrics.csv")

        # UTC-midnight boundaries are charged only in the Q5 monthly summary: the Q6 rows say "Same cause" and
        # keep their points. A missing row still costs. UTC boundaries in Q6 alone cost nothing, and the Q6
        # rows name the boundary and the fix.
        shifted = copy(correct, base / "utc-boundaries")
        utc_boundaries(shifted, monthly=True)
        result, _ = checker(shifted)
        assert losses(result) == {"Q5 q5_monthly_station_summary.csv": 1}, details(result)
        assert details(result).count("Same cause as the q5_monthly_station_summary.csv check") == 3, details(result)
        utc_boundaries(shifted, monthly=True, drop=1)
        result, _ = checker(shifted)
        assert losses(result) == {"Q5 q5_monthly_station_summary.csv": 1,
                                  "Q6 q6_X_train/validation/test.csv: rows": 1}, details(result)
        splits_only = copy(correct, base / "utc-boundaries-in-q6-only")
        utc_boundaries(splits_only, monthly=False)
        result, _ = checker(splits_only)
        assert losses(result) == {}, details(result)
        assert "Same cause" not in details(result), details(result)
        assert details(result).count("split at UTC midnight, which costs nothing here") == 3, details(result)
        utc_boundaries(splits_only, monthly=False, drop=1)
        result, _ = checker(splits_only)
        assert losses(result) == {"Q6 q6_X_train/validation/test.csv: rows": 1}, details(result)
        print("UTC-midnight boundaries in Q5 and Q6: -1, in the Q5 monthly summary only, the Q6 rows say same cause; "
              "with a test row missing as well: -1 more; in Q6 only: 0, the X rows name the boundary; "
              "in Q6 only with a test row missing: -1")

        # A student who never converts to local time has UTC boundaries and UTC months in Q5: still one charge,
        # in Q5. UTC months with a local boundary (a row in 2024-01) show no UTC boundary: Q5 charges its extra
        # rows, and the Q6 rows keep their points and name the boundary.
        unconverted = copy(correct, base / "utc-boundaries-utc-months")
        utc_boundaries(unconverted, monthly=True, month_zone="UTC")
        result, _ = checker(unconverted)
        assert losses(result) == {"Q5 q5_monthly_station_summary.csv": 1}, details(result)
        assert details(result).count("Same cause as the q5_monthly_station_summary.csv check") == 3, details(result)
        rewrite(unconverted / "output" / "q5_monthly_station_summary.csv",
                lambda f: pd.concat([f, f.drop_duplicates("station_name").assign(year="2024", month="1",
                                                                               n_observed="6")]))
        result, _ = checker(unconverted)
        assert list(losses(result)) == ["Q5 q5_monthly_station_summary.csv"], details(result)
        assert "Same cause" not in details(result), details(result)
        assert details(result).count("split at UTC midnight, which costs nothing here") == 3, details(result)
        print("UTC boundaries and UTC months in Q5, UTC boundaries in Q6: -1, in the Q5 monthly summary only; "
              "UTC months with a 2024-01 row in Q5: charged in Q5 only, the Q6 rows name the boundary")

        # Without its predictions file a metrics file is judged on what can still be checked: the missing file
        # costs its own six points, while a model n that disagrees with the baseline's still costs the metrics.
        unpredicted = copy(correct, base / "no-test-predictions")
        (unpredicted / "output" / "q8_test_predictions.csv").unlink()
        result, _ = checker(unpredicted)
        lost = losses(result)
        assert all(name.startswith("Q8 q8_test_predictions.csv") for name in lost) and sum(lost.values()) == 6, \
            details(result)
        metrics = pd.read_csv(unpredicted / "output" / "q8_test_metrics.csv", dtype=str, keep_default_na=False)
        metrics.loc[metrics["model"] == "student_model", "n"] = "1"
        metrics.to_csv(unpredicted / "output" / "q8_test_metrics.csv", index=False)
        result, _ = checker(unpredicted)
        assert losses(result).get("Q8 q8_test_metrics.csv") == 1, details(result)
        print("q8_test_predictions.csv missing: -6, its own checks only; with a wrong model n as well, the metrics -1")

    print("Assignment 11 self-test passed")


if __name__ == "__main__":
    run()
