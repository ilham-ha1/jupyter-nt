"""Validate the learning materials; optionally execute notebooks without modifying them."""

from pathlib import Path
from datetime import date
from collections import Counter
import argparse
import ast
import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = [
    "00_start_here.ipynb", "01_workflow_and_baselines.ipynb",
    "02_regression_and_classification.ipynb", "03_supervised_models.ipynb",
    "04_clustering_and_embeddings.ipynb", "05_evaluation_and_tuning.ipynb",
    "06_projects_and_self_assessment.ipynb",
]


def text(cell):
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def read_csv(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def validate_static():
    notebooks = []
    code_count = 0
    for name in NOTEBOOKS:
        path = ROOT / name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4, name
        assert notebook["cells"], name
        ids = [cell["id"] for cell in notebook["cells"]]
        assert len(ids) == len(set(ids)), f"Duplicate cell IDs in {name}"
        for cell in notebook["cells"]:
            source = text(cell)
            assert source.strip(), f"Empty cell in {name}"
            if cell["cell_type"] == "code":
                ast.parse(source, filename=f"{name}:{cell['id']}")
                assert cell["execution_count"] is None and cell["outputs"] == [], name
                code_count += 1
            elif cell["cell_type"] == "markdown":
                for href in re.findall(r"\]\(([^)]+)\)", source):
                    if not href.startswith(("http:", "https:", "#")):
                        assert (ROOT / href.split("#")[0]).exists(), f"Missing link: {href}"
            else:
                raise AssertionError(f"Unexpected cell type in {name}")
        notebooks.append((name, notebook))
    for path in ROOT.rglob("*.py"):
        if ".venv" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    passengers = read_csv("passenger_survival_practice.csv")
    assert len(passengers) == 800
    assert len({row["passenger_id"] for row in passengers}) == 800
    assert {row["survived"] for row in passengers} == {"0", "1"}
    assert any(not row["age"] for row in passengers)
    assert any(not row["fare"] for row in passengers)

    weather = read_csv("weather_practice.csv")
    assert len(weather) == 1260
    dates = sorted({date.fromisoformat(row["date"]) for row in weather})
    assert len(dates) == 420 and (dates[-1] - dates[0]).days == 419
    assert set(Counter(row["date"] for row in weather).values()) == {3}
    assert len({(row["date"], row["station"]) for row in weather}) == len(weather)
    assert {row["rain_tomorrow"] for row in weather} == {"0", "1"}
    for row in weather:
        assert 0 <= float(row["cloud_fraction"]) <= 1
        assert float(row["wind_kmh"]) >= 0 and float(row["rain_today_mm"]) >= 0
    assert any(not row["humidity_pct"] for row in weather)
    assert any(not row["pressure_hpa"] for row in weather)
    for name in ["requirements.txt", "requirements-full.txt", "practice.py", "README.md", "data/README.md"]:
        assert (ROOT / name).is_file(), name
    print(f"PASS: {len(notebooks)} notebooks, {code_count} code cells, syntax, local links, and dataset invariants.")
    return notebooks


def execute(notebooks, require_extensions=False, keep_artifacts=False):
    required = ["numpy", "pandas", "sklearn", "matplotlib", "joblib", "IPython"]
    if require_extensions:
        required += ["xgboost", "umap"]
    missing = [module for module in required if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError("Execution requires installed packages: " + ", ".join(missing)
                           + ". Install requirements.txt or requirements-full.txt first.")
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    import practice

    original_directory = Path.cwd()
    original_artifacts = practice.ARTIFACTS
    extensions = {}
    with tempfile.TemporaryDirectory(prefix="ml-practice-run-") as temporary:
        if not keep_artifacts:
            practice.ARTIFACTS = Path(temporary) / "artifacts"
        try:
            os.chdir(ROOT)
            with threadpool_limits(limits=1):
                for name, notebook in notebooks:
                    namespace = {"__name__": "__notebook__"}
                    captured = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(captured):
                            for cell in notebook["cells"]:
                                if cell["cell_type"] == "code":
                                    exec(compile(text(cell), f"{name}:{cell['id']}", "exec"), namespace)
                    except Exception:
                        print(f"FAILED in {name}. Recent cell output:")
                        print(captured.getvalue()[-2000:])
                        raise
                    finally:
                        plt.close("all")
                    extensions.update(namespace.get("EXTENSION_STATUS", {}))
                    print(f"PASS execution: {name}")
        finally:
            os.chdir(original_directory)
            practice.ARTIFACTS = original_artifacts
    for extension, status in extensions.items():
        print(f"Extension {extension}: {status}")
    if require_extensions:
        assert extensions == {"xgboost": "executed", "umap": "executed"}, extensions
    print("Source notebooks retain empty execution outputs; no exercise answers were filled in.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--require-extensions", action="store_true")
    parser.add_argument("--keep-artifacts", action="store_true")
    args = parser.parse_args()
    if args.require_extensions and not args.execute:
        parser.error("--require-extensions is used with --execute")
    try:
        notebooks = validate_static()
        if args.execute:
            execute(notebooks, args.require_extensions, args.keep_artifacts)
    except (AssertionError, RuntimeError) as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
