"""Reproduce the archived H1 and H2 notebooks without opening a Jupyter kernel."""

import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from importlib.util import find_spec
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy import stats

from .run import ROOT


H1_PATH = Path("research/h1/h1_licensed_vs_nonlicensed.ipynb")
H2_PATH = Path("research/h2/h2_top25_logit.ipynb")


def read_h2():
    local = ROOT / H2_PATH
    if local.is_file():
        return local.read_text(encoding="utf-8")
    for ref in ("origin/research/h2-top25-logit", "research/h2-top25-logit"):
        found = subprocess.run(
            ["git", "show", f"{ref}:{H2_PATH.as_posix()}"], cwd=ROOT,
            capture_output=True, text=True, check=False,
        )
        if found.returncode == 0:
            return found.stdout
    raise FileNotFoundError("The archived H2 notebook is missing from the checkout and local H2 refs.")


def compare_h2_metrics(scope):
    actual = np.asarray(scope["y_test"], dtype=int)
    prediction = np.asarray(scope["pred_test"], dtype=int)
    tn, fp, fn, tp = (int(value) for value in np.bincount(2 * actual + prediction, minlength=4))
    reported = scope["res_test"]
    np.testing.assert_array_equal([tp, fp, fn, tn], [reported[key] for key in ("TP", "FP", "FN", "TN")])
    accuracy = (tp + tn) / len(actual)
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    np.testing.assert_allclose([accuracy, precision, recall], [reported[key] for key in ("accuracy", "precision", "recall")])
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
        "accuracy": accuracy, "always_no_accuracy": (fp + tn) / len(actual),
    }


def execute_notebook(notebook, workdir, log_path, *, h2=False):
    import matplotlib.pyplot as plt

    scope = {"__name__": "__main__", "display": lambda *args, **kwargs: None}
    fallback = h2 and find_spec("sklearn") is None
    count = 0
    with log_path.open("w", encoding="utf-8") as log, chdir(workdir), redirect_stdout(log), redirect_stderr(log):
        for index, cell in enumerate(json.loads(notebook)["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            source = "".join(cell["source"])
            print(f"Cell {index}", flush=True)
            if fallback and source.startswith("from sklearn.metrics import confusion_matrix"):
                print("Independent NumPy cross-check of the notebook's confusion matrix and scoring.")
                print(compare_h2_metrics(scope))
                continue
            exec(compile(source, f"{log_path.stem}:cell{index}", "exec"), scope)
        plt.close("all")
    return scope, count, fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/snapshots/2026-11-28")
    parser.add_argument("--out", type=Path, default=ROOT / "data/work/project_verification/notebooks")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="lego-notebooks-") as directory:
        work = Path(directory)
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["MPLCONFIGDIR"] = str(work / "matplotlib")
        snapshot = work / "data/snapshots/2026-11-28"
        snapshot.parent.mkdir(parents=True)
        copytree(args.snapshot.resolve(), snapshot)

        h1_dir, h2_dir = (work / path.parent for path in (H1_PATH, H2_PATH))
        h1_dir.mkdir(parents=True)
        h2_dir.mkdir(parents=True)
        h1, h1_count, _ = execute_notebook(
            (ROOT / H1_PATH).read_text(encoding="utf-8"), h1_dir, output / "h1.log",
        )
        welch = stats.ttest_ind(h1["x"], h1["y"], equal_var=False, alternative="greater")
        np.testing.assert_array_equal([len(h1["x"]), len(h1["y"])], [807, 1195])
        np.testing.assert_allclose([welch.statistic, welch.pvalue], [-2.0928, 0.981738], atol=0.0001, rtol=0)

        h2, h2_count, fallback = execute_notebook(read_h2(), h2_dir, output / "h2.log", h2=True)
        h2_summary = compare_h2_metrics(h2)
        np.testing.assert_array_equal(list(h2_summary.values())[:4], [9, 28, 260, 778])

    report = {
        "h1": {"code_cells": h1_count, "n": 2002, "welch_t": float(welch.statistic), "welch_p": float(welch.pvalue)},
        "h2": {"code_cells": h2_count, "numpy_substituted_for_optional_sklearn_check": fallback, **h2_summary},
    }
    (output / "notebooks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified original notebook results: {output}")


if __name__ == "__main__":
    main()
