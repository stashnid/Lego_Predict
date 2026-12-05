"""Run the full local LEGO research workflow on one frozen snapshot."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .run import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "data/snapshots/2026-11-28")
    parser.add_argument("--originals", type=Path, default=ROOT / "data/original")
    parser.add_argument("--release-zip", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/work/project_verification")
    args = parser.parse_args()
    snapshot, originals, output = (path.resolve() for path in (args.snapshot, args.originals, args.out))
    output.mkdir(parents=True, exist_ok=True)
    sources = [
        "research.calibration.check_sources", "--snapshot", str(snapshot),
        "--originals", str(originals), "--out", str(output / "sources.json"),
    ]
    if args.release_zip:
        sources.extend(["--release-zip", str(args.release_zip.resolve())])

    steps = (
        ("regression_tests", ["unittest", "discover", "-s", "research/calibration", "-p", "test_*.py", "-v"]),
        ("frozen_snapshot_and_sources", sources),
        ("original_h1_and_h2", [
            "research.calibration.check_notebooks", "--snapshot", str(snapshot), "--out", str(output / "notebooks"),
        ]),
        ("updated_h1_and_h2", ["research.calibration.run", "--snapshot", str(snapshot), "--out", str(output / "analysis")]),
        ("calibrated_dataset", ["research.calibration.dataset", "--snapshot", str(snapshot), "--out", str(output / "dataset")]),
        ("historical_extension", [
            "research.calibration.historical", "--snapshot", str(snapshot), "--out", str(output / "historical"),
        ]),
    )
    report = {"snapshot": str(snapshot), "steps": {}}
    for name, command in steps:
        print(f"Running {name}", flush=True)
        result = subprocess.run([sys.executable, "-m", *command], cwd=ROOT, check=False)
        report["steps"][name] = result.returncode
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verification results: {output}")
    if any(report["steps"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
