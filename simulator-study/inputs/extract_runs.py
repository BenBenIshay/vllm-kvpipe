"""Rebuild study inputs from the published archive and the two HPC run folders."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def extract_run(path, source_file):
    raw = path.read_bytes()
    run = json.loads(raw)
    if run["model"] != "Qwen/Qwen2.5-32B-Instruct" or run["dtype"] != "float16":
        raise ValueError(f"Unexpected model in {path}")
    if run["rig"] != "decode_node_pd_emulated" or run["attend_mode"] != "full":
        raise ValueError(f"Unexpected harness or attention path in {path}")
    usable = [row for row in run["rows"] if row["usable"]]
    baseline = next(row["step_ms"] for row in usable if row["riders"] == 0)
    for row in usable:
        reps = row["reps"]
        if not all(rep["purity"]["ok"] for rep in reps):
            raise ValueError(f"Impure repetition in {path}")
        yield dict(
            run_id=path.stem, source_file=source_file, job_id=run["slurm_job_id"],
            arm=run["xfer_mode"], residents=run["batch"], ctx=run["ctx"],
            riders=row["riders"], step_ms=row["step_ms"], baseline_ms=baseline,
            h2d_bytes=row["stream_gb_per_step"] * 1e9,
            nominal_h2d_bytes=row["nominal_gb_per_step"] * 1e9,
            d2h_bytes=row["writeback_gb_per_step"] * 1e9,
            h2d_launches=row["h2d_launches_per_step"], k_window=run["k_window"],
            link_GBs=run["link_gbps"], n_reps=len(reps),
            rep_min_ms=min(rep["step_ms"] for rep in reps),
            rep_max_ms=max(rep["step_ms"] for rep in reps),
            git_commit=run["git_commit"],
            sha256=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["paper", "m22c", "m23"]:
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    root = args.paper / "data/overhead/22_c_context"
    groups = {
        "validation": [
            (root, "CC_*.json", "git:data/overhead/22_c_context"),
            (args.m22c, "KK_*.json", "paper_runs/20261019/m22c"),
            (args.m23, "RB_real*.json", "paper_runs/20261020/m23"),
        ],
        "calibration": [
            (root, "MB_*.json", "git:data/overhead/22_c_context"),
            (args.m23, "RB_minb*.json", "paper_runs/20261020/m23"),
        ],
    }
    for split, sources in groups.items():
        rows = []
        for folder, pattern, locator in sources:
            paths = sorted(folder.glob(pattern))
            if not paths:
                raise FileNotFoundError(f"{folder}/{pattern}")
            for path in paths:
                rows.extend(extract_run(path, f"{locator}/{path.name}"))
        with (args.out / f"a100_{split}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
