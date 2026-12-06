"""Replay the A100 validation or GH200 sweep using LLMServingSim's ASTRA runtime."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from heterokv_trace import Case, run_case


ROOT = Path(__file__).resolve().parent
UPSTREAM_REVISION = "94ae874bc16523a5b5aafd1b58dbbe5a01f41923"


def replay(task):
    fields, metadata, upstream, work, binary = task
    case = Case(**fields)
    directory = work / case.case_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "case.json").write_text(json.dumps(fields, indent=2) + "\n")
    result = run_case(case, upstream, directory, binary)
    row = dict(metadata)
    row.update(result)
    row.update(case_id=case.case_id, residents=case.residents, riders=case.riders)
    return row


def write_table(path, rows):
    columns = list(dict.fromkeys(column for row in rows for column in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["a100", "a100_memory", "gh200"])
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path, help="directory for ET files and backend logs")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        parser.error(f"this study uses LLMServingSim {UPSTREAM_REVISION}, found {revision}")
    astra_revision = subprocess.check_output(
        ["git", "-C", str(upstream / "astra-sim"), "rev-parse", "HEAD"], text=True
    ).strip()
    args.results.mkdir(parents=True, exist_ok=True)
    if args.family == "gh200":
        from gh200_cases import gh200_cases
        cases = list(gh200_cases())
    elif args.family == "a100_memory":
        from a100_memory_cases import a100_memory_cases
        cases = list(a100_memory_cases(ROOT / "inputs"))
    else:
        from a100_cases import a100_cases
        cases, calibration = a100_cases(ROOT / "inputs")
        write_table(args.results / "a100_calibration_fit.csv", calibration)
    ids = [case["case_id"] for case, _ in cases]
    if not ids or len(ids) != len(set(ids)) or args.workers < 1:
        parser.error("expected a nonempty grid, unique case identifiers, and at least one worker")
    for fields, _ in cases:
        Case(**fields)
    (args.results / f"{args.family}_cases.jsonl").write_text(
        "".join(json.dumps(fields, sort_keys=True) + "\n" for fields, _ in cases)
    )
    tasks = [(case, meta, upstream, args.work.resolve(), args.binary) for case, meta in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, tasks, chunksize=4))
    write_table(args.results / f"{args.family}.csv", rows)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "inputs").glob("*")
              if p.is_file()}
    manifest = {"upstream": revision, "astra": astra_revision, "completed_cases": len(rows),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "input_sha256": hashes}
    (args.results / f"{args.family}_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{args.family}: {len(rows)} completed executions; {args.results}")


if __name__ == "__main__":
    main()
