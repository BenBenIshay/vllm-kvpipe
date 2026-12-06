"""Replay each minimum-payload control with and without a shared HBM endpoint.

Run inside the study's configured LLMServingSim environment:
    python a100_memory_control_audit.py --upstream /path/to/LLMServingSim \
        --work /path/to/control-replays --workers 4

The output contains one row per workload and the mean measured time across
its two minimum-payload calibration runs. Paired replay differences isolate
the FIFO's contribution at calibration. Separate full-payload observations
test predictive accuracy.
"""

import argparse
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from a100_memory_cases import a100_memory_control_cases
from run_study import ROOT, UPSTREAM_REVISION, replay, write_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path, help="directory for native traces and logs")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/a100_memory_control_audit.csv")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION or args.workers < 1:
        parser.error(f"requires LLMServingSim {UPSTREAM_REVISION} and at least one worker")

    cases = list(a100_memory_control_cases(args.inputs))
    for fields, meta in cases.copy():
        if meta["hbm_chunk_bytes"] == 8 * 1024**2:
            isolated = dict(fields, hbm=None, case_id=fields["case_id"] + "_isolated")
            cases.append((isolated, dict(meta, hbm_chunk_bytes=0)))
    tasks = [(f, m, args.upstream.resolve(), args.work.resolve(), None) for f, m in cases]
    grouped = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(replay, tasks):
            key = row["residents"], row["context_tokens"], row["riders"]
            chunk_mib = row["hbm_chunk_bytes"] // 1024**2
            grouped[key][chunk_mib] = row

    records = []
    for (b, s, r), modes in sorted(grouped.items()):
        single = modes[0]
        records.append(dict(
            residents=b, context_tokens=s, riders=r, calibration_runs=single["calibration_runs"],
            measured_control_ms=single["measured_step_ms"], isolated_ns=single["step_cycles"],
            fifo_8mib_ns=modes[8]["step_cycles"], fifo_32mib_ns=modes[32]["step_cycles"],
            fifo_8mib_minus_isolated_ns=modes[8]["step_cycles"] - single["step_cycles"],
            fifo_32mib_minus_isolated_ns=modes[32]["step_cycles"] - single["step_cycles"],
        ))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_table(args.output, records)
    print(f"{len(cases)} native replays across {len(records)} control settings written to {args.output}")


if __name__ == "__main__":
    main()
