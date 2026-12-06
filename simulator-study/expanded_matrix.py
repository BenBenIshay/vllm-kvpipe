"""Replay a controlled GH200 link-by-KV-pool sweep in the native ASTRA runtime."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gh200_cases import GH96, GH144, HOST_GB, Scenario, _cases_for_point
from run_study import ROOT, UPSTREAM_REVISION, replay, write_table


ASTRA_REVISION = "df1bdba4d4a09deb3f1dd6738d17a9ab86ae9ba6"
CONTEXT = 14724
MATRIX = (
    (GH96, (12, 16), (25, 40, 80, 120, 140, 160, 200, 240, 320, 419)),
    (GH144, (16, 24, 32, 48, 64), (25, 49, 98, 147, 172, 196, 245, 294, 392, 419)),
)


def inputs():
    for hw, pools, rates in MATRIX:
        for rate in rates:
            for pool_gb in pools:
                for mode in ("timed", "shared_fifo_32mib"):
                    scenario = Scenario(
                        f"expanded_{mode}_link{rate}", h2d_gbps=rate,
                        hbm_chunk_bytes=(32 * 1024**2 if mode != "timed" else 0),
                        kappa=(1.06 if mode == "timed" else 0),
                    )
                    for fields, meta in _cases_for_point(hw, CONTEXT, pool_gb, scenario):
                        if meta["other_or_reserved_hbm_bytes"] < 4_000_000_000:
                            raise ValueError(f"insufficient HBM headroom: {fields['case_id']}")
                        if meta["host_kv_bytes"] > HOST_GB * 10**9 or meta["unused_pool_bytes"] < 0:
                            raise ValueError(f"overcommitted cache: {fields['case_id']}")
                        meta["memory_mode"] = mode
                        meta["link_rate_basis"] = (
                            "419/371 reported on GH200-96GB; carried to GH200-144GB"
                            if rate == 419 else "counterfactual inbound rate; outbound fixed at 371 GB/s"
                        )
                        yield fields, meta


def summarize(rows, original):
    groups = defaultdict(list)
    repeat = {}
    with original.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["context_tokens"]) != CONTEXT:
                continue
            mode = {"nominal": "timed", "shared_hbm_fifo_32mib": "shared_fifo_32mib"}.get(row["scenario"])
            if mode:
                repeat[(row["hardware"], int(row["kv_pool_gb"]), mode, int(row["riders"]))] = int(row["step_cycles"])
    matched = 0
    for row in rows:
        key = (row["hardware"], row["kv_pool_gb"], row["memory_mode"], row["h2d_gbps"])
        groups[key].append(row)
        expected = repeat.get((*key[:3], row["riders"]))
        if key[-1] == 419 and expected is not None:
            if row["step_cycles"] != expected:
                raise ValueError(f"earlier native replay disagrees: {row['case_id']}")
            matched += 1
        token_rate = (row["residents"] + row["riders"]) * 1000 / row["step_ms"]
        if not math.isclose(token_rate, row["tokens_per_s"]) or row["step_cycles"] <= 0:
            raise ValueError(f"inconsistent native timing: {row['case_id']}")
    if matched != len(repeat):
        raise ValueError(f"overlap coverage: {matched} of {len(repeat)}")
    summary = []
    for (hw, pool, mode, rate), group in sorted(groups.items()):
        group.sort(key=lambda r: r["riders"])
        base = group[0]
        if [r["riders"] for r in group] != list(range(base["max_tested_riders"] + 1)):
            raise ValueError(f"missing feasible rider count: {base['case_id']}")
        best = max(group, key=lambda r: r["tokens_per_s"])
        summary.append(dict(
            hardware=hw, pool_gb=pool, mode=mode, inbound_gbps=rate,
            inbound_hbm_pct=100 * rate / base["hbm_gbps"], outbound_gbps=base["d2h_gbps"],
            residents=base["residents"], max_riders=base["max_tested_riders"], best_riders=best["riders"],
            baseline_ms=base["step_ms"], best_ms=best["step_ms"],
            baseline_tokens_per_s=base["tokens_per_s"], best_tokens_per_s=best["tokens_per_s"],
            gain_pct=100 * (best["tokens_per_s"] / base["tokens_per_s"] - 1),
            step_increase_pct=100 * (best["step_ms"] / base["step_ms"] - 1),
            baseline_case=base["case_id"], best_case=best["case_id"],
        ))
    return summary, matched


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    astra = upstream / "astra-sim"
    for path, target in ((upstream, UPSTREAM_REVISION), (astra, ASTRA_REVISION)):
        if subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip() != target:
            raise ValueError(f"expected revision {target} in {path}")
    binary = astra / "build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    cases = list(inputs())
    if len({c["case_id"] for c, _ in cases}) != len(cases):
        raise ValueError("duplicate simulator case")
    args.results.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    tasks = [(f, m, upstream, args.work.resolve(), binary) for f, m in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, tasks, chunksize=4))
    summary, matched = summarize(rows, ROOT / "results/gh200.csv")
    write_table(args.results / "expanded_matrix.csv", rows)
    write_table(args.results / "expanded_best.csv", summary)
    sources = ("gh200_cases.py", "run_study.py", "heterokv_trace.py", "expanded_matrix.py", "results/gh200.csv")
    manifest = dict(upstream=UPSTREAM_REVISION, astra=ASTRA_REVISION, binary_sha256=fingerprint(binary),
                    slurm_job=os.environ.get("SLURM_JOB_ID"), completed_cases=len(rows),
                    completed_cells=len(summary), earlier_exact_cycle_matches=matched, context_tokens=CONTEXT,
                    trace_and_log_directory=str(args.work.resolve()),
                    source_sha256={s: fingerprint(ROOT / s) for s in sources})
    (args.results / "expanded_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
