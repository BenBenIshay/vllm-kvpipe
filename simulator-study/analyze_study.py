"""Verify sweep inputs and summarize simulated latency and throughput choices.

Total MAPE includes resident-only controls. Active MAPE uses only positive
rider counts. Incremental errors compare each mixed step with its own run's
resident-only step, using separate measured and simulated controls. Selection
regret is the measured throughput loss relative to the best count observed
within that run. All rows carry equal weight.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

from a100_cases import a100_cases
from a100_memory_cases import a100_memory_cases
from gh200_cases import gh200_cases


ROOT = Path(__file__).resolve().parent
REVISIONS = {
    "upstream": "94ae874bc16523a5b5aafd1b58dbbe5a01f41923",
    "astra": "df1bdba4d4a09deb3f1dd6738d17a9ab86ae9ba6",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index_cases(items, id_from):
    entries = {}
    for item in items:
        key = id_from(item)
        check(key and key not in entries, f"Missing or duplicate case ID: {key!r}")
        entries[key] = item
    check(entries, "Empty case set")
    return entries


def check_ids(left, right, description):
    missing, extra = set(left) - set(right), set(right) - set(left)
    check(not (missing or extra), f"{description}: missing {len(missing)} {sorted(missing)[:3]}, "
          f"extra {len(extra)} {sorted(extra)[:3]}")


def check_value(actual, expected, description):
    if isinstance(expected, dict):
        check(isinstance(actual, dict), f"{description}: expected a mapping")
        check_ids(expected, actual, description)
        for key in expected:
            check_value(actual[key], expected[key], f"{description}.{key}")
    elif type(expected) in (float, int):
        check(math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-8),
              f"{description}: {actual} differs from {expected}")
    else:
        check(actual == expected, f"{description}: {actual!r} differs from {expected!r}")


def validate_case(row, fields, metadata, family):
    cid = fields["case_id"]
    for key, value in metadata.items():
        check_value(row[key], value, f"{cid}.{key}")
    residents, riders = fields["residents"], fields["riders"]
    ns = int(row["step_cycles"])
    check(ns > 0 and int(row["graph_nodes"]) > 0, f"{cid}: empty step")
    check(residents == int(row["residents"]) and riders == int(row["riders"]), f"{cid}: batch")
    check_value(row["step_ms"], ns / 1e6, f"{cid}.step_ms")
    batch_rate = (residents + riders) * 1e9 / ns
    for column in ("tokens_per_second", "tokens_per_s"):
        check_value(row[column], batch_rate, f"{cid}.{column}")
    for direction in ("h2d", "d2h"):
        check(int(row[f"{direction}_bytes"]) == fields["layers"] * fields[f"{direction}_bytes_per_layer"],
              f"{cid}: {direction} byte total")
        check(int(row[f"backend_{direction}_gbps"]) == round(fields[f"{direction}_gbps"]),
              f"{cid}: {direction} bandwidth")
    if family == "gh200":
        pool = int(row["kv_pool_gb"]) * 10**9
        hbm_bytes = {"GH200-96GB": 96, "GH200-144GB": 144}[row["hardware"]] * 10**9
        cache, slots, free, host, reserve, weights = (int(row[k]) for k in (
            "resident_kv_bytes", "rolling_slot_bytes", "unused_pool_bytes", "host_kv_bytes",
            "other_or_reserved_hbm_bytes", "model_weight_bytes"))
        cache_per_resident = (int(row["physical_tokens"]) * 4096) * fields["layers"]
        check(int(row["physical_tokens"]) == 16 * math.ceil(int(row["context_tokens"]) / 16),
              f"{cid}: physical cache blocks")
        check(residents == pool // cache_per_resident and cache == residents * cache_per_resident,
              f"{cid}: resident cache")
        check(host == riders * cache_per_resident and host <= 480 * 10**9, f"{cid}: host cache")
        check(fields["slots"] == 2 and slots == fields["slots"] * fields["h2d_bytes_per_layer"],
              f"{cid}: staging slots")
        slot_bytes_per_rider = 2 * (cache_per_resident // fields["layers"])
        expected_max = min((pool - cache) // slot_bytes_per_rider, 480 * 10**9 // cache_per_resident)
        check(int(row["max_tested_riders"]) == expected_max, f"{cid}: feasible rider limit")
        check(weights + reserve + pool == hbm_bytes and min(reserve, free) >= 0
              and cache + slots + free == pool, f"{cid}: HBM capacity")


def load_suite(family, results, inputs):
    manifest = json.loads((results / f"{family}_run.json").read_text())
    for key, value in REVISIONS.items():
        check(manifest[key] == value, f"{family}: unexpected {key} revision {manifest[key]}")
    for name, digest in manifest["input_sha256"].items():
        data = (inputs / name).read_bytes()
        # A text-mode Git checkout may have translated LF to CRLF.
        matches = digest in (hashlib.sha256(data).hexdigest(),
                             hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest())
        check(matches, f"{family}: input hash differs for {name}")
    if family == "gh200":
        generated = gh200_cases()
    elif family == "a100_memory":
        generated = a100_memory_cases(inputs)
    else:
        generated, _ = a100_cases(inputs)
    expected = index_cases(generated, lambda pair: pair[0]["case_id"])
    case_path = results / f"{family}_cases.jsonl"
    with case_path.open() as stream:
        executed = index_cases((json.loads(line) for line in stream), lambda case: case["case_id"])
    with (results / f"{family}.csv").open(newline="") as stream:
        observed = index_cases(csv.DictReader(stream), lambda row: row["case_id"])
    check_ids(expected, executed, f"{family} execution inputs")
    check_ids(executed, observed, f"{family} results")
    check(len(observed) == manifest["completed_cases"], f"{family}: execution count mismatch")
    for cid, (fields, metadata) in expected.items():
        check_value(executed[cid], fields, cid)
        validate_case(observed[cid], fields, metadata, family)
    return list(observed.values())


def group_rows(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def zero_riders(rows):
    controls = [row for row in rows if int(row["riders"]) == 0]
    check(len(controls) == 1, f"Expected one resident-only row near {rows[0]['case_id']}")
    return controls[0]


def best_at_rate(rows, rate):
    # For exact equal throughput, prefer the smaller rider count.
    return max(rows, key=lambda row: (rate(row), -int(row["riders"])))


def predicted_rate(row):
    return float(row["tokens_per_s"])


def measured_rate(row):
    return (int(row["residents"]) + int(row["riders"])) * 1000 / float(row["measured_step_ms"])


def a100_metrics(family, rows):
    choices, errors = [], []
    for (scenario, run), group in sorted(group_rows(rows, ("scenario", "run_id")).items()):
        base = zero_riders(group)
        baseline_ms = float(base["measured_step_ms"])
        predicted_baseline_ms = float(base["step_ms"])
        simulated, measured = best_at_rate(group, predicted_rate), best_at_rate(group, measured_rate)
        b, s = int(base["residents"]), int(base["context_tokens"])
        columns = dict(family=family, scenario=scenario, residents=b, context_tokens=s)
        choices.append(dict(**columns, run_id=run, measured_best_riders=int(measured["riders"]),
                            predicted_best_riders=int(simulated["riders"]),
                            abs_rider_error=abs(int(measured["riders"]) - int(simulated["riders"])),
                            measured_best_tokens_per_s=measured_rate(measured),
                            measured_tokens_per_s_at_predicted_best=measured_rate(simulated),
                            measured_regret_pct=100 * (1 - measured_rate(simulated) / measured_rate(measured))))
        for row in group:
            check(int(row["residents"]) == b and int(row["context_tokens"]) == s, f"{run}: mixed workload")
            check_value(row["measured_baseline_ms"], baseline_ms, f"{run}.measured_baseline_ms")
            sim_ms, obs_ms = float(row["step_ms"]), float(row["measured_step_ms"])
            check(obs_ms > 0, f"{run}: invalid measured step")
            incremental_error = (sim_ms - predicted_baseline_ms) - (obs_ms - baseline_ms)
            errors.append(dict(**columns, run_id=run, riders=int(row["riders"]),
                               total_error_ms=sim_ms - obs_ms, total_ape_pct=100 * abs(sim_ms - obs_ms) / obs_ms,
                               incremental_error_ms=incremental_error))
    summaries = []
    for (scenario, b, s), group in sorted(group_rows(errors, ("scenario", "residents", "context_tokens")).items()):
        active = [r for r in group if r["riders"] > 0]
        summaries.append(dict(family=family, scenario=scenario, residents=b, context_tokens=s,
                              n_runs=len({r["run_id"] for r in group}), n_cases=len(group), n_active=len(active),
                              total_mape_pct=mean(r["total_ape_pct"] for r in group),
                              active_total_mape_pct=mean(r["total_ape_pct"] for r in active),
                              total_mae_ms=mean(abs(r["total_error_ms"]) for r in group),
                              increment_mae_ms=mean(abs(r["incremental_error_ms"]) for r in active),
                              increment_bias_ms=mean(r["incremental_error_ms"] for r in active)))
    return summaries, choices


def gh200_metrics(rows):
    best = []
    for (hw, pool, s, scenario), group in group_rows(rows, ("hardware", "kv_pool_gb", "context_tokens", "scenario")).items():
        base = zero_riders(group)
        observed = sorted(int(r["riders"]) for r in group)
        maximum = int(base["max_tested_riders"])
        check(observed == list(range(maximum + 1)), f"{base['case_id']}: incomplete rider sweep")
        peak = best_at_rate(group, predicted_rate)
        rate0, rate1 = predicted_rate(base), predicted_rate(peak)
        ms0, ms1 = float(base["step_ms"]), float(peak["step_ms"])
        best.append(dict(hardware=hw, kv_pool_gb=int(pool), context_tokens=int(s), scenario=scenario,
                         residents=int(base["residents"]), max_tested_riders=maximum,
                         best_riders=int(peak["riders"]), baseline_step_ms=ms0, best_step_ms=ms1,
                         baseline_tokens_per_s=rate0, best_tokens_per_s=rate1, gain_pct=100 * (rate1 / rate0 - 1),
                         step_increase_pct=100 * (ms1 / ms0 - 1)))
    return sorted(best, key=lambda r: (r["kv_pool_gb"], r["context_tokens"], r["scenario"] != "nominal", r["scenario"]))


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format(value, ".8f") if isinstance(value, float) else value
                             for key, value in row.items()})
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--output", type=Path, help="Defaults to --results")
    families = ("a100", "a100_memory", "gh200")
    parser.add_argument("--families", nargs="+", choices=families, default=families)
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.families))
    output = args.output or args.results
    tables = defaultdict(list)
    for family in selected:
        rows = load_suite(family, args.results, args.inputs)
        if family.startswith("a100"):
            errors, choices = a100_metrics(family, rows)
            tables["a100_error_by_workload.csv"].extend(errors)
            tables["a100_selection_by_run.csv"].extend(choices)
        else:
            tables["gh200_best.csv"] = gh200_metrics(rows)
        print(f"{family}: verified {len(rows)} executions")
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in tables.items():
        write_rows(output / filename, rows)


if __name__ == "__main__":
    main()
