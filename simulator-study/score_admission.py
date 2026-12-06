"""Replay frozen homogeneous admission choices, then score recorded decode steps.

Run with Python 3.10+ from any directory. See admission_evaluation.md for scope.
"""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from a100_cases import BYTES_PER_TOKEN_LAYER, HBM_GBPS, PCIE_PENALTY, fit_controls, load_rows


ROOT = Path(__file__).resolve().parent
TAIL_MS = 6.8  # Already published A100 M22c constant, Slurm 2190742.
TAIL_SOURCE_JOB = "2190742"
TAIL_CALIBRATION_RUN = "KK_k2_c1024_a"


@dataclass(frozen=True)
class Profile:
    residents: int
    baseline_ms: float
    fixed_ms: float
    slope_ms: float
    transfer_ms: float
    tail_ms: float = TAIL_MS

    def time_estimate(self, riders):
        if riders == 0:
            return self.baseline_ms
        compute = self.baseline_ms + self.fixed_ms + self.slope_ms * riders
        transfer = self.tail_ms + self.transfer_ms * riders
        return max(compute, transfer)


def choose(profile, counts, reserve=0.0, latency_cap_ms=None):
    """Use only the profile and offered counts. Prefer fewer riders on exact ties."""
    counts = sorted(counts)
    if not counts or counts[0] != 0:
        raise ValueError("the candidate set must include resident-only execution")
    eligible = [r for r in counts if latency_cap_ms is None or profile.time_estimate(r) <= latency_cap_ms]
    model = max(eligible, key=lambda r: (profile.residents + r) / profile.time_estimate(r))
    budget = max(r for r in counts if r * profile.transfer_ms <= profile.baseline_ms * (1 - reserve))
    return model, budget


def score(profile, times, metadata, latency_cap_ms=None):
    counts = sorted(times)
    model, budget = choose(profile, counts, latency_cap_ms=latency_cap_ms)
    _, default_budget = choose(profile, counts, reserve=0.1)
    raw_model, raw_budget = choose(profile, range(counts[-1] + 1), latency_cap_ms=latency_cap_ms)
    rates = {r: 1000 * (profile.residents + r) / t for r, t in times.items()}
    best = max((r for r in counts if latency_cap_ms is None or times[r] <= latency_cap_ms), key=rates.get)
    result = dict(**metadata, residents=profile.residents,
                  profile_baseline_ms=profile.baseline_ms, fixed_ms=profile.fixed_ms,
                  slope_ms=profile.slope_ms, transfer_ms=profile.transfer_ms,
                  tail_ms=profile.tail_ms, latency_cap_ms=latency_cap_ms,
                  candidate_riders=" ".join(map(str, counts)),
                  dense_model_r=raw_model, dense_budget_r=raw_budget)
    for label, r in (("zero", 0), ("budget", budget), ("budget_10pct", default_budget),
                     ("model", model), ("best", best)):
        meets_cap = latency_cap_ms is None or times[r] <= latency_cap_ms
        result.update({label + "_r": r, label + "_step_ms": times[r],
                       label + "_tok_s": rates[r],
                       label + "_meets_cap": meets_cap,
                       label + "_loss_to_best_pct": 100 * (1 - rates[r] / rates[best]) if meets_cap else None})
    result["model_vs_zero_gain_pct"] = 100 * (rates[model] / rates[0] - 1)
    result["model_vs_budget_gain_pct"] = 100 * (rates[model] / rates[budget] - 1)
    result["model_vs_budget_10pct_gain_pct"] = 100 * (rates[model] / rates[default_budget] - 1)
    return result


def indexed_times(rows, field):
    times = {int(row["riders"]): float(row[field]) for row in rows}
    if len(times) != len(rows) or any(t <= 0 for t in times.values()):
        raise ValueError("invalid or duplicate candidate timing")
    return times


def hardware_rows(holdout=False):
    calibration = load_rows(ROOT / "inputs" / "a100_calibration.csv")
    measurements = load_rows(ROOT / "inputs" / "a100_validation.csv")
    if {r["run_id"] for r in calibration} & {r["run_id"] for r in measurements}:
        raise ValueError("full-payload run reused in the reduced-payload fit")
    controls = defaultdict(list)
    for row in calibration:
        if row["arm"] != "minbytes":
            raise ValueError("expected reduced-payload calibration")
        controls[int(row["residents"]), int(row["ctx"])].append(row)
    profiles = {}
    for (residents, context), rows in controls.items():
        fit = fit_controls(rows)
        payload = fit["full_payload_per_rider"]
        link = fit["h2d_gbps"]
        # Restore the first layer, concurrent writes to HBM, and one outgoing
        # token that fit_controls removed from its reduced-payload coefficients.
        slope_ns = (fit["per_rider_ns"] + payload / (64 * link)
                    + PCIE_PENALTY * payload / HBM_GBPS
                    + BYTES_PER_TOKEN_LAYER * 64 / link)
        profiles[residents, context] = Profile(
            residents, fit["baseline_ns"] / 1e6, fit["fixed_ns"] / 1e6,
            slope_ns / 1e6, payload / (link * 1e6))
    runs = defaultdict(list)
    for row in measurements:
        if row["arm"] != "real":
            raise ValueError("expected full-payload hardware outcome")
        runs[row["run_id"]].append(row)
    if holdout:
        # Set the tail from the largest load of one entire reserved run. Project
        # notes identify r>=5 as link-limited on this experiment. No outcome of
        # the other five repetitions enters their profiles or choices.
        anchor = max(runs[TAIL_CALIBRATION_RUN], key=lambda row: int(row["riders"]))
        if int(anchor["riders"]) != 6 or anchor["job_id"] != TAIL_SOURCE_JOB:
            raise ValueError("unexpected A100 tail calibration anchor")
        tail_ms = float(anchor["step_ms"]) - float(anchor["h2d_bytes"]) / (float(anchor["link_GBs"]) * 1e6)
        if tail_ms < 0:
            raise ValueError("negative tail")
    for run_id, rows in runs.items():
        row = rows[0]
        if holdout and (run_id == TAIL_CALIBRATION_RUN or row["job_id"] != TAIL_SOURCE_JOB):
            continue
        b, s = int(row["residents"]), int(row["ctx"])
        profile = replace(profiles[b, s], tail_ms=tail_ms) if holdout else profiles[b, s]
        scenario = "heldout_runs" if holdout else "full_payload"
        yield score(profile, indexed_times(rows, "step_ms"),
                    dict(evidence="A100 hardware", hardware="A100-80GB", scenario=scenario,
                         unit=run_id, job_id=row["job_id"], context_tokens=s, kv_pool_gb="",
                         tail_source_job=int(row["job_id"] == TAIL_SOURCE_JOB)))


def simulator_rows(latency_caps=False):
    groups = defaultdict(list)
    for row in load_rows(ROOT / "results" / "gh200.csv"):
        if row["scenario"] == "nominal":
            groups[row["hardware"], int(row["kv_pool_gb"]), int(row["context_tokens"])].append(row)
    for (hardware, pool, context), rows in sorted(groups.items()):
        if latency_caps and (hardware, pool, context) != ("GH200-96GB", 16, 14724):
            continue
        times = indexed_times(rows, "step_ms")
        row = rows[0]
        b, max_r = int(row["residents"]), int(row["max_tested_riders"])
        if sorted(times) != list(range(max_r + 1)):
            raise ValueError("incomplete GH200 rider sweep")
        payload = context * 327680  # Eq. for c(S) uses logical history length.
        link, hbm = float(row["h2d_gbps"]), float(row["hbm_gbps"])
        kv_bw = hbm * float(row["kv_bandwidth_efficiency"])
        slope_ns = (500000 * 80 / 64 + payload / kv_bw + float(row["kappa"]) * payload / hbm
                    + payload / (80 * link))
        profile = Profile(b, times[0], 3.39 * 80 / 64, slope_ns / 1e6, payload / (link * 1e6))
        metadata = dict(evidence="GH200 simulation", hardware=hardware,
                        scenario="nominal", unit=f"{hardware}_p{pool}_s{context}",
                        job_id="", context_tokens=context, kv_pool_gb=pool, tail_source_job="")
        for cap in ([40, 45, 50, 55, 60] if latency_caps else [None]):
            yield score(profile, times, metadata, cap)


def write_rows(path, results):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    results = list(hardware_rows()) + list(simulator_rows())
    write_rows(args.output_dir / "admission_choices.csv", results)
    write_rows(args.output_dir / "admission_heldout.csv", list(hardware_rows(holdout=True)))
    write_rows(args.output_dir / "admission_latency_caps.csv", list(simulator_rows(latency_caps=True)))
    for row in results:
        print(f"{row['unit']:<25} zero/budget/model/best=0/{row['budget_r']}/{row['model_r']}/"
              f"{row['best_r']}  model loss={row['model_loss_to_best_pct']:.2f}%")


if __name__ == "__main__":
    main()
