"""Fit on minimum-payload controls and predict separate full-payload A100 sweeps."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

LAYERS = 64
BYTES_PER_TOKEN_LAYER = 4096
HBM_GBPS = 1935
# Separate PCIe copy-interference experiment in the project's E1 microbench.
PCIE_PENALTY = 4.55
KV_READ_EFFICIENCY = 0.64


def load_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fit_controls(rows):
    positive = [row for row in rows if int(row["riders"]) > 0]
    x, y = [], []
    for row in positive:
        r = int(row["riders"])
        physical = float(row["h2d_bytes"])
        bw = round(float(row["link_GBs"]))  # native backend uses integer decimal GB/s
        # Minimum-payload controls retain the original launches and a small transfer.
        # Remove the modeled first load, HBM landing cost, and token write-back
        # before fitting the exposed fixed and per-request work.
        retained_dma_ns = (physical / LAYERS / bw + physical * PCIE_PENALTY / HBM_GBPS
                           + r * BYTES_PER_TOKEN_LAYER * LAYERS / bw)
        x.append(r)
        y.append((float(row["step_ms"]) - float(row["baseline_ms"])) * 1e6 - retained_dma_ns)
    xbar, ybar = mean(x), mean(y)
    slope = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / sum((a - xbar)**2 for a in x)
    fixed = ybar - slope * xbar
    if min(slope, fixed) < 0:
        raise ValueError(f"unphysical control fit: fixed={fixed}, slope={slope}")
    return {
        "baseline_ns": median(float(row["step_ms"]) * 1e6 for row in rows if int(row["riders"]) == 0),
        "fixed_ns": fixed, "per_rider_ns": slope,
        "full_payload_per_rider": median(float(row["nominal_h2d_bytes"]) / int(row["riders"])
                                         for row in positive),
        "h2d_gbps": median(float(row["link_GBs"]) for row in rows),
        "control_points": len(positive), "control_runs": ",".join(sorted({row["run_id"] for row in rows})),
    }


def a100_cases(inputs: Path):
    calibration = load_rows(inputs / "a100_calibration.csv")
    validation = load_rows(inputs / "a100_validation.csv")
    if {r["run_id"] for r in calibration} & {r["run_id"] for r in validation}:
        raise ValueError("calibration and validation runs overlap")
    controls = defaultdict(list)
    for row in calibration:
        if row["arm"] != "minbytes":
            raise ValueError("only minimum-payload runs may be used for calibration")
        controls[int(row["residents"]), int(row["ctx"])].append(row)
    fits = {key: fit_controls(rows) for key, rows in controls.items()}
    traces = {trace["riders"]: trace["median"] for trace in
              json.loads((inputs / "a100_trace_primitives.json").read_text())}
    r0 = traces[0]
    suffix = r0["nonlayer_forward_kernel_busy_ns"] + r0["outside_forward_kernel_busy_ns"]
    qkv_fraction = r0["prefix_to_resident_attention_ns"] / (
        r0["layer_kernel_busy_ns"] - r0["resident_attention_ns"])
    cases = []
    for record in validation:
        if record["arm"] != "real":
            raise ValueError("expected an independent full-payload observation")
        residents, context, r = (int(record[k]) for k in ("residents", "ctx", "riders"))
        fit = fits[residents, context]
        # Case inputs depend on the calibration workload, never on a full-payload
        # run's measured time, measured r0 or transfer counter. The averaged bytes
        # cover block rounding and growth during generation in this harness.
        incoming = round(fit["full_payload_per_rider"] * r / LAYERS)
        resident_attn = max(r0["resident_attention_ns"],
                            residents * context * BYTES_PER_TOKEN_LAYER / (HBM_GBPS * KV_READ_EFFICIENCY))
        combined = (fit["fixed_ns"] + r * fit["per_rider_ns"]) / LAYERS if r else 0
        # These two sequential nodes divide the fitted control work. Only the r=3,
        # B=1 trace identifies the second FlashAttention kernel separately. The
        # split is illustrative elsewhere and does not change dependencies.
        rider_attn = min(combined, traces[3]["rider_attention_ns"]) if r else 0
        case = {
            "case_id": f"a100_{record['run_id']}_r{r}", "layers": LAYERS, "residents": residents,
            "riders": r, "h2d_bytes_per_layer": incoming, "d2h_bytes_per_layer": r * BYTES_PER_TOKEN_LAYER,
            "h2d_gbps": fit["h2d_gbps"], "d2h_gbps": fit["h2d_gbps"],
            "baseline_layer_ns": (fit["baseline_ns"] - suffix) / LAYERS,
            "resident_attention_ns": resident_attn, "rider_attention_ns": rider_attn,
            "host_rider_layer_ns": combined - rider_attn,
            "contention_ns_per_layer": PCIE_PENALTY * incoming / HBM_GBPS,
            "prefix_ns": 0, "suffix_ns": suffix, "pre_attention_fraction": qkv_fraction,
            "slots": int(record["k_window"]),
        }
        cases.append((case, dict(scenario="full_payload_holdout", run_id=record["run_id"],
                                 context_tokens=context, job_id=record["job_id"], slots=case["slots"],
                                 measured_step_ms=float(record["step_ms"]),
                                 measured_baseline_ms=float(record["baseline_ms"]),
                                 measured_h2d_bytes=float(record["h2d_bytes"]))))
    fit_rows = [dict(residents=b, context_tokens=s, **fit) for (b, s), fit in fits.items()]
    return cases, fit_rows
