"""Replay held-out A100 runs through the same shared-HBM FIFO as the GH200 study.

The campaign's model/p4_qwen32b_a100.json reports 65,527,841,856 weight bytes
for Qwen2.5-32B. The two untied 152064 x 5120 vocabulary tensors are outside
the layer loop. Input embedding fetches selected rows; the output projection
is already in the non-overlapped measured suffix. The FP16 matrices, biases
and RMSNorm weights below account for 975,210,496 bytes per decoder layer.
The configured tensor count including both vocabulary matrices and final
RMSNorm is 89,152 bytes below the campaign footprint. These are one-read
tensor sizes, not HBM performance-counter measurements. Intermediate
activations, cache reuse, repeat reads, and controller priorities are unknown.

Configuration: https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json
Measurements: inputs/README.md. Only the matching minimum-payload control
runs determine timing, bytes, and the conversion from control to full payload.
"""

from collections import defaultdict
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from a100_cases import BYTES_PER_TOKEN_LAYER, HBM_GBPS, LAYERS, PCIE_PENALTY, a100_cases, load_rows


RUN_IDS = {"CC_c128_a", "CC_c512_a", "KK_k2_c1024_a"}
HIDDEN, INTERMEDIATE, KV_WIDTH = 5120, 27648, 8 * 128
QKV_WIDTH = HIDDEN + 2 * KV_WIDTH
# QKV matrix and bias, and the input norm. Post-attention contains the output
# projection, three MLP matrices, and the other RMSNorm.
QKV_WEIGHT_BYTES = 2 * (HIDDEN * QKV_WIDTH + QKV_WIDTH + HIDDEN)
WEIGHT_BYTES_PER_LAYER = QKV_WEIGHT_BYTES + 2 * (HIDDEN**2 + 3 * HIDDEN * INTERMEDIATE + HIDDEN)
SHORT_STEPS, LONG_STEPS, BLOCK_TOKENS = 8, 48, 16


def build_cases(inputs: Path, control_audit: bool):
    base_cases, fits = a100_cases(inputs)
    control_rows = load_rows(inputs / "a100_calibration.csv")
    minimum_units, observations = defaultdict(set), defaultdict(list)
    for row in control_rows:
        b, s, r = (int(row[key]) for key in ("residents", "ctx", "riders"))
        observations[b, s, r].append(float(row["step_ms"]))
        if r:
            minimum_units[b, s].add(float(row["h2d_bytes"]) / (LAYERS * r))
    fits = {(f["residents"], f["context_tokens"]): f for f in fits}

    for original, meta in base_cases:
        if meta["run_id"] not in RUN_IDS:
            continue
        b, s, r = original["residents"], meta["context_tokens"], original["riders"]
        fit = fits[b, s]
        if len(minimum_units[b, s]) != 1:
            raise ValueError(f"Inconsistent minimum control payload for B={b}, S={s}")
        retained = round(next(iter(minimum_units[b, s])) * r)
        # Long-minus-short time and byte counters cover exactly 40 decode steps.
        # The block-padded payload predicted from these lengths must also match
        # the nominal traffic independently recorded by the reduced-byte controls.
        lengths = range(s + SHORT_STEPS, s + LONG_STEPS)
        useful = round(mean(lengths) * BYTES_PER_TOKEN_LAYER)
        padded = mean(ceil(t / BLOCK_TOKENS) * BLOCK_TOKENS for t in lengths)
        if not isclose(fit["full_payload_per_rider"], padded * LAYERS * BYTES_PER_TOKEN_LAYER):
            raise ValueError(f"Inconsistent averaged decode history for B={b}, S={s}")
        if control_audit and (b, s, r) not in observations:
            continue
        # fit_controls previously removed kappa times the tiny control landing
        # charge. Restore only that already-subtracted amount to the calibrated
        # residual. The full-payload contention coefficient is zero. In the
        # audit the minimum write takes less local service than the concurrent
        # token write-back's link time, so it fits inside the same critical path.
        restored_ns = retained * PCIE_PENALTY / HBM_GBPS
        for size in (8, 32):
            tag = f"shared_hbm_fifo_{size}mib"
            prefix = "min_control" if control_audit else meta["run_id"]
            fields = dict(original, case_id=f"a100_{prefix}_b{b}_s{s}_r{r}_{size}mib",
                          contention_ns_per_layer=0,
                          host_rider_layer_ns=original["host_rider_layer_ns"] + restored_ns,
                          hbm=dict(gbps=HBM_GBPS, weight_bytes_per_layer=WEIGHT_BYTES_PER_LAYER,
                                   qkv_weight_bytes_per_layer=QKV_WEIGHT_BYTES,
                                   resident_kv_bytes_per_layer=b * useful,
                                   rider_kv_bytes_per_layer=r * useful, chunk_bytes=size * 1024**2))
            if control_audit:
                fields["h2d_bytes_per_layer"] = retained
            # Keep traced operator durations and their residuals separate.
            # A byte count that cannot fit its own replay duration invalidates
            # an isolated operator, even if the whole layer has sufficient time.
            nonattention = fields["baseline_layer_ns"] - fields["resident_attention_ns"]
            pre = round(nonattention * fields["pre_attention_fraction"])
            post = round(nonattention) - pre
            for byte_count, duration in ((QKV_WEIGHT_BYTES, pre), (WEIGHT_BYTES_PER_LAYER - QKV_WEIGHT_BYTES, post),
                                         (b * useful, fields["resident_attention_ns"]),
                                         (r * useful, fields["rider_attention_ns"])):
                if byte_count > duration * HBM_GBPS:
                    raise ValueError(f"Isolated HBM demand exceeds replay budget in {fields['case_id']}")
            if control_audit:
                # The audit uses means across separate control runs at the same
                # rider count. Some B=1 validation counts have no control row.
                metadata = dict(context_tokens=s, slots=fields["slots"], calibration_runs=fit["control_runs"],
                                measured_step_ms=mean(observations[b, s, r]))
            else:
                metadata = dict(meta)
            metadata.update(scenario=tag, hbm_chunk_bytes=size * 1024**2, hbm_gbps=HBM_GBPS,
                            weight_bytes_per_layer=WEIGHT_BYTES_PER_LAYER, qkv_weight_bytes_per_layer=QKV_WEIGHT_BYTES,
                            useful_history_tokens=mean(lengths), retained_control_h2d_bytes_per_layer=retained,
                            restored_control_landing_ns_per_layer=restored_ns)
            yield fields, metadata


def a100_memory_cases(inputs: Path):
    """46 held-out full-payload cases; their observed times are scoring metadata."""
    return build_cases(inputs, control_audit=False)


def a100_memory_control_cases(inputs: Path):
    """42 minimum-payload checks of the fitted replay, separate from held-out scoring."""
    return build_cases(inputs, control_audit=True)
