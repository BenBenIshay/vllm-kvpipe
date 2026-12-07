"""Operation- and byte-level inputs for a conditional GH200 HeteroKV study.

The base hardware scenario is a single 96 GB GH200 (decimal GB), 4 TB/s
peak HBM and 480 GB host memory. The 144 GB HBM3e variant has 4.9 TB/s
peak HBM. The 419/371 GB/s directional link rates are Pie's measured rates
for the 96 GB part as recorded in secs. 2 and 6 of the manuscript. We
assume those rates carry over to the 144 GB part without verification.
The 76 GB weight budget is the paper's FP8 scenario, not the size or a
timing measurement of a resident GH200 checkpoint. All histories are the
same length within a case. Payloads use 16-bit KV.

Sources for the inputs:

* https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/config.json
  for layers, attention heads, hidden width, and MLP width.
* https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/ for the two
  single-superchip HBM capacities and peak HBM bandwidths.
* The paper source's model/gain_curve.py (F64, C_MECH64, EFF_KV, KAPPA) and
  manuscript secs. 4.2 and 6.6 for the assumed effective bandwidths and
  exposed bookkeeping fitted on the A100. These inputs are shared with
  the analytical projection; reproducing that projection is not
  independent validation on GH200. No predicted step duration, empirical
  saturation tail, or optimal rider count is supplied to the simulator.
"""

from dataclasses import dataclass


LAYERS = 80
KV_HEADS = 8
Q_HEADS = 64
HIDDEN = 8192
INTERMEDIATE = 29568
HEAD_DIMENSION = HIDDEN // Q_HEADS
KV_BYTES_PER_TOKEN_LAYER = 2 * KV_HEADS * HEAD_DIMENSION * 2
BLOCK_TOKENS = 16
SLOTS = 2
WEIGHT_BYTES = 76_000_000_000
WEIGHT_EFFICIENCY = 0.75
KV_EFFICIENCY = 0.64
HOST_GB = 480

# We distribute the paper's effective streamed weight bytes evenly across
# layers, then split them by the parameter counts of Q/K/V versus O and the
# three MLP projections. Embedding/final-head reads, norms and quantization
# scale traffic have no separate profile here. This split locates the
# attention call in the DAG; it does not change total weight traffic.
QKV_WIDTH = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIMENSION
PRE_ATTENTION_FRACTION = QKV_WIDTH / (QKV_WIDTH + HIDDEN + 3 * INTERMEDIATE)


@dataclass(frozen=True)
class Hardware:
    id_prefix: str
    hbm_gb: int
    hbm_gbps: int
    kv_pools_gb: tuple[int, ...]


GH96 = Hardware("gh200", 96, 4000, (12, 16))
GH144 = Hardware("gh200_144gb", 144, 4900, (64,))


@dataclass(frozen=True)
class Scenario:
    name: str
    h2d_gbps: int = 419
    d2h_gbps: int = 371
    kappa: float = 1.06
    serialized: bool = False
    hbm_chunk_bytes: int = 0
    suffix_fraction: float = 0.0


DEFAULT = Scenario("nominal")
# One input changes at a time at the target configuration. In slow/fast
# cases both directional rates scale together as a link-speed sensitivity.
TARGET_VARIANTS = (
    Scenario("no_landing_cost", kappa=0.0),
    Scenario("double_landing_cost", kappa=2.12),
    Scenario("pcie_landing_cost", kappa=4.55),
    Scenario("half_link", h2d_gbps=210, d2h_gbps=186),
    Scenario("double_link", h2d_gbps=838, d2h_gbps=742),
    # Serialized copies have no overlapping GPU work to slow down.
    Scenario("serialized_fetch", serialized=True, kappa=0.0),
    Scenario("shorter_overlap_window", suffix_fraction=0.10),
    # Explicit data movements contend in a shared FIFO at peak HBM speed.
    # No externally assumed kappa penalty is added in this mode.
    Scenario("shared_hbm_fifo_8mib", kappa=0.0, hbm_chunk_bytes=8 * 1024**2),
    Scenario("shared_hbm_fifo_32mib", kappa=0.0, hbm_chunk_bytes=32 * 1024**2),
)


def _cases_for_point(hardware, context, pool_gb, scenario):
    pool_bytes = int(round(pool_gb * 1_000_000_000))
    blocks = (context + BLOCK_TOKENS - 1) // BLOCK_TOKENS
    physical_layer = blocks * BLOCK_TOKENS * KV_BYTES_PER_TOKEN_LAYER
    useful_layer = context * KV_BYTES_PER_TOKEN_LAYER
    cache_per_resident = physical_layer * LAYERS
    residents = pool_bytes // cache_per_resident
    if residents < 1:
        return
    resident_cache = residents * cache_per_resident
    free = pool_bytes - resident_cache
    slots_per_rider_bytes = SLOTS * physical_layer
    max_riders = min(free // slots_per_rider_bytes,
                     HOST_GB * 1_000_000_000 // cache_per_resident)
    resident_attention_ns = residents * useful_layer / (hardware.hbm_gbps * KV_EFFICIENCY)
    weight_layer_ns = (WEIGHT_BYTES / LAYERS) / (hardware.hbm_gbps * WEIGHT_EFFICIENCY)
    isolated_layer_ns = weight_layer_ns + resident_attention_ns
    # Move a fraction of the resident-only step from otherwise overlappable
    # non-attention work to a single suffix; keep its isolated cost fixed.
    # Illustrative timing placement, independent of the model's 6.8 ms tail.
    suffix_per_layer_ns = isolated_layer_ns * scenario.suffix_fraction
    if suffix_per_layer_ns > weight_layer_ns:
        raise ValueError("the suffix would take time away from resident attention")
    for riders in range(max_riders + 1):
        fetch_bytes = riders * physical_layer
        # A100 fits for 64 layers, in nanoseconds per layer. Each active
        # rider adds one KV entry per layer to the return stream. Data
        # bytes are timed by ASTRA separately; fixed and per-rider
        # bookkeeping represent the *exposed* portion of issuing the work.
        host_work_ns = (3_390_000 + 500_000 * riders) / 64 if riders else 0
        case = {
            "case_id": f"{hardware.id_prefix}_{scenario.name}_p{pool_gb}GB_s{context}_r{riders}",
            "layers": LAYERS,
            "residents": residents,
            "riders": riders,
            "h2d_bytes_per_layer": fetch_bytes,
            "d2h_bytes_per_layer": riders * KV_BYTES_PER_TOKEN_LAYER,
            "h2d_gbps": scenario.h2d_gbps,
            "d2h_gbps": scenario.d2h_gbps,
            "baseline_layer_ns": isolated_layer_ns - suffix_per_layer_ns,
            "suffix_ns": suffix_per_layer_ns * LAYERS,
            "resident_attention_ns": resident_attention_ns,
            "rider_attention_ns": riders * useful_layer / (hardware.hbm_gbps * KV_EFFICIENCY),
            "host_rider_layer_ns": host_work_ns,
            "contention_ns_per_layer": scenario.kappa * fetch_bytes / hardware.hbm_gbps,
            "pre_attention_fraction": PRE_ATTENTION_FRACTION,
            "slots": SLOTS,
            "serialized_fetch": scenario.serialized,
        }
        if scenario.hbm_chunk_bytes:
            case["hbm"] = {
                "gbps": hardware.hbm_gbps,
                "weight_bytes_per_layer": WEIGHT_BYTES // LAYERS,
                "resident_kv_bytes_per_layer": residents * useful_layer,
                "rider_kv_bytes_per_layer": riders * useful_layer,
                "chunk_bytes": scenario.hbm_chunk_bytes,
            }
        meta = {
            "hardware": f"GH200-{hardware.hbm_gb}GB",
            "model": "Qwen2.5-72B FP8 weights / 16-bit KV",
            "scenario": scenario.name,
            "context_tokens": context,
            "physical_tokens": blocks * BLOCK_TOKENS,
            "kv_pool_gb": pool_gb,
            "residents": residents,
            "riders": riders,
            "max_tested_riders": max_riders,
            "resident_kv_bytes": resident_cache,
            "rolling_slot_bytes": riders * slots_per_rider_bytes,
            "host_kv_bytes": riders * cache_per_resident,
            "unused_pool_bytes": free - riders * slots_per_rider_bytes,
            "other_or_reserved_hbm_bytes": hardware.hbm_gb * 1_000_000_000 - WEIGHT_BYTES - pool_bytes,
            "weight_bytes_per_layer": WEIGHT_BYTES // LAYERS,
            "model_weight_bytes": WEIGHT_BYTES,
            "resident_read_bytes_per_layer": residents * useful_layer,
            "rider_read_bytes_per_layer": riders * useful_layer,
            "h2d_gbps": scenario.h2d_gbps,
            "d2h_gbps": scenario.d2h_gbps,
            "kappa": scenario.kappa,
            "hbm_gbps": hardware.hbm_gbps,
            "hbm_chunk_bytes": scenario.hbm_chunk_bytes,
            "weight_bandwidth_efficiency": WEIGHT_EFFICIENCY,
            "kv_bandwidth_efficiency": KV_EFFICIENCY,
            "qkv_weight_fraction": PRE_ATTENTION_FRACTION,
            "prefix_ns": 0,
            "suffix_ns": case["suffix_ns"],
            "suffix_fraction_of_baseline": scenario.suffix_fraction,
            "link_rate_basis": ("96 GB measured directional bandwidth carried to 144 GB without verification"
                                if hardware == GH144 else "96 GB measured rates, varied in link-speed arms"),
            "timing_source": "A100 efficiency and exposed bookkeeping priors from paper; no GH200 operator timings",
            "input_scope": "single homogeneous decode step; all requests ready; no arrival queue",
        }
        yield case, meta


def gh200_cases():
    """Yield adapter inputs and reporting metadata for every feasible point."""
    for hardware in (GH96, GH144):
        for pool_gb in hardware.kv_pools_gb:
            for context in (4096, 8192, 14724, 24576, 32768):
                yield from _cases_for_point(hardware, context, pool_gb, DEFAULT)
    for scenario in TARGET_VARIANTS:
        yield from _cases_for_point(GH96, 14724, 16, scenario)
