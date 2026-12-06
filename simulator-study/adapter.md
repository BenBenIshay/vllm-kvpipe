# HeteroKV decode-step adapter for LLMServingSim 2.0

`heterokv_trace.py` constructs a custom single-rank Chakra execution trace with the LLMServingSim fork's own `LLMConverter` primitives. Its native AnalyticalAstra executable schedules the graph and reports completion time. The adapter bypasses the generic request scheduler and stock layer lookup because this experiment supplies a fixed batch with two KV paths. One sample represents a steady-state decode step at the specified history sizes. Prefill, queueing, dynamic admission, model loading and request migration are outside this experiment.

The upstream revisions used here are LLMServingSim `94ae874bc16523a5b5aafd1b58dbbe5a01f41923`, ASTRA `df1bdba4d4a09deb3f1dd6738d17a9ab86ae9ba6` and Chakra `5e6e9b28438bc1899105dbdd68eed4cf61bee6fd`. The branch used for implementation order is `heterokv-code` at `1d62196cc4a12c3594553a883bacfd3a053f493b`. See `vllm/v1/attention/backends/flash_attn.py::_pool_cpu_override` and `vllm/v1/hybrid_rungd_pool.py::{stream_layer,_launch_prefetch,write_token}`.

## What the simulator executes

The main stream runs shared QKV work and the resident attention pass. At the rider override it waits for the current layer's transfer. The first layer fetches on the main stream. Each subsequent layer is fetched one layer ahead on the copy stream, after the current layer is available and its destination slot is free. The GPU issues the new-token write-back on the main stream before rider attention and the remaining shared projection and feed-forward work. The direction-specific copy endpoints can overlap with one another; the main stream waits for its own queued work. The final layer never prefetches across the step boundary. Two slots suffice for this schedule. Prefix and suffix timings sit outside the loop. A resident-only workload issues no transfers, second attention or rider bookkeeping.

For duration replay the pinned fork interprets the timing field in nanoseconds despite Chakra's legacy `duration_micros` spelling. AnalyticalMemory prices an operation using integer bytes divided by integer decimal GB/s plus configured latency (zero here). It serializes requests per endpoint. We use `REMOTE` for inbound and the spare `CXL` enum for outbound so the two physical directions have independent queues and rates. There is no physical CXL link in the configuration. The single-rank network carries no collectives. Transfer sizes are per-layer aggregates across the active riders, so per-copy launch and software overheads enter through the timing inputs.

## Running one case

From an environment with LLMServingSim's pinned Chakra module installed and analytical backend built:

```sh
python heterokv_trace.py --upstream /path/to/LLMServingSim --case case.json --out run-dir
```

Provide a separate directory per concurrent run. The directory receives `step.0.et`, the system/memory/network configurations, engine output `astra.log` and `result.json`. The last contains elapsed simulator cycles (one nanosecond each), step time in milliseconds, output tokens/s, bytes crossing each direction and the actual integer link rates. The `--binary` option overrides the standard upstream binary path.

| Case input | Definition |
|---|---|
| `case_id`, `layers`, `residents`, `riders` | Identity, model depth and cohort sizes. |
| `h2d_bytes_per_layer`, `d2h_bytes_per_layer` | Total inbound and outbound traffic of one layer; use measured transferred bytes where available, including block padding. |
| `h2d_gbps`, `d2h_gbps` | Directional effective copy bandwidths in decimal GB/s; rounded to the integer rate representable by the upstream backend. |
| `baseline_layer_ns`, `resident_attention_ns` | Main GPU work per layer. Resident attention is included in the baseline. Use a batch-appropriate resident pass value if riders change its masked-row cost. |
| `pre_attention_fraction` | Fraction of the non-attention time spent before the resident attention pass. Remaining non-attention work follows the rider override. |
| `rider_attention_ns` | Entire rider group's additional attention duration per layer. |
| `host_rider_layer_ns` | Exposed rider setup, gather/scatter and per-rider work that is not already in the other durations. Represented as critical-path delay; no separately simulated host instruction execution. |
| `prefix_ns`, `suffix_ns` | Non-layer costs outside the overlapped layer pipeline. |
| `contention_ns_per_layer` | Optional externally specified exposed HBM contention cost. The simulator does not infer a new contention factor in this mode. |
| `slots`, `serialized_fetch` | Rolling-buffer count (at least two), and optional switch for the serialized-copy control. |
| `hbm` | Optional independent shared-HBM queue described below. Cannot be used with an externally supplied contention penalty. |

## Shared-HBM queue sensitivity

With `hbm` set, operator reads and arriving copy writes contend for ASTRA's same `LOCAL` memory endpoint. Supply `gbps`, `weight_bytes_per_layer`, `resident_kv_bytes_per_layer`, `rider_kv_bytes_per_layer` and optionally `chunk_bytes`. Set `hbm.qkv_weight_bytes_per_layer` when the QKV tensor sizes are known. The remaining layer weight reads belong to the output projection and MLP. If the QKV byte count is omitted, the projection phases split weight reads by `pre_attention_fraction`. That fraction always controls the replayed timing split. Attention reads each cohort's own history.

Each operator issues its HBM reads and a residual duration chosen to preserve its isolated latency. This requires an isolated operation duration at least as large as its peak-bandwidth read time. For a transfer chunk the graph issues source and destination operations concurrently, then advances when both are complete. A local DMA write competes with the GPU reads, and D2H consumes local read service. There is no paper-derived landing penalty in this mode.

This is a finite-chunk FIFO approximation. Smaller chunks approximate finer arbitration but generate larger traces. It does not model DRAM banks, memory-controller priority, NVLink credits, CUDA launch jitter or DAK's directly addressed attention. Vary chunk size, compare against hardware and label GH200 outputs as simulated. Supplied layer times, residuals, numerical hardware parameters and their provenance remain part of the experimental evidence.
