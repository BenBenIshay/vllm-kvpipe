# Hardware measurements and calibration inputs

The target GPU is a **96 GB GH200**. The project has physical measurements of the HeteroKV decode path on an **80 GB A100 on PCIe Gen4**. All A100 records here use Qwen2.5-32B-Instruct, FP16, 64 transformer layers, 16-token cache blocks, an emulated prefill handoff, forced rider counts, and the eager decode engine. A “rider” has a host-held history. A “resident” keeps its history in GPU memory. The context column is the history length on entry. The histories grow during the timed run.

## Input partitions

| File | Population | Intended use |
|---|---|---|
| `a100_calibration.csv` | 58 full-precision aggregate timing records from eight minimum-payload runs; 16 residents at starting contexts 128, 256, and 512, and one resident at 1024 | Estimate the resident-only step duration and the incremental overhead of the launch, attention, and bookkeeping paths. |
| `a100_validation.csv` | 124 aggregate records from 17 full-payload runs, including their 17 resident-only controls | Assess predictions against actual measurements after choosing parameters. The paper's original 32-point holdout is the one-resident subset with 1–4 riders at context 1024. The table also includes the six source runs' measurements at 5 and 6 riders and the separate 16-resident sweeps. |
| `a100_trace_primitives.json` | Operator-level times from two separately instrumented minimum-payload control traces at one resident, starting context 1024, with zero and three riders | Locate attention in the layer and quantify resident and rider kernel time separately. Time is in **nanoseconds**. |
| `a100_copy_contention.csv` | A100 matrix multiplication slowdown during concurrent device copies (`d2d`), host-to-device copies (`h2d`), and a no-copy control (`sleep`) | Independent microbenchmark evidence about copy interference with arithmetic kernels. `traffic` is decimal GB/s and `slow` is percentage slowdown. |

`step_ms` and `baseline_ms` are the original unprofiled run's aggregate step duration and zero-rider duration in milliseconds. Use only the zero-rider durations from the calibration file when evaluating independent absolute latency. Both partitions contain separate runs at the same configurations, and some come from the same Slurm jobs. All exported rows passed the harness's purity gate. The source run IDs, revisions, observation ranges, repeat counts, and hashes are included in each row. Repeats and rider counts in the same run share hardware and the zero-rider control. The original paper used an independent calibration procedure; its 1.7% result does not transfer to this simulator.

`h2d_bytes` is the harness-reported host-to-device payload per step. `nominal_h2d_bytes` gives the corresponding logical payload, even in minimum-payload controls. An intentionally reduced payload makes those controls numerically unsuitable for serving model output, but keeps copy launches and request management active. `d2h_bytes` is the **harness counter**; it reports zero in these files even though GPU traces show write-back copies and the asynchronous path sends one token's keys and values per rider and layer. Logical write-back per rider in Qwen2.5-32B is 262,144 bytes per step (4,096 per layer). For blind validation, the corresponding minimum-payload control carries the logical H2D byte count; full-payload step durations belong only to the comparison.

The trace extractor reads GPU kernel events on the stream running the model's rotary embedding, selects forward passes after the first three, and identifies transformer layers by the QKV projection and the neighboring normalization and rotary kernels. Within each layer, the first FlashAttention call serves the residents and the second serves the riders. Each call includes its split-KV combine kernel where present. Output is the median across step-level means of the first 63 layers. The final layer lacks a following QKV boundary. The script records any excluded forward passes. The two traces retain 45 and 44 passes. `prefix_to_resident_attention_ns` and both attention fields are included in `layer_kernel_busy_ns`. Instrumented forward wall time includes instrumentation and GPU gaps: do not treat it as unprofiled latency.

## Reproduction

Use the [HeteroKV campaign repository](https://github.com/BenBenIshay/vllm-kvpipe/tree/0e536905f1cfa60fb35b846ba238289d13aa29f7) at the pinned `heterokv-paper` revision. The two HPC directories below contain unmodified archived primary records. The simulation inputs contain derived values and hashes rather than bulk profiler traces.

```sh
python3 extract_runs.py --paper /path/to/heterokv-paper \
  --m22c /mnt/beegfs/benishay/paper_runs/20261019/m22c \
  --m23 /mnt/beegfs/benishay/paper_runs/20261020/m23
python3 extract_trace.py /mnt/beegfs/benishay/paper_runs/20261020/m23/traces > a100_trace_primitives.json
cp /path/to/heterokv-paper/v2/figs/data/abl_e1.csv a100_copy_contention.csv
```

In the public tree, `data/overhead/22_c_context/{CC,MB}_*.json` supply the 16-resident tests and controls. The HPC `KK_*.json` and `RB_{real,minb}*.json` supply the one-resident measurements. The CSV source hashes use LF line endings so a Windows Git checkout gives the same hashes as the committed Git blobs. Trace hashes use the original compressed bytes. `model/p4_qwen32b_a100.json` reports 65,527,841,856 weight bytes and 262,144 KV bytes per token. The campaign measured 25.1 GB/s host to A100, and used a 1,935 GB/s A100 HBM peak.

## GH200 evidence

The 80-layer Qwen2.5-72B configuration uses 8 KV heads of width 128 with 16-bit KV, or 327,680 bytes per token across all layers. The model weights occupy the paper's assumed 76 GB with FP8 storage. The source for these quantities and the 96 GB / 4 TB/s GPU is the [model and hardware configuration](https://github.com/BenBenIshay/vllm-kvpipe/blob/0e536905f1cfa60fb35b846ba238289d13aa29f7/model/overhead_model.py). The study has no physical GH200 Qwen2.5-72B operator trace or HeteroKV step measurement.

[Pie, §2.4](https://arxiv.org/html/2411.09317v1#S2.SS4) reports 419 GB/s CPU to GPU and 371 GB/s GPU to CPU, with only transfers larger than 16 MB reaching 95% of peak in its size sweep. With separate K and V transfers, each contiguous per-rider, per-layer copy has approximately 2,048 bytes per token; the bulk-bandwidth input is optimistic at short contexts. The per-layer HBM write contention coefficient of 1.06 in the manuscript is transferred from an A100 **device-copy** microbenchmark; its A100 **PCIe host-copy** coefficient is 4.55. Neither value measures HeteroKV C2C transfer interference on a GH200. [DAK, §2.3](https://arxiv.org/html/2604.26074v1#S2.SS3) provides independent evidence of GH200 slowdown under concurrent copies for its own benchmark.
