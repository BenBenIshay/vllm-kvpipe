# Evaluating HeteroKV with A100 measurements and LLMServingSim

When the GPU can hold only three complete request histories, can it serve more tokens per second by fetching additional histories from host memory during decode? At 14,724 tokens per request on a simulated 96 GB GH200 with a 16 GB KV pool, four additional requests raised aggregate throughput from **96.81 to 137.36 tokens/s**. The increase came at a cost. Each decode step took **50.96 ms**, up from **30.99 ms**. On a simulated 144 GB GH200 with a 64 GB KV pool, thirteen complete histories fit on the GPU at the same context length. The resident-only batch was fastest there at **319.56 tokens/s**.

For each fixed batch, a **resident** keeps its history on the GPU. A **rider** keeps its history in host memory and stages one layer at a time on the GPU. Every request is ready at the start of the step and produces one token. All requests in a given case have the same context length. Throughput is the number of participating requests divided by the recorded step duration. The study answers three questions.

| Question | Evidence |
|---|---|
| How closely does the simulator track measured decode times? | Physical A100 measurements with full transfers and a replay calibrated from reduced-transfer controls. [Error by workload](results/a100_error_by_workload.csv) |
| When does fetching additional histories help? | 518 native GH200 replays cover contexts, pool sizes and transfer schedules. A further 3,200 replays vary the link rate and available KV memory together across 70 settings and two memory-contention treatments. [Expanded experiment](expanded_study.md) |
| How well does the admission model choose a batch before seeing its throughput? | Offline choices scored against recorded A100 hardware timings and 15 nominal GH200 simulator configurations. The model supplies the rider count. The outcome comes from the hardware measurement or native replay for that count. [Admission experiment](admission_evaluation.md) |

![Measured and simulated A100 step durations, and simulated GH200 throughput as riders are added](results/decode_curves.png)

The left panel shows the median and range across available one-resident A100 measurements at a starting context of 1,024. The simulator underestimates the increase in step time at five and six riders. The right panel shows how slowing or serializing host transfers changes the GH200 result at the paper's operating point. The dotted line is the throughput from three GPU-resident requests. [Vector figure](results/decode_curves.pdf)

## Context length and KV capacity

We ran **518 native simulator executions** for Qwen2.5-72B with FP8 weights and 16-bit KV. The 401 nominal cases cover five context lengths for each of three memory configurations. Another 117 cases vary link speeds, GPU memory contention, or the overlap schedule at the paper's operating point. For each configuration, we first fill the KV pool with as many complete resident histories as it can hold. We then sweep every rider count that fits two staging slots in the remaining GPU memory and a full history per rider in host memory. This search keeps the resident count fixed. Each gain uses the resident-only baseline for that same hardware, pool and context. [All 518 executions](results/gh200.csv) · [Best choice per configuration](results/gh200_best.csv)

| GH200 | GPU KV pool | Context | Residents | Best riders | Resident-only tokens/s | Best tokens/s | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 GB | 16 GB | 4,096 | 11 | 21 | 353.69 | 469.86 | 32.8% |
| 96 GB | 16 GB | 8,192 | 5 | 9 | 163.53 | 239.88 | 46.7% |
| 96 GB | 16 GB | 14,724 | 3 | 4 | 96.81 | 137.36 | 41.9% |
| 96 GB | 16 GB | 24,576 | 1 | 3 | 35.11 | 68.62 | 95.4% |
| 96 GB | 16 GB | 32,768 | 1 | 2 | 33.87 | 57.84 | 70.8% |
| 96 GB | 12 GB | 14,724 | 2 | 4 | 68.72 | 122.26 | 77.9% |
| 144 GB | 64 GB | 14,724 | 13 | 0 | 319.56 | 319.56 | 0.0% |

Two details matter when interpreting the table. First, the 95.4% gain is sensitive to rounding down the resident count. At 24,576 tokens, two full histories require about 16.106 GB, just 106 MB more than the chosen 16 GB pool. Real context-length variation or a slightly larger pool would change the comparison. Second, the 144 GB configuration selected zero riders at **all five** tested context lengths. Even at 14,724 tokens, where four riders help the smaller system, the larger system serves 319.56 tokens/s with its resident requests alone. The reserved memory and KV pool sizes are deployment assumptions. The two GPU capacities and peak HBM bandwidths follow NVIDIA's specifications. [NVIDIA Grace Performance Tuning Guide](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/)

## What determines the operating point

At 14,724 tokens on the 96 GB system with a 16 GB KV pool, four and five riders deliver **137.36 and 137.22 tokens/s**, a difference of just 0.10%. The fifth rider increases step time from 50.96 to 58.30 ms. Even before saturation, a latency budget changes the choice. A service allowing at most 40% longer steps could use two riders, giving 116.03 tokens/s at 43.09 ms. The unconstrained peak would exceed that budget.

| Change at the same operating point | Best riders | Step at that count | Throughput gain |
|---|---:|---:|---:|
| Nominal link and contention | 4 | 50.96 ms | 41.9% |
| Half the directional link bandwidth | 2 | 46.52 ms | 11.0% |
| Double the nominal copy-induced slowdown of GPU work | 5 | 61.29 ms | 34.8% |
| Share one simulated GPU-memory queue between GPU reads and DMA writes, 8 or 32 MiB chunks | 4 | 48.42–48.57 ms | 48.9–49.3% |
| Disable overlap between inbound transfers and computation | 0 | 30.99 ms | 0.0% |

One rider brings about 4.83 GB across the link per step. At 419 GB/s, that transfer alone takes about 11.5 ms. The resident-only batch produces a token every 10.3 ms in aggregate. A fully serialized transfer is therefore already too expensive before adding rider attention or software overhead. In the nominal case, the next layer's transfer can overlap GPU work on the current layer. This is the mechanism the simulation tests.

The expanded experiment separates the effect of KV capacity from the effect of the link. At 14,724 tokens on the simulated 144 GB device with a 419 GB/s inbound link, the shared-queue replay gave a **31.19%** gain with a 16 GB KV pool, **6.90%** with a 32 GB pool and **zero** with a 48 or 64 GB pool. The first tested inbound rate that gave a gain rose from **147 GB/s** for a 16 GB pool to **392 GB/s** for a 32 GB pool. Each comparison uses the resident-only step for the same pool. [Settings and per-setting results](expanded_study.md)

The admission replay tests whether the scheduler could identify a productive count without first timing each candidate. At the 96 GB, 16 GB-pool operating point above, a byte ceiling selected two riders. The calibrated throughput rule selected four. The recorded simulator runs gave **116.03** and **137.36 tokens/s**, respectively. Across the 15 nominal configurations the rule chose the fastest count in nine and came within **4.96%** of the fastest count in all 15. Both rule and simulator use several A100-derived inputs, so these results describe decisions under the stated assumptions. [Policy inputs and scoring](admission_evaluation.md)

## How well the replay tracks real hardware

Calibration used eight reduced-payload Qwen2.5-32B FP16 A100 runs, two instrumented traces, and a separate copy-contention microbenchmark. The control runs keep the rider path active while transferring very few bytes. They supply the resident baseline and the fixed and per-rider work at each of four resident-count and context-length combinations. Testing uses separate runs at the same combinations with full transfers. Observed full-payload durations, baselines and transfer counters enter the score only. Some calibration and test runs share a Slurm allocation. [Measurement provenance](inputs/README.md) · [Fitted controls](results/a100_calibration_fit.csv)

| A100 residents | Starting context | Held-out points with riders | Mean absolute percentage error in step time | Mean absolute error in added time |
|---:|---:|---:|---:|---:|
| 16 | 128 | 21 | 1.00% | 0.48 ms |
| 16 | 256 | 21 | 0.53% | 0.29 ms |
| 16 | 512 | 21 | 0.63% | 0.35 ms |
| 1 | 1,024 | 44 | 2.13% | 1.42 ms |
| **Combined** | | **107** | **1.30%** | **0.80 ms** |

The largest absolute percentage error was **7.41%**. In the one-resident, six-rider case the simulator predicted about 68.46 ms where the hardware took about 73.94 ms. All 17 measured runs chose the same throughput-maximizing rider count as the replay among the counts tested. Eleven runs peaked at their largest tested count, which limits the evidence about the position of the true peak. The validation has 17 additional resident-only observations, for 124 total. A good fit at these A100 settings does not give a GH200 error bound. [Raw validation results](results/a100.csv) · [Errors by workload](results/a100_error_by_workload.csv) · [Selections by run](results/a100_selection_by_run.csv)

A second check sends GPU kernel reads and incoming copies through the same simulated HBM queue. It replays three of the same hardware runs using two transfer chunk sizes. Across the 20 points with riders in each replay, mean absolute step-time error is 2.05% at 8 MiB and 2.00% at 32 MiB. The largest error is about 7.71% in both. On the 21 available reduced-payload calibration settings, both chunk sizes reproduced the corresponding isolated replay to the nanosecond. The full-payload comparison tests the alternative contention model on A100. Its GH200 predictions remain sensitive to how the actual memory controller arbitrates concurrent requests. [Shared-memory-queue results](results/a100_memory.csv) · [Calibration audit](results/a100_memory_control_audit.csv)

## Simulator and hardware assumptions

The adapter constructs one Chakra execution trace per case and runs the native ASTRA analytical executable from LLMServingSim 2.0. Trace dependencies encode resident attention, the rider copy and attention path, write-back, the rolling slots, and shared GPU work. ASTRA returns completion cycles for the complete step. The target runs bypass the generic request scheduler because the experiment supplies a fixed batch. The stock serving frontend was separately exercised with ten requests using the upstream RTX PRO 6000 example and produced 352.39 generated tokens/s and an 11.18 ms mean time per output token. This checks the installation. [Adapter and trace semantics](adapter.md) · [Stock reference output](results/stock_reference.csv) · [LLMServingSim 2.0](https://arxiv.org/html/2602.23036v1)

The GH200 cases reserve 76 GB for weights and use 4,096 bytes of KV per token per layer across 80 layers. They assume a 480 GB host, use 16-token GPU cache blocks, and charge both staging slots to the same GPU KV pool as the residents. The 96 GB and 144 GB variants use 4.0 and 4.9 TB/s peak GPU bandwidth respectively. The nominal replay assumes 75% of peak for weight reads and 64% for KV reads, with rider bookkeeping and nominal landing contention transferred from A100. It holds shared projection time constant as more requests join the batch. At high batch sizes, compute saturation or masked attention work could reduce the gain. [Configuration generator](gh200_cases.py)

The 419 GB/s host-to-GPU and 371 GB/s return rates come from Pie's measurements on a 96 GB GH200. We carry those rates over to the 144 GB configuration as an assumption. Shorter histories can also generate separate K and V copies below the size at which Pie observes near-peak bandwidth. Using the full bulk rate can overstate short-context gains. Numerical token generation, request arrivals, queueing, time to first token, service-level goodput and competing systems such as DAK lie outside the simulated step. A GH200 measurement of the resident baseline, effective transfer rate during decode and the three-to-six-rider region would directly test the prediction that matters most for the paper. [Pie, §2.4](https://arxiv.org/html/2411.09317v1#S2.SS4)

## Reproduce the study

The HeteroKV implementation used for execution order is revision `1d62196cc4a12c3594553a883bacfd3a053f493b`. The paper's measurement archive is from `0e536905f1cfa60fb35b846ba238289d13aa29f7`. The runner records the LLMServingSim and ASTRA revisions, input hashes, job IDs and case counts in the result manifests. The primary jobs were A100 `2990459`, A100 shared HBM `2990464`, GH200 `2990466`, and the expanded GH200 sweep `2990546`. Each raw case directory on the study HPC contains the generated trace, simulator configuration, log and result under `~/heterokv-simulator/replays/<job>/<case>/`. The per-case outcomes for all four jobs are included here. [Pinned LLMServingSim source](https://github.com/casys-kaist/LLMServingSim/tree/94ae874bc16523a5b5aafd1b58dbbe5a01f41923)

To reproduce the admission scores from the archived outcomes, run `python score_admission.py` from this directory with Python 3.10 or later. To keep the archived files intact, pass `--output-dir` followed by an existing scratch directory. The script writes per-decision results for the main sweeps, the run-disjoint A100 check, and the GH200 step-duration caps. [Scoring details](admission_evaluation.md)

To run the native simulator, clone this branch and enter its study directory. The following commands assume Slurm and the pinned runtime installed under `~/heterokv-simulator`. For a fresh install, run the supplied `setup_runtime.sh` from the directory in which you want to install the runtime, on an allocated Linux node with Python 3.12 and Apptainer. Set `SIM_RUNTIME` to that directory if it differs from the default.

```sh
git clone --branch llmservingsim-study https://github.com/BenBenIshay/vllm-kvpipe.git
cd vllm-kvpipe/simulator-study
sbatch run_hpc.sh a100
sbatch run_hpc.sh a100_memory
sbatch run_hpc.sh gh200
# After all three jobs complete, check raw outputs and rebuild the summaries.
"${SIM_RUNTIME:-$HOME/heterokv-simulator}/pyenv/bin/python" analyze_study.py
# The expanded runner checks earlier GH200 cycle counts against results/gh200.csv.
sbatch expanded_hpc.sh
# Optional, in a Python environment with matplotlib installed.
python plot_study.py
```

The `*_cases.jsonl` files retain every parameter used in each execution, and the `*_run.json` files identify the source data. The analysis verifies the cases against the generators and recomputes transfer bytes, batch throughput, HBM allocation and the largest feasible rider count. The raw per-case CSVs are sufficient to explore other latency budgets or plot another point from this grid.
