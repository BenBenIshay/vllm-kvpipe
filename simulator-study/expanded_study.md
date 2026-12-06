# Link bandwidth and KV memory in a simulated HeteroKV decode step

This experiment asks when streaming host-resident requests increases total decode throughput, and how the answer changes as more requests fit in HBM. Each point compares the fastest simulated rider count with a resident-only decode step on the same simulated device, at the same context length and with the same KV pool. Both configurations keep the maximum number of full request histories in that pool. The comparison measures best attainable throughput for this placement policy. A scheduler might choose a different rider count.

## What varies

All runs use Qwen2.5-72B with a 76 GB FP8 weight budget, 16-bit KV, 14,724 useful tokens per request, two staging slots and a 480 GB host memory limit. Physical allocations round histories up to a multiple of 16 tokens. Capacity budgets use decimal GB.

| Simulated device | KV pool sizes (GB) | Inbound host bandwidths (GB/s) |
|---|---|---|
| GH200, 96 GB HBM, 4 TB/s | 12, 16 | 25, 40, 80, 120, 140, 160, 200, 240, 320, 419 |
| GH200, 144 GB HBM, 4.9 TB/s | 16, 24, 32, 48, 64 | 25, 49, 98, 147, 172, 196, 245, 294, 392, 419 |

The return link stays at 371 GB/s. Pie reported the 419/371 GB/s directional rates on the 96 GB device. The experiment assumes the same rates for the 144 GB configuration. Lower inbound rates are controlled sensitivity settings. Shrinking a pool leaves the remaining HBM reserved or unused. Every point leaves at least 4 GB outside the weight and KV allocations.

Each cell runs once for every feasible rider count under two treatments of HBM contention. In the timed treatment, HBM traffic slows GPU work by a supplied factor. In the shared-FIFO treatment, operator reads and DMA writes contend for a single simulated HBM endpoint in chunks of up to 32 MiB. Both use the same assumed bandwidth efficiencies and exposed host bookkeeping times derived from A100 inputs. GH200 operator timings still need hardware validation. These are native event replays of a fixed ready batch. They provide no request-queue or tail-latency measurement. The simulator and timing assumptions are documented in [the adapter](adapter.md) and [the case generator](gh200_cases.py).

## What the simulator returned

Job 2990546 completed 3,200 replays across 70 link/pool settings and two memory treatments. At the 57 overlapping rider counts from the previous native study, the terminal cycle counts matched exactly.

The table gives the shared-FIFO results on the 144 GB device with a 419 GB/s inbound link. The last column gives the first tested inbound rate at which any feasible rider count improved throughput over the resident-only run. The same first beneficial sampled rates occurred with the timed treatment. The experiment resolves outcomes at the tested rates.

| KV pool (GB) | Residents | Best riders at 419 GB/s | Resident-only tokens/s | Best tokens/s | Gain | First beneficial sampled inbound rate |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 3 | 3 | 118.60 | 155.59 | 31.19% | 147 GB/s (3% of peak HBM bandwidth) |
| 24 | 4 | 3 | 149.06 | 174.55 | 17.10% | 245 GB/s (5%) |
| 32 | 6 | 4 | 200.59 | 214.44 | 6.90% | 392 GB/s (8%) |
| 48 | 9 | 0 | 260.67 | 260.67 | 0% | None through 419 GB/s |
| 64 | 13 | 0 | 319.56 | 319.56 | 0% | None through 419 GB/s |

Increasing the pool raises absolute resident-only throughput and reduces the incremental benefit of streaming in these runs. At 196 GB/s (4% of HBM bandwidth), the 16 GB pool gains 2.84% and all four larger pools favor resident-only execution. In the 16 GB pool at 419 GB/s, the throughput gain comes with a longer decode step, from 25.30 to 38.56 ms. Even the sign of a small gain near a crossing needs validation against target timing measurements.

## Reproduction

In the study directory of a configured checkout on the HPC, submit `sbatch expanded_hpc.sh`. The pinned runtime and container setup are documented in [the study README](README.md). To use another deployment, run the following command inside its configured Python environment.

```sh
python expanded_matrix.py --upstream /path/to/LLMServingSim \
    --work /path/to/expanded-traces --results ./results --workers 4
```

[Every replay](results/expanded_matrix.csv) records cycle counts and traffic. [The per-setting comparison](results/expanded_best.csv) reports the best result over all feasible rider counts, the resident-only result, and their case IDs. [The manifest](results/expanded_run.json) identifies the executable, source versions, job number and directory with per-case Chakra traces, native logs and simulator configurations. The generator verifies agreement with previously archived nominal and shared-FIFO replays wherever the two studies overlap.
