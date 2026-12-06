# Admission decisions on recorded decode steps

This study asks whether a calibrated rule chooses a productive number of host-resident requests (riders). It scores the choice on A100 hardware timings and GH200 simulator timings. The paper's model supplies only the choice. Throughput comes from the chosen run's recorded step duration, using one output token per resident and rider per step.

## Reproduce the replay

Run `python score_admission.py` from this directory. The script requires Python 3.10 or later and uses the standard library. To compare output without overwriting existing files, pass an existing directory with `--output-dir DIRECTORY`.

| Output in `results/` | Unit of observation |
|---|---|
| `admission_choices.csv` | 17 A100 full-transfer sweeps and 15 nominal GH200 simulator configurations |
| `admission_heldout.csv` | Five A100 sweeps scored after reserving a sixth sweep to fit the saturation tail |
| `admission_latency_caps.csv` | Five illustrative step-duration caps on one GH200 configuration |

The zero-rider policy uses only residents. The byte-budget reference admits the largest group whose transfer fits within the resident-only step. The replay includes the manuscript's full budget and a second ceiling with the prototype's default 10% reserve. The throughput rule maximizes the estimated tokens per second over the offered homogeneous counts, including zero. The hindsight reference picks the fastest observed offered count. All ties favor fewer riders. A loss of 5% means the selected count delivers 95% of the fastest observed throughput. Percentage gains in the CSV use the named comparison as their denominator.

The prototype compares actual sequence lengths against its available byte budget each time a request arrives. Its feedback, queue ordering, configured caps, migration and closed-loop timing can also affect the outcome. The replay compares the two byte ceilings at one fixed cohort. The budget formula and default reserve are in `_should_admit_hybrid` and `_budget_margin`. [Prototype scheduling code, revision 1d62196cc](https://github.com/BenBenIshay/vllm-kvpipe/blob/1d62196cc/vllm/v1/core/sched/transfer_aware_admission.py)

## A100 measurements

The policy estimates the rider-free step, fixed overhead and per-rider work using only the applicable reduced-payload runs in `inputs/a100_calibration.csv`. The control fit retains attention and request management work. Its per-rider slope adds back the first layer's transfer, the HBM copy-interference cost and one token of write-back. The copy-interference coefficient is 4.55 and the link rate is 25.1 GB/s. Each control's full-size logical byte counter includes block rounding and sequence growth over the timed run. Its median bytes per rider approximate the policy input to this fixed-step replay. The full-payload durations used for scoring come from `inputs/a100_validation.csv`. Some controls and full-payload runs share an allocation, although their run IDs are disjoint. The control fit is the one implemented in `a100_cases.py`. [Input provenance and source revisions](inputs/README.md)

With the previously published 6.8 ms saturation tail, the throughput rule selected the fastest **tested** count in all 17 runs. Eleven runs stop at the count both the byte-budget reference and the throughput rule chose. The other six runs all belong to Slurm job 2190742, which supplied the published tail. They do not independently establish a throughput gain.

For the run-disjoint replay, the largest offered group (six riders) in `KK_k2_c1024_a` supplied the tail. Subtracting that group's observed H2D bytes divided by 25.1 GB/s from its measured step gives **7.61648 ms**. We excluded the entire calibration run and scored the five remaining sweeps from the same allocation. The policy selected five riders in each sweep. Five was the fastest measured count from zero to six and delivered **96.60–96.65 tokens/s**. The full byte budget selected four, delivering **88.42–88.85 tokens/s**. The paired throughput gain was **8.73–9.29%** (median **9.02%**). The 10%-reserve envelope selected three. These are five repeat sweeps at one workload with one resident and an initial context of 1,024 tokens. The original model and its choice of a saturated sample were informed by this campaign. The separate M23 full-payload sweeps end at four riders, before the saturation point.

The offered A100 counts come from the original forced-count sweeps. The 16-resident sweeps omit seven between six and eight, and the M23 sweeps end at four. Allowing every integer from zero to the same upper endpoint gives the same choices throughout this dataset. The endpoint still limits what can be learned about the unrestricted optimum.

## GH200 simulation

The 15 configurations cover five context lengths for each of three GPU/KV-pool settings. Each has a complete sweep through its configured memory-feasible rider limit. The controller reads the simulated rider-free step, uses a fixed 6.8 ms tail and applies the published slope to logical context bytes. The event simulator uses block-padded transfers and a dependency graph to determine the elapsed time. The two share A100-derived bookkeeping, efficiency and copy-interference assumptions. The comparison measures how the rule behaves under these assumptions. Physical accuracy on GH200 remains unverified. [Simulator inputs and hardware assumptions](gh200_cases.py)

The rule selected the fastest simulated count in **9 of 15** configurations. Its worst throughput loss against the best feasible simulated count was **4.96%**, at 4,096 tokens with a 12 GB KV pool on the 96 GB part (16 chosen, 20 fastest). It selected zero in all five 144 GB configurations with a 64 GB pool, where zero was fastest. Compared with the full byte ceiling, simulated throughput was **7.13–29.52% higher** (median **17.57%** across configurations). The median comparison with the 10%-reserve envelope was **18.29%**.

With 96 GB HBM, a 16 GB KV pool and 14,724-token contexts, the zero-rider baseline served **96.81 tokens/s** in **30.99 ms** per step. Both byte ceilings selected two riders, giving **116.03 tokens/s** in **43.09 ms**. The model chose four and delivered **137.36 tokens/s** in **50.96 ms**, the highest simulated rate. The four riders raised throughput by **18.38%** over the byte ceiling and **41.88%** over zero riders. Step duration rose by **64.46%** relative to zero riders.

In the same configuration, the cap experiment first excludes counts whose **estimated** step exceeds the specified threshold, then chooses by estimated throughput. The hindsight reference instead enforces the cap on recorded simulated duration. In each row the model chose the fastest count that met the cap in simulation.

| Step cap (ms) | Chosen riders | Simulated step (ms) | Simulated tokens/s |
|---:|---:|---:|---:|
| 40 | 1 | 39.16 | 102.15 |
| 45 | 2 | 43.09 | 116.03 |
| 50 | 3 | 47.03 | 127.59 |
| 55 | 4 | 50.96 | 137.36 |
| 60 | 4 | 50.96 | 137.36 |

These are steady, homogeneous decode steps with all requests already available. Queueing, prefill, mixed histories and per-request latency distributions require a separate online serving evaluation.
