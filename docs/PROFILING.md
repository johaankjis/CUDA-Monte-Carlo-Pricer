# Profiling the measured CUDA implementation

## Evidence and scope

The measured implementation is
`a49a57fa54a9ec20f3323bf7dff084e8b288784b`. The publication branch changes
analysis, documentation, and reproduction tooling, not the measured C++ or CUDA
source.

The preserved evidence is in
[`results/t4-colab/`](../results/t4-colab/):

- `pricer-results-a49a57fa54a9ec20f3323bf7dff084e8b288784b.zip` is the original
  Colab results archive. It contains the raw JSONL trials, test reports,
  environment, `capture.log`, and all three `.ncu-rep` reports.
- `source/` contains the exact measured Git archive and its SHA-256 checksum.
- `profile/` contains raw CSV exports from all three Nsight reports.
- `profile-summary.csv` is the compact table derived from those exports.
- `summary.csv`, `audit.json`, and the figures are derived from the unprofiled
  trials. They are not profiler outputs.

The captures used Nsight Compute 2025.3.1 on a Tesla T4 with compute capability
7.5 and 40 SMs. The driver was 580.82.07 and the toolkit was CUDA 13.0.88. Each
capture priced the same call fixture at **1,048,576 paths** with seed 42. This
is deliberately distinct from the 1,000,000-path benchmark case. The capture log
shows nine replay passes for each profiled kernel. Nsight replay and counter
collection change execution conditions, so neither the one-shot wall times in
`capture.log` nor `gpu__time_duration.avg` belongs in the application speedup
table.

The exported CSVs contain the raw metric names and units. As a cross-check, the
new `optimized-fused.csv` export agrees value-for-value with the original CSV in
the results ZIP across all 527 columns after removing thousands separators.

## Measured kernel metrics

`profiled_duration` below is Nsight's `gpu__time_duration.avg`. Occupancy is a
percentage of the device's peak sustained active warps. DRAM rate is the exact
`dram__bytes.sum.per_second` metric; its units are preserved rather than
normalized away.

| Capture | Launch | Grid × block | Profiled duration | Registers/thread | Theoretical occupancy | Achieved occupancy | Local spills | DRAM byte rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive payoff | 0 | 4096 × 256 | 1.825664 ms | 26 | 100% | 96.17% | 0 | 10.019719 Gbyte/s |
| Fused Philox/payoff | 0 | 320 × 256 | 3.431680 ms | 65 | 75% | 69.26% | 0 | 17.549422 Mbyte/s |
| Reduction | 0 | 2 × 256 | 30.688 µs | 44 | 100% | 20.87% | 0 | 0.969760 Gbyte/s |
| Reduction | 1 | 1 × 256 | 8.032 µs | 44 | 100% | 19.72% | 0 | 2.601594 Gbyte/s |

The fused and reduction kernels each use 192 bytes of static shared memory per
block; the naive payoff kernel uses none. The fused grid has 2.67 waves per SM.
Nsight describes a partial final wave, but its estimated benefit from removing
that tail is a hypothesis, not a measured optimization.

## What the captures support

### Path-sized arrays and DRAM traffic

At 1,048,576 paths, the naive payoff kernel reads an 8 MiB normal array and
writes an 8 MiB payoff array, using 8-byte doubles. Its capture excludes the
cuRAND generation kernel, the device-to-host copy, and the CPU reduction. The
fused kernel performs Philox initialization, normal generation, payoff
evaluation, and thread/block moment reduction without path-sized arrays. It
writes 320 block partials, each containing an 8-byte count, mean, and M2. The
reduction launches then combine those partials.

The different DRAM byte rates are consistent with that source-level difference
in memory traffic. They are rates over different kernels with different work
and durations, not total byte counts, application bandwidth, or isolated
measurements of fusion. The naive payoff kernel's 10.02 Gbyte/s and the fused
kernel's 17.55 Mbyte/s must not be turned into a standalone speedup claim.

The unprofiled trials supply the end-to-end evidence. At 10 million paths, the
median of same-trial wall time minus CUDA-event time was 94.20 ms for naive CUDA
and 0.021 ms for optimized CUDA. The source identifies two contributors to that
residual: the naive engine copies an 80 MB payoff array and reduces it on the
CPU, while the optimized engine copies one 24-byte aggregate after device
reduction. The residual also includes synchronization and other host work, so
it is not a direct PCIe or copy-only measurement.

### Register pressure and occupancy

The fused kernel uses 65 registers per thread. Nsight reports a three-block
register limit per SM, versus a four-block warp limit, giving 75% theoretical
occupancy. Achieved occupancy was 69.26%, and local-memory spilling requests
were zero. This is evidence of register-limited residency, not evidence of a
performance defect or a guaranteed gain from another block size.

The naive payoff kernel uses 26 registers per thread and achieved 96.17%
occupancy. Comparing its occupancy with the fused kernel's lower occupancy
does not establish which engine is faster: the fused kernel does substantially
more work per thread and avoids the path-sized traffic.

The reduction capture has two launches because 320 fused partials require two
256-thread blocks in the first reduction, followed by one block for the final
aggregate. Their achieved occupancies are low because those grids contain only
two blocks and one block on a 40-SM device. Their theoretical occupancy is 100%;
registers are not the limiting factor. These tiny-grid launches should not be
generalized into a reduction bottleneck at every path count.

### What is not isolated

The complete engines differ in RNG, intermediate storage, launch structure,
transfer volume, and aggregation placement. These captures do not isolate any
one of those changes. In particular:

- the naive payoff report does not include the cuRAND generation kernel;
- that report also excludes the naive engine's host copy and CPU reduction;
- kernel counters do not explain the 10-million-path warm-wall timing bands;
- no clock, power, temperature, or host-contention telemetry was recorded during
  the timed trials;
- no controlled block-size or fusion ablation has been run.

## Controlled follow-up

A block-size sweep is warranted because the fused kernel is register-limited,
not because an improvement has already been demonstrated. Keep the measured
`a49a57f` implementation as the baseline. Compare 128, 256, and 512 threads on
the same GPU and toolkit with the same financial inputs, seeds, warmups, and
unprofiled timing protocol.

Separate block size from total launched threads. The current grid cap is eight
blocks per SM, so changing block size also changes the thread cap and the number
of Philox-initializing threads. Either record that interaction explicitly or
add a comparison with comparable total thread counts. A geometry change can
change Philox's sample-to-path mapping, so require statistical agreement rather
than bitwise agreement across geometries.

For each candidate, record registers per thread, register-limited residency,
local spills, theoretical and achieved occupancy, DRAM metrics, device time,
and end-to-end warm wall time with its spread. Select a configuration only if
the unprofiled trials establish an improvement. No such optimization is part of
the measured results published here.

## Reproduce the exports and derived tables

The commands below use the preserved ZIP and a compatible Nsight Compute
installation. Offline import does not require a GPU. Use a matching Nsight
release where possible, and write to new output directories.

```bash
python3 -m zipfile -e \
  results/t4-colab/pricer-results-a49a57fa54a9ec20f3323bf7dff084e8b288784b.zip \
  /tmp/pricer-t4-results
mkdir -p /tmp/pricer-t4-profiles
for report in naive-payoff optimized-fused optimized-reduction; do
  ncu --import "/tmp/pricer-t4-results/artifacts/profile/$report.ncu-rep" \
    --page raw --csv > "/tmp/pricer-t4-profiles/$report.csv"
done

python3 benchmarks/analyze.py /tmp/pricer-t4-results/artifacts /tmp/pricer-derived \
  --commit a49a57fa54a9ec20f3323bf7dff084e8b288784b \
  --profile-dir /tmp/pricer-t4-profiles --figures
```

The [capture recipes](RESEARCH.md#profiling-recipes-for-implementation) describe
how the original reports were collected. Keep capture and analysis separate:
use unprofiled JSONL for application results, and Nsight reports for kernel
resource and memory evidence.