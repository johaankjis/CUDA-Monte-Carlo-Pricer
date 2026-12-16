# From CPU to CUDA: Accelerating Monte Carlo Option Pricing by 46×

Monte Carlo pricing estimates an option's value by averaging discounted payoffs
across simulated market outcomes. Every path can be evaluated independently,
which makes terminal-price sampling a natural GPU workload. This project uses
the same European option model in three C++17 pricing engines to measure how RNG,
memory traffic and aggregation affect end-to-end performance.

On a Colab Tesla T4, the optimized engine priced 10 million paths in **12.54 ms**
median warm wall time. That was **46.54×** faster than the sequential CPU and
**9.35×** faster than the naive CUDA engine on the same host.

## Financial model

Under the Black–Scholes assumptions, the risk-neutral terminal price is

```math
S_T = S_0 \exp\left[(r-q-\tfrac{1}{2}\sigma^2)T+\sigma\sqrt{T}Z\right],
\qquad Z\sim\mathcal N(0,1).
```

Here `r` is the risk-free rate, `q` is the continuous dividend yield, and
`σ` is annualized volatility. A path contributes the present value of
`max(S_T - K, 0)` for a call or `max(K - S_T, 0)` for a put. The analytical
Black–Scholes formula provides an independent reference for the same model.
This example samples terminal values directly. It needs no time-stepping grid.

Each engine returns the sample mean, the sample variance, and a standard error
estimated as `sqrt(sample_variance / paths)`. The reported 95% interval uses a
normal approximation with a half-width of 1.95996 standard errors. Zero maturity
or volatility takes a deterministic path through the pricing interface.
Discounted payoffs use log prices and `expm1` to preserve small differences near
the strike. A Welford accumulator stores count, mean and centered second moment
and can merge partial results without subtracting two large squared sums.

## Three implementations

**Sequential CPU.** The C++ standard library supplies a seeded
`std::mt19937_64` and `std::normal_distribution<double>`. A single loop draws
one sample, prices its payoff, and adds it to the accumulator. This is the
sequential baseline for the comparison.

**Naive CUDA.** cuRAND's host API generates a contiguous array of double normals
using XORWOW. A separate CUDA kernel reads that array and writes discounted
payoffs. Neighboring lanes access neighboring elements. The program copies all
payoffs to pageable host memory and reduces them on the CPU. Device arrays use
approximately 16 bytes per path and the host copy transfers 8 bytes per path.
CUDA may block the host during the pageable device-to-host copy.

**Optimized CUDA.** Each participating thread initializes a Philox subsequence
with the trial seed and a unique thread index. Threads retain local RNG state
and consume two double normals from each `curand_normal2_double` call, advancing
through a grid-stride traversal. Tail checks exclude unused draws from the
accumulator. cuRAND's `curand_normal4` returns floats. The primary comparison
uses the double-precision generator and double payoff and moment arithmetic.

The fused kernel evaluates the payoff and updates thread-local moments without
writing normal or payoff arrays. Warp shuffles merge the lane accumulators.
A block reduction writes contiguous per-field partials, and subsequent device
reductions read those arrays and combine them until one aggregate remains.
The final host transfer contains a count, mean and second moment. The
implementation uses 256 threads per block and caps the initial optimized grid
at eight blocks per streaming multiprocessor. The cap controls how many threads
initialize Philox and how many paths each thread processes.

## Benchmark methodology

The Colab handoff compares the three engines in one Release executable on the
same host. The option is an at-the-money European call with spot and strike 100,
maturity one year, rate 5%, zero dividend yield and volatility 20%. The analytical
call price is approximately 10.4505835722. The default matrix has 10,000,
100,000, 1,000,000 and 10,000,000 paths, three warmups and ten measured
invocations per backend and size. Trial seeds run from 42 to 51. The launch
order rotates between path counts. Each backend uses its own random stream.

The primary wall-clock timer covers a warm invocation with reusable GPU
resources already prepared. It includes RNG work, synchronization, the
host-visible transfer and result finalization. GPU session construction is a
separate observation per process, repeated as metadata on that process's trial
records. The `price` CLI measures one-shot latency including construction and
teardown. Neither timing scope includes starting the process or calculating the
analytical reference.

Each trial's throughput is `paths / wall_seconds`; the reported throughput is
the median of those per-trial rates. It is not necessarily `paths / median wall
time`, especially for a multimodal timing distribution. Speedups are ratios of
median warm wall times for the same path count. The figures show medians with
p10–p90 error bars where applicable.

GPU event time covers the device work queued between events. For the naive
engine it brackets cuRAND generation and the payoff kernel. The generator seed
and offset are set before the start event, and the host copy and reduction follow
the stop event. For the optimized engine the event interval includes Philox
initialization inside the fused kernel and subsequent device reductions. The
end-to-end comparison uses synchronized wall time.

The measured source revision is
[`a49a57fa54a9ec20f3323bf7dff084e8b288784b`](https://github.com/johaankjis/CUDA-Monte-Carlo-Pricer/commit/a49a57fa54a9ec20f3323bf7dff084e8b288784b).
The [original results ZIP](results/t4-colab/pricer-results-a49a57fa54a9ec20f3323bf7dff084e8b288784b.zip)
contains the raw JSONL, test reports, environment, and all three Nsight reports.
The [evidence manifest](results/t4-colab/manifest.json) records its checksum, the
exact source archive checksum, run ID, and derived files.

## Measured results

The Colab runtime reported a Tesla T4 with driver 580.82.07, CUDA 13.0.88 and a
2.00 GHz Xeon with two visible logical CPUs. The benchmark used the sequential
CPU engine on that same host. The CPU-only, CUDA-build, and GPU-labelled test
reports all passed. All 120 trials match the source commit and report a clean
build.

| Paths | CPU median (ms) | Naive CUDA median (ms) | Optimized CUDA median (ms) | Optimized vs CPU | Optimized vs naive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.600 | 0.350 | 0.054 | 11.08× | 6.46× |
| 100,000 | 5.725 | 1.141 | 0.251 | 22.80× | 4.55× |
| 1,000,000 | 57.634 | 10.190 | 1.241 | 46.44× | 8.21× |
| 10,000,000 | 583.684 | 117.252 | 12.542 | 46.54× | 9.35× |

![Warm invocation time and throughput by path count](results/t4-colab/performance.svg)

The highest case-median throughput was **809.8 million paths/s** at 10 million
paths. The fastest individual trial reached 911.2 million paths/s. At that size,
optimized wall time had a p10–p90 range of 10.98–15.17 ms. Event time tracked the
same shift during the ten consecutive trials. The run did not record enough
telemetry to explain the shift. The [recomputed table](results/t4-colab/summary.csv)
includes the full spread, setup time, event time and accuracy statistics.

The separate GPU setup observations ranged from 161.5 to 353.2 ms for naive CUDA
and 154.2 to 211.7 ms for optimized CUDA. Setup includes session construction
and can include first-use CUDA initialization. It is recorded once per case and
excluded from warm timings. The benchmark does not establish a cold-start
speedup.

At one million paths, the naive event interval was marginally shorter than the
optimized interval (1.189 vs 1.224 ms), yet the naive warm invocation took
10.190 ms. At ten million paths, the median of naive wall time minus same-trial
event time was 94.20 ms, versus 0.021 ms for optimized CUDA. Two source-level
differences are consistent with that residual. The naive engine copies the full
80 MB payoff array and aggregates on the CPU. The optimized engine copies a
24-byte aggregate after reducing on the GPU. The residual covers several kinds
of host-side work and cannot quantify the copy and CPU reduction separately.

## What Nsight Compute shows

Nsight Compute 2025.3.1 captured the naive payoff, fused Philox/payoff, and two
hierarchical reduction launches at 1,048,576 paths. Nsight's
`dram__bytes.sum.per_second` metric was 17.55 Mbyte/s for the fused kernel and
10.02 Gbyte/s for the naive payoff kernel. These are rates over different kernels
with different work and durations, not total byte counts or end-to-end bandwidth.
The direction is consistent with replacing path-sized arrays with block partials.
The fused kernel also generates normals and reduces moments; the naive capture
excludes cuRAND generation, the host copy, and the CPU reduction.

The fused launch uses 65 registers per thread. Registers limited it to three
resident blocks per SM, with 75% theoretical and 69.26% achieved occupancy.
The report recorded zero local memory spilling requests. This warrants a
controlled block-size experiment, with end-to-end timings and resource metrics
for each build. See the [profiler findings and CSV exports](docs/PROFILING.md).

## Numerical accuracy and limitations

The CPU and GPU test suites check analytical fixtures, deterministic branches,
invalid input, and agreement with Black–Scholes in units of estimated standard
error. GPU tests also verify path counts near launch boundaries and same-seed
reproducibility for a fixed backend and launch geometry.

![Absolute pricing error and estimated standard error by path count](results/t4-colab/convergence.svg)

The analytical price was inside **118 of 120** approximate 95% intervals. The
two misses were the optimized 10,000-path case at seed 44 (2.11 standard errors)
and the naive 1,000,000-path case at seed 42 (2.21 standard errors). Each engine's
median reported standard error fell from about 0.147 at 10,000 paths to about
0.00465 at 10 million paths, consistent with `1/sqrt(N)` scaling. The hit rate
is descriptive. Seeds are reused across path counts and the samples can be
dependent. The normal approximation can also be unreliable for rare payoffs.

A comparison of the two complete CUDA engines combines changes in RNG,
intermediate arrays, launch structure, transfer volume and aggregation
placement. Isolating a particular optimization requires an experiment that
changes that factor while holding the others fixed. Measurements from one
Colab GPU apply to that device, workload and software configuration. The
[profiling protocol](docs/PROFILING.md) describes what to inspect before
choosing a block-size experiment.

## Reproduction

Build and test locally with a C++17 compiler and CMake 3.24 or later.

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel
ctest --test-dir build/cpu --output-on-failure
./build/cpu/pricer price --backend cpu --paths 1000000 --seed 42
```

For GPU reproduction, use the preserved
[Colab notebook](notebooks/CUDA_pricer_Colab_handoff.ipynb) and
[exact source archive](results/t4-colab/source/pricer-a49a57fa54a9ec20f3323bf7dff084e8b288784b.tar.gz).
Verify the archive against its
[SHA-256 checksum](results/t4-colab/source/pricer-a49a57fa54a9ec20f3323bf7dff084e8b288784b.sha256),
then open the notebook in Colab with an NVIDIA GPU runtime and upload the archive.
The notebook runs the CPU and CUDA tests and unprofiled benchmarks before
collecting Nsight Compute captures. Download the resulting artifacts before
disconnecting. The [remote instructions](docs/REMOTE.md) and
[shell runner](scripts/pricer_remote.sh) cover other Linux CUDA hosts.

To rebuild the published summary, profiler table, and figures, extract the raw
results ZIP and run the auditor. Install matplotlib in the analysis environment
to enable figure export. The output directory must not already exist. Use a
fresh Nsight export directory from [the profiling instructions](docs/PROFILING.md)
in place of `results/t4-colab/profile` to reproduce the profiler CSVs as well.

```bash
python3 -m zipfile -e \
  results/t4-colab/pricer-results-a49a57fa54a9ec20f3323bf7dff084e8b288784b.zip \
  /tmp/pricer-t4-results
python3 benchmarks/analyze.py /tmp/pricer-t4-results/artifacts /tmp/pricer-derived \
  --commit a49a57fa54a9ec20f3323bf7dff084e8b288784b \
  --profile-dir results/t4-colab/profile --figures
```
