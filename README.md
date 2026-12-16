# From CPU to CUDA: Accelerating Monte Carlo Option Pricing

Monte Carlo pricing estimates an option's value by averaging discounted payoffs
across simulated market outcomes. Every path can be evaluated independently,
which makes terminal-price sampling a natural GPU workload. This project uses
the same European option model in three C++17 pricing engines to measure how RNG,
memory traffic and aggregation affect end-to-end performance.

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

GPU event time covers the device work queued between events. For the naive
engine it brackets cuRAND generation and the payoff kernel. For the optimized
engine it includes Philox initialization inside the fused kernel and subsequent
device reductions. The end-to-end comparison uses synchronized wall time.
Device time and profiler replay time serve different purposes.

The measured source revision is
[`a49a57fa54a9ec20f3323bf7dff084e8b288784b`](https://github.com/johaankjis/CUDA-Monte-Carlo-Pricer/commit/a49a57fa54a9ec20f3323bf7dff084e8b288784b).
The results archive is needed to independently verify the benchmark and profiler
captures before publishing numerical results.

## Numerical accuracy and limitations

The CPU and GPU test suites check analytical fixtures, deterministic branches,
invalid input, and agreement with Black–Scholes in units of estimated standard
error. GPU tests also verify path counts near launch boundaries and same-seed
reproducibility for a fixed backend and launch geometry. The portfolio analysis
will report confidence-interval hits as a descriptive count. Seeds are reused
across path counts, so those hits do not form an independent binomial coverage
experiment. Rare payoffs can also make the normal approximation unreliable.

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

For GPU reproduction, use [the Colab handoff and remote instructions](docs/REMOTE.md)
at the measured revision. Run the CPU and CUDA test suites, collect the
unprofiled benchmark trials, then collect Nsight Compute reports separately.
Download the exported artifacts before the runtime disconnects.

After extracting the results ZIP into a new directory, rebuild the summary and
figures from its per-case JSONL files. Install matplotlib in the analysis
environment to enable figure export.

```bash
python3 benchmarks/analyze.py extracted/artifacts derived-t4 \
  --commit a49a57fa54a9ec20f3323bf7dff084e8b288784b --figures
```
