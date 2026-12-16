# CUDA Monte Carlo Option Pricer

A C++17 comparison of three Monte Carlo engines for European options, with an
analytical Black–Scholes reference. The CPU build uses the standard library.
CUDA is optional and runs on a separate NVIDIA machine. See the [CLI contract](docs/CLI.md),
[remote GPU handoff](docs/REMOTE.md) and [research notes](docs/RESEARCH.md).

## Build and run

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --parallel
ctest --test-dir build/cpu --output-on-failure
./build/cpu/pricer price --backend black_scholes --kind call
./build/cpu/pricer price --backend cpu --paths 1000000 --seed 42
```

The at-the-money reference fixture has spot and strike 100, one year to maturity,
rate 5%, volatility 20%, and zero dividend yield. Its analytical call and put
prices round to 10.4506 and 5.5735.

Enable CUDA on the GPU machine. For a GPU with compute capability 7.5, pass
`-DPRICER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` at configure time.
Use the actual capability of the assigned GPU. CUDA 12 or newer, a supported
host compiler and an NVIDIA driver compatible with the toolkit are required.

## Simulating the discounted payoff

Under Black–Scholes assumptions the terminal stock price has a known lognormal
distribution. One standard normal draw per path is sufficient for a European
option. The engines evaluate the present value of the terminal payoff. Their
sample mean estimates the option price and the unbiased sample variance gives an
estimated standard error of `sqrt(variance / N)`. The CLI reports the mean plus
and minus 1.95996 standard errors as an approximate 95% interval. A sample with
few nonzero payoffs can give a poor normal approximation.

All three engines use double-precision payoff and moment arithmetic. The
payoff calculation uses discounted log prices and `expm1` to avoid subtracting
two close asset values near the strike. Welford updates and pairwise merges
maintain count, mean and centered second moment. Monte Carlo tests compare fixed
seed results to the analytical value in units of standard error. Exact prices
and degenerate cases have deterministic assertions.

| Engine | Work per invocation | Data needed by the host |
| --- | --- | --- |
| Sequential CPU | Seed and draw from a standard-library generator, price each path and update the moments serially | The host owns the accumulator |
| Naive GPU | Reset cuRAND XORWOW, generate contiguous double normals and run a separate payoff kernel | Copy all payoffs back and reduce them serially |
| Optimized GPU | Initialize Philox per participating thread, draw doubles in pairs, and fuse payoff and moments in a grid-stride traversal. Merge by warp, block and then reduction kernel when needed. | Copy one count/mean/M2 aggregate |

The naive engine allocates about 16 bytes per path in device arrays, plus up to
one extra normal for odd counts, and copies 8 bytes per path to the host.
Adjacent CUDA lanes read and write contiguous entries. The optimized engine
allocates no path-sized array. Threads retain Philox state inside the fused
kernel, and the reduction reads contiguous per-field block partials. The final
aggregate has three 8-byte fields.

The naive engine copies into pageable host memory. CUDA may block the host
during that device-to-host transfer despite the asynchronous API call. The
primary wall-clock measurement includes the transfer and subsequent CPU reduction.

The optimized engine uses `curand_normal2_double`. Philox also offers
`curand_normal4()`, whose `float4` output would change input precision even if
payoffs were evaluated in double. The primary comparison uses the double
generator and includes Philox state initialization inside the timed kernel.
Capped launch geometry allows threads to amortize initialization over multiple
draws. The initial cap is eight blocks per SM with 256 threads per block. Its
impact on occupancy, registers and memory traffic remains to be measured.

## Measurement and evidence

Compare the three engines in one Release build on the same remote host, with
warmups and trial timing from `steady_clock`. The primary wall time includes
RNG reset, GPU work, transfer, synchronization, and host finalization.
Warm trials reuse GPU resources and report setup separately. CUDA-event time
covers the selected device work and serves as a secondary diagnostic. Use a
separate Nsight Compute run for counters, since replay and instrumentation change
timings.

Report median runtime, variability, paths per second, speedups, absolute pricing
error and confidence intervals, together with the commit and platform metadata.
The comparison has pending GPU validation, measurements and profiler captures.
