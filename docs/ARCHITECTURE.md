# Architecture

## Build and targets

Use CMake 3.24 or newer and C++17. Default to `PRICER_ENABLE_CUDA=OFF` and declare only CXX in the root project. Build the public headers, CPU library, CLI and CPU tests without CUDA headers, libraries, device discovery, or a GPU runtime dependency. Use CTest and its `BUILD_TESTING` option. Keep test dependencies in the repository or use a small standard-library test harness.

With `PRICER_ENABLE_CUDA=ON`, explicitly check for a CUDA compiler, enable the CUDA language, find the toolkit with `find_package(CUDAToolkit REQUIRED)`, and require CUDA C++17 on the CUDA target. Report a configure error with the missing prerequisite if CUDA was requested and discovery fails. Limit `CUDA::cudart` and `CUDA::curand` to the CUDA build. The CLI registers CUDA engines only when compiled with them and reports an unavailable backend when one is explicitly requested in a CPU build. CUDA tests carry a `gpu` label. Missing hardware can be recorded as a test skip, but a remote verification run requires the GPU tests to execute and pass.

Use CUDA 12.x or a newer compatible toolkit and a host compiler supported by that toolkit. Require `CMAKE_CUDA_ARCHITECTURES` explicitly for remote builds. Use the allocated GPU's compute capability for a single-host benchmark and permit an explicit semicolon-separated list for multi-architecture builds. Use separate build directories for CPU and CUDA builds. Use Release defaults with double precision and no fast-math flags. A profiling preset or build option can add line information without disabling optimization.

## Shared pricing contract

The interface below is the proposed contract for the next milestone. The manager will commit the actual declarations and CLI scaffolding before implementation worktrees are created.

| Declaration in `namespace pricer` | Meaning |
| --- | --- |
| `OptionKind { Call, Put }` | European payoff direction |
| `OptionSpec { kind, spot, strike, maturity_years, rate, dividend_yield, volatility }` | Numeric fields are `double`. Rates and volatility are annualized decimals. |
| `MonteCarloConfig { paths, seed }` | Both fields are `std::uint64_t`. Paths count actual payoff observations. |
| `MonteCarloResult { estimate, sample_variance, standard_error, ci95_low, ci95_high, paths }` | Statistics are `double`, with a `std::uint64_t` observed count. |
| `black_scholes(const OptionSpec&)` | Returns `double`. |
| `monte_carlo_cpu(const OptionSpec&, const MonteCarloConfig&)` | Returns `MonteCarloResult`, sequentially. |
| `monte_carlo_cuda_naive(const OptionSpec&, const MonteCarloConfig&)` and `monte_carlo_cuda_optimized(const OptionSpec&, const MonteCarloConfig&)` | Return `MonteCarloResult`. Declare CUDA entry points in a separate host-facing header. |

Put declarations in `include/pricer/pricing.hpp` and `include/pricer/cuda.hpp`. Put shared input validation, deterministic payoffs and result finalization in manager-owned internal code. The interface baseline will specify internal symbols and ownership before the CPU worker starts. Pricing functions have no console output. Invalid arguments throw `std::invalid_argument`, unsupported arithmetic range raises an explicit numerical error, and CUDA allocation, launch and synchronization failures surface as backend errors. The CLI exposes stable backend IDs `black_scholes`, `cpu`, `cuda_naive` and `cuda_optimized`, plus machine-readable price and benchmark modes. The manager owns CLI parsing and timing hooks and supplies them in the interface baseline as needed by the benchmark worker.

Require finite inputs, positive spot and strike, nonnegative maturity and volatility, a valid option kind, and at least two paths for Monte Carlo. Negative rates and yields are accepted. Check count conversions, device buffer size calculations and derived results for overflow. Report unrepresentable calculations explicitly. Zero maturity returns intrinsic value. At zero volatility use the discounted deterministic terminal payoff. Both deterministic branches return the requested count, zero variance and standard error, and a confidence interval collapsed to the exact payoff. A sampled zero variance in a stochastic case describes the sample and cannot establish that the true price is zero.

## Pricing and accuracy

Use risk-neutral terminal sampling with independent standard normal draws and double-precision payoff arithmetic.

```text
S_T = S_0 * exp((r - q - sigma^2 / 2) * T + sigma * sqrt(T) * Z)
Y_call = exp(-r * T) * max(S_T - K, 0)
Y_put  = exp(-r * T) * max(K - S_T, 0)
estimate = mean(Y)
sample_variance = M2 / (N - 1)
standard_error = sqrt(sample_variance / N)
CI95 = estimate +/- 1.959963984540054 * standard_error
```

Use Welford updates and mergeable count, mean and M2 partials so reduction order can differ without subtracting nearly equal squared moments. Use `std::erfc` for the reference normal CDF. Return raw interval endpoints and describe the interval as a normal approximation, with limitations for rare payoffs or small samples. Same-seed comparisons require reproducibility within a fixed executable, backend and launch geometry. CPU library versions and CUDA toolkit versions can change streams or arithmetic. Cross-backend correctness uses statistical agreement.

- Analytical tests cover published-formula fixtures, including an at-the-money call near 10.4505835721856 and put near 5.5735260222570 at spot and strike 100, maturity 1, rate 0.05, yield 0 and volatility 0.2. Use absolute tolerance `1e-10` for these fixtures. Include dividend yield, negative rates, put–call parity and deterministic limits with tolerances appropriate to the fixture scale.
- Check validation failures, count preservation, finite statistics, interval construction, and independently check moments against known observations, including constant data and a small nonconstant sequence. Exercise odd counts, one less and one more than GPU launch boundaries, and more than one block.
- Predeclare representative call and put cases and fixed seeds with adequate expected nonzero payoffs. For example, use 262,144 paths per case and seed, require positive finite standard error, and check absolute price error against `5 * standard_error + 1e-10`. Keep the 95% interval as a reported statistic and avoid requiring every seed to contain the reference. Use a separately reported multi-seed coverage experiment if coverage is evaluated. Keep rare-event cases outside the normal-coverage gate.

## Execution engines

**CPU.** Use a seeded `std::mt19937_64` and `std::normal_distribution<double>` once per invocation, with one sequential loop over paths and Welford updates.

**Naive CUDA.** On one stream, use cuRAND host API XORWOW with an explicit reproducible ordering mode, generate a device array of double normals, then launch a one-path-per-thread payoff kernel that reads and writes contiguous arrays. cuRAND normal generation uses pairs. Round the generation count up for odd requests, check for overflow, and ignore the surplus draw. Copy only the requested payoffs to the host and finish the Welford reduction on the CPU. Account for both arrays and full payoff transfer in measurements.

**Optimized CUDA.** Initialize device Philox from the requested seed and a unique subsequence per logical thread. Use a grid-stride traversal with adjacent lanes processing adjacent logical paths, reuse thread-local RNG state inside the kernel, and evaluate both values from each `curand_normal2_double` call when both map to valid paths. Assign the second draw to the next grid-stride iteration to keep lane indices contiguous on each iteration. Use an explicit valid-tail check so every path contributes exactly once. Fuse random generation, discounted payoff and per-thread statistics, then merge using a warp/block reduction. Store block results in contiguous per-field buffers and merge on the device in a follow-up reduction stage, repeating as necessary with a fixed tree for a given geometry. Transfer one aggregate to the host. Check actual memory traffic, register pressure and launch behavior on the target GPU. The fused kernel has no path-sized global array.

Use one stream per benchmark session, RAII-managed device allocations and cuRAND handles, and explicit error checks. Reuse buffers for warm invocation measurements and reset the generator to the trial seed inside the timed invocation. Select launch geometry using correctness and measured data. Start with 256 threads per block as a profiling candidate.

## Benchmark contract

- Use the same host, revision, Release build, inputs, seeds, double precision and path counts across backends. The initial matrix is the at-the-money call fixture at `2^16`, `2^20` and `2^24` paths, where device memory permits. Run three unmeasured warmups and at least ten measured trials per backend and size. Rotate backend order within a case to reduce run-order bias. Use identical timing seed schedules, even though engines consume different random streams.
- Report warm invocation wall time using `steady_clock`. It covers RNG reset, device work, synchronization, transfers and host reduction or result finalization, with reusable resources prepared before timing. Report session setup separately. If reporting fresh-process latency, acquire it separately and label its full scope. On GPU add a secondary CUDA-event metric on the work stream around RNG generation and compute through the final device kernel, including fused initialization where applicable. Exclude host-visible transfers and host reductions from that device metric. Synchronize before reading timings. Use warm invocation time for speedups against the CPU.
- Derive paths per second from each trial, then publish count, median, spread such as p10/p90, and speedups as ratios of median warm invocation times for the same case. Calculate summaries from raw unprofiled trials. Keep environment and workload comparisons contextualized by host and GPU.
- Emit one versioned JSONL record per trial with commit, dirty flag, run ID, backend, input parameters, path count, seed, timing scope, wall and optional device time, pricing statistics, analytical price, trial index, and status or error. Join by run ID to versioned environment JSON containing the CPU, GPU, driver, OS, toolkit, compilers, build flags and GPU architecture. Capture launch geometry for GPU trials. Save raw data before making plots. Record memory or runtime limits as skipped cases with reasons.
