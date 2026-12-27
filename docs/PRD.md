# CUDA Monte Carlo Option Pricer

## Objective

Build a reproducible C++17 portfolio project that prices European calls and puts under Black–Scholes assumptions. Use the analytical price to validate the simulations. Measure the sequential CPU, naive CUDA, and optimized CUDA engines on the same GPU host, then explain optimization results using profiler evidence.

## Scope

- Price a European option on one asset with constant volatility, continuously compounded risk-free rate, and continuous dividend yield. Each simulated path draws a single terminal price under geometric Brownian motion.
- Provide an analytical Black–Scholes reference and a sequential CPU Monte Carlo engine. Build and test both with a standard Linux C++ toolchain and no CUDA toolkit or GPU.
- Provide a naive CUDA engine that generates cuRAND normals and materializes discounted payoffs, plus an optimized CUDA engine that uses device Philox, kernel fusion, coalesced global memory access, and parallel reductions.
- Report sample mean, sample standard error and a two-sided approximate 95% confidence interval. Test deterministic cases separately from statistical accuracy cases.
- Supply a Colab notebook and Bash scripts that build, test, and benchmark the exact same repository revision on Linux. Target free Colab first, with a portable route for university HPC and RunPod.
- Export machine-readable results, plotting commands, and reproducible Nsight Compute commands. Document measured results and profiling evidence in a developer-focused README.md.

American and path-dependent options, Greeks, calibration, variance reduction, a GUI, and distributed or multi-GPU pricing are outside the initial scope.

## Acceptance criteria

| Milestone | Evidence |
| --- | --- |
| CPU reference and simulation | A clean CPU-only Release configure, build, and CTest run. Analytical fixtures, edge cases, and fixed-seed numerical checks pass. |
| CUDA engines | A clean CUDA-enabled Release configure, build, and CTest run on an NVIDIA GPU. Both backends pass numerical and path-boundary tests. |
| Remote workflow | The notebook or portable runner checks out an exact commit from a provided source, captures environment metadata, and exports benchmark artifacts. |
| Comparison | One host runs all three engines over the same benchmark matrix. Raw trials contain timing scopes, seed, path count, and correctness data. Missing or failed measurements carry status and reason. |
| Profiling and article | The project records Nsight Compute commands, tool and GPU metadata, representative reports, and evidence for each published optimization claim. If the selected host blocks hardware counters, record the permission error and complete counter-based analysis on an approved alternate host. |

The ZimaOS mini PC is the development host. Build and profile CUDA on a separate NVIDIA machine. Work inside the repository or an approved development environment. Existing host services and Docker configuration are outside scope. Purchases require user approval.
