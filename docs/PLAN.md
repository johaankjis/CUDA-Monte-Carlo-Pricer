# Delivery plan

## Starting state

The repository started at `6918e177757c6d7f59d7ea8765c92e754d8f88c0` with `.gitattributes` as its only tracked file. The T3 workspace runs Debian 12 on x86-64 with Git 2.39.5 and Python 3.11.2. No C++ compiler, CMake, build tool or NVIDIA tool was on `PATH`, and no NVIDIA device node was visible in the environment. The planning milestone needs no toolchain installation. CPU compilation needs a C++ toolchain in the development environment or an equipped Linux runtime. CUDA compilation, testing, benchmarking and profiling run on the separate NVIDIA machine.

## Milestones

1. Commit the requirements, architecture, research, and delivery plan locally on `planning/baseline` for review. This documentation commit records the interface design.
2. After approval, the manager creates an implementation branch and commits the build targets, actual shared headers, internal statistics helpers and CLI contract. Verify a clean CPU-only configure and build before marking that commit as the interface baseline. Record its full SHA. If tools are missing in T3, run the check in an approved development environment or a remote Linux runtime with a C++ compiler.
3. Confirm provider availability and model IDs against T3 capabilities before launching any worker. Use separate orchestrator-managed Git worktrees pinned to the interface baseline for implementation assignments. Each assignment names its provider instance, model, starting SHA, writable paths, and verification commands. Return a commit SHA and test evidence.
4. Integrate worker commits on an integration branch, resolve conflicts there, and verify a clean CPU build and a clean CUDA build with GPU tests. The manager runs initial same-host benchmarks and profiles representative kernels. Record source revision, report filenames and any limits.
5. Request read-only independent review on the exact integrated SHA in a separate worktree. Record findings against that SHA and address them in integration. A new review request identifies any replacement SHA. Add the developer article and measured figures before release. Keep publishing and default-branch integration subject to user direction.

## Assignments

| Role | Provider and model | Writable paths and deliverable |
| --- | --- | --- |
| Manager | T3 instance `codex`, active model `gpt-6.2-sol` | `CMakeLists.txt`, `CMakePresets.json` if used, `cmake/`, `include/pricer/`, `src/common/`, `src/cli/`, `src/cuda/`, `tests/cuda/`, `README.md`, and planning docs. Own the interface, build, CLI, CUDA implementations, integration and profiling. Register worker-owned files in CMake. |
| CPU and numerical tests | T3 instance `claudeAgent`. T3 reports it is unauthenticated. Exact model ID pending a successful capability check. | `src/cpu/` and `tests/cpu/`. Implement Black–Scholes, sequential Monte Carlo, validation/fixture tests and statistical tests through the shared contract. |
| Benchmark and remote automation | T3 instance `codex`, proposed model `gpt-6.2-sol`, verified as the active Codex model and Codex child tasks are available. | `benchmarks/`, `notebooks/`, `scripts/`. Consume the stable CLI contract. Deliver JSONL collection and plots, portable build/test/benchmark runner, profiling command wrapper if needed, and Colab notebook. |
| Independent reviewer | T3 instance `opencode`, available catalog ID `openrouter/z-ai/glm-5.1:tee`. | Read-only checkout of the integrated SHA. Review correctness, numerical stability, RNG mapping and tail handling, same-host timing fairness, CPU-only portability, remote reproducibility and evidence for performance claims. Return findings with file locations and severity. |

Capability discovery is a preflight check. Confirm the selected model is accepted by each worker route when preparing launches. Keep the Claude assignment pending until authenticated and an exact model ID is available. Request changes to shared files through the manager so worktree ownership remains disjoint.

## Remote GPU workflow

1. **Prepare source.** Select an exact committed SHA and make it available through a user-approved Git remote or a Git bundle. For a local-only branch, create a bundle with `git bundle create /tmp/pricer.bundle <branch>`, upload the bundle to Colab or copy it to an approved remote Linux host, and clone it there. Check out the requested SHA detached and verify `git rev-parse HEAD`. Use a clean checkout for published measurements. In Colab, build in the runtime filesystem and export artifacts before disconnect.
2. **Preflight.** Select a Colab GPU runtime or obtain a GPU allocation from the HPC scheduler. On RunPod, use only an approved existing environment or an explicitly approved purchase. Record `nvidia-smi`, OS, host compiler, CMake, `nvcc`, toolkit and `ncu` versions where available. Check GPU compute capability, driver/toolkit compatibility, and writable storage. Use the site's CUDA and compiler modules on HPC when required. Run inside the allocated job with scheduler-provided device visibility. The generic runner operates without root or system configuration changes.
3. **Build and test.** Perform a CPU-only build on a development machine with the CPU toolchain and run the same CPU tests on the GPU host. Configure and build the CUDA variant remotely. Treat missing CUDA tools, no GPU allocation and GPU tests that skip as incomplete CUDA verification. Derive the architecture value from the visible GPU or accept it as an explicit runner input.
4. **Benchmark.** Run the CPU, naive and optimized workloads in the CUDA-enabled executable on the GPU host, using the shared benchmark protocol. Run the notebook on free Colab first, with explicit reduced-size runs if memory or the session limit requires them. Use the same shell runner in Colab, HPC and RunPod. Export raw JSONL, environment JSON, summaries and plots to persistent storage or download them before the session ends.
5. **Profile.** Preflight Nsight Compute separately and save profiler version and available sections. Run on the performance comparison GPU where access permits. Colab may lack the profiler or access to GPU hardware counters. Preserve the actual failure and profile on an approved alternate host. Label profiler and benchmark artifacts by their respective machines. On HPC, follow site policy and request the required access through the site. Idle time, installed components, GPU models and session limits can vary.

Proposed commands for the implementation milestone. The executable, runner, notebook and CMake switches are deliverables of later milestones.

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DPRICER_ENABLE_CUDA=OFF
cmake --build build/cpu --parallel
ctest --test-dir build/cpu --output-on-failure

# Set CUDA_ARCH to the visible GPU's CMake architecture value, for example 75.
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DPRICER_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:?set CUDA_ARCH for the allocated GPU}"
cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
ctest --test-dir build/cuda -L gpu --output-on-failure
```

## Outstanding decisions

- Select the exact Claude model after the `claudeAgent` instance authenticates.
- Decide where CPU compilation should run if the T3 development environment still lacks a C++ toolchain. A suitably equipped remote Linux runtime can run CPU tests without changing the ZimaOS host.
- Confirm how the first remote runtime will receive commits. A bundle can carry local-only revisions without a GitHub push.
- Record the Colab GPU, toolkit and driver on first allocation. Establish an approved counter-capable fallback if Colab denies profiling access.
- Confirm the smallest supported toolkit and compiler combination from real build evidence. Choose GPU launch parameters after measurements and revise benchmark sizes if the first GPU's capacity requires it.
