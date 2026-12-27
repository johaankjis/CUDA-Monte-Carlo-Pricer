# Technical research

Sources were accessed on 2026-12-16. Installed compiler and profiler versions may differ from the online manuals. Capture the versions used for each run.

## CUDA execution and measurement

- The CUDA Programming Guide describes SIMT execution, thread blocks, synchronization and global memory behavior. Use contiguous lane access for arrays and per-block output buffers. Use a separate kernel stage to merge across blocks, so the implementation uses stream ordering at the grid boundary. [Writing CUDA kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) · [Understanding CUDA memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)
- NVIDIA's Best Practices Guide recommends coalescing global loads and stores and minimizing host-to-device transfers. It distinguishes host timing of asynchronous work from event timing on a CUDA stream. Explicitly synchronize before reading wall-clock results. Use event time for the selected device stages and host wall time for comparison across engines. [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- Device code compilation targets a compute architecture, and supported host compilers depend on toolkit release. Set the CMake architecture explicitly and record the toolkit and host compiler on every GPU environment. [CUDA Linux Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) · [CMake CUDA architectures](https://cmake.org/cmake/help/latest/variable/CMAKE_CUDA_ARCHITECTURES.html) · [CMake FindCUDAToolkit](https://cmake.org/cmake/help/latest/module/FindCUDAToolkit.html)

## cuRAND

- The host API provides XORWOW, device generators, stream binding, explicit generator ordering and double-precision normal generation. Use `curandGenerateNormalDouble` for the array-based baseline and request an even number of values. Set the seed and reestablish the initial generator position for each timing trial. Record the ordering and toolkit. [cuRAND Host API overview](https://docs.nvidia.com/cuda/curand/host-api-overview.html)
- The device API supports Philox initialization with seed, subsequence and offset, plus a `curand_normal2_double` overload that returns a pair. Assign each logical thread its own subsequence, retain the thread-local state across its draws and handle a partially consumed pair explicitly. Benchmark the initialization work as part of the fused kernel. [cuRAND Device API overview](https://docs.nvidia.com/cuda/curand/device-api-overview.html)

## Nsight Compute

- Nsight Compute supports kernel filtering, launch selection, metric sections and report export. Inspect installed section names with `ncu --list-sections`. Kernel replay can rerun kernels and collect counters over several passes. Collect benchmark wall times in a separate, unprofiled process. [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- Start with Launch Statistics, Occupancy, Speed of Light and Memory Workload Analysis. Examine realized DRAM traffic, memory transactions and access efficiency, registers per thread and achieved occupancy. Use host timing and transfer sizes to account for the naive device-to-host copy. Kernel counters describe device kernels, and the workload wall timer covers the complete invocation. Where the environment supports it, collect evidence per kernel and include the cuRAND generation and reduction stages in the comparison. [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- Fusion, removing intermediate arrays, changing RNG and moving reduction onto the GPU can all affect runtime. Attribute individual gains only after an isolated change with comparable conditions. Candidate ablations are an unfused Philox path with the same draw mapping and a path that changes only the reduction placement. Report a combined effect when only the two final engines have been measured. [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- GPU performance counters can be restricted by the platform, which may surface as `ERR_NVGPUCTRPERM`. Record this reason and use an approved profiling environment with counter access. Colab's free limits and available GPU types vary, so a successful Colab CUDA run and counter access are separate checks. [NVIDIA performance counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM) · [Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Profiling recipes for implementation

Provide a `price` command that runs one invocation of the requested backend for the supplied fixture, and use stable kernel names `naive_discounted_payoffs`, `philox_fused_payoffs` and `reduce_payoff_moments`. Build in Release with optional source line information. First inspect the unfiltered kernel list on the selected toolkit to discover cuRAND's internal kernel names and match reduction launches. Then filter for focused captures. The following Bash commands assume the proposed CLI contract and kernel names.

```bash
mkdir -p artifacts/profile
ncu --version
ncu --list-sections

common=(--kind call --spot 100 --strike 100 --maturity-years 1 \
  --rate 0.05 --dividend-yield 0 --volatility 0.2 --paths 1048576 --seed 42)
sections=(--section LaunchStats --section Occupancy \
  --section SpeedOfLight --section MemoryWorkloadAnalysis)

ncu "${sections[@]}" --kernel-name-base function \
  --kernel-name 'regex:^naive_discounted_payoffs$' --launch-count 1 \
  --export artifacts/profile/naive-payoff \
  ./build/cuda/pricer price --backend cuda_naive "${common[@]}"

ncu "${sections[@]}" --kernel-name-base function \
  --kernel-name 'regex:^philox_fused_payoffs$' --launch-count 1 \
  --export artifacts/profile/optimized-fused \
  ./build/cuda/pricer price --backend cuda_optimized "${common[@]}"

ncu "${sections[@]}" --kernel-name-base function \
  --kernel-name 'regex:^reduce_payoff_moments$' \
  --export artifacts/profile/optimized-reduction \
  ./build/cuda/pricer price --backend cuda_optimized "${common[@]}"

ncu --import artifacts/profile/optimized-fused.ncu-rep --page raw --csv \
  > artifacts/profile/optimized-fused.csv
```

For each capture record the revision, backend, seed, path count, device, build configuration, NVIDIA driver, toolkit and profiler version. Verify that each filter captured the intended launch. Keep separate reports for different GPU models. Publish optimization conclusions after GPU data is collected.
