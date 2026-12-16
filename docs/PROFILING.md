# Profiling the measured CUDA implementation

The measured implementation is
`a49a57fa54a9ec20f3323bf7dff084e8b288784b`. Preserve the original results ZIP
and its untouched extracted files before analysis. Record the ZIP SHA-256,
benchmark environment, source commit, and Nsight Compute version next to the
reports. Save derived summaries and figures separately.

The profiler findings require the results archive. This document records the
capture and interpretation protocol pending verification of the reports.

## Inspect or export the reports

The [capture commands](RESEARCH.md#profiling-recipes-for-implementation) profile
the same option fixture at 1,048,576 paths. The capture size differs from the
1,000,000-path benchmark. Nsight Compute replay and counter collection affect
runtime, so use unprofiled JSONL trials for application speedups.

Inspect the existing `.ncu-rep` files using a matching Nsight Compute release
where possible. Import is an offline report operation and can be run on a
compatible system with the CLI installed. If the ZIP contains only the fused
kernel CSV, use the saved binaries to export the others. Write to a new output
directory to preserve all original captures.

```bash
mkdir derived-ncu
for report in naive-payoff optimized-fused optimized-reduction; do
  ncu --import "extracted/artifacts/profile/$report.ncu-rep" --page raw --csv \
    > "derived-ncu/$report.csv"
done
```

Identify launch IDs and kernel names before aggregating. A reduction capture can
contain multiple launches with different input counts. The naive payoff report
covers the payoff kernel. The cuRAND generation kernel, device-to-host transfer
and CPU reduction need separate evidence. A kernel report also cannot establish
how much of an application-level difference was caused by one optimization.

## Interpreting counters

| Observation | Evidence to record | Interpretation limit |
| --- | --- | --- |
| Fused kernel resource usage | Registers per thread, shared memory, block and grid sizes, and limiting occupancy resource | Higher register use can reduce resident warps. Occupancy alone does not determine runtime. |
| Scheduler behavior | Theoretical and achieved occupancy, active and eligible warps, and relevant stall metrics if collected | A difference between theoretical and achieved occupancy can also reflect wave count, tail effects or workload imbalance. |
| Memory behavior | DRAM bytes, throughput, sectors or requests, and local-memory evidence where available | Removed path-sized arrays are a source-level fact. The amount of traffic saved must come from comparable measurements. |
| Reduction overhead | Per-launch duration, geometry and size for the hierarchical reduction | One reduction launch cannot be generalized to every benchmark case. |
| Host overhead | Warm wall time, same-trial device event time and the one setup observation per case | Wall minus device time is a residual including host work, copy, synchronization and timer boundaries. It is not a direct PCIe measurement. |

Record metric units and the launch associated with each result. Use compatible
metrics and collection settings when comparing launches. If a metric or section
was absent from a report, treat it as missing evidence.

## Controlled follow-up

A block-size sweep is warranted when the baseline reports point to a resource
limit, poor latency hiding or too little work per block. Compare 128, 256 and
512 threads on the same GPU and toolkit, with the measured implementation kept
as its own committed baseline. Use the same seeds, same financial inputs,
validation checks, and unprofiled timing protocol. A changed launch geometry can
change Philox's sample-to-path mapping. Require statistical agreement rather
than bitwise agreement across geometries.

Separate the effect of block size from the effect of changing total launched
threads. The current optimized grid cap is expressed in blocks per SM, so a
block-size change also changes the thread cap. Record that interaction or run
a second comparison with comparable total thread counts. Record registers per
thread, register-limited residency, spills or local memory traffic, device time
and end-to-end time. Select a configuration only after the bank of measured
trials establishes an improvement for the workloads of interest.
