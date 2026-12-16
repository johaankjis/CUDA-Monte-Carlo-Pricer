# CLI contract v1

`pricer info` emits a JSON object with `schema_version: 1`, `status: "ok"` and
`cuda_enabled`. This reports build support. It does not probe the GPU.

Every JSON record includes `commit` and `dirty`. A Git checkout records the
full commit SHA and worktree status at build time. An intact exact-commit Git
archive embeds its commit SHA and reports `dirty: false`. If provenance cannot
be determined, the corresponding field is `null`. Rebuild after updating a
checkout so the executable reflects its source.

`pricer price` and `pricer benchmark` accept these flags:

| Flag | Values or default |
| --- | --- |
| `--backend` | `cpu` (default), `black_scholes` (price only), `cuda_naive`, `cuda_optimized` |
| `--kind` | `call` (default) or `put` |
| `--spot`, `--strike` | 100 each |
| `--maturity-years` | 1 |
| `--rate`, `--dividend-yield`, `--volatility` | 0.05, 0, 0.20 |
| `--paths`, `--seed` | 1000000, 42. Unsigned 64-bit integers. |
| `--warmups`, `--trials` | Benchmark only. 3, 10. Warmup count can be zero. |

`price` runs one invocation with the given seed. `benchmark` creates one session
per process, runs unreported warmups, then reports one JSON object per measured
trial. Within each sequence, the seed is the base seed plus the zero-based index
modulo 2^64. Use the same base seed on all compared backends. A benchmark runner
can rotate backend order within each path-count case. No process startup overhead
or analytical validation is timed in either command.

Each successful JSON line contains:

- `schema_version`, `status`, `backend`, `timing_scope`, `trial_index`.
- `parameters` with `kind`, `spot`, `strike`, `maturity_years`, `rate`,
  `dividend_yield`, and `volatility`.
- `paths`, `seed`, `estimate`, `analytical_price`, `absolute_error`,
  `sample_variance`, `standard_error`, `ci95_low`, `ci95_high`.
- `wall_ms`, `setup_ms`, `device_ms`, `launch`.

For analytics, `paths` is zero, `seed` is null and the interval collapses to the
analytical price. `device_ms` and `launch` are null for CPU and deterministic
trials. On GPU `launch` contains the initial kernel's `blocks` and
`threads_per_block`. `setup_ms` measures GPU session construction and is repeated
as metadata on each line. The CPU has no separate session setup.

`warm_invocation` wall time covers the invocation, including the seed reset,
CUDA synchronization, transfers and CPU-side finalization. It uses a session with
resources already allocated. `one_shot` wall time includes session construction,
the invocation and session teardown. GPU event time measures stream work from RNG
through the final compute kernel and excludes host-visible copies and reductions.

An error writes a JSON line with `schema_version: 1`, `status` and `error`.
Exit codes are 2 for `invalid_input`, 3 for `unavailable`, 4 for
`numerical_error` and 5 for `backend_error`. A failure can follow earlier
successful trials. The automation layer adds workload and backend context to the
error, records source SHA, run ID and environment, and determines whether the
failed trial or case can be skipped. Benchmark runs and profiler captures are
separate. The initial benchmark sizes are 10,000, 100,000, 1,000,000 and
10,000,000, with 100,000,000 optional when the environment can support it.
