"""Audit a Colab result directory and derive tables and figures from raw trials."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles
from xml.etree import ElementTree


BACKENDS = ("cpu", "cuda_naive", "cuda_optimized")
LABELS = dict(zip(BACKENDS, ("Sequential CPU", "Naive CUDA", "Optimized CUDA")))
COLORS = dict(zip(BACKENDS, ("#42647b", "#ba581b", "#087d65")))
PATH_COUNTS = (10_000, 100_000, 1_000_000, 10_000_000)
Z_95 = 1.959963984540054


def check(condition, message):
    if not condition:
        raise ValueError(message)


def reference_price(parameters):
    spot, strike = parameters["spot"], parameters["strike"]
    years, vol = parameters["maturity_years"], parameters["volatility"]
    rate, yield_ = parameters["rate"], parameters["dividend_yield"]
    discounted_spot = spot * math.exp(-yield_ * years)
    discounted_strike = strike * math.exp(-rate * years)
    diffusion = vol * math.sqrt(years)
    standardized = (math.log(spot / strike) + (rate - yield_) * years) / diffusion
    d1, d2 = standardized + diffusion / 2, standardized - diffusion / 2

    def cdf(value):
        return math.erfc(-value / math.sqrt(2)) / 2

    if parameters["kind"] == "call":
        return discounted_spot * cdf(d1) - discounted_strike * cdf(d2)
    check(parameters["kind"] == "put", "unknown option kind")
    return discounted_strike * cdf(-d2) - discounted_spot * cdf(-d1)


def approximately(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12)


def audit_trial(row, revision, file):
    check(row["schema_version"] == 1 and row["status"] == "ok", f"{file}: failed trial or schema")
    check(row["commit"] == revision and row["dirty"] is False, f"{file}: invalid provenance")
    check(row["timing_scope"] == "warm_invocation", f"{file}: unexpected timing scope")
    fields = ("estimate", "analytical_price", "absolute_error", "sample_variance",
              "standard_error", "ci95_low", "ci95_high", "wall_ms", "setup_ms")
    check(all(math.isfinite(row[key]) for key in fields), f"{file}: nonfinite result")
    check(row["wall_ms"] > 0 and row["setup_ms"] >= 0, f"{file}: invalid timing")
    check(row["estimate"] >= 0 and row["sample_variance"] >= 0, f"{file}: invalid moments")
    if row["backend"] == "cpu":
        check(row["device_ms"] is None and row["launch"] is None and row["setup_ms"] == 0,
              f"{file}: unexpected CPU device or session metadata")
    else:
        check(math.isfinite(row["device_ms"]) and row["device_ms"] >= 0,
              f"{file}: invalid device timing")
        check(row["launch"]["blocks"] > 0 and row["launch"]["threads_per_block"] > 0,
              f"{file}: invalid CUDA launch geometry")
    check(approximately(row["analytical_price"], reference_price(row["parameters"])),
          f"{file}: analytical reference mismatch")
    error = abs(row["estimate"] - row["analytical_price"])
    se = math.sqrt(row["sample_variance"] / row["paths"])
    check(approximately(row["absolute_error"], error), f"{file}: error mismatch")
    check(approximately(row["standard_error"], se), f"{file}: standard error mismatch")
    check(approximately(row["ci95_low"], row["estimate"] - Z_95 * se) and
          approximately(row["ci95_high"], row["estimate"] + Z_95 * se),
          f"{file}: confidence interval mismatch")


def load_cases(results, revision):
    groups = defaultdict(list)
    parameters = None
    optional_paths = 100_000_000
    for file in sorted(results.glob(f"{revision}-*.jsonl")):
        paths, backend = file.stem[len(revision) + 1:].split("-", 1)
        paths = int(paths)
        check(paths in (*PATH_COUNTS, optional_paths) and backend in BACKENDS,
              f"{file}: unexpected workload or backend")
        check(file.with_suffix(".exit").read_text().strip() == "0", f"{file}: process failed")
        for line in file.read_text().splitlines():
            row = json.loads(line)
            check(row["paths"] == paths and row["backend"] == backend, f"{file}: mislabeled row")
            audit_trial(row, revision, file)
            if parameters is None:
                parameters = row["parameters"]
            check(parameters == row["parameters"], f"{file}: option parameters changed")
            groups[paths, backend].append(row)
        rows = groups[paths, backend]
        check(len(rows) == 10, f"{file}: expected ten measured trials")
        check([row["trial_index"] for row in rows] == list(range(10)),
              f"{file}: trial indices are missing or duplicated")
        check([row["seed"] for row in rows] == list(range(42, 52)), f"{file}: unexpected seeds")
        check(len({row["setup_ms"] for row in rows}) == 1, f"{file}: inconsistent session setup")
    sizes = (*PATH_COUNTS, optional_paths) if any(n == optional_paths for n, _ in groups) else PATH_COUNTS
    check(set(groups) == {(n, b) for n in sizes for b in BACKENDS}, "incomplete benchmark matrix")
    return groups


def audit_build(results, revision):
    check((results / "source-commit.txt").read_text().strip() == revision,
          "source commit manifest does not match")
    build = json.loads((results / "build-info.json").read_text())
    check(build["status"] == "ok" and build["cuda_enabled"] is True and
          build["commit"] == revision and build["dirty"] is False, "CUDA build provenance mismatch")
    expected = {
        "cpu-tests.xml": {"test_black_scholes", "test_cpu"},
        "cuda-build-tests.xml": {"test_black_scholes", "test_cpu", "test_cuda"},
        "gpu-tests.xml": {"test_cuda"},
    }
    verified = {}
    for filename, names in expected.items():
        tests = ElementTree.parse(results / filename).findall(".//testcase")
        check(len(tests) == len(names) and {test.attrib["name"] for test in tests} == names,
              f"{filename}: unexpected tests")
        for test in tests:
            check(test.attrib.get("status", "run") == "run" and not any(
                test.find(tag) is not None for tag in ("failure", "error", "skipped")
            ), f"{filename}: {test.attrib['name']} did not pass")
        verified[filename] = sorted(names)
    return verified


def summarize(groups):
    rows = []
    for (paths, backend), trials in sorted(groups.items()):
        wall = [trial["wall_ms"] for trial in trials]
        p10, *_, p90 = quantiles(wall, n=10, method="inclusive")
        device = [trial["device_ms"] for trial in trials if trial["device_ms"] is not None]
        rows.append({
            "paths": paths, "backend": backend, "trials": len(trials),
            "median_wall_ms": median(wall), "p10_wall_ms": p10, "p90_wall_ms": p90,
            "median_paths_per_second": median(1000 * paths / elapsed for elapsed in wall),
            "max_trial_paths_per_second": 1000 * paths / min(wall),
            "session_setup_ms": trials[0]["setup_ms"],
            "median_device_ms": median(device) if device else None,
            "median_wall_less_device_ms": median(
                trial["wall_ms"] - trial["device_ms"] for trial in trials
            ) if device else None,
            "median_absolute_error": median(trial["absolute_error"] for trial in trials),
            "median_standard_error": median(trial["standard_error"] for trial in trials),
            "interval_hits": sum(trial["ci95_low"] <= trial["analytical_price"] <= trial["ci95_high"]
                                 for trial in trials),
        })
    medians = {(row["paths"], row["backend"]): row["median_wall_ms"] for row in rows}
    for row in rows:
        row["speedup_vs_cpu"] = medians[row["paths"], "cpu"] / row["median_wall_ms"]
        row["speedup_vs_naive"] = medians[row["paths"], "cuda_naive"] / row["median_wall_ms"]
    return rows


def audit_exports(results, revision, groups, summary):
    environment = json.loads((results / "environment.json").read_text())
    check(environment["source_commit"] == revision, "environment revision mismatch")
    raw = {(paths, backend, row["trial_index"]): row for (paths, backend), trials in groups.items()
           for row in trials}
    merged = [json.loads(line) for line in (results / "trials.jsonl").read_text().splitlines()]
    check(len(merged) == len(raw), "merged trial count differs from raw records")
    for row in merged:
        key = (row["paths"], row["backend"], row["trial_index"])
        source = raw.pop(key)
        check(all(row[field] == value for field, value in source.items()),
              f"merged trial differs from raw record: {key}")
        check(row["run_id"] == environment["run_id"] and row["source_commit"] == revision and
              row["source_archive_sha256"] == environment["source_archive_sha256"] and
              row["exit_code"] == 0, f"merged trial provenance mismatch: {key}")
    expected = {(row["paths"], row["backend"]): row for row in summary}
    aliases = {"median_ms": "median_wall_ms", "p10_ms": "p10_wall_ms",
               "p90_ms": "p90_wall_ms", "paths_per_second": "median_paths_per_second"}
    with (results / "summary.csv").open(newline="") as exported:
        for row in csv.DictReader(exported):
            key = (int(row["paths"]), row["backend"])
            derived = expected.pop(key)
            check(all(approximately(float(value), derived[aliases.get(field, field)])
                      for field, value in row.items() if field not in ("paths", "backend")),
                  f"Colab summary differs from recomputed summary: {key}")
    check(not expected, "Colab summary omitted cases")
    return environment


def profile_summary(directory):
    """Extract publication metrics from Nsight Compute raw CSV exports."""
    files = sorted(directory.glob("*.csv"))
    check(files, f"{directory}: no Nsight Compute CSV exports")
    rows = []
    for file in files:
        with file.open(newline="") as source:
            reader = csv.reader(source)
            try:
                headers = next(reader)
                units = next(reader)
            except StopIteration as error:
                raise ValueError(f"{file}: incomplete Nsight Compute CSV") from error
            for values in reader:
                if not values:
                    continue
                metric = dict(zip(headers, values))
                unit = dict(zip(headers, units))

                def number(name):
                    return float(metric[name].replace(",", ""))

                kernel = metric["Kernel Name"].split("(", 1)[0].rsplit("::", 1)[-1]
                max_warps = number("device__attribute_max_warps_per_multiprocessor")
                theoretical_warps = number("sm__maximum_warps_avg_per_active_cycle")
                rows.append({
                    "report": file.stem,
                    "launch_id": int(metric["ID"]),
                    "kernel": kernel,
                    "grid_blocks": int(number("launch__grid_size")),
                    "threads_per_block": int(number("launch__block_size")),
                    "profiled_duration": number("gpu__time_duration.avg"),
                    "profiled_duration_unit": unit["gpu__time_duration.avg"],
                    "registers_per_thread": int(number("launch__registers_per_thread")),
                    "register_limited_blocks_per_sm": number("launch__occupancy_limit_registers"),
                    "static_shared_memory_bytes": int(number("launch__shared_mem_per_block_static")),
                    "theoretical_occupancy_pct": 100 * theoretical_warps / max_warps,
                    "achieved_occupancy_pct": number(
                        "sm__warps_active.avg.pct_of_peak_sustained_active"),
                    "local_spilling_requests": int(number("derived__local_spilling_requests")),
                    "dram_bytes_sum_per_second": number("dram__bytes.sum.per_second"),
                    "dram_bytes_sum_per_second_unit": unit["dram__bytes.sum.per_second"],
                    "waves_per_sm": number("launch__waves_per_multiprocessor"),
                })
    check(rows, f"{directory}: Nsight Compute CSV exports contain no kernel rows")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def figures(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "cuda-monte-carlo-pricer",
    })
    perf, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    convergence, axis = plt.subplots(figsize=(6.6, 4), layout="constrained")
    for backend in BACKENDS:
        cases = [row for row in rows if row["backend"] == backend]
        paths = [row["paths"] for row in cases]
        medians = [row["median_wall_ms"] for row in cases]
        colors = {"color": COLORS[backend], "marker": "o", "label": LABELS[backend]}
        axes[0].errorbar(paths, medians, **colors, capsize=3, yerr=[
            [row["median_wall_ms"] - row["p10_wall_ms"] for row in cases],
            [row["p90_wall_ms"] - row["median_wall_ms"] for row in cases],
        ])
        axes[1].plot(paths, [row["median_paths_per_second"] / 1e6 for row in cases], **colors)
        axis.plot(paths, [row["median_absolute_error"] or math.nan for row in cases], **colors)
        axis.plot(paths, [row["median_standard_error"] or math.nan for row in cases],
                  color=COLORS[backend], linestyle="--")
    for item in (*axes, axis):
        item.set(xscale="log", yscale="log", xlabel="Simulated paths")
        item.grid(True, which="major", alpha=0.25)
    axes[0].set_ylabel("Warm invocation time (ms)")
    axes[0].set_title("Median and p10–p90")
    axes[1].set_ylabel("Million paths per second")
    axes[1].set_title("Median throughput")
    axes[0].legend(frameon=False)
    axis.set_ylabel("Price units")
    axis.set_title("Median absolute pricing error (solid) and standard error (dashed)")
    axis.legend(frameon=False)
    for name, figure in (("performance", perf), ("convergence", convergence)):
        svg_path = output / f"{name}.svg"
        figure.savefig(svg_path, bbox_inches="tight", metadata={"Date": None})
        # Matplotlib pads SVG path lines with spaces; keep the generated files
        # deterministic and free of trailing whitespace.
        svg = "\n".join(line.rstrip() for line in
                        svg_path.read_text(encoding="utf-8").splitlines())
        svg_path.write_text(svg + "\n", encoding="utf-8")
        figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight",
                       metadata={"Software": None})
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="extracted directory with per-case JSONL files")
    parser.add_argument("output", type=Path, help="new directory for derived files")
    parser.add_argument("--commit", required=True, help="exact measured source revision")
    parser.add_argument("--figures", action="store_true", help="also generate figures with matplotlib")
    parser.add_argument("--profile-dir", type=Path,
                        help="directory of raw Nsight Compute CSV exports to summarize")
    args = parser.parse_args()
    try:
        verified_tests = audit_build(args.results, args.commit)
        groups = load_cases(args.results, args.commit)
        rows = summarize(groups)
        environment = audit_exports(args.results, args.commit, groups, rows)
        profile_rows = profile_summary(args.profile_dir) if args.profile_dir else None
    except (ValueError, KeyError, TypeError, OSError, ElementTree.ParseError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "summary.csv", rows)
    if profile_rows is not None:
        write_csv(args.output / "profile-summary.csv", profile_rows)
    audit = {"source_commit": args.commit,
             "run_id": environment["run_id"],
             "source_archive_sha256": environment["source_archive_sha256"],
             "verified_tests": verified_tests,
             "successful_trials": sum(row["trials"] for row in rows),
             "interval_hits": sum(row["interval_hits"] for row in rows)}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if args.figures:
        figures(rows, args.output)


if __name__ == "__main__":
    main()
