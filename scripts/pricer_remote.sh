#!/usr/bin/env bash
set -euo pipefail

case ${1:-help} in
    archive)
        revision=$(git rev-parse --verify "${2:?supply a Git revision}^{commit}")
        output=${3:-.}
        mkdir -p "$output"
        filename="$output/pricer-$revision.tar.gz"
        git archive --format=tar.gz --prefix="pricer-$revision/" --output="$filename" "$revision"
        sha256sum "$filename"
        ;;
    build)
        set -euo pipefail
        mkdir -p artifacts
        revision=${PWD##*/pricer-}
        [[ "$revision" =~ ^[0-9a-f]{40}$ ]]
        printf '%s\n' "$revision" > artifacts/source-commit.txt
        {
          date -u
          uname -a
          cat /etc/os-release
          lscpu
          nvidia-smi
          nvidia-smi --query-gpu=index,name,uuid,compute_cap,driver_version,memory.total --format=csv
          c++ --version
          cmake --version
          nvcc --version
        } | tee artifacts/environment.txt

        arch=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.')}
        [[ "$arch" =~ ^[0-9]+$ ]]
        cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DPRICER_ENABLE_CUDA=OFF
        cmake --build build/cpu --parallel
        ctest --test-dir build/cpu --output-on-failure --output-junit "$PWD/artifacts/cpu-tests.xml"

        cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DPRICER_ENABLE_CUDA=ON \
          -DPRICER_CUDA_LINEINFO=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
        cmake --build build/cuda --parallel
        ./build/cuda/pricer info > artifacts/build-info.json
        python3 - "$revision" <<'PYTHON'
import json
import sys
with open("artifacts/build-info.json") as source:
    info = json.load(source)
if info["commit"] != sys.argv[1] or info["dirty"] is not False:
    raise SystemExit("Build provenance does not match the exact source archive")
PYTHON
        ctest --test-dir build/cuda --output-on-failure --output-junit "$PWD/artifacts/cuda-build-tests.xml"
        ctest --test-dir build/cuda -L gpu --no-tests=error --output-on-failure \
          --output-junit "$PWD/artifacts/gpu-tests.xml"
        python3 - <<'PY'
from xml.etree import ElementTree
tests = ElementTree.parse("artifacts/gpu-tests.xml").findall(".//testcase")
if not tests or any(test.find("skipped") is not None for test in tests):
    raise SystemExit("GPU verification requires every GPU test to run")
PY
        cp build/cuda/CMakeCache.txt artifacts/cuda-CMakeCache.txt
        ;;
    benchmark)
        set -euo pipefail
        revision=$(cat artifacts/source-commit.txt)
        paths=(10000 100000 1000000 10000000)
        if [[ ${BENCHMARK_100M:-0} == 1 ]]; then paths+=(100000000); fi
        backends=(cpu cuda_naive cuda_optimized)
        for i in "${!paths[@]}"; do
          n=${paths[i]}
          for j in 0 1 2; do
            backend=${backends[(i+j)%3]}
            output="artifacts/${revision}-${n}-${backend}"
            rc=0
            ./build/cuda/pricer benchmark --backend "$backend" --paths "$n" --seed 42 \
              --warmups 3 --trials 10 > "$output.jsonl" 2> "$output.stderr" || rc=$?
            printf '%s\n' "$rc" > "$output.exit"
          done
        done
        ;;
    profile)
        mkdir -p artifacts/profile
        if ! command -v ncu >/dev/null; then
          echo 'Nsight Compute (ncu) is unavailable in this runtime.' | tee artifacts/profile/status.txt
          exit 3
        fi
        (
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
        ) 2>&1 | tee artifacts/profile/capture.log
        ;;
    help|-h|--help)
        cat <<'HELP'
Usage:
  pricer_remote.sh archive REVISION [OUTPUT_DIR]
  pricer_remote.sh build
  pricer_remote.sh benchmark
  pricer_remote.sh profile

Run archive from a Git checkout. Run build, benchmark, and profile
from the root of the extracted pricer-<SHA> source archive. Set CUDA_ARCH
if the GPU architecture cannot be inferred. Set BENCHMARK_100M=1 to
include the optional 100-million-path case.
HELP
        ;;
    *)
        echo "Unknown action: $1" >&2
        exit 2
        ;;
esac
