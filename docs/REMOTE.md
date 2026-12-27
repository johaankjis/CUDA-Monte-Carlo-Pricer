# Exact-commit GPU handoff

The publication branch includes the
[Colab notebook](../notebooks/CUDA_pricer_Colab_handoff.ipynb) and the
[portable shell runner](../scripts/pricer_remote.sh). The notebook is the
complete Colab workflow. The runner exposes `archive`, `build`, `benchmark`, and
`profile` commands for other Linux CUDA hosts; run `archive` from a Git checkout
and the other commands from the extracted `pricer-<full-SHA>` source directory.

The accepted planning documents describe the initial design. Milestone 2 uses
Git archives for source transfer and the decimal path-count matrix below.
Nothing in the run needs a GitHub account or access to the ZimaOS filesystem.

## Export the reviewed revision

Run from the repository. Supply the exact integration SHA as `PRICER_SHA`.

```bash
revision=$(git rev-parse --verify "${PRICER_SHA:?set PRICER_SHA to the integration commit}^{commit}")
git archive --format=tar.gz --prefix="pricer-$revision/" \
  --output="/tmp/pricer-$revision.tar.gz" "$revision"
sha256sum "/tmp/pricer-$revision.tar.gz"
```

For Colab, open a notebook and select an NVIDIA GPU under **Runtime → Change
runtime type → Hardware accelerator**. Upload the source archive with the Files
panel or this Python cell. The selected GPU and time limits depend on
availability.

```python
from google.colab import files
uploaded = files.upload()
assert len(uploaded) == 1
archive_name = next(iter(uploaded))
print(archive_name)
```

Run the remaining Bash blocks in the same working directory. In Colab, prefix
each block with `%%bash` and use `%cd /content/pricer-<full-SHA>` in its own cell
after extracting the archive. In HPC use the allocated GPU job and any required
site-provided toolkit modules. For RunPod use an approved existing runtime.
Set `CUDA_VISIBLE_DEVICES` according to your allocation if more than one GPU is
visible. The executable uses CUDA device 0 within that visibility.

```bash
set -euo pipefail
archive=$(find . -maxdepth 1 -type f -name 'pricer-*.tar.gz' -print -quit)
test -n "$archive"
sha256sum "$archive"                     # Compare this with the exporter checksum.
revision=$(gzip -dc "$archive" | { git get-tar-commit-id && cat >/dev/null; })
test "$(basename "$archive")" = "pricer-$revision.tar.gz"
tar -xzf "$archive"
printf 'Extracted commit %s into %s\n' "$revision" "pricer-$revision"
```

## Build and validate

The following assumes the current directory is the extracted source root. It
captures the selected hardware and toolchain before doing work. The CUDA
architecture is taken from the selected GPU. If the query fails or lists multiple
devices, set `CUDA_ARCH` explicitly for the device under test.

```bash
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
python3 - "$revision" <<'PY'
import json
import sys
with open("artifacts/build-info.json") as source:
    info = json.load(source)
if info["commit"] != sys.argv[1] or info["dirty"] is not False:
    raise SystemExit("Build provenance does not match the exact source archive")
PY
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
```

## Benchmark and export

Run the benchmark only after GPU verification. The commands below run 3 warmups
and 10 measured trials per backend and size. Benchmark the CPU in the same CUDA
build on the same machine. The naive engine needs about 1.6 GB of free device
memory and 0.8 GB of host memory at 100 million paths, plus runtime overhead.
Enable that case explicitly with `BENCHMARK_100M=1` if capacity and runtime
permit. Preserve error records and exit codes even if one case fails.

```bash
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
```

After unprofiled runs have finished, check `command -v ncu`. If present, record
`ncu --version` and `ncu --list-sections`, then run the captures in
[RESEARCH.md](RESEARCH.md#profiling-recipes-for-implementation). A first capture
checks performance counter access. Save any permission error and use an
approved alternate host for profiler evidence if necessary. Attach profiler
reports and their metadata to the exported artifacts. Do not combine replay
timings with the unprofiled trials.

In Colab, package and download the artifacts before closing the runtime.

```python
from shutil import make_archive
from google.colab import files
files.download(make_archive("/content/pricer-run-artifacts", "zip", ".", "artifacts"))
```

## Development toolchain

For the local CPU build, the manager used a disposable micromamba prefix in
`/tmp` with CMake, Ninja and the conda-forge C++ toolchain. It needs a writable
temporary directory and outbound HTTPS. It may disappear if the container is
recreated or temporary files are cleaned. It requires no root or service change.

On Debian 12, a privileged alternative would be to run `apt-get update` followed
by `apt-get install --no-install-recommends build-essential cmake ninja-build`
inside the development container. Those commands require root or equivalent
package-manager privileges. They would write into the container's system paths,
persist for that writable container layer and typically disappear on container
recreation without an image or volume change. No privileged commands were used.
