#!/usr/bin/env bash
# Bootstrap the CPU-only LLMServingSim runtime from an isolated Linux directory.
# Run on an allocated compute node. Working host: x86-64, Python 3.12.14,
# Apptainer 1.1.8. The image is upstream's scripts/docker-sim.sh image, pinned
# to the linux/amd64 Docker manifest corresponding to the actual build.
set -euo pipefail

runtime_dir=$(pwd -P)
repo="$runtime_dir/LLMServingSim"
sim_venv="$runtime_dir/pyenv"
image="$runtime_dir/astra-micro2024.sif"
sim_python=${SIM_PYTHON:-python3.12}
upstream_commit=94ae874bc16523a5b5aafd1b58dbbe5a01f41923
image_source=docker://astrasim/tutorial-micro2024@sha256:567a0f020f18de9b7391d620041d2fd10120d6e0f1485b5110e0db79c2849305

if [[ ! -e "$repo" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/casys-kaist/LLMServingSim.git
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --quiet --depth=1 origin "$upstream_commit"
    git -C "$repo" checkout --quiet --detach "$upstream_commit"
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$upstream_commit" ]]; then
    echo "The existing checkout is at a different revision. Use a fresh runtime directory." >&2
    exit 1
fi
git -C "$repo" submodule update --init --depth 1 -- astra-sim
astra="$repo/astra-sim"
git -C "$astra" submodule update --init --recursive -j 4 --depth 1 -- \
    extern/helper/fmt extern/helper/spdlog extern/graph_frontend/chakra \
    extern/network_backend/analytical extern/memory_backend/analytical

if [[ ! -f "$image" ]]; then
    apptainer pull --disable-cache "$image" "$image_source"
fi
# Upstream build.sh runs up to nproc jobs. Restrict its actual CPU affinity
# to our Slurm allocation (two CPUs by default, hard cap of sixteen).
cpus=$("$sim_python" - "${SLURM_CPUS_PER_TASK:-2}" <<'PY'
import os
import sys
available = sorted(os.sched_getaffinity(0))
selected = available[:max(1, min(16, int(sys.argv[1])))]
print(",".join(map(str, selected)))
PY
)
(
    cd "$astra"
    taskset -c "$cpus" apptainer exec --cleanenv --bind "$runtime_dir" \
        "$image" bash build/astra_analytical/build.sh -t congestion_unaware
)

"$sim_python" -m venv "$sim_venv"
py="$sim_venv/bin/python"
# Actual installed host Python packages on the reference run. Only the
# converter and protobuf schema of the pinned Chakra tree are needed.
"$py" -m pip install pip==25.0.1
"$py" -m pip install graphviz==0.21 grpcio==1.86.0 grpcio-tools==1.86.0 \
    markdown-it-py==4.3.0 mdurl==0.1.2 numpy==2.5.5 pandas==3.1.2 \
    protobuf==7.36.2 Pygments==2.21.0 pyinstrument==5.1.4 \
    python-dateutil==4.0.0 PyYAML==6.0.4 rich==15.0.0 scipy==1.18.1 \
    typing_extensions==4.16.0 tzdata==2026.6
chakra="$astra/extern/graph_frontend/chakra"
site=$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
mkdir -p "$site/chakra/schema/protobuf"
if [[ ! -e "$site/chakra/src" ]]; then
    ln -s "$chakra/src" "$site/chakra/src"
fi
"$py" -m grpc_tools.protoc -I "$chakra/schema/protobuf" \
    --python_out="$site/chakra/schema/protobuf" "$chakra/schema/protobuf/et_def.proto"
apptainer exec --cleanenv --bind "$runtime_dir" "$image" "$py" \
    -c 'from chakra.src.converter.llm_converter import LLMConverter; from chakra.schema.protobuf.et_def_pb2 import Node'
test -x "$astra/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
echo "LLMServingSim is ready in $runtime_dir"
