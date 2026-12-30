#!/bin/bash
# Compile gssr-record of the CSCS GPU Saturation Scorer (https://docs.cscs.ch/running/gssr) on the node which runs the job.
# Usage: ci/build-gssr.sh FOLDER
# If it works, FOLDER/record exists: "FOLDER/record -o OUT COMMAND..." records all GPUs of the node while COMMAND runs.
# GH200_DCGM_LIBRARY (file) and GH200_DCGM_INCLUDE (folder) are only needed if DCGM is at an unusual place.
# The measurements do not depend on it: if something is missing, one line says why and the job goes on without it.

commit=4b64f94
url=https://github.com/eth-cscs/GPU-Saturation-Scorer
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$1" && out="$(cd "$1" && pwd)" || exit 1
no() {
    echo "GSSR: NOT AVAILABLE, the job goes on without it: $*"
    rm -f "$out/record"
    exit 1
}
# first existing file or a slow search; never longer than some seconds
search() {
    local name="$1" x
    shift
    for x in "$@"; do [ -e "$x/$name" ] && echo "$x/$name" && return; done
    timeout 20 find /usr /opt -xdev -name "$name" 2> /dev/null | head -1
}

# -------------------------------------------------------------------------------------------------- source, two ways
src="$out/src"
rm -rf "$src"
GIT_TERMINAL_PROMPT=0 timeout 60 git clone -q "$url.git" "$src" 2> "$out/git.log" && git -C "$src" checkout -q "$commit" 2>> "$out/git.log"
if [ "$(git -C "$src" rev-parse --short=7 HEAD 2> /dev/null)" != $commit ]; then
    rm -rf "$src"
    mkdir -p "$src"
    timeout 60 curl -sfL "$url/archive/$commit.tar.gz" 2> /dev/null | tar xz -C "$src" --strip-components=1 2> /dev/null
fi
[ -f "$src/gssr-record.c" ] || no "its source can't be downloaded ($(tail -1 "$out/git.log"))"

# -------------------------------------------------------------------------------------------------------------- DCGM
lib="$GH200_DCGM_LIBRARY"
for x in $(ldconfig -p 2> /dev/null | awk '/libdcgm\.so/ {print $NF}'); do
    [ -z "$lib" ] && [ -e "$x" ] && lib="$x"
done
[ -n "$lib" ] || lib="$(search 'libdcgm.so' /usr/lib64 /usr/lib/"$(uname -m)"-linux-gnu /usr/local/lib64 /usr/local/lib)"
[ -n "$lib" ] || lib="$(search 'libdcgm.so.[34]' /nonexistent)"
[ -e "$lib" ] || no "libdcgm is not on this node"
version="$(basename "$(readlink -f "$lib")" | sed -n 's/^libdcgm\.so\.\([0-9][0-9.]*\)$/\1/p')"
header="$(search dcgm_agent.h ${GH200_DCGM_INCLUDE:+"$GH200_DCGM_INCLUDE"} /usr/include \
    /usr/include/datacenter-gpu-manager-4 /usr/local/include /usr/local/dcgm/include)"
include="$(dirname "${header:-/nonexistent/x}")"
if [ -z "$header" ]; then
    # only the library is installed: the headers of the same version are public
    include="$out/include"
    mkdir -p "$include"
    for f in dcgm_agent.h dcgm_api_export.h dcgm_errors.h dcgm_fields.h dcgm_structs.h; do
        timeout 30 curl -sfL "https://raw.githubusercontent.com/NVIDIA/DCGM/v$version/dcgmlib/$f" -o "$include/$f" ||
            no "headers of DCGM $version are not on this node and can't be downloaded"
    done
    header="downloaded"
fi
echo "GSSR: DCGM ${version:-of unknown version}, library $lib, headers: ${header%/dcgm_agent.h}"

# ------------------------------------------------------------------------------------------------------- compilation
cc="$(dirname "${GH200_CXX:-/nonexistent/x}")/gcc"
[ -x "$cc" ] || cc="$(command -v gcc || command -v cc)" || no "no C compiler"
compile() {
    "$cc" -O1 -g -I "$include" "$src/gssr-record.c" "$src/gssr-record-tests.c" "$lib" -Wl,-rpath,"$(dirname "$lib")" \
        -Wl,--unresolved-symbols=ignore-in-shared-libs -o "$out/gssr-record" > "$out/cc.log" 2>&1
}
patched="with ci/gssr-record.patch"
cp "$src/gssr-record.c" "$out/original.c"
if ! (cd "$src" && { git apply "$here/gssr-record.patch" || patch -s -p1 < "$here/gssr-record.patch"; } > /dev/null 2>&1) ||
    ! compile; then
    patched="WITHOUT ci/gssr-record.patch: rates above 2 GB/s are recorded as 0"
    cp "$out/original.c" "$src/gssr-record.c"
    compile || no "gssr-record can't be compiled: $(grep -m1 -i "error" "$out/cc.log")"
fi
echo "GSSR: gssr-record $commit is compiled $patched"

# Names of the folder and of the job in the results come from these variables. Without them the name of the machine is used.
cat > "$out/record" << 'SH'
#!/bin/bash
export SLURM_CLUSTER_NAME="${SLURM_CLUSTER_NAME:-${CLUSTER_NAME:-cluster}}" SLURM_JOB_ID="${SLURM_JOB_ID:-0}" SLURM_JOB_NAME=sirius-gh200-node
export SLURM_PROCID=0 SLURM_LOCALID=0 SLURM_STEP_ID=0 SLURM_NTASKS=1 SLURM_STEP_NUM_TASKS=1 SLURM_JOB_NUM_NODES=1
export SLURM_STEP_NUM_NODES=1 SLURM_GPUS_ON_NODE="${SLURM_GPUS_ON_NODE:-4}"
exec "$(dirname "${BASH_SOURCE[0]}")/gssr-record" "$@"
SH
chmod +x "$out/record"

# ------------------------------------------------------------------------------------------------- does it get numbers?
rm -rf "$out/trial"
mkdir -p "$out/trial"
timeout -k 5 40 "$out/record" -o "$out/trial" sleep 8 > "$out/trial.log" 2>&1
if ! python3 "$here/../apps/stacked/gh200_gssr.py" check "$out/trial"; then
    grep -v "warning: Job lasted" "$out/trial.log" | head -5
    if command -v dcgmi > /dev/null; then timeout 20 dcgmi profile --list -i 0 2>&1 | head -20; fi
    no "gssr-record does not get numbers from DCGM"
fi
