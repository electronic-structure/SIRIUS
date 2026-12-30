#!/bin/bash
# Job on one GH200: apps/stacked/gh200_first_run.sh, gh200_stress.sh and gh200_compare.sh. A problem in one of them makes
# the job red, but the others are done anyway. Matrices for which the eigen-solver has failed are in gh200_matrices.
# With GH200_MODULES=4 the job has all modules of a node: apps/stacked/gh200_node.sh runs both scripts side by side.
# Runs inside the uenv of the build job, SIRIUS is unpacked in $GH200_STAGE.

GH200_STAGE="${GH200_STAGE:-/dev/shm/spack-stage}"
UENV="${GH200_UENV:-/user-environment}"
stop() {
    echo "STOP: $*"
    exit 1
}
# newest NAME FOLDER...: first program of this name which can be started
program() {
    local name="$1"
    shift
    find "$@" \( -type f -o -type l \) -path "*/bin/$name" -perm -u+x 2> /dev/null | sort | tail -1
}

echo "=================== set-up ==================="
SIRIUS_SCF="$(program sirius.scf "$GH200_STAGE")"
SIRIUS_STREAM="$(program sirius.stream "$GH200_STAGE")"
[ -n "$SIRIUS_SCF" ] || stop "no sirius.scf in the result of the build job"
[ -n "$SIRIUS_STREAM" ] || stop "no sirius.stream in the result of the build job"
export SIRIUS_SCF SIRIUS_STREAM

# nvcc and the compiler are in the view of the uenv or only in its store; a link would hide the files next to nvcc
nvcc="$(command -v nvcc || program nvcc "$UENV/env")"
[ -n "$nvcc" ] || nvcc="$(program nvcc "$UENV")"
[ -n "$nvcc" ] || stop "nvcc is not in the uenv"
nvcc="$(readlink -f "$nvcc")"
cuda="$(dirname "$(dirname "$nvcc")")"
gxx="$(program g++ "$UENV/env")"
[ -n "$gxx" ] || gxx="$(program g++ "$UENV")"
[ -n "$gxx" ] || stop "g++ is not in the uenv"
export GH200_CXX="$gxx"
gcclib="$(dirname "$(readlink -f "$("$gxx" -print-file-name=libstdc++.so.6)")")"
export PATH="$(dirname "$nvcc"):$PATH"
# the test of the kernels is compiled without paths of the libraries
for x in "$cuda/lib64" "$cuda/lib" "$gcclib"; do
    [ -d "$x" ] && LD_LIBRARY_PATH="$x${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export LD_LIBRARY_PATH
nvcc --version | tail -2
"$gxx" --version | head -1
python3 --version || stop "no python3"
command -v nvidia-cuda-mps-control > /dev/null || echo "nvidia-cuda-mps-control is not in PATH"
if ldd "$SIRIUS_STREAM" | grep "not found"; then stop "libraries of sirius.stream are missing"; fi
echo "cores: $(env -u OMP_NUM_THREADS nproc), NUMA of the cores: $(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L | sed 's/(UUID.*//'

# ------------------------------------------------------------------------------------------------------------------
# This script is itself one task of srun. Here it starts many MPI programs, also at the same time: find a way that works.
work="$(mktemp -d /dev/shm/gh200_job.XXXXXX)" || stop "can't write to /dev/shm"
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT TERM HUP
python3 - "$PWD/verification/test04" "$work" << 'PY' || stop "can't write the input of the first test"
import json, os, sys
folder, work = sys.argv[1:]
d = json.load(open(folder + "/sirius.json"))
f = d["unit_cell"]["atom_files"]
for k in f:
    f[k] = os.path.join(folder, f[k])
d["parameters"].update({"ngridk": [2, 2, 2]})
d["control"] = {"processing_unit": "cpu", "verbosity": 1}
json.dump(d, open(work + "/sirius.json", "w"))
PY
# starts PREFIX: two times 8 programs at once
starts() {
    local i j pids
    for j in 1 2; do
        pids=()
        for i in 1 2 3 4 5 6 7 8; do
            mkdir -p "$work/$i"
            rm -f "$work/$i/output.json"
            cp "$work/sirius.json" "$work/$i/"
            (cd "$work/$i" && OMP_NUM_THREADS=2 exec timeout -k 5 90 $1 "$SIRIUS_SCF" --output=output.json > log 2>&1 < /dev/null) &
            pids+=($!)
        done
        wait "${pids[@]}"
        for i in 1 2 3 4 5 6 7 8; do
            [ -s "$work/$i/output.json" ] && continue
            echo "does not work, last lines of program $i:"
            tail -n 6 "$work/$i/log" | cut -c1-300
            return 1
        done
    done
    return 0
}
alone="env $(env | grep -oE '^(PMI|PMIX|PALS|SLURM|OMPI)_[A-Za-z0-9_]*' | sed 's/^/-u /' | tr '\n' ' ')"
# programs which believe to be the same task share memory of MPI: this ends now and then with a bus error
ways=("alone|$alone" "as a part of this task|")
# srun would choose the GPUs again: this does not work if each program has to take the GPU of its module
[ "${GH200_MODULES:-1}" = 1 ] && ways+=("with srun|srun --overlap -n1 -c$(nproc) --gpus-per-task=1 --cpu-bind=none")
found=0
for x in "${ways[@]}"; do
    echo "start of MPI programs ${x%%|*}:"
    if starts "${x#*|}"; then
        echo "works"
        export LAUNCH="${x#*|}"
        found=1
        break
    fi
done
[ $found = 1 ] || stop "8 MPI programs at once can't be started inside of this job"

# ------------------------------------------------------------------------------------------------------------------
# both scripts print everything that is in their logs
export OMP_NUM_THREADS=1
mkdir -p gh200_matrices
export SIRIUS_STACKED_DUMP="$PWD/gh200_matrices"
if [ "${GH200_MODULES:-1}" = 4 ]; then
    # use of the GPUs; the job is the same without it
    ./ci/build-gssr.sh "$work/gssr" && export GH200_GSSR="$work/gssr/record" GH200_GSSR_OUT="$PWD/gh200_gssr"
    GH200_WORK="$work/node" ./apps/stacked/gh200_node.sh gh200_node.log
    exit
fi
GH200_WORK="$work/first_run" ./apps/stacked/gh200_first_run.sh gh200_first_run.log
code=$?
GH200_WORK="$work/stress" STACKED_TEST="$work/first_run/test_stacked_backend" STRESS_MATRICES="$SIRIUS_STACKED_DUMP" \
    ./apps/stacked/gh200_stress.sh gh200_stress.log || code=1
GH200_WORK="$work/compare" ./apps/stacked/gh200_compare.sh gh200_compare.log || code=1
if [ $code != 0 ]; then
    echo
    echo "a script has problems, see above"
fi
exit $code
