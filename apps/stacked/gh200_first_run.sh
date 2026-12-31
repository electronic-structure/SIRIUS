#!/bin/bash
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

help_text="First run of the stacked engine on a GPU, made for a GH200. Everything goes into one log file.

  apps/stacked/gh200_first_run.sh [--no-stream] [--check] [LOG]

  --no-stream   only the test and the benchmark of the kernels; sirius.stream is not needed
  --check       only look if everything is there
  LOG           name of the log file (default: gh200_first_run.log)

Needed: nvcc and a C++ compiler, a GPU, python3 and, unless --no-stream is given, sirius.stream which was compiled with
SIRIUS_USE_CUDA=ON. The internet is not needed. The part on the GPU stops after 25 minutes at the latest, plus one minute to stop a program.

Environment variables:
  SIRIUS_STREAM   path of sirius.stream (default: searched in PATH and in build folders of this repository)
  LAUNCH          put before each program that uses MPI, for example LAUNCH=\"srun -n1 -c72\" if MPI programs do not
                  start alone
  GH200_ARCH            architecture for nvcc (default: sm_90)
  GH200_CXX             host compiler for nvcc (default: what nvcc takes)
  GH200_RUN_SECONDS     time of each run of the stream (default: 120)
  SIRIUS_STACKED_DUMP   folder for matrices of eigen-value problems which have failed (default: not saved)
  GH200_WORK            folder for temporary files (default: gh200_first_run.work next to the log)
"
run_stream=1
check_only=0
log=gh200_first_run.log
for a in "$@"; do
    case "$a" in
        --no-stream) run_stream=0 ;;
        --check) check_only=1 ;;
        -h | --help) echo "$help_text"; exit 0 ;;
        -*) echo "unknown option $a, try --help"; exit 2 ;;
        *) log="$a" ;;
    esac
done
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
log="$(cd "$(dirname "$log")" 2>/dev/null && pwd)/$(basename "$log")"
work="${GH200_WORK:-${log%.log}.work}"
arch="${GH200_ARCH:-sm_90}"
run_seconds="${GH200_RUN_SECONDS:-120}"
gpu_minutes=25
# the first GPU is used, also if the node has more
gpu="${CUDA_VISIBLE_DEVICES%%,*}"
# nproc takes OMP_NUM_THREADS for the number of cores
cores=$($LAUNCH env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2> /dev/null | tail -1)
case "$cores" in "" | *[!0-9]*) cores=1 ;; esac

# ------------------------------------------------------------------------------------------- is everything there?
missing=""
need() { missing="$missing"$'\n'"  - $1"; }
have() { command -v "$1" > /dev/null 2>&1; }

have nvcc || need "nvcc is not in PATH: load the module of CUDA (12.0 or newer)"
have python3 || need "python3 is not in PATH"
have timeout || need "timeout (GNU coreutils) is not in PATH"
if ! have nvidia-smi; then
    need "nvidia-smi is not in PATH: is this a node with a GPU?"
elif ! nvidia-smi -L 2> /dev/null | grep -q GPU; then
    need "nvidia-smi does not see a GPU: run this on a compute node, inside of an allocation with a GPU"
fi
for f in src/stacked/backend_cuda.cu apps/tests/test_stacked_backend.cpp src/core/cmd_args.cpp \
    apps/stacked/gh200_counters.py verification/test04/sirius.json; do
    [ -f "$root/$f" ] || need "$root/$f does not exist: the repository is not complete"
done
stream="${SIRIUS_STREAM:-}"
if [ $run_stream = 1 ]; then
    if [ -z "$stream" ]; then
        stream="$(command -v sirius.stream || ls -t "$root"/*/apps/stacked/sirius.stream 2> /dev/null | head -1)"
    fi
    if [ -z "$stream" ]; then
        need "sirius.stream is not found: compile SIRIUS with -DSIRIUS_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 \
-DSIRIUS_USE_FP32=OFF (target sirius.stream) and set SIRIUS_STREAM, or use --no-stream"
    elif ! $LAUNCH "$stream" --help > /dev/null 2>&1; then
        need "$stream does not start: $($LAUNCH "$stream" --help 2>&1 | head -2 | tr '\n' ' ')"
    fi
fi
if ! mkdir -p "$work" 2> /dev/null || ! touch "$log" 2> /dev/null; then
    need "can't write $log or $work"
fi
# nothing is left behind if the script stops here
if [ -n "$missing" ] || [ $check_only = 1 ]; then
    rmdir "$work" 2> /dev/null
    [ -s "$log" ] || rm -f "$log"
fi
if [ -n "$missing" ]; then
    echo "gh200_first_run.sh can't start, this is missing:$missing" >&2
    exit 1
fi
if [ $check_only = 1 ]; then
    echo "everything is there"
    exit 0
fi

# -------------------------------------------------------------------------------------------------------- helpers
: > "$log"
# names of the user, of the machine and of the home folder do not belong into a file which is sent around
clean() {
    sed -u -e "s#${HOME:-/nonexistent}#~#g" -e "s#$root#SIRIUS#g" -e "s#\b$(id -un 2> /dev/null || echo nobody)\b#USER#g" \
        -e "s#\b$(uname -n)\b#HOST#g"
}
say() { echo "$*" | clean | tee -a "$log"; }
title() { say ""; say "=================== $* ==================="; }
failures=""
start=0
# nvidia-smi which runs next to the stream must not stay behind
smi=""
trap '[ -z "$smi" ] || kill $smi 2> /dev/null' EXIT
trap 'exit 130' INT TERM
left() { echo $((gpu_minutes * 60 - (SECONDS - start))); }
# mark start|end NAME: time of a run for the table of gh200_gssr.py
mark() {
    [ -z "$GH200_MARKS" ] || echo "$(date +%s.%N) $1 ${gpu:-0} $2" >> "$GH200_MARKS"
}
# mark_steady NAME < output of sirius.stream: the same for the steady state, which the program has found itself
mark_steady() {
    [ -n "$GH200_MARKS" ] || return 0
    awk -v name="${gpu:-0} $1, steady" '/^time of the steady state:/ {a = $6; b = $8}
        END {if (b) printf "%s start %s\n%s end %s\n", a, name, b, name}' >> "$GH200_MARKS"
}
# run NAME SECONDS COMMAND...: output goes to the log, the program is stopped after this time
run() {
    local name="$1" limit="$2" code lines t0=$SECONDS
    shift 2
    if [ "$(left)" -lt "$limit" ]; then limit=$(left); fi
    if [ "$limit" -lt 20 ]; then
        say "SKIPPED $name: no time left"
        failures="$failures"$'\n'"  - $name was skipped, no time left"
        return 1
    fi
    title "$name"
    lines=$(wc -l < "$log")
    mark start "first run: $name"
    # --foreground: the signal goes only to the program, which then finishes in order and prints its summary
    $LAUNCH timeout --foreground -s TERM -k 60 "$limit" "$@" 2>&1 | clean | tee -a "$log"
    code=${PIPESTATUS[0]}
    mark end "first run: $name"
    tail -n +"$lines" "$log" | mark_steady "first run: $name"
    say "[$name: exit code $code, $((SECONDS - t0)) s]"
    if [ $code = 124 ] && [ "$stop_is_good" = 1 ]; then code=0; fi
    if [ $code != 0 ]; then failures="$failures"$'\n'"  - $name: exit code $code"; fi
    return $code
}

# -------------------------------------------------------------------------------------------------------- machine
title "machine"
{
    date -u
    uname -srm
    git -C "$root" log -1 --format='commit %h %s' 2> /dev/null
    grep -m1 -i "model name" /proc/cpuinfo || lscpu | grep -i "model name"
    echo "cores for this process: $cores, memory: $(awk '/MemTotal/ {printf "%.0f GB", $2 / 1e6}' /proc/meminfo)"
    echo "page size: $(getconf PAGESIZE)"
    nvcc --version | tail -2
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,clocks.max.sm,power.limit --format=csv
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    env | grep -E "^(SIRIUS|OMP|OPENBLAS|MPICH)_" | sort
} 2>&1 | clean | tee -a "$log"

# ---------------------------------------------------------------------------------- the backend without the rest of SIRIUS
title "compilation of the test"
test_bin="$work/test_stacked_backend"
(
    cd "$root" || exit 1
    set -x
    nvcc ${GH200_CXX:+-ccbin "$GH200_CXX"} -O3 -std=c++17 -arch="$arch" -DSTACKED_STANDALONE -I src src/stacked/backend_cuda.cu \
        apps/tests/test_stacked_backend.cpp src/core/cmd_args.cpp -lcublas -lcufft -lcusolver -o "$test_bin"
) 2>&1 | clean | tee -a "$log"
if [ ! -x "$test_bin" ]; then
    say "STOP: the test of the kernels was not compiled, see above"
    exit 1
fi

start=$SECONDS
stop_is_good=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run "test, default" 200 env SIRIUS_STACKED_CHECK=1 "$test_bin"
kernels_ok=$?
run "test, other kernels" 100 env SIRIUS_STACKED_CHECK=1 SIRIUS_STACKED_FFT=lines SIRIUS_STACKED_GEMM_LARGE=1 \
    SIRIUS_STACKED_GEMM_TILE=64x32x32 "$test_bin"
# the kernel for products with tensor cores is not the default, its failure stops nothing
run "test, products with tensor cores" 100 env SIRIUS_STACKED_CHECK=1 SIRIUS_STACKED_GEMM_TILE=tensor64x64 "$test_bin"
run "test, libraries" 200 env SIRIUS_STACKED_CHECK=1 SIRIUS_STACKED_FFT=cufft SIRIUS_STACKED_GEMM=cublas \
    SIRIUS_STACKED_EIG=batched "$test_bin"
libraries_ok=$?
# a benchmark which is stopped has printed its first numbers, this is not a problem
stop_is_good=1
run "benchmark, default" 120 "$test_bin" --no_tests --bench
run "benchmark, libraries" 120 env SIRIUS_STACKED_FFT=cufft SIRIUS_STACKED_GEMM=cublas SIRIUS_STACKED_EIG=batched \
    "$test_bin" --no_tests --bench
# which kernels take the time, and which versions are the best: about two minutes
run "time of the kernels, default" 60 env SIRIUS_STACKED_PROFILE=1 "$test_bin" --no_tests --bench --crystals=32
run "time of the kernels, lines and own matrix products" 60 env SIRIUS_STACKED_PROFILE=1 SIRIUS_STACKED_FFT=lines \
    SIRIUS_STACKED_GEMM=native "$test_bin" --no_tests --bench --crystals=32
run "time of the kernels, products with tensor cores" 60 env SIRIUS_STACKED_PROFILE=1 SIRIUS_STACKED_GEMM_TILE=tensor64x64 \
    "$test_bin" --no_tests --bench --crystals=32
run "comparison of versions" 240 "$test_bin" --no_tests --scan
# one large crystal: the stack are its k-points and spins, here 1 against all of them; the subspace has up to 3 x bands
for size in "26 107 82 104" "41 200 70 1" "41 200 70 28" "60 288 99 1" "60 288 99 20"; do
    read -r atoms bands box problems <<< "$size"
    run "benchmark, $atoms atoms, $bands bands, box $box, $problems k-points and spins" 60 "$test_bin" --no_tests --bench \
        --crystals=1 --repeat=2 --bands="$bands" --box="$box" --kpoints="$problems"
done
# eigen-values all at once (the default up to n = 1536) and one after the other; plane waves do not matter here
for method in batched single; do
    for size in "200 1" "288 20" "396 16"; do
        read -r bands problems <<< "$size"
        run "eigen-values $method, $bands bands, $problems matrices" 60 env SIRIUS_STACKED_EIG=$method "$test_bin" --no_tests \
            --bench --crystals=1 --repeat=2 --bands="$bands" --kpoints="$problems"
    done
done
stop_is_good=0

# ---------------------------------------------------------------------------------------------------------- stream
if [ $kernels_ok != 0 ] && [ $libraries_ok = 0 ]; then
    say ""
    say "The test of our kernels has failed, the test of the NVIDIA libraries has passed: the stream uses the libraries."
    export SIRIUS_STACKED_FFT=cufft SIRIUS_STACKED_GEMM=cublas SIRIUS_STACKED_EIG=batched
    kernels_ok=0
fi
if [ $run_stream = 1 ] && [ $kernels_ok != 0 ]; then
    say ""
    say "The stream is not started because the test of the kernels has failed."
    failures="$failures"$'\n'"  - stream was not started"
elif [ $run_stream = 1 ]; then
    # inputs: small.jsonl for the comparison with the CPU, copies_64.jsonl and copies_8192.jsonl for the speed
    python3 - "$root" "$work" << 'PY' || { say "STOP: can't write the lists of crystals"; exit 1; }
import json, os, sys

root, work = sys.argv[1:]


def crystal(test, name, scale=1.0, **parameters):
    folder = os.path.join(root, "verification", test)
    d = json.load(open(os.path.join(folder, "sirius.json")))
    uc = d["unit_cell"]
    for k in uc["atom_files"]:
        uc["atom_files"][k] = os.path.join(folder, uc["atom_files"][k])
    uc["lattice_vectors_scale"] = uc.get("lattice_vectors_scale", 1.0) * scale
    d["parameters"].update(parameters)
    d["id"] = name
    return d


def write(name, jobs):
    with open(os.path.join(work, name), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")


tight = {"density_tol": 1e-9, "energy_tol": 1e-10}
# ultrasoft, PAW, spin-orbit, magnetic; the last one is a relaxation of the cell
small = [crystal(t, t, **tight) for t in ("test08", "test23", "test04", "test10", "test06")]
small.append(dict(crystal("test04", "relax_test04", 1.02), task="relax_cell"))
write("small.jsonl", small)
# SrVO3, LiF, NiO (magnetic) and LiCoO2 (Hubbard correction), pseudopotentials without UPF files
kinds = ("test01", "test04", "test05", "test27")
for n in (64, 8192):
    write("copies_%i.jsonl" % n,
          [crystal(kinds[i % 4], "%s-%i" % (kinds[i % 4], i), 0.995 + 0.01 * i / n) for i in range(n)])
PY
    rm -f "$work"/small_*.jsonl
    options=(--table_dir="$work/tables" --overwrite)
    run "stream, small crystals on the GPU" 150 "$stream" --input="$work/small.jsonl" --output="$work/small_cuda.jsonl" \
        --backend=cuda --threads=$((cores < 18 ? cores : 18)) "${options[@]}"
    run "stream, small crystals on the CPU" 150 "$stream" --input="$work/small.jsonl" --output="$work/small_cpu.jsonl" \
        --backend=cpu --threads="$cores" "${options[@]}"
    title "GPU against CPU"
    python3 - "$work/small_cpu.jsonl" "$work/small_cuda.jsonl" << 'PY' 2>&1 | clean | tee -a "$log"
import json, sys


def read(name):
    return {d["id"]: d for d in map(json.loads, open(name))}


def flat(x):
    return sum((flat(y) for y in x), []) if isinstance(x, list) else [x]


a, b = map(read, sys.argv[1:])
bad = 0
for k in ("test08", "test23", "test04", "test10", "test06", "relax_test04"):
    x, y = a.get(k, {}), b.get(k, {})
    if x.get("status") != "ok" or y.get("status") != "ok":
        print("%-14s FAILED cpu: %s %s, cuda: %s %s" % (k, x.get("status"), x.get("reason", ""), y.get("status"),
                                                        y.get("reason", "")))
        bad += 1
        continue
    if "repeated" in y:
        print("%-14s REPEATED on the GPU: %s" % (k, y["repeated"]))
        bad += 1
    # the end of a relaxation is only as exact as its target
    tol = 1e-4 if k.startswith("relax") else 1e-6
    d = [max([0] + [abs(p - q) for p, q in zip(flat([x.get(e, [])]), flat([y.get(e, [])]))])
         for e in ("energy", "forces", "stress")]
    ok = max(d) < tol
    bad += not ok
    print("%-14s %s  energy %.1e  forces %.1e  stress %.1e  SCF steps %i / %i" %
          (k, "OK    " if ok else "FAILED", d[0], d[1], d[2], x["num_scf_steps"], y["num_scf_steps"]))
sys.exit(bad > 0)
PY
    if [ "${PIPESTATUS[0]}" != 0 ]; then failures="$failures"$'\n'"  - results of the GPU and the CPU are different"; fi

    # a stopped run prints its summary too, the rates in it are what counts. The long list is never finished: up to 1024
    # crystals are in work at once and the speed is only known after they have been replaced by new ones.
    stop_is_good=1
    # host threads, --max_active, --min_stack, --stacks. The first one has the default values of the program and does not
    # give them as options. The others look for a better setting.
    first_way=72,512,0.25,2
    for way in $first_way 72,512,0.25,3 72,1024,0.25,2 72,1024,0.25,3; do
        IFS=, read -r threads active min_stack stacks <<< "$way"
        if [ $threads -gt "$cores" ]; then
            say "runs with $threads host threads are skipped: only $cores cores"
            continue
        fi
        more=()
        if [ "$way" != "$first_way" ]; then
            more=(--max_active=$active --min_stack=$min_stack --stacks=$stacks)
        fi
        if [ $active = 1024 ]; then
            # they need more memory of the host than one module has, about 0.13 GB each. A quarter of what is free is enough;
            # the total of a GH200 contains the memory of the GPUs.
            free=$(awk '/^MemAvailable/ {print int($2 / 4194304)}' /proc/meminfo)
            more+=(--host_memory="${free:-90}")
        fi
        for n in 64 8192; do
            [ $n = 64 ] && [ "$way" != "$first_way" ] && continue
            # two times as many crystals as are in work at once must be finished before the steady state
            seconds=$((active > 512 ? run_seconds * 3 / 2 : run_seconds))
            rm -f "$work/copies_$n.out.jsonl"
            nvidia-smi -i "${gpu:-0}" --query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader,nounits -l 2 \
                > "$work/smi" 2> /dev/null &
            smi=$!
            name="stream $n, active $active, min_stack $min_stack, stacks $stacks"
            say "$threads host threads"
            run "$name" "$seconds" "$stream" --input="$work/copies_$n.jsonl" --output="$work/copies_$n.out.jsonl" \
                --backend=cuda --threads=$threads --quiet \
                "${more[@]}" "${options[@]}"
            kill $smi 2> /dev/null
            wait $smi 2> /dev/null
            smi=""
            python3 - "$work/smi" "$work/copies_$n.out.jsonl" << 'PY' 2>&1 | clean | tee -a "$log"
import json, os, sys

rows = []
for line in open(sys.argv[1]):
    try:
        rows.append([float(x) for x in line.split(",")])
    except ValueError:
        pass
if rows:
    c = list(zip(*rows))
    print("nvidia-smi: average use %.0f%%, largest memory %.0f MB, average power %.0f W, average clock %.0f MHz" %
          (sum(c[0]) / len(rows), max(c[1]), sum(c[2]) / len(rows), sum(c[3]) / len(rows)))
total, count, bad, repeated = {}, 0, [], False
if os.path.exists(sys.argv[2]):
    for line in open(sys.argv[2]):
        d = json.loads(line)
        if "repeated" in d:
            repeated = True
            print("REPEATED: %s: %s" % (d["id"], d["repeated"]))
        if d["status"] != "ok":
            bad.append("%s: %s %s" % (d["id"], d["status"], d.get("reason", "")))
        count += 1
        for k, v in d.get("timings", {}).items():
            if not k.startswith(("device_", "wait_")) and k != "total":
                total[k] = total.get(k, 0) + v
if count:
    print("host seconds per finished crystal (%i): " % count +
          ", ".join("%s %.2f" % (k, v / count) for k, v in sorted(total.items(), key=lambda x: -x[1]) if v / count > 0.005))
# every failure with its complete message: it may be a rare one
for i, e in enumerate(sorted(bad, key=lambda e: ": failed" not in e)):
    if ": failed" in e or i < 5:
        print("not ok:", e)
sys.exit(any(": failed" in e for e in bad) or repeated)
PY
            if [ "${PIPESTATUS[0]}" != 0 ]; then
                failures="$failures"$'\n'"  - $name: some crystals have failed or were repeated"
            fi
        done
    done
fi

# ------------------------------------------------------------------------------------------------------- counters
# what limits the kernels; only for information, therefore at the end and never a problem
seconds=$(($(left) - 30))
if [ $seconds -ge 30 ]; then
    title "counters of the GPU"
    LAUNCH="$LAUNCH" python3 "$root/apps/stacked/gh200_counters.py" "$test_bin" "$work" $((seconds < 300 ? seconds : 300)) \
        2>&1 | clean | tee -a "$log"
fi

# --------------------------------------------------------------------------------------------------------- summary
title "summary"
say "time on the GPU: $((SECONDS - start)) s"
if [ -n "$failures" ]; then
    say "PROBLEMS:$failures"
else
    say "no problems"
fi
echo "Please send back this file: $log"
[ -z "$failures" ]
