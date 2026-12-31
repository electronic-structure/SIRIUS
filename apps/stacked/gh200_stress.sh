#!/bin/bash
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

help_text="Large stacks again and again on one GPU: looks for failures which are rare or depend on the grouping. 3 minutes.

  apps/stacked/gh200_stress.sh [LOG]

  LOG           name of the log file (default: gh200_stress.log)

1. test_stacked_backend --stress: stacks of 1500 jobs of random sizes and order, each answer is compared with the first;
   with the batched eigen-solver and SIRIUS_STACKED_CHECK=1, then with one matrix after the other (SIRIUS_STACKED_EIG=single)
2. sirius.stream: the 256 crystals of gh200_first_run.sh and 32 more SrVO3, all at once in another order each time,
   about 1500 band problems in one stack. As they are, with SIRIUS_STACKED_CHECK=1 and with SIRIUS_STACKED_EIG=single;
   the last one is slow and is stopped by the time. Each result is compared bit by bit with the first run
SIRIUS_STACKED_CHECK=1 fills memory with NaN when it is not needed any more. If an eigen-value problem fails, it is solved
again alone, in the same stack and on the host, and the matrix is saved; test_stacked_backend --matrix=FILE repeats it.
The exit code is 1 if a crystal or an eigen-value problem has failed or if a result is wrong. Matrices which were solved
again and results which differ only in the last digits are counted and printed.

Environment variables:
  SIRIUS_STREAM         path of sirius.stream (default: searched in PATH and in build folders of this repository)
  STACKED_TEST          compiled test_stacked_backend, for example that of gh200_first_run.sh (default: compiled here)
  LAUNCH, GH200_ARCH, GH200_CXX, GH200_WORK    the same as for gh200_first_run.sh
  STRESS_SECONDS        time for all runs together (default: 170), without the compilation
  STRESS_CRYSTALS       number of crystals without the additional ones (default: 256)
  STRESS_MATRICES       folder for matrices which could not be solved (default: LOG without .log + .matrices)
  STRESS_THREADS        number of host threads (default: all, but not more than 72)
  STRESS_BACKEND        backend of both programs (default: cuda)
"
log=gh200_stress.log
for a in "$@"; do
    case "$a" in
        -h | --help) echo "$help_text"; exit 0 ;;
        -*) echo "unknown option $a, try --help"; exit 2 ;;
        *) log="$a" ;;
    esac
done
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
log="$(cd "$(dirname "$log")" 2> /dev/null && pwd)/$(basename "$log")"
work="${GH200_WORK:-${log%.log}.work}"
seconds="${STRESS_SECONDS:-170}"
crystals="${STRESS_CRYSTALS:-256}"
backend="${STRESS_BACKEND:-cuda}"
matrices="${STRESS_MATRICES:-${log%.log}.matrices}"
# nproc takes OMP_NUM_THREADS for the number of cores
cores=$($LAUNCH env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2> /dev/null | tail -1)
case "$cores" in "" | *[!0-9]*) cores=1 ;; esac
threads="${STRESS_THREADS:-$((cores < 72 ? cores : 72))}"
stream="${SIRIUS_STREAM:-$(command -v sirius.stream || ls -t "$root"/*/apps/stacked/sirius.stream 2> /dev/null | head -1)}"

mkdir -p "$work" "$matrices" && : > "$log" || { echo "can't write $log, $work or $matrices"; exit 1; }
export SIRIUS_STACKED_DUMP="$matrices"
# names of the user, of the machine and of the home folder do not belong into a file which is sent around
clean() {
    sed -u -e "s#${HOME:-/nonexistent}#~#g" -e "s#$root#SIRIUS#g" \
        -e "s#\b$(id -un 2> /dev/null || echo nobody)\b#USER#g" -e "s#\b$(uname -n)\b#HOST#g"
}
say() { echo "$*" | clean | tee -a "$log"; }
problems=""
problem() { problems="$problems"$'\n'"  - $1"; }
gpu="${CUDA_VISIBLE_DEVICES%%,*}"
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
trap 'exit 130' INT TERM

test_bin="${STACKED_TEST:-$work/test_stacked_backend}"
if [ ! -x "$test_bin" ]; then
    say "compilation of the test"
    (cd "$root" && nvcc ${GH200_CXX:+-ccbin "$GH200_CXX"} -O3 -std=c++17 -arch="${GH200_ARCH:-sm_90}" -DSTACKED_STANDALONE \
        -I src src/stacked/backend_cuda.cu apps/tests/test_stacked_backend.cpp src/core/cmd_args.cpp \
        -lcublas -lcufft -lcusolver -o "$test_bin") 2>&1 | clean | tee -a "$log"
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
start=$SECONDS
left() { echo $((seconds - (SECONDS - start))); }

# kernels: a quarter of the time
for way in "SIRIUS_STACKED_CHECK=1" "SIRIUS_STACKED_EIG=single"; do
    say ""
    say "=================== stress of the kernels, $way ==================="
    t=$((seconds / 8))
    mark start "stress: kernels, $way"
    $LAUNCH timeout --foreground -k 10 $((t + 25)) env "$way" "$test_bin" --backend="$backend" --no_tests --stress=$t \
        2>&1 | clean | tee -a "$log"
    code=${PIPESTATUS[0]}
    mark end "stress: kernels, $way"
    [ "$code" = 0 ] || problem "stress of the kernels with $way: exit code $code"
done

# stream: at least one run of each kind, the solver without batches at the end
if [ -z "$stream" ]; then
    say "sirius.stream is not found, set SIRIUS_STREAM"
    problem "sirius.stream was not tested"
else
    longest=0
    n=0
    ways=("SIRIUS_STACKED_CHECK=0" "SIRIUS_STACKED_CHECK=1")
    last=0
    while [ $last = 0 ]; do
        way="${ways[$((n % 2))]}"
        # 40 seconds are kept for the last run
        if [ $n -ge 2 ] && [ "$(left)" -lt $((longest + 43)) ]; then
            way="SIRIUS_STACKED_EIG=single"
            last=1
        fi
        # the same crystals each time, but in another order
        python3 - "$root" "$work/stress.jsonl" "$crystals" "$n" << 'PY' || { say "STOP: can't write the list"; exit 1; }
import json, os, random, sys

root, name, num, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
# the crystals of gh200_first_run.sh
kinds = ("test01", "test04", "test05", "test27")
jobs = []
for i in range(num):
    folder = os.path.join(root, "verification", kinds[i % 4])
    d = json.load(open(os.path.join(folder, "sirius.json")))
    uc = d["unit_cell"]
    for k in uc["atom_files"]:
        uc["atom_files"][k] = os.path.join(folder, uc["atom_files"][k])
    uc["lattice_vectors_scale"] = uc.get("lattice_vectors_scale", 1.0) * (0.995 + 0.01 * i / num)
    d["id"] = "%s-%i" % (kinds[i % 4], i)
    jobs.append(d)
# the kind of crystal which has failed once in the first runs on a GPU: more of it, with cells next to that one
for i in range(num // 8):
    d = json.loads(json.dumps(jobs[num // 2 // 4 * 4]))
    d["unit_cell"]["lattice_vectors_scale"] *= 1 + 1e-4 * (i + 1)
    d["id"] = "test01-more-%i" % i
    jobs.append(d)
if seed:
    random.Random(seed).shuffle(jobs)
with open(name, "w") as f:
    for d in jobs:
        f.write(json.dumps(d) + "\n")
PY
        rm -f "$work/stress.$n.jsonl" "$work/stress.$n.jsonl.journal"
        say ""
        say "=================== stream, run $n, $way ==================="
        t0=$SECONDS
        # a stopped program finishes the step of the device in work
        limit=$(($(left) - 10))
        [ "$limit" -gt 20 ] || limit=20
        lines=$(wc -l < "$log")
        mark start "stress: stream $n, $way"
        $LAUNCH timeout --foreground -s TERM -k 15 "$limit" env "$way" "$stream" \
            --input="$work/stress.jsonl" --output="$work/stress.$n.jsonl" --backend="$backend" --threads="$threads" --quiet \
            --table_dir="$work/tables" --overwrite 2>&1 | clean | tee -a "$log"
        code=${PIPESTATUS[0]}
        mark end "stress: stream $n, $way"
        tail -n +"$lines" "$log" | mark_steady "stress: stream $n, $way"
        # the last run is only as long as the time allows; failed crystals are found in its output
        if [ $last = 1 ] && { [ "$code" = 124 ] || [ "$code" = 137 ]; }; then
            say "[stopped by the time]"
        elif [ "$code" != 0 ]; then
            problem "stream, run $n: exit code $code"
        fi
        [ $((SECONDS - t0)) -gt $longest ] && longest=$((SECONDS - t0))
        n=$((n + 1))
    done
    say ""
    say "=================== comparison of $n runs ==================="
    python3 - "$work" "$n" $((crystals + crystals / 8)) << 'PY' 2>&1 | clean | tee -a "$log"
import json, os, sys

work, num, crystals = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def flat(x):
    return sum((flat(y) for y in x), []) if isinstance(x, list) else [x]


first, bad, solved, repeated, different, largest, steps, other, other_diff = {}, 0, 0, 0, 0, 0.0, 0.0, 0, 0.0
for n in range(num):
    name = "%s/stress.%i.jsonl" % (work, n)
    count = 0
    for d in map(json.loads, open(name) if os.path.exists(name) else []):
        count += 1
        if d["status"] == "failed":
            bad += 1
            print("run %i, %s FAILED: %s" % (n, d["id"], d.get("reason", "")))
            continue
        if "repeated" in d:
            repeated += 1
            print("run %i, %s was repeated: %s" % (n, d["id"], d["repeated"]))
            continue
        solved += 1
        x = [d["num_scf_steps"]] + flat([d.get(k, []) for k in ("energy", "forces", "stress")])
        y = first.setdefault(d["id"], x)
        if n == num - 1:
            # one matrix after the other: another algorithm, therefore other last digits
            other += 1
            other_diff = max([other_diff, abs(x[1] - y[1])])
        elif x != y:
            different += 1
            d = max([abs(p - q) for p, q in zip(x[1:], y[1:])] + [0.0 if len(x) == len(y) else 1.0])
            if x[0] == y[0]:
                largest = max(largest, d)
            else:
                # rounding errors depend on the other crystals: one more step ends at another density within the tolerance
                steps = max(steps, d)
                print("run %i, %s: %i SCF steps, before %i" % (n, d["id"], x[0], y[0]))
    if count != crystals and n != num - 1:
        print("run %i: only %i of %i crystals" % (n, count, crystals))
print("%i results, %i failed, %i were repeated, %i not identical to the first one, largest difference %.1e, with another number "
      "of SCF steps %.1e" % (solved, bad, repeated, different, largest, steps))
print("SIRIUS_STACKED_EIG=single: %i results, largest difference of the energy %.1e Ha" % (other, other_diff))
sys.exit(bad + repeated > 0 or largest > 1e-7 or steps > 1e-6 or other_diff > 1e-5 or not solved)
PY
    [ "${PIPESTATUS[0]}" = 0 ] || problem "some crystals have failed, were repeated or have different results"
fi

say ""
say "time: $((SECONDS - start)) s"
say "saved matrices: $(find "$matrices" -name 'matrix_*.txt' | wc -l)"
if [ -n "$problems" ]; then
    say "PROBLEMS:$problems"
    exit 1
fi
say "no problems"
