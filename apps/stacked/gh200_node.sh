#!/bin/bash
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

help_text="All four modules of a node with GH200: a node hour costs the same if one or four of them work.

  apps/stacked/gh200_node.sh [LOG]

  LOG           name of the log file (default: gh200_node.log)

First, side by side, each with its own GPU, host cores, memory, MPS server and folder:
  module 0      gh200_first_run.sh
  module 1      gh200_compare.sh with sirius.stream and 16 processes of sirius.scf, then gh200_stress.sh (8 minutes)
  module 2      gh200_large.sh, part 1: sirius.stream and sirius.scf by the size of the crystal, 2 to 60 atoms (25 minutes)
  module 3      gh200_large.sh, part 2: the cells of GH200_CELLS_DIR (15 minutes), nothing without this folder
                Without this script modules 2 and 3: gh200_compare.sh with 8 and with 32 processes of sirius.scf
The comparison is printed when all are ready. Then a long list of the same crystals:
  one module    sirius.stream on module 0 with a quarter of the list, the other modules do nothing
  four modules  one sirius.stream on each module with its quarter of the list, at the same time
  closed stacks the same with --open_stack=no, which is not the default; the rates and energies are compared
The speed-up is the sum of the rates of the four over the rate of the one, both stopped after the same time.
Module 0 computes the same crystals twice, and all modules with open and with closed stacks: energies may differ by 1e-6 Ha.
Relaxations which have ended in different basis sets are listed apart, both ends are computed again by sirius.scf.

Needed: what gh200_first_run.sh and gh200_compare.sh need, and all four GPUs visible.

Environment variables: SIRIUS_SCF, SIRIUS_STREAM, LAUNCH and GH200_* as in the two scripts, and
  GH200_FIRST_RUN       0: without the two scripts, module 0 is not used in the first part (default: 1)
  SIRIUS_STACKED_DUMP   folder for matrices of eigen-value problems which have failed (default: not saved)
  GH200_STREAM_OPTIONS  more options for sirius.stream in the long runs and in the comparison, for example
                        \"--stacks=3 --max_active=1024\" (default: none)
  GH200_PART_MINUTES    time for each run of gh200_compare.sh in the first part (default: 15)
  GH200_LARGE           script for modules 2 and 3, called as SCRIPT LOG with GH200_PART=1 or 2 (default:
                        gh200_large.sh next to this script, if it is there; none: without)
  GH200_SIZES_MINUTES   time for part 1 (default: 25)
  GH200_LARGE_MINUTES   time for part 2 (default: 15)
  GH200_NODE_SECONDS    time of each of the three runs with the long list (default: 240)
  GH200_NODE_MINUTES    time for everything (default: 45): the runs with the long list take what the first part has left, if
                        this is not enough for three of them there are no closed stacks
  GH200_NODE_CRYSTALS   length of the long list (default: 16384)
  GH200_GSSR            program gssr-record of the GPU Saturation Scorer (ci/build-gssr.sh): the use of the GPUs is recorded
                        and a table for all runs is printed (default: not used)
  GH200_GSSR_OUT        folder for its results (default: next to the log)
"
log=gh200_node.log
for a in "$@"; do
    case "$a" in
        -h | --help) echo "$help_text"; exit 0 ;;
        -*) echo "unknown option $a, try --help"; exit 2 ;;
        *) log="$a" ;;
    esac
done
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
log="$(cd "$(dirname "$log")" 2> /dev/null && pwd)/$(basename "$log")"
part_minutes="${GH200_PART_MINUTES:-15}"
large="${GH200_LARGE:-$root/apps/stacked/gh200_large.sh}"
# of part 1 and part 2
large_minutes=("${GH200_SIZES_MINUTES:-25}" "${GH200_LARGE_MINUTES:-15}")
seconds="${GH200_NODE_SECONDS:-240}"
node_minutes="${GH200_NODE_MINUTES:-45}"
crystals="${GH200_NODE_CRYSTALS:-16384}"
first_run="${GH200_FIRST_RUN:-1}"
parts=("" "stream 16" "8" "32")
names=("gh200_first_run.sh" "gh200_compare.sh (${parts[1]}) and gh200_stress.sh" "gh200_compare.sh (${parts[2]})"
    "gh200_compare.sh (${parts[3]})")
if [ -f "$large" ]; then
    parts=("" "stream 16" "" "")
    names[2]="gh200_large.sh, by the size of the crystal"
    names[3]="gh200_large.sh, cells of GH200_CELLS_DIR"
fi

stop() {
    echo "gh200_node.sh can't start: $*" >&2
    exit 1
}
for x in "$part_minutes" "${large_minutes[@]}" "$seconds" "$node_minutes" "$crystals" "$first_run"; do
    case "$x" in "" | *[!0-9]*) stop "'$x' is not a number" ;; esac
done
for x in python3 taskset timeout nvidia-smi; do
    command -v $x > /dev/null || stop "$x is not in PATH"
done
stream="${SIRIUS_STREAM:-$(command -v sirius.stream || ls -t "$root"/*/apps/stacked/sirius.stream 2> /dev/null | head -1)}"
[ -n "$stream" ] || stop "sirius.stream is not found: set SIRIUS_STREAM"
scf="${SIRIUS_SCF:-$(command -v sirius.scf || ls -t "$root"/*/apps/mini_app/sirius.scf 2> /dev/null | head -1)}"
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ ${#gpus[@]} -ge 4 ] || stop "four GPUs are needed, CUDA_VISIBLE_DEVICES is '$CUDA_VISIBLE_DEVICES'"
for g in "${gpus[@]:0:4}"; do
    # -i and -L together are refused
    x="$(nvidia-smi -i "$g" --query-gpu=index,name --format=csv,noheader 2>&1)" || stop "nvidia-smi does not see GPU $g: $x"
done
work="${GH200_WORK:-$(mktemp -d /dev/shm/gh200_node.XXXXXX)}"
keep_work=${GH200_WORK:+1}
mkdir -p "$work" && touch "$log" || stop "can't write $log or $work"
work="$(cd "$work" && pwd)"
: > "$log"

# -------------------------------------------------------------------------------------------------------- helpers
# names of the user, of the machine and of folders do not belong into a file which is sent around
clean() {
    sed -u -e "s#$work#GH200_WORK#g" -e "s#$root#SIRIUS#g" -e "s#$(dirname "$stream")#STREAM_FOLDER#g" \
        -e "s#${HOME:-/nonexistent}#~#g" -e "s#\b$(id -un 2> /dev/null || echo nobody)\b#USER#g" \
        -e "s#\b$(uname -n)\b[.a-zA-Z0-9-]*#HOST#g"
}
say() { echo "$*" | clean | tee -a "$log"; }
title() { say ""; say "=================== $* ==================="; }
failures=""
problem() { failures="$failures"$'\n'"  - $1"; }
# mark start|end NAME MODULE: time of a run for the table of gh200_gssr.py
mark() {
    [ -z "$GH200_MARKS" ] || echo "$(date +%s.%N) $1 ${gpus[$3]} $2" >> "$GH200_MARKS"
}
# mark_steady NAME MODULE < output of sirius.stream: the same for the steady state, which the program has found itself
mark_steady() {
    [ -n "$GH200_MARKS" ] || return 0
    awk -v name="${gpus[$2]} $1, steady" '/^time of the steady state:/ {a = $6; b = $8}
        END {if (b) printf "%s start %s\n%s end %s\n", a, name, b, name}' >> "$GH200_MARKS"
}
children=()
# The recorder of the GPU Saturation Scorer runs next to this script and not around it: it does not return the exit code of
# its command. It ends together with the command, here a loop which waits for a file or for the end of this script. A signal
# would also stop it, but then the last second is twice in the results and gssr-analyze fails. It records all GPUs
# of the node. What goes wrong with it is only printed.
recorder=""
gssr_out=""
start_recorder() {
    [ -n "$GH200_GSSR" ] && [ -x "$GH200_GSSR" ] || return 0
    gssr_out="${GH200_GSSR_OUT:-${log%.log}_gssr}"
    if ! mkdir -p "$gssr_out" || ! gssr_out="$(cd "$gssr_out" && pwd)"; then
        say "GSSR: can't write $gssr_out"
        gssr_out=""
        return 0
    fi
    export GH200_MARKS="$gssr_out/marks.txt"
    : > "$GH200_MARKS"
    rm -f "$work/gssr.stop"
    # a file and not bash -c: quotes in the command line would give a wrong description of the job
    echo 'while [ ! -e "$1" ] && kill -0 "$2" 2> /dev/null; do sleep 0.5; done' > "$work/gssr.wait"
    "$GH200_GSSR" -o "$gssr_out" bash "$work/gssr.wait" "$work/gssr.stop" $$ > "$work/gssr.log" 2>&1 < /dev/null &
    recorder=$!
    say "GSSR: the use of the GPUs is recorded"
}
stop_recorder() {
    [ -n "$recorder" ] || return 0
    local pid=$recorder
    recorder=""
    : > "$work/gssr.stop"
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 "$pid" 2> /dev/null || break
        sleep 1
    done
    kill "$pid" 2> /dev/null && sleep 2
    kill -9 "$pid" 2> /dev/null
    wait "$pid" 2> /dev/null
    # also if this script is interrupted: the results are complete and have no names of folders
    timeout 60 python3 "$root/apps/stacked/gh200_gssr.py" clean "$gssr_out" > /dev/null 2>&1
}
finish() {
    # the scripts and programs which are started here stop their own children
    [ ${#children[@]} = 0 ] || { kill "${children[@]}" 2> /dev/null; wait "${children[@]}" 2> /dev/null; }
    stop_recorder
    [ -n "$keep_work" ] || rm -rf "$work"
}
trap finish EXIT
trap 'exit 130' INT TERM HUP

cat > "$work/node.py" << 'PY'
"""Parts of gh200_node.sh: host cores of the modules, lists, table."""
import json, os, re, shlex, subprocess, sys, time


def expand(text):
    r = []
    for x in text.strip().split(","):
        if x:
            a, _, b = x.partition("-")
            r += range(int(a), int(b or a) + 1)
    return r


def cores(gpus):
    """cores of the NUMA node next to each GPU, otherwise equal parts in the order of the GPUs"""
    allowed = sorted(os.sched_getaffinity(0))
    found = []
    try:
        for g in gpus:
            bus = subprocess.check_output(["nvidia-smi", "-i", g, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                                          universal_newlines=True).strip().lower()
            node = int(open("/sys/bus/pci/devices/%s/numa_node" % bus[-12:]).read())
            found.append([c for c in expand(open("/sys/devices/system/node/node%i/cpulist" % node).read())
                          if c in allowed])
    except (OSError, ValueError, subprocess.CalledProcessError):
        found = []
    every = sum(found, [])
    if not found or not all(found) or len(set(every)) != len(every):
        n = len(allowed) // len(gpus)
        # less cores than GPUs is only possible in a test of this script
        found = [allowed[i * n:(i + 1) * n] or [allowed[i % len(allowed)]] for i in range(len(gpus))]
    for c in found:
        print(",".join(map(str, c)))


def split(name, num):
    """every module gets the same mixture: the list repeats 6 kinds"""
    lines = open(name).read().splitlines()
    for m in range(num):
        with open("%s.%i" % (name, m), "w") as f:
            f.write("".join(x + "\n" for i, x in enumerate(lines) if i // 6 % num == m))


def one(folder):
    """finished crystals, their kinds, seconds, rate in the steady state, use of the GPU, crystals which have failed"""
    done, bad = {}, []
    name = os.path.join(folder, "out.jsonl")
    for line in open(name) if os.path.exists(name) else []:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["status"] == "ok":
            done[r["id"]] = r
        else:
            bad.append("%s: %s %s" % (r["id"], r["status"], r.get("reason", "")))
    text = open(os.path.join(folder, "log"), errors="replace").read()
    m = re.search(r"^steady state: (\d+) crystals per hour", text, re.M)
    t = re.search(r"failed in ([\d.]+) s,", text)
    use = []
    for line in open(os.path.join(folder, "smi")):
        try:
            use.append(float(line.split(",")[0]))
        except ValueError:
            pass
    return done, float(t.group(1)) if t else 0, float(m.group(1)) if m else None, sum(use) / len(use) if use else 0, bad


def basis(r):
    """numbers of plane waves: of all k-points together and of the density"""
    return r.get("num_gkvec"), r.get("num_gvec")


def same_crystals(a, b, title, tags, limit=1e-6):
    """Compare two runs with the same crystals. Return: differences are small, crystals with another basis at the end.

    The basis of the last point of a relaxation belongs to its own cell. If a shell of plane waves enters the sphere close
    to the minimum, both sides can have a point with small stress, and rounding errors decide which one is found. For LiF
    with 8 atoms this happens for the end of the long list (cells 0.44 to 0.5% too large): on the CPU, too, 9 of 31 of
    them end with 5383 instead of 5431 plane waves and an energy 4.9e-4 Ha higher, and a change of the cell by 1e-13
    is enough to go from one end to the other."""
    both = [i for i in a if i in b]
    if not both:
        return True, []
    diff = {i: abs(a[i]["energy"] - b[i]["energy"]) for i in both}
    both.sort(key=lambda i: -diff[i])
    print("%s: %i crystals, largest difference of the energy %.1e Ha, %i above %.0e Ha" %
          (title, len(both), diff[both[0]], sum(not x <= limit for x in diff.values()), limit))
    other = [i for i in both if basis(a[i]) != basis(b[i])]
    same = [i for i in both if basis(a[i]) == basis(b[i])]
    row = "%-20s %-10s %-6s %8s %15s %11s %7s %7s %5s %5s %4s %8s %7s"
    result = True
    for name, some in (("same final basis", same), ("other final basis", other)):
        print("%s: %i crystals%s" % (name, len(some), ", largest difference %.1e Ha" % diff[some[0]] if some else ""))
        if some:
            print(row % ("crystal", "task", "run", "dE/Ha", "energy/Ha", "volume", "G+k", "G", "bases", "steps", "SCF",
                         "repeated", "on host"))
        for i in some[:5]:
            for tag, x in zip(tags, (a[i], b[i])):
                c = x.get("counters", {})
                print(row % (i, x.get("task", "-"), tag, "%.1e" % diff[i], "%.8f" % x["energy"],
                             "%.5f" % x["volume"] if "volume" in x else "-", x.get("num_gkvec", "-"), x.get("num_gvec", "-"),
                             x.get("num_basis_sets", "-"), x.get("num_relax_steps", "-"), x.get("num_scf_steps", "-"),
                             c.get("eig_repeated", "-"), c.get("eig_on_host", "-")))
    print("G+k: plane waves of all k-points at the end, G: of the density, bases: basis sets of the relaxation, repeated and "
          "on host: matrices which the eigen-solver has refused at first and for good")
    bad = [i for i in same if not diff[i] <= limit]
    if bad:
        print("PROBLEM: same final basis, but the energy of %i crystals differs by more than %.0e Ha" % (len(bad), limit))
        result = False
    return result, other


def together(work, name, num):
    """crystals of the runs of all modules, each of them has its own part of the list"""
    done = {}
    for m in range(num):
        if os.path.exists("%s/%s%i/log" % (work, name, m)):
            done.update(one("%s/%s%i" % (work, name, m))[0])
    return done


def check_ends(work, scf, gpu, unit="gpu", limit=1e-6, seconds=120):
    """new calculations of sirius.scf at both ends of relaxations which have ended with another basis"""
    ends = []
    for tags, a, b in ((("alone", "next"), one(work + "/alone")[0], one(work + "/node0")[0]),
                       (("open", "closed"), together(work, "node", 4), together(work, "closed", 4))):
        other = sorted((i for i in a if i in b and basis(a[i]) != basis(b[i])),
                       key=lambda i: -abs(a[i]["energy"] - b[i]["energy"]))
        ends += [(i, tag, x[i]) for i in other[:4] for tag, x in zip(tags, (a, b))]
    if not ends:
        return 0
    jobs = {}
    for m in range(4):
        for line in open("%s/long.jsonl.%i" % (work, m)):
            d = json.loads(line)
            if any(d["id"] == i for i, _, _ in ends):
                jobs[d["id"]] = d
    print("each end of these relaxations, computed again by sirius.scf at the final cell")
    result, stop, known = 0, time.time() + seconds, {}
    for i, tag, r in ends:
        # an end can belong to both comparisons
        cell = json.dumps([i, r["lattice_vectors"], r["positions"]])
        e = known.get(cell)
        if e is None:
            left = stop - time.time()
            if left < 5:
                print("%s, %s: not computed, no time left" % (i, tag))
                continue
            d = {k: v for k, v in jobs[i].items() if k not in ("id", "task")}
            uc = dict(d["unit_cell"], lattice_vectors=r["lattice_vectors"], lattice_vectors_scale=1.0,
                      atom_coordinate_units="lattice")
            positions = iter(r["positions"])
            uc["atoms"] = {t: [next(positions) + x[3:] for x in uc["atoms"][t]] for t in uc["atom_types"]}
            d.update(unit_cell=uc, control=dict(d.get("control", {}), processing_unit=unit))
            folder = "%s/ends/%s-%s" % (work, i, tag)
            os.makedirs(folder, exist_ok=True)
            json.dump(d, open(folder + "/sirius.json", "w"))
            name = folder + "/output.json"
            if os.path.exists(name):
                os.remove(name)
            try:
                with open(folder + "/log", "w") as log:
                    subprocess.call(shlex.split(os.environ.get("LAUNCH", "")) + [scf, "--output=output.json"], cwd=folder,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=log, timeout=left)
                e = known[cell] = json.load(open(name))["ground_state"]["energy"]["total"]
            except subprocess.TimeoutExpired:
                print("%s, %s: not finished in %.0f s" % (i, tag, left))
                continue
            except (OSError, ValueError, KeyError) as x:
                print("PROBLEM: %s, %s: sirius.scf has failed: %s" % (i, tag, type(x).__name__))
                result = 1
                continue
        ok = abs(e - r["energy"]) <= limit
        print("%s%-20s %-6s sirius.stream %.8f  sirius.scf %.8f  difference %.1e Ha" %
              ("" if ok else "PROBLEM: ", i, tag, r["energy"], e, abs(e - r["energy"])))
        result = result or int(not ok)
    return result


def table(work, num):
    runs = [("one module, 0", one(work + "/alone"))] + [("all, module %i" % m, one(work + "/node%i" % m)) for m in range(num)]
    print("%-15s %9s %8s %16s %16s %9s" % ("", "finished", "time/s", "per hour, all", "per hour, steady", "GPU use, %"))
    for tag, (done, t, steady, use, bad) in runs:
        print("%-15s %9i %8.1f %16s %16s %9.0f" % (tag, len(done), t, "%.0f" % (len(done) * 3600 / t) if t else "-",
                                                  "%.0f" % steady if steady else "-", use))
    result = 0
    for title, rate in (("start included", lambda r: len(r[0]) * 3600 / r[1] if r[1] else 0),
                        ("steady state", lambda r: r[2] or 0)):
        a, b = rate(runs[0][1]), [rate(r) for _, r in runs[1:]]
        if a and all(b):
            print("%s: one module %.0f, four modules together %.0f crystals per hour, speed-up %.2f" %
                  (title, a, sum(b), sum(b) / a))
        else:
            print("%s: no speed-up, a run is missing%s" %
                  (title, " or was too short" if title == "steady state" else ""))
            result = 1
    # module 0 has computed the same crystals alone and next to the others
    if not same_crystals(runs[0][1][0], runs[1][1][0], "the same crystal alone and next to the other modules",
                         ("alone", "next"))[0]:
        result = 1
    # each module has computed the same crystals again with closed stacks
    closed = [("closed, module %i" % m, one(work + "/closed%i" % m)) for m in range(num)
              if os.path.exists(work + "/closed%i/log" % m)]
    for tag, (done, t, steady, use, bad) in closed:
        print("%-16s %8i %8.1f %16s %16s %9.0f" % (tag, len(done), t, "%.0f" % (len(done) * 3600 / t) if t else "-",
                                                  "%.0f" % steady if steady else "-", use))
    if len(closed) == num:
        for title, rate in (("start included", lambda r: len(r[0]) * 3600 / r[1] if r[1] else 0),
                            ("steady state", lambda r: r[2] or 0)):
            a, b = [[rate(r) for _, r in x] for x in (runs[1:], closed)]
            if all(a) and all(b):
                print("%s: open stacks %.0f, closed stacks %.0f crystals per hour on four modules, ratio %.2f" %
                      (title, sum(a), sum(b), sum(a) / sum(b)))
        if not same_crystals(together(work, "node", num), together(work, "closed", num),
                             "the same crystal with open and with closed stacks", ("open", "closed"))[0]:
            result = 1
    for tag, r in runs + closed:
        for e in r[4][:20]:
            print("%s: %s" % (tag, e))
            result = 1
    return result


if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "cores":
        cores(a)
    elif what == "split":
        split(a[0], int(a[1]))
    elif what == "table":
        sys.exit(table(a[0], int(a[1])))
    elif what == "ends":
        sys.exit(check_ends(*a))
PY
mapfile -t cores < <(python3 "$work/node.py" cores "${gpus[@]:0:4}")
[ ${#cores[@]} = 4 ] || stop "can't find the host cores of the four modules"

start_recorder
title "modules"
for m in 0 1 2 3; do
    say "module $m: GPU ${gpus[m]}, host cores $(taskset -c "${cores[m]}" awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)"
done

# ------------------------------------------------------------------------------------------- first part: side by side
title "first part: side by side"
t0=$SECONDS
for m in 0 1 2 3; do
    mkdir -p "$work/part$m"
    # the scripts take the host cores which they are allowed to use
    if [ $m = 0 ]; then
        [ "$first_run" = 1 ] || continue
        CUDA_VISIBLE_DEVICES="${gpus[m]}" GH200_WORK="$work/part0" \
            taskset -c "${cores[m]}" "$root/apps/stacked/gh200_first_run.sh" "$work/part0.log" > "$work/part$m.screen" 2>&1 &
    elif [ $m -gt 1 ] && [ -f "$large" ]; then
        CUDA_VISIBLE_DEVICES="${gpus[m]}" GH200_WORK="$work/part$m" GH200_PART=$((m - 1)) GH200_MINUTES="${large_minutes[m - 2]}" \
            SIRIUS_STREAM="$stream" taskset -c "${cores[m]}" bash "$large" "$work/part$m.log" > "$work/part$m.screen" 2>&1 &
    elif [ $m = 1 ] && [ "$first_run" = 1 ]; then
        # problems of the first script do not stop the second one, which takes the test program of module 0
        (
            export CUDA_VISIBLE_DEVICES="${gpus[m]}"
            child=""
            trap '[ -z "$child" ] || { kill $child 2> /dev/null; wait $child; }; exit 130' TERM INT
            GH200_WORK="$work/part1" GH200_PART="${parts[m]}" GH200_MINUTES="$part_minutes" \
                taskset -c "${cores[m]}" "$root/apps/stacked/gh200_compare.sh" "$work/part1.log" &
            child=$!
            wait $child
            code=$?
            GH200_WORK="$work/stress" STACKED_TEST="$work/part0/test_stacked_backend" \
                STRESS_MATRICES="${SIRIUS_STACKED_DUMP:-$work/matrices}" \
                env STRESS_SECONDS="${STRESS_SECONDS:-480}" taskset -c "${cores[m]}" "$root/apps/stacked/gh200_stress.sh" "$work/stress.log" &
            child=$!
            wait $child || code=1
            exit $code
        ) > "$work/part$m.screen" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES="${gpus[m]}" GH200_WORK="$work/part$m" GH200_PART="${parts[m]}" GH200_MINUTES="$part_minutes" \
            taskset -c "${cores[m]}" "$root/apps/stacked/gh200_compare.sh" "$work/part$m.log" > "$work/part$m.screen" 2>&1 &
    fi
    children[m]=$!
    say "module $m: ${names[m]}"
done
codes=()
for m in "${!children[@]}"; do
    wait "${children[m]}"
    codes[m]=$?
done
children=()
say "time: $((SECONDS - t0)) s"
for m in "${!codes[@]}"; do
    title "module $m: ${names[m]}, exit code ${codes[m]}"
    clean < "$work/part$m.screen" | tee -a "$log"
    [ "${codes[m]}" = 0 ] || problem "module $m (${names[m]}) has problems, see its log"
done

title "sirius.stream and sirius.scf, each on one module"
mkdir -p "$work/all"
processes=""
for m in 1 2 3; do
    for f in "$work/part$m"/stream.info "$work/part$m"/stream.out.jsonl "$work/part$m"/stream.smi "$work/part$m"/scf_*; do
        [ -f "$f" ] && cp "$f" "$work/all/"
    done
    processes="$processes $(echo "${parts[m]}" | sed 's/stream//')"
done
if [ -f "$work/part1/tool.py" ]; then
    python3 "$work/part1/tool.py" summary "$work/all" "$work/part1/list.jsonl" "$processes" 2>&1 | clean | tee -a "$log"
    [ "${PIPESTATUS[0]}" = 0 ] || problem "some crystals have failed or have different results, or nothing could be compared"
else
    say "nothing to compare"
    problem "gh200_compare.sh did not start"
fi

# --------------------------------------------------------------------------------------------- second part: long list
title "second part: one long list on one and on four modules"
# 330 s are for the start and the end of these runs and for all that comes after them
left=$((node_minutes * 60 - SECONDS - 330))
closed_stacks=1
if [ $((left / 3)) -lt "$seconds" ] && [ $((left / 3)) -lt 150 ]; then
    closed_stacks=0
    [ $((left / 2)) -ge "$seconds" ] || seconds=$((left / 2 > 60 ? left / 2 : 60))
elif [ $((left / 3)) -lt "$seconds" ]; then
    seconds=$((left / 3))
fi
# start_stream MODULE FOLDER [more options of sirius.stream]
start_stream() {
    local m="$1" d="$work/$2" more="${3:-}" smi pid
    mkdir -p "$d"
    (
        # all runs which go side by side have the same name
        name="node: one module"
        [ "$2" = alone ] || name="node: four modules${more:+, closed stacks}"
        nvidia-smi -i "${gpus[m]}" --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 2 > "$d/smi" 2> /dev/null &
        smi=$!
        mark start "$name" "$m"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="${gpus[m]}" CUDA_MPS_PIPE_DIRECTORY="$d/no_mps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            $LAUNCH timeout --foreground -s TERM -k 60 "$seconds" taskset -c "${cores[m]}" "$stream" \
            --input="$work/long.jsonl.$m" --output="$d/out.jsonl" --table_dir="$d/tables" --backend=cuda \
            --threads="$(echo "${cores[m]}" | tr ',' '\n' | wc -l)" --host_memory="$host_memory" --quiet --overwrite \
            $GH200_STREAM_OPTIONS $more \
            > "$d/log" 2>&1 &
        pid=$!
        trap 'kill $pid $smi 2> /dev/null; wait $pid; exit 130' TERM INT
        wait $pid
        code=$?
        mark end "$name" "$m"
        mark_steady "$name" "$m" < "$d/log"
        kill $smi 2> /dev/null
        # the list is so long that it is stopped by the time
        [ $code = 124 ] && code=0
        exit $code
    ) &
    children+=($!)
}
wait_all() {
    local i
    for i in "${!children[@]}"; do
        wait "${children[i]}" || problem "$1: sirius.stream has failed (exit code $?)"
    done
    children=()
}
# GB for each of the four processes, they do not know of each other: 80% of a quarter of the host memory. The total of a
# node with GH200 contains the memory of the GPUs, which is a little less than one half of it.
host_memory="$(awk '/MemTotal/ {print int($2 / 1048576 / 4 * 0.5 * 0.8) + 1}' /proc/meminfo)"
if [ -f "$work/part1/tool.py" ] && python3 "$work/part1/tool.py" list "$root" "$work/long.jsonl" "$crystals" 0 &&
    python3 "$work/node.py" split "$work/long.jsonl" 4; then
    say "$crystals crystals in the list, $((crystals / 4)) for each module, at most $seconds s for each run"
    start_stream 0 alone
    wait_all "one module"
    for m in 0 1 2 3; do start_stream $m node$m; done
    wait_all "four modules"
    if [ $closed_stacks = 1 ]; then
        for m in 0 1 2 3; do start_stream $m closed$m --open_stack=no; done
        wait_all "closed stacks"
    else
        say "no time for the runs with closed stacks"
    fi
    for d in alone node0 node1 node2 node3 closed0 closed1 closed2 closed3; do
        [ -f "$work/$d/log" ] || continue
        name="${d/node/all modules, module }"
        title "sirius.stream, ${name/closed/closed stacks, module }"
        clean < "$work/$d/log" | tee -a "$log"
    done
    title "speed-up of four modules"
    python3 "$work/node.py" table "$work" 4 2>&1 | clean | tee -a "$log"
    [ "${PIPESTATUS[0]}" = 0 ] || problem "the long list on four modules: see the table"
    if [ -n "$scf" ]; then
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 taskset -c "${cores[0]}" \
            python3 "$work/node.py" ends "$work" "$scf" "${gpus[0]}" 2>&1 | clean | tee -a "$log"
        [ "${PIPESTATUS[0]}" = 0 ] || problem "ends of relaxations are not confirmed by sirius.scf: see the table"
    else
        say "ends of relaxations are not checked: sirius.scf is not found, set SIRIUS_SCF"
    fi
else
    say "can't write the long list"
    problem "the long list was not computed"
fi

# why does cuSOLVER give up on them, and what would help? Only for information.
matrices="${SIRIUS_STACKED_DUMP:-$work/matrices}"
if [ -x "$work/part0/test_stacked_backend" ] && ls "$matrices"/matrix_*.txt > /dev/null 2>&1; then
    title "matrices which cuSOLVER could not solve"
    head -qn 1 "$matrices"/matrix_*.txt | cut -c 1-400 | clean | tee -a "$log"
    t0=$SECONDS
    for f in $(ls -S -r "$matrices"/matrix_*.txt | head -8); do
        [ $((SECONDS - t0)) -lt 60 ] || break
        CUDA_VISIBLE_DEVICES="${gpus[0]}" timeout 30 $LAUNCH "$work/part0/test_stacked_backend" --backend=cuda --no_tests \
            --stack=64 --matrix="$f" 2>&1 | sed "s#$matrices/##" | grep -v "^backend" | clean | tee -a "$log"
    done
fi

if [ -n "$gssr_out" ]; then
    title "use of the GPUs, GPU Saturation Scorer (DCGM)"
    stop_recorder
    grep -v "warning: Workload was terminated" "$work/gssr.log" | sort | uniq -c | head -8 | clean | tee -a "$log"
    {
        tool="$root/apps/stacked/gh200_gssr.py"
        timeout 60 python3 "$tool" table "$gssr_out" "$GH200_MARKS"
        # a proposal shows a typical run: only sirius.stream on all four GPUs
        timeout 60 python3 "$tool" cut "$gssr_out" "$GH200_MARKS" "node: four modules" "$gssr_out/stream" &&
            echo "for the PDF see GSSR.md; $(basename "$gssr_out")/stream is only sirius.stream on all modules"
    } 2>&1 | clean | tee -a "$log"
fi

title "summary of the node"
say "time: $SECONDS s"
if [ -n "$failures" ]; then
    say "PROBLEMS:$failures"
    exit 1
fi
say "no problems"
