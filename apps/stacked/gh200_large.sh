#!/bin/bash
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

help_text="Crystals with 2 to 60 atoms on one GH200: sirius.stream and sirius.scf.

  apps/stacked/gh200_large.sh [LOG]

  LOG           name of the log file (default: gh200_large.log)

How well is the GPU used at each size of the crystals by sirius.stream, one sirius.scf and several of them? Runs:
  small, large  First a trial of each way with the smallest crystal, less than a minute: if sirius.stream or sirius.scf does not
                work, everything stops here. Then classes of 2-8 and 9-16 atoms (small) and of 17-23 and 24-60 atoms (large): the
                same crystals, settings and number of SCF iterations in all ways on the same GPU, with cut-offs for production.
                Each crystal in several sirius.scf at the same time, in one, and a list of copies of it in sirius.stream, then all
                crystals of the class in sirius.stream. This is a fixed work, its time is that of the GPU from the first to the
                last SCF iteration. SCF iterations per GPU-second with an error, SCF runs per hour, energy, use of the GPU
                Tables show where the time of these lists goes: start, tail, set-up, stages on the host, use of the host cores
  whole         three small crystals up to convergence with forces and stress: whole calculations per hour in both programs
  check         other crystals which converge: same energy, forces, stress?
  cells         inputs of GH200_CELLS_DIR: some SCF iterations of each cell alone, of several copies at once, with one spin,
                and in one and several sirius.scf
A crystal which does not converge is a line in the table. Problems are only: other results in the two programs, a crash, a
crystal which converges only in sirius.scf.

The cells of GH200_CELLS_DIR can be private: the folder is only read, what is made of it is removed at the end, and only
times, numbers of iterations, memory, status and differences between the programs are printed. The crystals of the list are
public (larger_cells/README.md), their pseudopotentials (60 MB) are downloaded from github.com.

Needed: sirius.scf and sirius.stream with CUDA, python3, curl, nvidia-smi, taskset; for several processes
nvidia-cuda-mps-control. Only the first of CUDA_VISIBLE_DEVICES is used.

Environment variables:
  SIRIUS_SCF, SIRIUS_STREAM   programs (default: searched in PATH and in build folders of this repository)
  LAUNCH                      put before each program that uses MPI, only if they do not start alone
  GH200_WORK                  folder for temporary files (default: a new one in /dev/shm, removed at the end)
  GH200_PART                  for gh200_node.sh, each part on another module: 1: small, whole, check; 2: large, cells (default: both)
  GH200_MINUTES               limit for everything, the time of the runs is reduced to it (default: none)
  GH200_CELLS_RUNS            names of the runs, instead of GH200_PART
  GH200_CELLS_SECONDS         time for each of the runs (default: what GH200_MINUTES leaves, 900 without it). Each part needs
                              29 to 36 minutes for a time of each crystal in each way
  GH200_CELLS_DIR             a folder for each cell with an input of pw.x and pseudo/, see larger_cells/pw_input.py
                              (default: gh200_cells in SCRATCH; without it these runs are skipped)
  GH200_CELLS_SCF             order of the cells (default: \"cell60 cell41b cell41a cell26 cell50\", then others)
  GH200_CELLS_COPIES          copies of a cell at once (default: 3)
  GH200_CELLS_PROCESSES       processes of sirius.scf at once in the classes (default: 8, 8, 4 and 3)
  GH200_CELLS_LARGE           crystals in the class of 24 to 60 atoms (default: 3)
  GH200_CELLS_LIMIT           SCF iterations of each crystal in the classes (default: 8, 8, 6 and 5)
  GH200_CELLS_STACK           copies of a crystal in sirius.stream (default: from the time of sirius.scf)
  GH200_CELLS_MIXTURE         copies of each crystal in the list with all of a class (default: from the times of the copies)
  GH200_CELLS_ITERATIONS      SCF iterations of the cells after the first one (default: 4)
  GH200_CELLS_HOST_MEMORY     --host_memory of sirius.stream in GB (default: 90)
  GH200_CELLS_HOST_FREE       a run is stopped if the module has less free host memory in GB (default: 8)
  GH200_CELLS_STREAM_OPTIONS  more options for sirius.stream (default: GH200_STREAM_OPTIONS)
  GH200_SPECIES               folder which was written by larger_cells/make_species.py: nothing is downloaded
"
log=gh200_large.log
for a in "$@"; do
    case "$a" in
        -h | --help) echo "$help_text"; exit 0 ;;
        -*) echo "unknown option $a, try --help"; exit 2 ;;
        *) log="$a" ;;
    esac
done
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tool="$root/apps/stacked/larger_cells/larger_cells.py"
log="$(cd "$(dirname "$log")" 2> /dev/null && pwd)/$(basename "$log")"
stop() {
    echo "gh200_large.sh can't start: $*" >&2
    exit 1
}
for x in python3 taskset nvidia-smi; do
    command -v $x > /dev/null || stop "$x is not in PATH"
done
for x in "${GH200_CELLS_SECONDS:-1}" "${GH200_CELLS_ITERATIONS:-1}" "${GH200_CELLS_LIMIT:-1}" "${GH200_CELLS_LARGE:-1}" \
    "${GH200_CELLS_HOST_MEMORY:-1}" "${GH200_CELLS_COPIES:-1}" "${GH200_CELLS_PROCESSES:-1}" "${GH200_MINUTES:-1}" \
    "${GH200_CELLS_STACK:-1}" "${GH200_CELLS_MIXTURE:-1}" "${GH200_CELLS_HOST_FREE:-1}"; do
    case "$x" in "" | 0 | *[!0-9]*) stop "'$x' is not a number" ;; esac
done
case "$GH200_PART" in "" | [12]) ;; *) stop "GH200_PART must be 1 or 2" ;; esac
for x in $GH200_CELLS_RUNS; do
    case "$x" in small | large | whole | check | cells) ;; *) stop "there is no run $x" ;; esac
done
# find_program PROGRAM FOLDER VALUE
find_program() {
    [ -n "$3" ] && echo "$3" && return
    command -v "$1" || ls -t "$root"/*/apps/"$2"/"$1" 2> /dev/null | head -1
}
SIRIUS_SCF="$(find_program sirius.scf mini_app "$SIRIUS_SCF")"
SIRIUS_STREAM="$(find_program sirius.stream stacked "$SIRIUS_STREAM")"
for x in "$SIRIUS_SCF" "$SIRIUS_STREAM"; do
    [ -n "$x" ] || stop "sirius.scf or sirius.stream is not found: set SIRIUS_SCF and SIRIUS_STREAM"
    # shellcheck disable=SC2086
    $LAUNCH "$x" --help > /dev/null 2>&1 || stop "$(basename "$x") does not start"
done
export SIRIUS_SCF SIRIUS_STREAM PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

work="${GH200_WORK:-$(mktemp -d /dev/shm/gh200_large.XXXXXX)}"
keep_work=${GH200_WORK:+1}
mkdir -p "$work" && touch "$log" || stop "can't write $log or $work"
work="$(cd "$work" && pwd)"
# files of another run would be taken for results
[ -z "$(ls -A "$work")" ] || work="$(mktemp -d "$work/large.XXXXXX")" || stop "can't write to GH200_WORK"
: > "$log"

# names of the user, of the machine and of folders do not belong into a file which is sent around
clean() {
    sed -u -e "s#$work#GH200_WORK#g" -e "s#$root#SIRIUS#g" -e "s#$(dirname "$SIRIUS_SCF")#SCF_FOLDER#g" \
        -e "s#$(dirname "$SIRIUS_STREAM")#STREAM_FOLDER#g" -e "s#${GH200_SPECIES:-/nonexistent}#SPECIES#g" \
        -e "s#${GH200_CELLS_DIR:-/nonexistent}#CELLS#g" -e "s#${SCRATCH:-/nonexistent}#SCRATCH#g" \
        -e "s#${HOME:-/nonexistent}#~#g" -e "s#\b$(id -un 2> /dev/null || echo nobody)\b#USER#g" \
        -e "s#\b$(uname -n)\b[.a-zA-Z0-9-]*#HOST#g"
}
say() { echo "$*" | clean | tee -a "$log"; }
title() { say ""; say "=================== $* ==================="; }
child=""
finish() {
    # the tool stops the programs which it has started
    [ -z "$child" ] || { kill "$child" 2> /dev/null; wait "$child" 2> /dev/null; }
    # inputs which can be private and all files about them, also if the other files are kept
    rm -rf "$work/cells"
    [ -n "$keep_work" ] || rm -rf "$work"
}
trap finish EXIT
trap 'exit 130' INT TERM HUP
# part COMMAND: in the background, a signal to this script is handled at once
part() {
    "$@" > >(clean | tee -a "$log") 2>&1 &
    child=$!
    wait "$child"
    local code=$?
    child=""
    sleep 0.5 # the last lines of the output
    return $code
}

code=0
title "larger cells: inputs"
part python3 "$tool" prepare "$work" || code=1
title "larger cells: runs"
export GH200_CELLS_USED=$SECONDS
part python3 "$tool" run "$work" || code=1
title "larger cells: results"
part python3 "$tool" tables "$work" || code=1
say ""
say "time: $SECONDS s"
[ $code = 0 ] || say "there were PROBLEMS, see above"
exit $code
