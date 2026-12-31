#!/bin/bash
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

help_text="Crystals per hour of one GPU: sirius.stream against sirius.scf, made for a GH200. One log file, at most one hour.

  apps/stacked/gh200_compare.sh [--check] [LOG]

  --check       only look if everything is there and if NVIDIA MPS can be started
  LOG           name of the log file (default: gh200_compare.log)

The same list of crystals (energies and relaxations of the cell, same settings) is computed by
  stream        sirius.stream
  1 process     sirius.scf, one crystal after the other
  N processes   N copies of sirius.scf share the GPU through NVIDIA MPS, each takes the next crystal of the list
All of them get the same host cores. sirius.scf keeps the plane waves of the first cell in a relaxation, therefore it is
started again from the last cell until the cell does not change; the rate without this is printed as well.
sirius.scf gets its fastest way: on the GPU, on the GPU with eigen-values on the host, on the CPU; with few processes also
with fewer threads. Each way calculates the first crystals of the same list, about three for each process and all kinds, and
the crystals per hour follow from the average time of each kind. The best way calculates the whole list, and also the
second one if it is not more than 10% slower and there is time: the better result counts.
Run gh200_first_run.sh before: it tells if sirius.stream works on this machine.

Needed: a GPU, NVIDIA MPS, python3, sirius.scf and sirius.stream compiled with SIRIUS_USE_CUDA=ON and
SIRIUS_USE_VCSQNM=ON (relaxations of sirius.scf). Start the script directly on the compute node (batch script).

Environment variables:
  SIRIUS_SCF      path of sirius.scf (default: searched in PATH and in build folders of this repository). To compare
                  with the code before the stacked engine, give the program of that version
  SIRIUS_STREAM   path of sirius.stream (default: the same search)
  LAUNCH          put before each program that uses MPI, only if MPI programs do not start alone. Many of them run at
                  the same time, for example LAUNCH=\"srun -n1 -c72 --overlap\"
  GH200_PROCESSES       numbers of processes (default: \"1 4 8 16 32\")
  GH200_CRYSTALS        length of the list (default: 192)
  GH200_CORES           number of host cores (default: all, but not more than 72)
  GH200_STREAM_OPTIONS  more options for sirius.stream (default: none)
  GH200_MINUTES         time for everything (default: 57)
  GH200_TRIAL_SECONDS   longest time for the first crystals in each way (default: 150, less if the time is short)
  GH200_WORK            folder for temporary files (default: a new one in /dev/shm, removed at the end)
  GH200_PART            only these runs, for example \"stream 1 4\": stream and numbers of processes. There is no
                  comparison at the end, the results stay in GH200_WORK; made for gh200_node.sh
"
check_only=0
log=gh200_compare.log
for a in "$@"; do
    case "$a" in
        --check) check_only=1 ;;
        -h | --help) echo "$help_text"; exit 0 ;;
        -*) echo "unknown option $a, try --help"; exit 2 ;;
        *) log="$a" ;;
    esac
done
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
log="$(cd "$(dirname "$log")" 2>/dev/null && pwd)/$(basename "$log")"
processes="${GH200_PROCESSES:-1 4 8 16 32}"
run_stream=1
if [ -n "$GH200_PART" ]; then
    processes="$(echo " $GH200_PART " | sed 's/ stream / /')"
    [[ " $GH200_PART " == *" stream "* ]] || run_stream=0
fi
crystals="${GH200_CRYSTALS:-192}"
minutes="${GH200_MINUTES:-57}"
trial_seconds="${GH200_TRIAL_SECONDS:-150}"
# only one GPU is used, also if the node has more
gpu="${CUDA_VISIBLE_DEVICES%%,*}"
gpu="${gpu:-0}"

# ------------------------------------------------------------------------------------------- is everything there?
missing=""
need() { missing="$missing"$'\n'"  - $1"; }
have() { command -v "$1" > /dev/null 2>&1; }

have python3 || need "python3 is not in PATH"
have timeout || need "timeout (GNU coreutils) is not in PATH"
have taskset || need "taskset (util-linux) is not in PATH"
if ! have nvidia-smi; then
    need "nvidia-smi is not in PATH: is this a node with a GPU?"
elif ! nvidia-smi -L 2> /dev/null | grep -q GPU; then
    need "nvidia-smi does not see a GPU: run this on a compute node, inside of an allocation with a GPU"
fi
for t in 01 04 05 27; do
    [ -f "$root/verification/test$t/sirius.json" ] || need "verification/test$t is missing: the repository is not complete"
done
for x in "$processes" "$crystals" "$minutes" "$trial_seconds" "${GH200_CORES:-1}"; do
    case "$x" in "" | *[!0-9\ ]*) need "'$x' is not a number: check GH200_PROCESSES, GH200_CRYSTALS, GH200_CORES and GH200_MINUTES" ;; esac
done
# find PROGRAM FOLDER VALUE
find_program() {
    [ -n "$3" ] && echo "$3" && return
    command -v "$1" || ls -t "$root"/*/apps/"$2"/"$1" 2> /dev/null | head -1
}
scf="$(find_program sirius.scf mini_app "$SIRIUS_SCF")"
stream="$(find_program sirius.stream stacked "$SIRIUS_STREAM")"
for x in "sirius.scf SIRIUS_SCF $scf" "sirius.stream SIRIUS_STREAM $stream"; do
    read -r name var path <<< "$x"
    if [ -z "$path" ]; then
        need "$name is not found: compile SIRIUS with -DSIRIUS_USE_CUDA=ON -DSIRIUS_USE_VCSQNM=ON and set $var"
    elif ! $LAUNCH "$path" --help > /dev/null 2>&1; then
        need "$path does not start: $($LAUNCH "$path" --help 2>&1 | head -2 | tr '\n' ' ')"
    fi
done
keep_work=1
if [ -z "$GH200_WORK" ]; then
    keep_work=0
    GH200_WORK="$(mktemp -d /dev/shm/gh200_compare.XXXXXX 2> /dev/null || mktemp -d "$log.XXXXXX" 2> /dev/null)"
fi
mkdir -p "$GH200_WORK" 2> /dev/null
work="$(cd "$GH200_WORK" 2> /dev/null && pwd)"
if [ -z "$GH200_WORK" ] || [ -z "$work" ] || ! touch "$log" "$work/x" 2> /dev/null; then
    need "can't write $log or the temporary folder $GH200_WORK"
fi
rm -f "$work/x"

# -------------------------------------------------------------------------------------------------------- helpers
# names of the user, of the machine and of folders do not belong into a file which is sent around
folder() { cd "$(dirname "$(command -v "$1" 2> /dev/null || echo /nonexistent/x)")" 2> /dev/null && pwd || echo /nonexistent; }
clean() {
    sed -u -e "s#$work#GH200_WORK#g" -e "s#$root#SIRIUS#g" -e "s#$(folder "$scf")#SCF_FOLDER#g" \
        -e "s#$(folder "$stream")#STREAM_FOLDER#g" -e "s#${HOME:-/nonexistent}#~#g" \
        -e "s#\b$(id -un 2> /dev/null || echo nobody)\b#USER#g" -e "s#\b$(uname -n)\b[.a-zA-Z0-9-]*#HOST#g"
}
say() { echo "$*" | clean | tee -a "$log"; }
title() { say ""; say "=================== $* ==================="; }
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
failures=""
problem() { failures="$failures"$'\n'"  - $1"; }
left() { echo $((minutes * 60 - SECONDS)); }

# The MPS daemon gets its own folder (names of sockets must be short) and is started new for each run: programs which are
# stopped while they use the GPU can leave it in a bad state.
mps_dir=""
mps() { echo "$1" | CUDA_MPS_PIPE_DIRECTORY="$mps_dir" timeout 20 nvidia-cuda-mps-control 2>&1; }
start_mps() {
    mps_dir="$(mktemp -d /tmp/mps.XXXXXX)" || { mps_error="no folder for it in /tmp"; return 1; }
    mps_error="$(CUDA_VISIBLE_DEVICES="$gpu" CUDA_MPS_PIPE_DIRECTORY="$mps_dir" CUDA_MPS_LOG_DIRECTORY="$mps_dir" \
        timeout 20 nvidia-cuda-mps-control -d 2>&1 < /dev/null)" && mps_error="$(mps get_server_list)" && return 0
    mps_error="$mps_error $(tail -n 3 "$mps_dir/control.log" 2> /dev/null)"
    stop_mps
    return 1
}
stop_mps() {
    [ -n "$mps_dir" ] || return 0
    local pid
    pid="$(cat "$mps_dir/nvidia-cuda-mps-control.pid" 2> /dev/null)"
    mps quit > /dev/null
    for _ in 1 2 3 4 5; do
        [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null || break
        sleep 1
    done
    # only the daemon of this script: the number is from its own folder
    [ -n "$pid" ] && kill "$pid" 2> /dev/null
    rm -rf "$mps_dir"
    mps_dir=""
}
smi=""
child=""
finish() {
    [ -z "$child" ] || { kill "$child" 2> /dev/null; wait "$child" 2> /dev/null; }
    [ -z "$smi" ] || kill "$smi" 2> /dev/null
    stop_mps
    [ $keep_work = 1 ] || rm -rf "$work"
}
trap finish EXIT
trap 'exit 130' INT TERM HUP

if [ -n "$missing" ]; then
    [ -s "$log" ] || rm -f "$log"
    echo "gh200_compare.sh can't start, this is missing:$missing" >&2
    exit 1
fi
mps_ok=1
if ! have nvidia-cuda-mps-control; then
    mps_ok=0
    mps_error="nvidia-cuda-mps-control is not in PATH"
elif start_mps; then
    stop_mps
else
    mps_ok=0
fi
if [ $check_only = 1 ]; then
    [ -s "$log" ] || rm -f "$log"
    [ $mps_ok = 1 ] && echo "everything is there, MPS can be started" && exit 0
    echo "everything is there, but MPS CAN NOT BE STARTED: $mps_error"
    exit 1
fi

# --------------------------------------------------------------------------------------------- list of the crystals
: > "$log"
cat > "$work/tool.py" << 'PY'
"""Parts of gh200_compare.sh: list of crystals, copies of sirius.scf, tables."""
import json, os, re, shlex, shutil, signal, subprocess, sys, threading, time

KBAR = 2.94210119e5
KINDS = ["test27", "relax_test04", "test05", "test01", "relax_test01", "test04"]


def kind(name):
    return name.rsplit("-", 1)[0]


def read(name):
    if not os.path.exists(name):
        return []
    r = []
    for line in open(name):
        try:
            r.append(json.loads(line))
        except ValueError:
            pass  # the last line of a stopped program
    return r


def make_list(root, name, num):
    """LiCoO2 (Hubbard correction), NiO (magnetic), SrVO3 and LiF; relaxations of the cells of LiF (cube with 8 atoms) and
    SrVO3. The cell of LiF with 2 atoms is not used: sirius.scf does not keep its symmetry and ends in a wrong cell."""
    with open(name, "w") as f:
        for i in range(num):
            k = KINDS[i % len(KINDS)]
            folder = os.path.join(root, "verification", k.replace("relax_", ""))
            d = json.load(open(os.path.join(folder, "sirius.json")))
            uc = d["unit_cell"]
            for a in uc["atom_files"]:
                uc["atom_files"][a] = os.path.join(folder, uc["atom_files"][a])
            if k == "relax_test04":
                a = 2 * max(uc["lattice_vectors"][0])
                uc["lattice_vectors"] = [[a, 0, 0], [0, a, 0], [0, 0, a]]
                fcc = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
                uc["atoms"] = {"Li": fcc, "F": [[(x + 0.5) % 1 for x in y] for y in fcc]}
                d["parameters"]["ngridk"] = [2, 2, 2]
            # no two crystals are the same
            uc["lattice_vectors_scale"] = uc.get("lattice_vectors_scale", 1.0) * (0.995 + 0.01 * i / num)
            d["parameters"].update({"density_tol": 1e-6, "energy_tol": 1e-8, "num_dft_iter": 100})
            d["control"] = {"verbosity": 1, "print_forces": True, "print_stress": True}
            d["vcsqnm"] = {"forces_tol": 1e-4, "stress_tol": 1e-5, "num_steps": 50}
            d["id"] = "%s-%i" % (k, i)
            d["task"] = "relax_cell" if k.startswith("relax") else "energy"
            f.write(json.dumps(d) + "\n")


def last_numbers(text, title, rows):
    """numbers of the table which is printed last under this title"""
    pos = text.rfind(title)
    if pos < 0:
        return None
    r = []
    for line in text[pos:].split("\n")[1:rows + 1]:
        r.append([float(x) for x in re.findall(r"-?\d+\.\d+", line)])
    return r


def volume_of(uc):
    a, b, c = uc["lattice_vectors"]
    v = sum(a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3]) for i in range(3))
    return abs(v) * uc["lattice_vectors_scale"] ** 3


class Copies:
    """N copies of sirius.scf, each takes the next crystal as soon as it is free"""

    def __init__(self, jobs, scf, work, cores, num, threads, mode):
        self.jobs, self.scf, self.work, self.mode = list(jobs), scf, work, mode
        self.lock = threading.Lock()
        self.running, self.results, self.stopped = {}, [], False
        self.slices = []
        for i in range(num):
            a, b = i * len(cores) // num, (i + 1) * len(cores) // num
            # more copies than cores: some of them share a core
            self.slices.append(cores[a:max(a + 1, b)][:threads or None])

    def program(self, i, d, relax):
        """run sirius.scf once: exit code, text, output; None if everything has to stop"""
        folder = os.path.join(self.work, "copy%i" % i)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        with open(os.path.join(folder, "sirius.json"), "w") as f:
            json.dump(d, f)
        c = self.slices[i]
        cmd = shlex.split(os.environ.get("LAUNCH", "")) + ["taskset", "-c", ",".join(map(str, c)), self.scf,
                                                           "--output=output.json"] + (["--task=6"] if relax else [])
        env = dict(os.environ, OMP_NUM_THREADS=str(len(c)), OPENBLAS_NUM_THREADS=str(len(c)))
        with open(os.path.join(folder, "log"), "w") as log:
            with self.lock:
                if self.stopped:
                    return None
                p = subprocess.Popen(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     start_new_session=True)
                self.running[i] = p
            p.wait()
        with self.lock:
            self.running.pop(i)
        text = open(os.path.join(folder, "log"), errors="replace").read()
        try:
            out = json.load(open(os.path.join(folder, "output.json")))
        except (OSError, ValueError):
            out = None
        return p.returncode, text, out

    def one(self, i, job):
        relax = job["task"] == "relax_cell"
        d = {k: v for k, v in job.items() if k not in ("id", "task")}
        d["control"] = dict(d["control"], processing_unit="cpu" if self.mode == "cpu" else "gpu")
        if self.mode != "gpu":
            d["control"].update({"std_evp_solver_name": "lapack", "gen_evp_solver_name": "lapack"})
        t0 = time.time()
        r = {"id": job["id"], "steps": 0, "passes": 0}
        # sirius.scf relaxes the cell with the plane waves of the first cell. The result is not the minimum, for LiF the
        # volume is wrong by 7%. The program is started again from the last cell until the cell does not change any more,
        # sirius.stream does the same inside.
        volume, change = None, True
        while change and r["passes"] < 10:
            answer = self.program(i, d, relax)
            if answer is None:
                r["status"] = "stopped"
                break
            code, text, out = answer
            r["passes"] += 1
            r["steps"] += len(re.findall(r"iteration : +\d+", text))
            if out is None or code:
                r["status"] = "stopped" if self.stopped else "failed"
                r["reason"] = " | ".join(text.strip().split("\n")[-6:])[-600:]
                break
            g = out["ground_state"]
            r.update({"energy": g["energy"]["total"], "volume": out["context"]["omega"], "status": "ok"})
            r["unit"] = "gpu" if re.search(r"processing unit *: *GPU", text) else "cpu"
            r["scf_seconds"] = g.get("scf_time", 0)
            r.setdefault("first_pass", time.time() - t0)
            if not relax:
                r["forces"], r["stress"] = g.get("forces"), g.get("stress")
                if not g.get("converged", True):
                    r["status"] = "not_converged"
                break
            n = sum(len(x) for x in job["unit_cell"]["atoms"].values())
            r["forces"] = last_numbers(text, "total Forces in Ha/bohr", n)
            s = last_numbers(text, "stress_total [kbar]", 3)
            r["stress"] = s and [[x / KBAR for x in y] for y in s]
            found = re.search(r"lattice relaxation is converged in (\d+) steps", text)
            if not found:
                r["status"] = "not_converged"
                break
            change = int(found.group(1)) > 0
            # these crystals are cubic and all atoms are fixed by symmetry: the volume is the whole result
            volume = volume or volume_of(job["unit_cell"])
            d["unit_cell"] = dict(job["unit_cell"], lattice_vectors_scale=job["unit_cell"]["lattice_vectors_scale"] *
                                  (r["volume"] / volume) ** (1 / 3))
        r["seconds"] = time.time() - t0
        if change and relax and r["status"] == "ok":
            r["status"] = "not_converged"
        with self.lock:
            self.results.append(r)

    def loop(self, i):
        while True:
            with self.lock:
                if self.stopped or not self.jobs:
                    return
                job = self.jobs.pop(0)
            try:
                self.one(i, job)
            except Exception as e:  # the other copies go on
                with self.lock:
                    self.results.append({"id": job["id"], "status": "failed", "reason": repr(e), "seconds": 0, "steps": 0})

    def stop(self):
        with self.lock:
            self.stopped = True
            running = list(self.running.values())
        for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            for p in running:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, sig)
                    except OSError:
                        pass
            end = time.time() + wait
            while time.time() < end and any(p.poll() is None for p in running):
                time.sleep(0.05)

    def run(self, limit):
        def leave(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, leave)
        t0 = time.time()
        threads = [threading.Thread(target=self.loop, args=(i,), daemon=True) for i in range(len(self.slices))]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(max(0, t0 + limit - time.time()))
        finally:
            # nothing stays behind, whatever happens
            elapsed = time.time() - t0
            self.stop()
        for t in threads:
            t.join(5)
        return elapsed


def copies(a):
    """tool.py copies LIST OUT SCF GH200_WORK GH200_CORES NUM THREADS MODE LIMIT TRIAL"""
    jobs = read(a[0])
    num, trial = int(a[5]), int(a[9])
    if trial:
        # complete sets of the six kinds; with few copies the relaxations are last, they need most of the time
        jobs = jobs[:6 * max(1, num // 2)]
        jobs = sorted(jobs, key=lambda j: j["task"] == "relax_cell") if num < 6 else jobs
    c = Copies(jobs, a[2], a[3], [int(x) for x in a[4].split(",")], num, int(a[6]), a[7])
    elapsed = c.run(float(a[8]))
    with open(a[1], "w") as f:
        f.write(json.dumps({"elapsed": elapsed, "num": num, "mode": a[7], "threads": len(c.slices[0])}) + "\n")
        for r in c.results:
            f.write(json.dumps(r) + "\n")
    if trial:
        # without VCSQNM only the relaxations fail
        bad = [r for r in c.results if r["status"] == "failed" and not r["id"].startswith("relax")]
        unit = {r.get("unit") for r in c.results if r["status"] == "ok"}
        if bad:
            print("0 failed: %s" % bad[0]["reason"])
        elif a[7] != "cpu" and unit == {"cpu"}:
            print("0 failed: this sirius.scf does not use the GPU")
        else:
            print("%i of %i crystals in %.0f s" % (sum(r["status"] == "ok" for r in c.results), len(jobs), elapsed))
    else:
        n = {}
        for r in c.results:
            n[r["status"]] = n.get(r["status"], 0) + 1
        print("%.0f s, " % elapsed + ", ".join("%i %s" % (v, k) for k, v in sorted(n.items())))
        for r in [r for r in c.results if r["status"] in ("failed", "not_converged")][:20]:
            print("%s: %s %s" % (r["id"], r["status"], r.get("reason", "")))


def gpu_use(name):
    """average use of the GPU in percent and the largest memory in GB from the output of nvidia-smi"""
    rows = []
    if os.path.exists(name):
        for line in open(name):
            try:
                rows.append([float(x) for x in line.split(",")[:2]])
            except ValueError:
                pass
    rows = [r for r in rows if len(r) == 2]
    if not rows:
        return "?", "?"
    return "%.0f" % (sum(r[0] for r in rows) / len(rows)), "%.1f" % (max(r[1] for r in rows) / 1024)


def flat(x):
    return sum((flat(y) for y in x), []) if isinstance(x, list) else [x]


def rates(jobs, results, elapsed, num, seconds="seconds"):
    """crystals per hour: what was finished, and what it would be in a long run"""
    ok = [r for r in results if r["status"] == "ok"]
    plain = len(ok) * 3600 / elapsed if elapsed else 0
    share, done = {}, {}
    for j in jobs:
        share[kind(j["id"])] = share.get(kind(j["id"]), 0) + 1 / len(jobs)
    for r in results if seconds == "first_pass" else ok:
        if num == 0 or seconds in r:
            done.setdefault(kind(r["id"]), []).append(r[seconds] if num else 1)
    if num == 0:
        # stream: easy crystals finish first, count only complete sets of all kinds
        return plain, min(len(done.get(k, [])) / share[k] for k in share) * 3600 / elapsed if elapsed else 0, ""
    # copies of sirius.scf: average time of each kind, nothing is lost at the end of the run
    mean, bound = 0, ""
    for k in share:
        t = done.get(k)
        if not t:
            # none was finished, the time so far is less than the real one
            t = [max([r["seconds"] for r in results if kind(r["id"]) == k] + [0])]
            bound = "<"
        mean += share[k] * sum(t) / len(t)
    return plain, num * 3600 / mean if mean else 0, bound


def choose(names):
    """order of the ways to use sirius.scf from the files of their trials: number of the way, crystals per hour, the fastest
    first. Only kinds which all of them have finished are compared"""
    runs = {}
    for i, name in enumerate(names):
        r = read(name)
        if r:
            t = {}
            for x in r[1:]:
                if x["status"] == "ok":
                    t.setdefault(kind(x["id"]), []).append(x["seconds"])
            runs[i] = r[0]["num"], t
    # a way without any finished crystal can't be compared, it is the last one
    good = {i: x for i, x in runs.items() if x[1]}
    same = [k for k in KINDS if all(k in t for _, t in good.values())] if good else []
    rate = {i: 3600 * n * len(same) / sum(sum(t[k]) / len(t[k]) for k in same) if i in good and same else 0
            for i, (n, t) in runs.items()}
    for i in sorted(rate, key=lambda i: -rate[i]):
        print("%i %.1f %i" % (i, rate[i], len(same)))


def summary(work, name, processes):
    jobs = read(name)
    runs = []
    s = {}
    if os.path.exists(os.path.join(work, "stream.info")):
        elapsed, code = open(os.path.join(work, "stream.info")).read().split()
        res = read(os.path.join(work, "stream.out.jsonl"))
        s = {r["id"]: r for r in res if r["status"] == "ok"}
        runs.append(("stream", "gpu", res, float(elapsed), 0, "stream.smi"))
    for n in processes.split():
        r = read(os.path.join(work, "scf_%s.jsonl" % n))
        if r:
            h = r[0]
            runs.append(("scf x %s" % n, "%s, %i thr." % (h["mode"], h["threads"]), r[1:], h["elapsed"], int(n),
                         "scf_%s.smi" % n))
    print("%-9s %-20s %8s %7s %11s %11s %9s %9s %9s" % ("", "", "", "", "finished", "long run", "not SCF", "GPU use",
                                                       "GPU mem."))
    print("%-9s %-20s %8s %7s %11s %11s %9s %9s %9s" % ("program", "processing", "finished", "time/s", "per hour",
                                                       "per hour", "% of time", "%", "GB"))
    best, value, one_pass = None, {}, []
    for tag, mode, res, elapsed, num, smi in runs:
        plain, long_run, bound = rates(jobs, res, elapsed, num)
        ok = [r for r in res if r["status"] == "ok"]
        # start of the program, tables, initial density, forces and stress: only known for energies
        e = [r for r in ok if num and "relax" not in r["id"]]
        t = sum(r["seconds"] for r in e)
        start = "%.0f" % (100 * (1 - sum(r["scf_seconds"] for r in e) / t)) if t else "-"
        use, mem = gpu_use(os.path.join(work, smi))
        print("%-9s %-20s %8i %7.0f %11.1f %11s %9s %9s %9s" %
              (tag, mode, len(ok), elapsed, plain, bound + "%.1f" % long_run, start, use, mem))
        value[tag] = (plain, long_run)
        if num:
            _, x, bound = rates(jobs, res, elapsed, num, "first_pass")
            one_pass.append("%s: %s%.1f" % (tag, bound, x))
        if num and (best is None or long_run > value[best][1]):
            best = tag
    print("not SCF: start of the program, tables, first density, forces and stress; only from the energies")
    print("finished per hour: finished crystals / time of the run, as measured")
    print("long run per hour: sirius.scf: from the average time of each kind of crystal, crystals which were cut off at the")
    print("                   end do not count against it (<: one kind was never finished, the true number is lower);")
    print("                   stream: only complete sets of all kinds are counted, start and end of the run are included")
    if one_pass:
        print("relaxations: sirius.scf is started again from the last cell until the cell does not change, because it keeps")
        print("                   the plane waves of the first cell. Long run per hour if it is started only once and the")
        print("                   wrong cells are accepted: " + ", ".join(one_pass))
    print()
    for tag in dict.fromkeys(t for t in (best, "scf x 1") if t in value and "stream" in value):
        x, y = value["stream"], value[tag]
        if x[1] and y[1]:
            print("sirius.stream / sirius.scf (%s%s): long run %.2f, finished %s" %
                  (tag, ", the best" if tag == best else "", x[1] / y[1], "%.2f" % (x[0] / y[0]) if y[0] else "-"))
        else:
            print("no comparison with %s: some kinds of crystals were not finished" % tag)

    print("\nlargest differences between sirius.stream and sirius.scf")
    bad = 0
    first = {}
    for tag, mode, res, elapsed, num, smi in runs:
        for r in res:
            if num and r["status"] == "ok":
                first.setdefault(r["id"], r)
    for title, relax in (("energies", False), ("relaxations", True)):
        d = {}
        ids = [i for i in s if i in first and i.startswith("relax") == relax]
        for i in ids:
            for q in ("energy", "forces", "stress") + (("volume",) if relax else ()):
                x, y = flat([s[i].get(q)]), flat([first[i].get(q)])
                if None in x or None in y or len(x) != len(y):
                    print("%s: no %s to compare" % (i, q))
                    bad += 1
                    continue
                v = max(abs(p - r) for p, r in zip(x, y)) / (y[0] if q == "volume" else 1)
                if v >= d.get(q, (-1, ""))[0]:
                    d[q] = (v, i)
        print("%-12s %i crystals compared" % (title, len(ids)))
        for q, (v, i) in d.items():
            unit = {"energy": "Ha", "forces": "Ha/bohr", "stress": "Ha/bohr^3", "volume": "(relative)"}[q]
            print("  %-7s %.1e %s, %s" % (q, v, unit, i))
        # a relaxation is only as exact as its target
        limits = {"energy": 2e-5 if relax else 1e-5, "forces": 2e-4 if relax else 1e-4, "stress": 2e-5, "volume": 5e-3}
        for q, (v, i) in d.items():
            if not v < limits[q]:
                print("  LARGE: %s of %s" % (q, i))
                bad += 1
        bad += not ids
    for tag, mode, res, elapsed, num, smi in runs:
        for r in [r for r in res if r["status"] not in ("ok", "stopped")][:20]:
            print("%s, %s: %s %s" % (tag, r["id"], r["status"], r.get("reason", "")))
            # a relaxation which sirius.scf gives up says nothing about the engine
            bad += not (num and r["status"] == "not_converged")
    return bad > 0


def cores(num, gpu):
    c = sorted(os.sched_getaffinity(0))
    if len(c) > 72:
        # node with several GH200: the 72 cores next to this GPU
        g = int(gpu) if gpu.isdigit() and len(c) >= 72 * (int(gpu) + 1) else 0
        c = c[72 * g:72 * (g + 1)]
    return ",".join(map(str, c[:num or None]))


if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "list":
        make_list(a[0], a[1], int(a[2]))
    elif what == "cores":
        print(cores(int(a[0]), a[1]))
    elif what == "copies":
        copies(a)
    elif what == "choose":
        choose(a)
    elif what == "better":
        # exit code 0: the second file has more crystals per hour in a long run than the third one
        x, y = [rates(read(a[0]), r[1:], r[0]["elapsed"], r[0]["num"])[1] for r in (read(a[1]), read(a[2]))]
        print("%.1f and %.1f crystals per hour: the better run counts" % (y, x))
        sys.exit(not x > y)
    elif what == "summary":
        sys.exit(summary(*a))
PY
core_list="$($LAUNCH python3 "$work/tool.py" cores "${GH200_CORES:-0}" "$gpu" 2> /dev/null | tail -1)"
num_cores=$(echo "$core_list" | tr ',' '\n' | grep -c .)
if [ "$num_cores" = 0 ] || ! python3 "$work/tool.py" list "$root" "$work/list.jsonl" "$crystals"; then
    say "STOP: can't write the list of crystals or find the host cores"
    exit 1
fi

# -------------------------------------------------------------------------------------------------------- machine
title "machine"
{
    date -u
    uname -srm
    git -C "$root" log -1 --format='commit of the script %h %s' 2> /dev/null
    grep -m1 -i "model name" /proc/cpuinfo || lscpu | grep -i "model name"
    echo "host cores for each run: $num_cores, memory: $(awk '/MemTotal/ {printf "%.0f GB", $2 / 1e6}' /proc/meminfo)"
    nvidia-smi -i "$gpu" --format=csv \
        --query-gpu=index,name,driver_version,memory.total,memory.used,clocks.max.sm,power.limit,compute_mode
    env | grep -E "^(SIRIUS_STACKED|OMP|OPENBLAS|MPICH)_" | sort
    echo "$crystals crystals: 1/6 each of LiCoO2, NiO, SrVO3, LiF (energy, forces, stress) and"
    echo "of LiF with 8 atoms, SrVO3 (relaxation of the cell)"
} 2>&1 | clean | tee -a "$log"
if [ $mps_ok = 1 ]; then
    say "NVIDIA MPS can be started"
else
    say ""
    say "NVIDIA MPS CAN NOT BE STARTED: $mps_error"
    say "Several processes on one GPU are therefore not measured, only 1 process and the stream."
    problem "NVIDIA MPS can not be started, runs with several processes are missing"
fi

start_smi() {
    nvidia-smi -i "$gpu" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 \
        > "$1" 2> /dev/null &
    smi=$!
}
stop_smi() {
    kill "$smi" 2> /dev/null
    wait "$smi" 2> /dev/null
    smi=""
}
# copies LIST OUT NUM THREADS MODE SECONDS TRIAL
copies() {
    local visible="$gpu" code pipe="$work/no_mps"
    if [ "$3" -gt 1 ] && [ "$5" != cpu ]; then
        if ! start_mps; then
            echo "0 failed: MPS can not be started: $mps_error"
            return 1
        fi
        # the daemon sees only one GPU, which has number 0 for its programs
        visible=0
        pipe="$mps_dir"
    fi
    CUDA_VISIBLE_DEVICES="$visible" CUDA_MPS_PIPE_DIRECTORY="$pipe" CUDA_MPS_LOG_DIRECTORY="$pipe" \
        python3 "$work/tool.py" copies "$1" "$2" "$scf" "$work" "$core_list" "$3" "$4" "$5" "$6" "$7" 2>&1 &
    child=$!
    wait $child
    code=$?
    child=""
    if [ -n "$mps_dir" ] && ! mps get_server_list | grep -q '[0-9]' &&
        ! grep -qi "new client" "$mps_dir/control.log" 2> /dev/null; then
        echo "WARNING: MPS was started, but it has not seen a program"
        code=1
    fi
    stop_mps
    return $code
}

# --------------------------------------------------------------------------------------------------------- stream
if [ $run_stream = 1 ]; then
    title "sirius.stream"
    # a fifth of the time is for the stream, the rest for sirius.scf
    limit=$(($(left) / 5))
    start_smi "$work/stream.smi"
    t0=$(date +%s.%N)
    mark start "compare: stream"
    CUDA_VISIBLE_DEVICES="$gpu" CUDA_MPS_PIPE_DIRECTORY="$work/no_mps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        $LAUNCH timeout --foreground -s TERM -k 60 "$limit" taskset -c "$core_list" "$stream" --input="$work/list.jsonl" \
        --output="$work/stream.out.jsonl" --backend=cuda --threads="$num_cores" --quiet --overwrite \
        $GH200_STREAM_OPTIONS > "$work/stream.log" 2>&1 &
    child=$!
    wait $child
    code=$?
    child=""
    t1=$(date +%s.%N)
    mark end "compare: stream"
    mark_steady "compare: stream" < "$work/stream.log"
    stop_smi
    python3 -c "import sys; print(float(sys.argv[2]) - float(sys.argv[1]), sys.argv[3])" "$t0" "$t1" "$code" > "$work/stream.info"
    tail -n 25 "$work/stream.log" | clean | tee -a "$log"
    if [ $code = 124 ]; then
        say "[stopped after $limit s, the list was not finished]"
    elif [ $code != 0 ]; then
        say "[exit code $code]"
        problem "sirius.stream: exit code $code"
    fi
fi

# ------------------------------------------------------------------------------------------------------ sirius.scf
runs=$(echo $processes | wc -w)
for n in $processes; do
    title "sirius.scf, processes: $n"
    if [ "$n" -gt 1 ] && [ $mps_ok = 0 ]; then
        say "not measured: MPS can not be started"
        runs=$((runs - 1))
        continue
    fi
    ways=(gpu:0 gpu+lapack:0 cpu:0)
    # many threads do not always help
    [ $((num_cores / n)) -gt 16 ] && ways+=(gpu:8)
    # not more than half of the time for the trials, the rest is for the list
    longest=$(($(left) / runs / 2 / ${#ways[@]}))
    if [ $longest -lt 10 ]; then
        say "SKIPPED: no time left"
        problem "sirius.scf with $n processes was skipped, no time left"
        continue
    fi
    [ $longest -lt "$trial_seconds" ] || longest=$trial_seconds
    files=()
    gpu_failed=0
    for i in "${!ways[@]}"; do
        w="${ways[i]}"
        name="trial: scf x $n, ${w%:*}"
        [ "${w#*:}" = 0 ] || name="$name, ${w#*:} threads"
        files[i]="$work/trial_$n.$i"
        mark start "$name"
        # no $(copies ...): the script could not stop it when it is interrupted
        copies "$work/list.jsonl" "${files[i]}" "$n" "${w#*:}" "${w%:*}" "$longest" 1 > "$work/out"
        mark end "$name"
        result="$(cat "$work/out")"
        threads=${w#*:}
        [ "$threads" = 0 ] && threads=$((num_cores / n > 0 ? num_cores / n : 1))
        say "trial, $(printf '%-10s' "${w%:*}") $threads threads: $result"
        if echo "$result" | grep -q "failed:"; then
            rm -f "${files[i]}"
            [ "${w#*:}" = 0 ] && [ "${w%:*}" = gpu ] && gpu_failed=1
            problem "sirius.scf with $n processes: trial of ${w%:*} has failed"
        fi
        if echo "$result" | grep -q "WARNING:"; then problem "sirius.scf with $n processes has perhaps not used MPS"; fi
    done
    # number of the way, crystals per hour, number of kinds; the fastest first
    mapfile -t order < <(python3 "$work/tool.py" choose "${files[@]}")
    if [ ${#order[@]} = 0 ]; then
        say "sirius.scf does not work in any way"
        problem "sirius.scf with $n processes: all trials have failed"
        runs=$((runs - 1))
        continue
    fi
    if [ $gpu_failed = 1 ] && [ -z "$GH200_COMPARE_CPU" ]; then
        # a comparison with the program on the CPU alone says nothing about the use of the GPU
        say "SKIPPED: sirius.scf does not work on the GPU"
        runs=$((runs - 1))
        continue
    fi
    text="crystals per hour from the average times of the kinds which all ways have finished"
    for x in "${order[@]}"; do
        read -r i rate kinds <<< "$x"
        text="$text, ${ways[i]%:*}$([ "${ways[i]#*:}" = 0 ] || echo " with ${ways[i]#*:} threads"): $rate"
    done
    say "$text ($kinds of 6 kinds)"
    [ "$kinds" -gt 0 ] || say "WARNING: the time was too short to compare the ways, gpu is taken"
    best_rate=""
    for x in "${order[@]:0:2}"; do
        read -r i rate kinds <<< "$x"
        w="${ways[i]}"
        # the rest of the time is shared by the runs which are still to be done
        limit=$(($(left) / runs - 30))
        if [ -n "$best_rate" ]; then
            # the second one, if it can be the best as well
            awk "BEGIN {exit !($rate > 0.9 * $best_rate)}" && [ $limit -gt $((seconds + seconds / 5)) ] || break
        elif [ $limit -lt 10 ]; then
            say "SKIPPED: no time left"
            problem "sirius.scf with $n processes was skipped, no time left"
            break
        fi
        say "$([ -z "$best_rate" ] && echo fastest || echo "nearly as fast"): ${w%:*}; now the list for at most $limit s"
        start_smi "$work/new.smi"
        mark start "compare: scf x $n, ${w%:*}"
        t0=$SECONDS
        copies "$work/list.jsonl" "$work/new.jsonl" "$n" "${w#*:}" "${w%:*}" "$limit" 0 > "$work/out"
        code=$?
        seconds=$((SECONDS - t0))
        mark end "compare: scf x $n, ${w%:*}"
        stop_smi
        clean < "$work/out" | tee -a "$log"
        [ $code = 0 ] || problem "sirius.scf with $n processes: see above"
        if [ -z "$best_rate" ] || python3 "$work/tool.py" better "$work/list.jsonl" "$work/new.jsonl" "$work/scf_$n.jsonl"; then
            mv "$work/new.jsonl" "$work/scf_$n.jsonl"
            mv "$work/new.smi" "$work/scf_$n.smi"
        fi
        best_rate=${best_rate:-$rate}
    done
    runs=$((runs - 1))
done

# --------------------------------------------------------------------------------------------------------- summary
if [ -z "$GH200_PART" ]; then
    title "results"
    python3 "$work/tool.py" summary "$work" "$work/list.jsonl" "$processes" 2>&1 | clean | tee -a "$log"
    [ "${PIPESTATUS[0]}" = 0 ] || problem "some crystals have failed or have different results, or nothing could be compared"
fi
title "summary"
say "time: $SECONDS s"
if [ -n "$failures" ]; then
    say "PROBLEMS:$failures"
else
    say "no problems"
fi
echo "Please send back this file: $log"
[ -z "$failures" ]
