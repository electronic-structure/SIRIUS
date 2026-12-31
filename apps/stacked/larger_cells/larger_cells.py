#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Runs and tables of apps/stacked/gh200_large.sh. Python 3.6 without other packages is enough.

  larger_cells.py prepare WORK      inputs and pseudopotentials
  larger_cells.py run WORK          all runs, the settings are in the environment (see gh200_large.sh)
  larger_cells.py tables WORK       only the tables of finished runs

A run does not need a finished crystal: SCF iterations are counted while the programs work.

WORK/cells has the cells of GH200_CELLS_DIR, their inputs can be private: all files about them are in this folder, and only
times, numbers of iterations, memory, status and differences between the two programs are printed.
"""
import json
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

# the runs of each part
PARTS = {"": "sizes cells", "1": "sizes", "2": "cells"}
# classes of the run "sizes": smallest and largest number of atoms, crystals, processes of sirius.scf at once, copies of each
# crystal for sirius.stream, largest number of SCF iterations, shares of the time for the runs in the order of WAYS
# one share is about 10 s, sirius.scf starts in 6 s or more
CLASSES = ((2, 8, 4, 8, 500, 10, (3, 3, 8, 8)), (9, 16, 4, 8, 200, 8, (4, 4, 8, 9)), (17, 23, 4, 4, 100, 6, (6, 6, 9, 11)),
           (24, 60, 3, 3, 30, 5, (6, 6, 6, 8)))
# ways to calculate the crystals of a class: folder, options of sirius.stream or number of processes of sirius.scf, 0 is the
# number of the class; the first one has the default settings, the gain is calculated with it
WAYS = (("stream", ()), ("stream_1", ("--stacks=1",)), ("scf", 1), ("scf", 0))
# a sirius.scf is not started again after so many failures without a success between them
FAILURES = 3
# largest number of seconds for each of the trials before the long runs
TRIAL = 60
# largest number of SCF iterations for the check of the results
CONVERGED = 40
# largest difference of energy [Ha], forces [Ha/bohr] and stress [Ha/bohr^3] if both programs have converged: both make the
# same SCF iterations, also if the density is not converged well
LIMITS = (1e-6, 1e-5, 1e-6)


def read(name):
    r = []
    if os.path.exists(name):
        for line in open(name, errors="replace"):
            try:
                r.append(json.loads(line))
            except ValueError:
                pass  # the last line of a stopped program
    return r


def number(name, default):
    x = os.environ.get(name, "")
    return type(default)(x) if x else default


def last_lines(text):
    """of the output of a program, before the message of MPI"""
    x = [y.strip() for y in re.split(r"-{20,}\n|MPI_ABORT was", text)[0].split("\n") if y.strip()]
    return " | ".join(x[-6:])[-500:]


def group_memory(pids):
    """GB of host memory of the processes which are in the sessions of these processes"""
    total = 0
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open("/proc/%s/stat" % p) as f:
                    session = int(f.read().rpartition(")")[2].split()[3])
                if session in pids:
                    with open("/proc/%s/status" % p) as f:
                        m = re.search(r"VmRSS:\s+(\d+)", f.read())
                    total += int(m.group(1)) * 1024e-9 if m else 0
            except (OSError, ValueError, IndexError):
                pass  # it has just ended
    return total


class Gpu:
    """One GPU with its host cores: programs, memory, use."""

    def __init__(self, name, cores, work, host_limit):
        self.name, self.cores, self.work, self.host_limit = name, cores, work, host_limit
        self.lock = threading.Lock()
        self.running = set()
        self.samples = []  # time, use in %, memory in GB, power in W or None
        self.host_peak = 0.0
        self.stopped = ""
        self.smi = subprocess.Popen(["nvidia-smi", "-i", name, "--query-gpu=utilization.gpu,memory.used,power.draw",
                                     "--format=csv,noheader,nounits", "-l", "1"], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, universal_newlines=True)
        threading.Thread(target=self.sample, daemon=True).start()
        threading.Thread(target=self.watch, daemon=True).start()

    def sample(self):
        for line in self.smi.stdout:
            try:
                x = line.split(",")
                power = float(x[2]) if len(x) > 2 and re.match(r" *[\d.]+ *$", x[2]) else None
                self.samples.append((time.time(), float(x[0]), float(x[1]) * 1048576e-9, power))
            except ValueError:
                pass

    def watch(self):
        """a run which takes too much host memory is stopped: the node is shared with other runs"""
        since = 0
        while True:
            with self.lock:
                pids = {p.pid for p in self.running}
            if pids:
                m = group_memory(pids)
                self.host_peak = max(self.host_peak, m)
                if m > self.host_limit and not self.stopped:
                    self.stopped = "more than %.0f GB of host memory" % self.host_limit
                    since = time.time()
                    with self.lock:
                        for p in self.running:
                            p.terminate()  # sirius.stream writes what it knows about its crystals
                if self.stopped and (m > 1.1 * self.host_limit or time.time() > since + 30):
                    self.stop()
            time.sleep(0.5)

    def between(self, t0, t1):
        """average use in % and largest memory in GB"""
        r = [s for s in self.samples if t0 <= s[0] <= t1]
        return (sum(s[1] for s in r) / len(r), max(s[2] for s in r)) if r else (None, None)

    def start(self, cmd, folder, cores, env, log):
        """a program in its own session; None if everything has to stop"""
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=self.name, OPENBLAS_NUM_THREADS=env.get("OMP_NUM_THREADS", "1"))
        e.update(env)
        if folder.startswith(os.path.join(self.work, "cells")):
            e.pop("SIRIUS_STACKED_DUMP", None)  # matrices of private inputs are not kept
        cmd = shlex.split(os.environ.get("LAUNCH", "")) + ["taskset", "-c", ",".join(map(str, cores))] + cmd
        with open(os.path.join(folder, log), "w") as f, self.lock:
            if self.stopped:
                return None
            p = subprocess.Popen(cmd, cwd=folder, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                 start_new_session=True)
            self.running.add(p)
        return p

    def end(self, p, wait=30):
        """stop one program: a signal only to the program itself, sirius.stream must be able to finish its files"""
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(wait)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(p.pid, signal.SIGKILL)  # what is left of the session
        except OSError:
            pass
        p.wait()
        with self.lock:
            self.running.discard(p)

    def stop(self):
        with self.lock:
            self.stopped = self.stopped or "stopped"
            running = list(self.running)
        for p in running:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass

    def close(self):
        self.stop()
        self.smi.kill()
        self.smi.wait()

    def power(self, t0, t1):
        """average power in W: more than the use it shows whether the kernels fill the GPU"""
        r = [s[3] for s in self.samples if t0 <= s[0] <= t1 and s[3] is not None]
        return sum(r) / len(r) if r else None


class Mps:
    """MPS server of one GPU. Names of sockets must be short: its own folder in /tmp."""

    def __init__(self, gpu):
        self.dir = tempfile.mkdtemp(prefix="mps.", dir="/tmp")
        # the daemon sees only one GPU, which has number 0 for its programs
        self.env = {"CUDA_MPS_PIPE_DIRECTORY": self.dir, "CUDA_MPS_LOG_DIRECTORY": self.dir, "CUDA_VISIBLE_DEVICES": "0"}
        self.error = ""
        try:
            p = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=dict(os.environ, **dict(self.env, CUDA_VISIBLE_DEVICES=gpu)),
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
            if p.returncode:
                self.error = p.stdout.decode(errors="replace").strip()
            else:
                self.command("get_server_list")
        except (OSError, subprocess.SubprocessError) as e:
            self.error = str(e)

    def command(self, text):
        subprocess.run(["nvidia-cuda-mps-control"], input=(text + "\n").encode(), env=dict(os.environ, **self.env),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=True)

    def close(self):
        pid = 0
        try:
            pid = int(open(os.path.join(self.dir, "nvidia-cuda-mps-control.pid")).read())
        except (OSError, ValueError):
            pass
        try:
            self.command("quit")
        except (OSError, subprocess.SubprocessError):
            pass
        for _ in range(20):
            if not pid or not os.path.exists("/proc/%i" % pid):
                break
            time.sleep(0.25)
        else:
            # only the daemon of this script: the number is from its own folder
            os.kill(pid, signal.SIGTERM)
        shutil.rmtree(self.dir, ignore_errors=True)


def mark(what, gpu, name):
    """time of a run for the table of gh200_gssr.py"""
    if os.environ.get("GH200_MARKS"):
        with open(os.environ["GH200_MARKS"], "a") as f:
            f.write("%.6f %s %s %s\n" % (time.time(), what, gpu.name, name))


# -------------------------------------------------------------------------------------------------------------- runs
def clean_job(d, **changes):
    """input for the programs without the entries of the lists which are only for this script"""
    d = json.loads(json.dumps({k: v for k, v in d.items() if k not in ("magnetic", "accuracy", "density_tol_relax")}))
    d["id"] = changes.pop("id", d["id"])
    d["task"] = changes.pop("task", d["task"])
    d["vcsqnm"]["num_steps"] = changes.pop("num_steps", d["vcsqnm"]["num_steps"])
    d["unit_cell"]["lattice_vectors_scale"] *= changes.pop("scale", 1.0)
    d["parameters"].update(changes)
    return d


def stream(gpu, folder, jobs, seconds, options=()):
    """one run of sirius.stream; what is known about it is in the file info"""
    os.makedirs(folder)
    with open(os.path.join(folder, "in.jsonl"), "w") as f:
        for d in jobs:
            f.write(json.dumps(d) + "\n")
    info = {"host_peak": 0, "seconds": seconds, "cores": len(gpu.cores)}
    gpu.host_peak = 0
    name = "larger cells: " + os.path.relpath(folder, gpu.work).replace("/", " ")
    if "sizes" not in name:
        mark("start", gpu, name)
    info["start"] = time.time()
    p = gpu.start([os.environ["SIRIUS_STREAM"], "--input=in.jsonl", "--output=out.jsonl", "--backend=cuda", "--progress=0.2",
                   "--threads=%i" % len(gpu.cores), "--host_memory=%i" % number("GH200_CELLS_HOST_MEMORY", 90),
                   "--quiet", "--overwrite"] + list(options) + shlex.split(
                       os.environ.get("GH200_CELLS_STREAM_OPTIONS") or os.environ.get("GH200_STREAM_OPTIONS", "")),
                  folder, gpu.cores, {"OMP_NUM_THREADS": "1", "CUDA_MPS_PIPE_DIRECTORY": folder + "/no_mps"}, "log")
    if p:
        try:
            p.wait(max(1, seconds))
        except subprocess.TimeoutExpired:
            pass
        info["end"] = time.time()
        gpu.end(p, 60)
        info["code"] = p.returncode
    if "sizes" not in name:
        mark("end", gpu, name)
    info["use"], info["device_peak"] = gpu.between(info["start"] + seconds / 2, info.get("end", 0))
    info["power"] = gpu.power(info["start"] + seconds / 2, info.get("end", 0))
    info.update({"host_peak": gpu.host_peak, "stopped": gpu.stopped})
    json.dump(info, open(os.path.join(folder, "info"), "w"))
    return info


def in_order(cells, names):
    """the cells with these names in this order; without names all of them"""
    found = {d["id"]: d for d in cells}
    return [found[x] for x in names if x in found]


def atoms_of(d):
    return sum(len(x) for x in d["unit_cell"]["atoms"].values())


def effort(d):
    """time of an SCF iteration up to a factor, without the symmetry: k-points x bands x plane waves"""
    a, p = d["unit_cell"]["lattice_vectors"], d["parameters"]
    volume = abs(sum(a[0][i] * (a[1][(i + 1) % 3] * a[2][(i + 2) % 3] - a[1][(i + 2) % 3] * a[2][(i + 1) % 3]) for i in range(3)))
    return p["ngridk"][0] * p["ngridk"][1] * p["ngridk"][2] * volume ** 2 * p["gk_cutoff"] ** 3


def class_name(lo, hi):
    return "%02i-%02i" % (lo, hi)


def mark_window(gpu, name, start, end):
    """seconds with SCF iterations of a run for the table of gh200_gssr.py, which joins those with the same name"""
    if os.environ.get("GH200_MARKS") and end > start:
        with open(os.environ["GH200_MARKS"], "a") as f:
            for t, what in ((start, "start"), (end, "end")):
                f.write("%.6f %s %s size: %s\n" % (t, what, gpu.name, name))


def trials(gpu, jobs):
    """one or two SCF iterations of the smallest crystal in each way, before the time of the long runs is spent on something
    which does not work at all: the ways which work"""
    small, most = min(jobs, key=effort), max(c[3] for c in CLASSES)
    good = []
    for name, x in (("sirius.stream", ()), ("1 x sirius.scf", 1), ("%i x sirius.scf" % number("GH200_CELLS_PROCESSES", most), 0)):
        gpu.stopped, t0 = "", time.time()
        folder = os.path.join(gpu.work, "trials", name.replace(" ", "_"))
        few = {"task": "energy", "num_dft_iter": 2}
        if x == ():
            info = stream(gpu, folder, [clean_job(small, **few)], TRIAL)
            done = read(folder + "/out.jsonl")
            why = info["stopped"] or (done[0].get("reason", "") if done and done[0]["status"] == "failed" else "") or \
                ("" if done else last_lines(open(folder + "/log", errors="replace").read()) or "no result after %i s" % TRIAL)
        else:
            num = x or number("GH200_CELLS_PROCESSES", most)
            if num == 1 and not x:
                continue
            res = run_scf(gpu, [clean_job(small, **few)] * num, num, TRIAL, folder, num)
            info = json.load(open(folder + "/info"))
            bad = [r for r in res if r["status"] != "ok"]
            cpu = any(r.get("unit") == "cpu" for r in res)
            why = info["error"] or info["stopped"] or (bad and (bad[0].get("reason") or "not finished after %i s" % TRIAL)) or \
                ("" if res else "no result") or ("it does not use the GPU" if cpu else "")
        if why:
            print("PROBLEM: STOP: the trial of %s has failed after %.0f s: %s" % (name, time.time() - t0, why))
        else:
            print("trial of %s: works, %.0f s" % (name, time.time() - t0))
            good.append(x)
        sys.stdout.flush()
    return good


def run_sizes(gpu, jobs, seconds):
    """for each class of the number of atoms: the same crystals, with the same settings and the same largest number of SCF
    iterations, in sirius.stream with its default settings and with one stack, one sirius.scf and several of them. False: a
    trial has failed"""
    end, small = time.time() + seconds, []
    good = trials(gpu, jobs)
    if () not in good or not {0, 1} & set(good):
        print("PROBLEM: the long runs are NOT STARTED: without %s there is nothing to compare" %
              ("sirius.scf" if () in good else "sirius.stream"))
        return False
    ways = [w for w in WAYS if (w[1] if w[0] == "scf" else ()) in good]
    if len(good) < 3:
        print("the long runs are without %s" % ("one sirius.scf" if 1 not in good else "several sirius.scf"), flush=True)
    # the last part is for the check of the results
    seconds, end = end - time.time(), end - 0.2 * (end - time.time())
    parts = sum(p for c in CLASSES for w, p in zip(WAYS, c[6]) if w in ways)
    for lo, hi, num, procs, copies, most, shares in CLASSES:
        if gpu.stopped == "stopped":
            break
        # jobs has a random order, which is always the same
        if hi == CLASSES[-1][1]:
            num = number("GH200_CELLS_LARGE", num)
        here = sorted([d for d in jobs if lo <= atoms_of(d) <= hi][:num], key=effort)
        if not here:
            continue
        small += here if hi < 24 else []
        procs, most = number("GH200_CELLS_PROCESSES", procs), number("GH200_CELLS_LIMIT", most)
        name = class_name(lo, hi)
        folder = os.path.join(gpu.work, "sizes", name)
        few = {"task": "energy", "num_dft_iter": most}
        # cells which differ by less than 0.5%: no crystal is there twice; copy 0 is the crystal of sirius.scf
        todo = [clean_job(d, id="%s-%i" % (d["id"], i), scale=1 + 0.01 * ((0.618034 * i + 0.5) % 1 - 0.5), **few)
                for i in range(copies) for d in here]
        lapack = set()
        for way, share in zip(WAYS, shares):
            if way not in ways:
                continue
            gpu.stopped, t0 = "", time.time()
            # what a run needs more or less than its share is divided between the others
            limit = (end - t0) * share / parts - 3
            parts -= share
            if way[0] != "scf":
                program = "sirius.stream" + "".join(", " + x[2:] for x in way[1])
                info = stream(gpu, folder + "/" + way[0], todo, limit, way[1])
                r = class_stream(folder + "/" + way[0])
                if r and r["per"]:
                    mark_window(gpu, "%s atoms, %s" % (name, program), *[info["start"] + x for x in r["window"]])
                more = "%s SCF its./GPU-s" % text(1 / r["per"] if r and r["per"] else None)
            else:
                n = way[1] or procs
                if n == 1 and not way[1]:
                    continue
                program = "%i x sirius.scf" % n
                again = [clean_job(d, **few) for _ in range(50) for d in here]
                res = run_scf(gpu, again, n, limit, folder + "/scf_%i" % n,
                              # small eigen-value problems can be faster on the host
                              len(here), n == 1 and hi < 24, lapack)
                fine = [r for r in res if len(r["times"]) > 1 and not r.get("trial")]
                if n == 1:
                    lapack = {r["id"] for r in fine if r["lapack"]}
                    for r in fine:
                        mark_window(gpu, "%s atoms, %s" % (name, program), r["times"][0], r["end"])
                elif fine:
                    mark_window(gpu, "%s atoms, %s" % (name, program), min(r["times"][0] for r in fine),
                                max(r["end"] for r in fine))
                more = "%i of %i crystals with a time" % (len({r["id"] for r in fine}), len(here))
            print("%s atoms, %s: %s, %.0f s%s" % (name, program, more, time.time() - t0,
                                                 gpu.stopped and ", STOPPED: " + gpu.stopped), flush=True)
            if gpu.stopped == "stopped":
                break
    if gpu.stopped != "stopped" and small:
        run_check(gpu, sorted(small, key=effort), 0.2 * seconds + end - time.time(), 0 in good)
    return len(good) == 3 or number("GH200_CELLS_PROCESSES", 2) == 1


def run_check(gpu, jobs, seconds, several=True):
    """the crystals which converge in sirius.scf in this time also in sirius.stream: are the results the same?"""
    end = time.time() + seconds
    folder = os.path.join(gpu.work, "check")
    few = {"task": "energy", "num_dft_iter": CONVERGED}
    gpu.stopped = ""
    res = run_scf(gpu, [clean_job(d, **few) for d in jobs], number("GH200_CELLS_PROCESSES", 8) if several else 1, 0.55 * seconds, folder + "/scf",
                  len(jobs))
    good = {r["id"] for r in res if r.get("converged")}
    # some more iterations: it is only a problem if it does not converge at all
    few["num_dft_iter"] = 3 * CONVERGED // 2
    todo = [clean_job(d, **few) for d in jobs if d["id"] in good]
    gpu.stopped = ""
    if todo:
        stream(gpu, folder + "/stream", todo, max(10, end - time.time() - 5))


def run_cells(gpu, cells, seconds):
    """SCF iterations of the first geometry: each cell alone, several copies at once, with one spin, and in sirius.scf with
    one and several processes. The most important runs of all cells are first"""
    end = time.time() + seconds
    few = {"task": "energy", "num_dft_iter": number("GH200_CELLS_ITERATIONS", 4) + 1}
    copies = number("GH200_CELLS_COPIES", 3)
    first = ["cell60", "cell41b", "cell41a", "cell26", "cell50"]
    names = os.environ.get("GH200_CELLS_SCF", "").split() or \
        [x for x in first if any(d["id"] == x for d in cells)] + sorted(d["id"] for d in cells if d["id"] not in first)
    for kinds in (("alone", "scf_1"), ("copies", "scf_%i" % copies), ("one_spin",)):
        for d in in_order(cells, names):
            for kind in kinds:
                folder = os.path.join(gpu.work, "cells", d["id"], kind)
                left = end - time.time()
                if left < 20 or gpu.stopped == "stopped" or (kind == "one_spin" and not d["parameters"]["num_mag_dims"]):
                    continue
                gpu.stopped = ""
                # a slow cell must not take the time of all others
                left = min(left, max(90, 0.4 * left))
                same = [clean_job(d, id="%s-%i" % (d["id"], i), scale=1 + 0.001 * i, **few) for i in range(copies)]
                if kind == "copies":
                    stream(gpu, folder, same, left)
                elif kind == "alone":
                    stream(gpu, folder, [clean_job(d, **few)], left)
                elif kind == "one_spin":
                    stream(gpu, folder, [clean_job(d, num_mag_dims=0, **few)], left)
                else:
                    num = int(kind[4:])
                    run_scf(gpu, same[:num], num, left, folder, num)


class Copies:
    """N processes of sirius.scf share one GPU, each takes the next crystal and leaves it after some SCF iterations"""

    def __init__(self, gpu, jobs, num, seconds, mps, folder, first, trial=False, lapack=()):
        """first: a calculation can go on to its end if there is time for the first so many jobs; trial: some iterations also
        with LAPACK, which is then used if it is faster, for the next crystal only if it was faster for the one before, because
        the small ones come first; lapack: crystals which are calculated with it"""
        self.gpu, self.jobs, self.num, self.mps, self.folder = gpu, list(jobs), num, mps, folder
        self.first, self.trial, self.lapack = first, trial, set(lapack)
        self.end, self.seconds = time.time() + seconds, seconds
        self.lock = threading.Lock()
        self.results = []
        self.failures = 0

    def turn(self):
        """seconds for the next crystal: the time is divided between those which had no turn"""
        left = self.end - time.time()
        with self.lock:
            self.first -= 1
            return left if self.first + 1 < self.num else left * self.num / (self.first + 1)

    def one(self, i, job, lapack, whole, longest):
        gpu, n = self.gpu, len(self.gpu.cores)
        folder = os.path.join(self.folder, "%i" % i)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        d = {k: v for k, v in clean_job(job).items() if k not in ("id", "task")}
        d["control"] = dict(d["control"], processing_unit="gpu")
        if lapack:
            d["control"].update({"std_evp_solver_name": "lapack", "gen_evp_solver_name": "lapack"})
        json.dump(d, open(os.path.join(folder, "sirius.json"), "w"))
        a = i * n // self.num
        cores = gpu.cores[a:max(a + 1, (i + 1) * n // self.num)]
        env = {"OMP_NUM_THREADS": str(len(cores))}
        env.update(self.mps.env if self.mps else {"CUDA_MPS_PIPE_DIRECTORY": folder + "/no_mps"})
        r = {"id": job["id"], "lapack": lapack, "start": time.time(), "times": [], "rss": 0, "status": "stopped"}
        p = gpu.start([os.environ["SIRIUS_SCF"], "--output=output.json"], folder, cores, env, "log")
        if p is None:
            return r
        log = open(os.path.join(folder, "log"), errors="replace")
        text, looked = "", 0
        while True:
            over = p.poll() is not None
            new = log.read()
            now = time.time()
            text += new
            r["times"] += [now] * (len(re.findall(r"iteration : +\d+", text)) - len(r["times"]))
            try:
                with open("/proc/%i/status" % p.pid) as f:
                    m = re.search(r"VmHWM:\s+(\d+)", f.read())
                r["rss"] = max(r["rss"], int(m.group(1)) * 1024e-9 if m else 0)
            except OSError:
                pass
            if now > looked + 0.5:
                # also if the program was started by another one
                r["rss"], looked = max(r["rss"], group_memory({p.pid})), now
            if over:
                if p.returncode:
                    r["status"] = "failed" if not gpu.stopped else gpu.stopped
                    r["reason"] = last_lines(text) or "exit code %i" % p.returncode
                else:
                    r["status"] = "ok"
                    try:
                        with open(os.path.join(folder, "output.json")) as f:
                            g = json.load(f)["ground_state"]
                        r.update({"energy": g["energy"]["total"], "forces": g.get("forces"), "stress": g.get("stress"),
                                  "converged": g["converged"]})
                    except (OSError, ValueError, KeyError):
                        pass
                break
            enough = len(r["times"]) > 2
            if not enough:
                with self.lock:
                    enough = any(x["id"] == r["id"] and len(x["times"]) > 1 for x in self.results)
            # a crystal without a result was calculated for nothing: it can take more than its part of the time
            if now > min(self.end + (0 if enough else 0.3 * self.seconds), r["start"] + longest * (1 if enough else 1.5)) or \
                    not whole and len(r["times"]) > 3:
                break
            time.sleep(0.02)
        r["end"] = time.time()
        m = re.search(r"processing unit *: *(\w+)", text)
        r["unit"] = m.group(1).lower() if m else ""
        gpu.end(p, 0.1)  # nothing of its output is needed
        since = r["times"][0] if r["times"] else r["end"]
        r["use"], r["device"] = gpu.between(since, r["end"])
        r["power"] = gpu.power(since, r["end"])
        return r

    def loop(self, i):
        tried = set()
        while time.time() < self.end and not self.gpu.stopped:
            with self.lock:
                if not self.jobs or self.failures >= max(FAILURES, self.num):
                    return
                job = self.jobs.pop(0)
            try:
                turn = self.turn()
                both = self.trial and job["id"] not in tried
                r = self.one(i, job, job["id"] in self.lapack, True, turn / 1.6 if both else turn)
                out = [r]
                if both:
                    # eigen-value problems on the GPU or on the host cores: what is faster is not known
                    out.append(self.one(i, job, True, False, turn - (r["end"] - r["start"])))
                    a, b = [interval(x) for x in out]
                    lapack = bool(b and (not a or b < a))
                    out[0 if lapack else 1]["trial"] = True
                    tried.add(job["id"])
                    self.trial = lapack
                    if lapack:
                        self.lapack.add(job["id"])
            except Exception as e:  # the other processes go on
                out = [{"id": job["id"], "status": "failed", "reason": repr(e), "times": [], "start": 0, "end": 0}]
            with self.lock:
                self.results += out
                for r in out:
                    self.failures = self.failures + 1 if r["status"] == "failed" else 0

    def run(self):
        threads = [threading.Thread(target=self.loop, args=(i,), daemon=True) for i in range(self.num)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


def run_scf(gpu, jobs, num, seconds, folder, *settings):
    """num processes of sirius.scf; settings: see Copies"""
    os.makedirs(folder)
    info = {"num": num, "cores": len(gpu.cores), "error": "", "results": []}
    mps = Mps(gpu.name) if num > 1 else None
    gpu.host_peak = 0
    if mps and mps.error:
        info["error"] = "MPS can't be started: " + mps.error
    else:
        name = "larger cells: " + os.path.relpath(folder, gpu.work).replace("/", " ")
        if "sizes" not in name:
            mark("start", gpu, name)
        c = Copies(gpu, jobs, num, seconds, mps, folder, *settings)
        info["start"] = time.time()
        c.run()
        info["end"] = time.time()
        if "sizes" not in name:
            mark("end", gpu, name)
        info["results"], info["given_up"] = c.results, c.failures >= max(FAILURES, num)
        info["use"], info["device_peak"] = gpu.between(info["start"], info["end"])
    if mps:
        mps.close()
    info.update({"host_peak": gpu.host_peak, "stopped": gpu.stopped})
    json.dump(info, open(os.path.join(folder, "info"), "w"))
    return info["results"]


def names_of_runs():
    return os.environ.get("GH200_CELLS_RUNS", "").split() or PARTS[os.environ.get("GH200_PART", "")].split()


def cells_folder():
    """GH200_CELLS_DIR, otherwise gh200_cells in the scratch folder of the user; its path is never printed"""
    if os.environ.get("GH200_CELLS_DIR"):
        found = [os.environ["GH200_CELLS_DIR"]]
    else:
        found = [os.path.join(os.environ["SCRATCH"], "gh200_cells")] if os.environ.get("SCRATCH") else []
        # SCRATCH is not always set in a job of the CI, but its folder is there
        head, runner, _ = os.getcwd().partition("/gitlab-runner/")
        found += [os.path.join(head, "gh200_cells")] if runner else []
    return next((x for x in found if os.path.isdir(x)), None)


def prepare(work):
    names = names_of_runs()
    here = os.path.dirname(os.path.abspath(__file__))
    crystals, cells = "sizes" in names, "cells" in names
    folder = cells_folder() if cells else None
    if cells and not folder:
        print("no folder with cells (GH200_CELLS_DIR or gh200_cells in SCRATCH): the run with them is SKIPPED")
    given = os.environ.get("GH200_SPECIES")
    shutil.copytree(given, work + "/in") if given else os.makedirs(work + "/in")
    code = 0
    if not given and (crystals or folder):
        code = subprocess.call([sys.executable, here + "/make_species.py", work + "/in"] +
                               ([here + "/crystals.jsonl"] if crystals else []))
        if code:
            print("PROBLEM: no pseudopotentials for crystals.jsonl" if crystals else "PROBLEM: no converter")
    if folder:
        os.makedirs(work + "/cells/in")
        with open(work + "/cells/in/errors", "w") as f:  # could show private inputs
            if subprocess.call([sys.executable, here + "/pw_input.py", folder, work + "/cells/in", work + "/in/converter"],
                               stderr=f):
                print("PROBLEM: no cell could be read")
                code = 1
    return code


def run(work):
    names = names_of_runs()
    jobs = read(os.path.join(work, "in", "crystals.jsonl"))
    cells = read(os.path.join(work, "cells", "in", "cells.jsonl"))
    # random, but always the same order: what is not reached in the time is not a choice
    random.Random(1).shuffle(jobs)
    names = [x for x in names if (cells if x == "cells" else jobs)]
    if not names:
        print("nothing to do")
        return 0
    seconds = number("GH200_CELLS_SECONDS", 900)
    if os.environ.get("GH200_MINUTES"):
        # without the time to stop everything and for the tables
        left = 60 * number("GH200_MINUTES", 15.0) - number("GH200_CELLS_USED", 0) - 45 - 15 * len(names)
        seconds = min(number("GH200_CELLS_SECONDS", 3600), int(left / len(names)))
        if seconds < 60:
            sys.exit("PROBLEM: not enough time, increase GH200_MINUTES")
    gpu = Gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], sorted(os.sched_getaffinity(0)), work,
              number("GH200_CELLS_HOST_LIMIT", 105.0))
    code = 0

    def leave(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    try:
        for name in names:
            t0 = time.time()
            gpu.stopped = ""
            try:
                if name == "sizes":
                    code = code or int(not run_sizes(gpu, jobs, seconds))
                else:
                    run_cells(gpu, cells, seconds)
            except Exception as e:  # the other runs go on; the text of the error could show a private input
                print("PROBLEM: %s: %s in line %i" % (name, type(e).__name__, sys.exc_info()[2].tb_lineno))
                code = 1
            print("%s: %.0f s of %i s%s" % (name, time.time() - t0, seconds, gpu.stopped and ", STOPPED: " + gpu.stopped),
                  flush=True)
    finally:
        gpu.close()
    return code


# ------------------------------------------------------------------------------------------------------------- tables
def interval(r):
    """seconds per SCF iteration without the first one, which contains the start of the program"""
    t = r["times"]
    return (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else None


def text(x, f="%.2f"):
    return "-" if x is None else f % x


def kind(name):
    return name.rsplit("-", 1)[0]


NUMBER = r"([\d.]+)"
PROGRESS = re.compile("progress: %s s, %s crystals on the device, %s wait for it, %s finished, %s SCF iterations, device thread "
                      "busy %s s, waits for the device %s s, host threads busy %s s, device memory %s GB, largest %s GB, "
                      "host memory %s GB, largest %s GB" % ((NUMBER,) * 12))


def progress(log):
    return [[float(x) for x in m.groups()] for m in PROGRESS.finditer(log)]


def united(log):
    """a crystal needs more than its part of the device memory: then sirius.stream goes on with one stack"""
    m = re.search(r"^one stack after ([\d.]+) s", log, re.M)
    return ", one stack after %s s" % m.group(1) if m else ""


def mixture(steps, times):
    """average of the times for each iteration with the mixture of sirius.stream: a crystal counts as often as it has made an
    SCF iteration of it. Crystals without a time are scaled with their work. Also: crystals with a time and their share"""
    common = [k for k in steps if k in times]
    if not common:
        return None, 0, 0
    speed = sum(times[k] for k in common) / sum(steps[k][1] for k in common)
    total = sum(n for n, w in steps.values())
    return (sum(n * times.get(k, speed * w) for k, (n, w) in steps.items()) / total, len(common),
            100 * sum(steps[k][0] for k in common) / total)


def average(x):
    x = list(x)
    return sum(x) / len(x) if x else None


def class_stream(folder):
    """sirius.stream for a class: seconds per iteration, finished crystals per hour, ... from the second half of the run"""
    if not os.path.exists(folder + "/info"):
        return None
    info = json.load(open(folder + "/info"))
    done, left = read(folder + "/out.jsonl"), read(folder + "/out.jsonl.unfinished")
    log = open(folder + "/log", errors="replace").read()
    rows = [r for r in progress(log) if r[0] <= info["seconds"]]
    # without the end, if all crystals are finished before
    num = len(read(folder + "/in.jsonl"))
    rows = [r for r in rows if r[3] + r[1] < num] or rows
    r = {"steps": {}, "size": {}, "per": None, "use": info["use"], "power": info.get("power"), "num": num,
         "failed": [x for x in done if x["status"] == "failed"], "stopped": info["stopped"], "done": len(done), "united": united(log),
         "its": [x["num_scf_steps"] for x in done if x["status"] in ("ok", "not_converged")],
         "first": {kind(x["id"]): x for x in done if x["id"].endswith("-0")}}
    for x in done + left:
        if "size" in x:
            s, k = x["size"], kind(x["id"])
            w = s["bands"] * s["kpoints"] * s["spins"] * s["plane_waves"] * (s["bands"] + 150)
            r["steps"][k] = (r["steps"].get(k, (0, 0))[0] + x.get("num_scf_steps", 0), w)
            r["size"][k] = s
    r["steps"] = {k: v for k, v in r["steps"].items() if v[0]}
    if len(rows) > 1 and rows[-1][4]:
        # the end is that of the last iteration, not of the program
        b = next(x for x in rows if x[4] == rows[-1][4])
        a = next(x for x in rows if x[0] >= b[0] / 2)
        if b[4] <= a[4]:
            # slow: everything after the first iterations
            a = next(x for x in rows if x[4])
        if b[4] > a[4]:
            dt = b[0] - a[0]
            r.update({"per": dt / (b[4] - a[4]), "busy": 100 * (b[5] - a[5]) / dt, "window": (a[0], b[0])})
        r.update({"once": max(x[1] for x in rows), "device": rows[-1][9], "host": rows[-1][11]})
    return r


def class_scf(folder):
    """N processes of sirius.scf for a class: GPU-seconds of each crystal for an iteration and for a whole calculation"""
    if not os.path.exists(folder + "/info"):
        return None
    info = json.load(open(folder + "/info"))
    good = [x for x in info["results"] if x.get("unit") == "gpu" and not x.get("trial") and len(x["times"]) > 1]
    r = {"num": info["num"], "error": info["error"], "stopped": info["stopped"], "times": {}, "calc": {}, "last": {},
         "failed": [x for x in info["results"] if x["status"] == "failed"],
         "measured": len(good), "cpu": any(x.get("unit") == "cpu" and x["times"] for x in info["results"])}
    r["given_up"] = info.get("given_up")
    r["host"] = {x["id"] for x in good if x["lapack"]}
    # why a crystal has no time: the calculation which came furthest
    r["missing"] = {}
    for x in sorted((x for x in info["results"] if x["id"] not in {y["id"] for y in good}), key=lambda x: len(x["times"])):
        r["missing"][x["id"]] = \
            "failed" if x["status"] == "failed" else "not on the GPU" if x.get("unit") == "cpu" and x["times"] else \
            "stopped after %.0f s with %i SCF iterations%s" % (
                x.get("end", x["start"]) - x["start"], len(x["times"]),
                "" if x["times"] or x.get("unit") else ", the start was not finished" if x.get("end") else ", never started")
    for k in set(x["id"] for x in good):
        here = [x for x in good if x["id"] == k]
        r["times"][k] = average(interval(x) for x in here) / info["num"]
        ready = [x for x in here if x["status"] == "ok"]
        if ready:
            r["calc"][k] = average(x["end"] - x["start"] for x in ready) / info["num"]
            r["last"][k] = ready[0]
    r["start"] = average(x["times"][0] - x["start"] for x in good)
    for x in ("use", "power"):
        y = [(z["end"] - z["times"][0], z[x]) for z in good if z.get(x) is not None]
        r[x] = sum(a * b for a, b in y) / sum(a for a, _ in y) if y else None
    return r


def largest(a, b):
    """largest difference of two lists of lists"""
    return max([abs(x - y) for u, v in zip(a, b) for x, y in zip(u, v)] or [0]) if a and b else None


def differences(engine, scf):
    """of energy, forces and stress"""
    return (abs(engine["energy"] - scf["energy"]), largest(engine.get("forces"), scf.get("forces")),
            largest(engine.get("stress"), scf.get("stress")))


def check_table(work):
    """crystals which converge in both programs"""
    folder, code, same = work + "/check", 0, 0
    if not os.path.exists(folder + "/scf/info"):
        return 0
    info = json.load(open(folder + "/scf/info"))
    engine = {x["id"]: x for x in read(folder + "/stream/out.jsonl")}
    print("\nResults of crystals which converge in sirius.scf, largest differences to sirius.stream in Ha and bohr")
    print("%-14s %-15s %8s %8s %8s" % ("crystal", "SCF stream, scf", "energy", "forces", "stress"))
    for x in info["results"]:
        k, y = x["id"], engine.get(x["id"])
        d, status = (None,) * 3, ""
        if x["status"] == "failed":
            status = "PROBLEM: sirius.scf has failed: " + x.get("reason", "")
        elif x["status"] != "ok" or not x.get("converged"):
            status = "no convergence of sirius.scf" + ("" if x["status"] == "ok" else " in the time")
        elif y is None:
            status = "sirius.stream is not finished in the time"
        elif y["status"] == "failed":
            status = "PROBLEM: sirius.stream has failed: " + y.get("reason", "")
        elif y["status"] != "ok":
            status = "PROBLEM: no convergence of sirius.stream"
        else:
            d = differences(y, x)
            if any(a is not None and not a <= b for a, b in zip(d, LIMITS)):
                status = "PROBLEM: other results"
            else:
                same += 1
        code = code or status.startswith("PROBLEM")
        print("%-14s %7s %7i %8s %8s %8s  %s" % (k, y.get("num_scf_steps", "-") if y else "-", len(x["times"]),
                                                *[text(a, "%.0e") for a in d], status))
    print("%i crystals have the same results, limits: %.0e, %.0e, %.0e" % ((same,) + LIMITS))
    return code


def sizes_table(work):
    base, code, lines, note, measured = os.path.join(work, "sizes"), 0, [], [], 0
    print("\nThe same crystals and settings in both programs, first geometry, two spins; k: k-points x spins; most: largest number of")
    print("SCF iterations; GPU-s: for one SCF iteration of sirius.scf, one and several processes at once, * eigen-solver on the host")
    print("%-14s %5s %4s %5s %6s %4s | %-15s | %-17s | %s" %
          ("crystal", "atoms", "k", "bands", "waves", "most", "SCF stream, scf", "GPU-s", "difference of the energy after the last iteration, Ha"))
    for lo, hi, _, _, _, most, _ in CLASSES:
        folder, name = os.path.join(base, class_name(lo, hi)), class_name(lo, hi)
        if not os.path.isdir(folder):
            continue
        s, s1 = class_stream(folder + "/stream"), class_stream(folder + "/stream_1")
        runs = sorted((x for x in os.listdir(folder) if x.startswith("scf_")), key=lambda x: int(x[4:]))
        scf = [x for x in (class_scf(os.path.join(folder, y)) for y in runs) if x]
        if not s:
            note.append("PROBLEM: %s atoms: sirius.stream was not started" % name)
            code = 1
            continue
        for k, x in sorted(s["size"].items(), key=lambda y: y[1]["atoms"]):
            a, b = s["first"].get(k), next((y["last"][k] for y in scf if k in y["last"]), None)
            both = a and b and a["status"] != "failed" and a["num_scf_steps"] == len(b["times"])
            print("%-14s %5i %4i %5i %6i %4i | %7s %7s | %8s %8s | %s" %
                  (k, x["atoms"], x["kpoints"] * x["spins"], x["bands"], x["plane_waves"], number("GH200_CELLS_LIMIT", most),
                   a.get("num_scf_steps", 0) if a else "-", len(b["times"]) if b else "-",
                   *["%s%s" % (text(y["times"].get(k), "%.3f"), "*" if k in y["host"] else " ") for y in (scf + [
                       {"times": {}, "host": ()}] * 2)[:2]], text(differences(a, b)[0], "%.0e") if both else ""))
        one = "sirius.stream, stacks=1"
        for x, program in [(s, "sirius.stream")] + ([(s1, one)] if s1 else []) + [(y, "%i x sirius.scf" % y["num"]) for y in scf]:
            problems = ["stopped: " + x["stopped"]] if x["stopped"] else []
            if x.get("error"):
                problems.append("MPS can't be started: " + x["error"])
            if x.get("cpu"):
                problems.append("NOT ON THE GPU")
            if x["failed"]:
                problems.append("%i calculations failed%s, the first: %s" % (
                    len(x["failed"]), ", no more were started" if x.get("given_up") else "", x["failed"][0].get("reason", "")))
            if "steps" in x and not x["per"] and not problems:
                problems.append("no rate, less than two SCF iterations in the time")
            missing = [k for k in s["size"] if k not in x["times"]] if "times" in x else []
            if missing:
                note.append("%s atoms, %s: no time for %s" % (name, program, "; ".join(
                    "%s: %s" % (k, x["missing"].get(k, "never started")) for k in missing)))
            note += ["PROBLEM: %s atoms, %s: %s" % (name, program, y) for y in problems]
            code = code or bool(problems)
        if s["done"] == s["num"]:
            note.append("%s atoms: sirius.stream has finished its list before the end of the time" % name)
        # iterations of a finished run, or the largest number if there was no time to finish one
        its, here = average(s["its"]) or number("GH200_CELLS_LIMIT", most), []
        for x, program in ((s, "sirius.stream"), (s1, one)):
            if x:
                x["hour"] = 3600 / x["per"] / its if x["per"] else None
                here.append([name, program, x["per"], x["hour"], x["use"], x["power"],
                             "%i at once, device thread busy %.0f%%, device %.1f GB, host %.1f GB" %
                             (x["once"], x.get("busy", 0), x["device"], x["host"]) + x["united"] if "once" in x else ""])
        streams = len(here)
        if s1 and s1["per"] and s["per"]:
            here[0][6] += ", %.2f times as fast as with one stack" % (s1["per"] / s["per"])
        for y in scf:
            x, common, _ = mixture(s["steps"], y["times"])
            hour = 3600 / average(y["calc"].values()) if y["calc"] and len(y["calc"]) == len(s["steps"]) else None
            here.append([name, "%i x sirius.scf" % y["num"], x, hour, y["use"], y["power"],
                         "%i of %i crystals, start %s s" % (common, len(s["steps"]), text(y["start"], "%.1f"))])
        speed = [x[2] for x in here[streams:] if x[2]]
        for x in here[streams:]:
            if x[2] and x[2] == min(speed):
                x[1] += " <"
        measured += bool(speed and s["per"])
        for i, x in enumerate(here):
            gain = x[2] / s["per"] if x[2] and s["per"] and i >= streams else None
            hours = s["hour"] / x[3] if x[3] and s["hour"] and i >= streams else None
            lines.append(x + [gain, hours])
    print("\nSUMMARY by the number of atoms, one GPU, for the same mixture of crystals")
    print("%-5s %-23s %9s %8s %8s %8s %6s %6s %7s %7s" % ("atoms", "", "SCF its./", "GPU-s/", "SCF runs", "J/", "use", "power",
                                                          "gain", "gain"))
    print("%-5s %-23s %9s %8s %8s %8s %6s %6s %7s %7s" % ("", "", "GPU-s", "SCF it.", "/ hour", "SCF it.", "%", "W", "its.", "runs"))
    for a, program, per, hour, use, power, more, gain, hours in lines:
        print("%-5s %-23s %9s %8s %8s %8s %6s %6s %7s %7s  %s" %
              (a, program, text(1 / per if per else None), text(per, "%.3f"), text(hour, "%.0f"),
               text(per * power if per and power else None, "%.0f"), text(use, "%.0f"), text(power, "%.0f"), text(gain), text(hours),
               more))
    print("  <: the faster way to use sirius.scf; gain: sirius.stream (default settings) against it; SCF runs: up to convergence or the largest\n"
          "  number of iterations, for sirius.scf with start, forces and stress, -: not all crystals have finished one\n"
          "  use: a kernel is on the GPU, it can be a small one (nvidia-smi); SM active, FP64 active and use of the memory are in the\n"
          "  table of the GPU Saturation Scorer under the same names; J: energy of the GPU\n"
          "  crystals without a time of sirius.scf are scaled with bands x k x plane waves x (bands + 150)")
    for x in note:
        print(x)
    if not measured:
        print("PROBLEM: NOTHING WAS MEASURED in both programs")
        code = 1
    return code


def reason(r):
    """status of a cell with a private input: only general words"""
    if r["status"] != "failed":
        return "SCF not converged" if r["status"] == "not_converged" else r["status"]
    s = r.get("reason", "").lower()
    for word, answer in (("stopped", "not finished in the time"), ("memory", "FAILED: memory"), ("cuda", "FAILED: error of CUDA"),
                         ("cusolver", "FAILED: eigen-solver"), ("diverge", "FAILED: SCF diverged"),
                         ("finite", "FAILED: not a finite number"), ("signal", "FAILED: killed by a signal")):
        if word in s:
            return answer
    return "FAILED"


def cell_run(folder):
    """result of sirius.stream for copies of one cell: status, seconds per iteration, iterations, crystals at once, rows"""
    if not os.path.exists(folder + "/info"):
        return None
    info = json.load(open(folder + "/info"))
    log = open(folder + "/log", errors="replace").read()
    rows = progress(log)
    res = read(folder + "/out.jsonl") + read(folder + "/out.jsonl.unfinished")
    num = len(read(folder + "/in.jsonl"))
    once = max([r[1] for r in rows] or [0])
    # all copies are past their first iteration and none is finished
    a = [r for r in rows if r[1] == once and r[4] >= num and not r[3]]
    a = [r for i, r in enumerate(a) if not i or r[4] > a[i - 1][4]]
    per = (a[-1][0] - a[0][0]) / (a[-1][4] - a[0][4]) if len(a) > 1 else None
    status = "STOPPED: " + info["stopped"] if info["stopped"] else reason(res[0]) if res else \
        "FAILED: exit code %s, no results" % info.get("code")
    return {"per": per, "n": max([r[4] for r in rows] or [0]), "once": once, "status": status, "res": res, "info": info, "united": united(log),
            "seconds": max([r[0] for r in rows] or [0]),
            "device": max([r[9] for r in rows] or [0]), "host": max([r[11] for r in rows] or [0]),
            "busy": 100 * (a[-1][6] - a[0][6]) / (a[-1][0] - a[0][0]) if per else None}


def cells_table(work):
    base = os.path.join(work, "cells")
    names = sorted(x for x in os.listdir(base) if x.startswith("cell") and os.path.isdir(os.path.join(base, x)))
    code = 0
    rows = [(x, kind, cell_run(os.path.join(base, x, kind))) for x in names for kind in ("alone", "copies", "one_spin")]
    if any(r for _, _, r in rows):
        print("\nSCF iterations of the first geometry. s/iteration: GPU-seconds for one iteration of one crystal without start.\n"
              "The cells are a check at some sizes, no average of them has a meaning")
        print("%-9s %-26s %9s %11s %8s %8s %8s %9s  %s" %
              ("", "", "SCF its.", "s/iteration", "GPU, %", "set-up", "dev. GB", "host GB", "status"))
    for x in names:
        energy = None
        for _, kind, r in [y for y in rows if y[0] == x and y[2]]:
            t = r["res"][0].get("timings", {}) if r["res"] else {}
            title = {"alone": "sirius.stream", "one_spin": "sirius.stream, one spin",
                     "copies": "sirius.stream, %i at once" % r["once"]}[kind]
            # these runs end after a few iterations
            status = "" if r["status"] in ("SCF not converged", "ok") else r["status"]
            code = code or status.startswith(("FAILED", "STOPPED"))
            print("%-9s %-26s %9i %11s %8s %8.1f %8.1f %9.1f  %s" %
                  (x, title, r["n"], text(r["per"]), text(r["busy"], "%.0f"), t.get("setup", 0), r["device"], r["host"],
                   (status + r["united"]).lstrip(", ")))
            if kind == "alone" and r["res"]:
                energy = r["res"][0].get("energy")
        for name in sorted((y for y in os.listdir(os.path.join(base, x)) if y.startswith("scf_")), key=lambda y: int(y[4:])):
            r = class_scf(os.path.join(base, x, name))
            if not r:
                continue
            status = "FAILED" if r["failed"] else "MPS can't be started" if r["error"] else "NOT ON THE GPU" if r["cpu"] else \
                "STOPPED: " + r["stopped"] if r["stopped"] else "less than two iterations in the time" if not r["measured"] else ""
            code = code or bool(status) and not status.startswith("less")
            e = next((y.get("energy") for y in r["last"].values()), None)
            if name == "scf_1" and None not in (e, energy):
                status += "energy after the same number of iterations: difference to sirius.stream %.1e Ha" % abs(energy - e)
            info = json.load(open(os.path.join(base, x, name, "info")))
            if r["missing"] and not r["failed"] and not status:
                status = next(iter(r["missing"].values()))
            print("%-9s %-26s %9i %11s %8s %8s %8s %9.1f  %s" %
                  (x, "%i x sirius.scf" % r["num"], sum(len(y["times"]) for y in info["results"]), text(average(r["times"].values())),
                   text(r["use"], "%.0f"), text(r["start"], "%.1f"), text(info.get("device_peak"), "%.1f"), info["host_peak"], status))
    return code


def tables(work):
    code = 0
    if os.path.isdir(work + "/sizes"):
        code = sizes_table(work)
        code = check_table(work) or code
    if os.path.isdir(work + "/cells"):
        code = cells_table(work) or code
    return int(code)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "run", "tables"):
        sys.exit(__doc__)
    try:
        sys.exit({"prepare": prepare, "run": run, "tables": tables}[sys.argv[1]](os.path.abspath(sys.argv[2])))
    except Exception as err:  # not the text, it could show a private input
        trace = sys.exc_info()[2]
        while trace.tb_next:
            trace = trace.tb_next
        sys.exit("PROBLEM: %s in line %i of larger_cells.py" % (type(err).__name__, trace.tb_lineno))
