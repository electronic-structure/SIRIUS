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

# all runs with their share of the time, in this order; "scf_N": N processes share a GPU
RUNS = {"sizes": 6, "cells": 6, "relax": 3, "kernels": 0, "stream": 1, "stream_1": 1, "scf_1": 1, "scf_4": 1}
PARTS = {"": "sizes cells relax kernels stream stream_1 scf_1 scf_4", "1": "sizes", "2": "cells", "3": "relax",
         "4": "kernels stream stream_1 scf_1 scf_4"}
# classes of the run "sizes": smallest and largest number of atoms, crystals, processes of sirius.scf at once, copies of each
# crystal for sirius.stream, share of the time
CLASSES = ((2, 8, 4, 8, 400, 2), (9, 16, 4, 8, 200, 3), (17, 23, 4, 4, 80, 4), (24, 60, 3, 3, 12, 4))
# relaxations which would need too much time: number of steps
FEW_STEPS = {"cell26": 6, "cell50": 3}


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
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=self.name, OPENBLAS_NUM_THREADS=env.get("OMP_NUM_THREADS", "1"), **env)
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
        self.env = {"CUDA_MPS_PIPE_DIRECTORY": self.dir, "CUDA_MPS_LOG_DIRECTORY": self.dir}
        self.error = ""
        try:
            p = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, **self.env),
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
def run_kernels(gpu, seconds):
    """matrices of the size of these crystals; above n = 512 the engine calls the eigen-solver for one matrix at a time"""
    folder = os.path.join(gpu.work, "kernels")
    os.makedirs(folder)
    for method in ("batched", "single"):
        p = gpu.start([os.environ["STACKED_TEST"], "--bench", "--backend=cuda", "--crystals=2", "--kpoints=8",
                       "--bands=270", "--repeat=2"], folder, gpu.cores, {"SIRIUS_STACKED_EIG": method}, method + ".log")
        if p:
            try:
                p.wait(seconds)
            except subprocess.TimeoutExpired:
                pass
            gpu.end(p, 1)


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
    mark("start", gpu, name)
    info["start"] = time.time()
    p = gpu.start([os.environ["SIRIUS_STREAM"], "--input=in.jsonl", "--output=out.jsonl", "--backend=cuda", "--progress=0.2",
                   "--threads=%i" % len(gpu.cores), "--host_memory=%i" % number("GH200_CELLS_HOST_MEMORY", 90),
                   "--quiet", "--overwrite"] + list(options) + shlex.split(os.environ.get("GH200_CELLS_STREAM_OPTIONS", "")),
                  folder, gpu.cores, {"OMP_NUM_THREADS": "1", "CUDA_MPS_PIPE_DIRECTORY": folder + "/no_mps"}, "log")
    if p:
        try:
            p.wait(max(1, seconds))
        except subprocess.TimeoutExpired:
            pass
        info["end"] = time.time()
        gpu.end(p, 60)
        info["code"] = p.returncode
    mark("end", gpu, name)
    info["use"], info["device_peak"] = gpu.between(info["start"] + seconds / 2, info.get("end", 0))
    info["power"] = gpu.power(info["start"] + seconds / 2, info.get("end", 0))
    info.update({"host_peak": gpu.host_peak, "stopped": gpu.stopped})
    json.dump(info, open(os.path.join(folder, "info"), "w"))
    return info


def run_stream(gpu, jobs, seconds, one_spin=False):
    """as many crystals as fit; the list is repeated with cells which differ by a little"""
    todo = []
    for i in range(8):
        order = [d for d in jobs if not (one_spin and d["magnetic"])]
        if i:
            random.Random(i).shuffle(order)
        spin = {"num_mag_dims": 0} if one_spin else {}
        todo += [clean_job(d, id="%s-%i" % (d["id"], i), scale=1 + 0.001 * i, **spin) for d in order]
    stream(gpu, os.path.join(gpu.work, "stream_1" if one_spin else "stream"), todo, seconds)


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


def run_sizes(gpu, jobs, seconds):
    """for each class of the number of atoms: the same crystals in sirius.stream, one sirius.scf and several of them"""
    end, parts = time.time() + seconds, 3 * sum(c[5] for c in CLASSES)
    for lo, hi, num, procs, copies, part in CLASSES:
        if gpu.stopped == "stopped":
            break
        # jobs has a random order, which is always the same
        here = sorted([d for d in jobs if lo <= atoms_of(d) <= hi][:num], key=effort)
        if not here:
            continue
        procs = number("GH200_CELLS_PROCESSES", procs)
        folder = os.path.join(gpu.work, "sizes", class_name(lo, hi))
        # both programs calculate only the first geometry, and cells which differ by less than 0.5%: no crystal is there twice
        todo = [clean_job(d, id="%s-%i" % (d["id"], i), task="energy", scale=1 + 0.01 * ((0.618034 * i + 0.5) % 1 - 0.5))
                for i in range(copies) for d in here]
        gpu.stopped = ""
        # what a run needs more or less than its share is divided between the others
        stream(gpu, folder + "/stream", todo, (end - time.time() - 5) * part / parts)
        lapack = set()
        for i, n in enumerate((1, procs)):
            gpu.stopped = ""
            again = [clean_job(d, task="energy") for _ in range(50) for d in here]
            res = run_scf(gpu, again, n, (end - time.time() - 5) * part / (parts - part * (i + 1)), folder + "/scf_%i" % n,
                          # small eigen-value problems can be faster on the host
                          len(here), n == 1 and hi < 24, lapack)
            if n == 1:
                lapack = {r["id"] for r in res if r["lapack"] and not r.get("trial")}
        parts -= 3 * part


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


def run_relax(gpu, cells, seconds):
    """whole relaxations, one after another"""
    end = time.time() + seconds
    for d in in_order(cells, os.environ.get("GH200_CELLS_RELAX", "cell41b cell60 cell41a cell26").split()):
        left = end - time.time()
        if left < 20 or gpu.stopped == "stopped":
            break
        gpu.stopped = ""
        steps = {"num_steps": FEW_STEPS[d["id"]]} if d["id"] in FEW_STEPS else {}
        stream(gpu, os.path.join(gpu.work, "cells", d["id"], "relax"),
               [clean_job(d, density_tol=d.get("density_tol_relax", d["parameters"]["density_tol"]), **steps)], left)


class Copies:
    """N processes of sirius.scf share one GPU, each takes the next crystal and leaves it after some SCF iterations"""

    def __init__(self, gpu, jobs, num, seconds, mps, folder, first=0, trial=False, lapack=()):
        """first: every calculation goes on to its end if there is time for the first so many jobs; trial: each crystal is
        calculated also with LAPACK; lapack: crystals which are calculated only with it. Otherwise each process leaves a
        crystal after some iterations and tries LAPACK for its first one"""
        self.gpu, self.jobs, self.num, self.mps, self.folder = gpu, list(jobs), num, mps, folder
        self.first, self.whole, self.trial, self.lapack = first, first > 0, trial, lapack
        self.end = time.time() + seconds
        # after the first iteration; every process has the same share of the time for a crystal
        self.iterations = number("GH200_CELLS_ITERATIONS", 4)
        self.longest = number("GH200_CELLS_CRYSTAL_SECONDS", 90)
        self.lock = threading.Lock()
        self.results = []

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
                    r["reason"] = " | ".join(text.strip().split("\n")[-6:])[-500:]
                else:
                    r["status"] = "ok"
                    try:
                        with open(os.path.join(folder, "output.json")) as f:
                            r["energy"] = json.load(f)["ground_state"]["energy"]["total"]
                    except (OSError, ValueError, KeyError):
                        pass
                break
            if now > min(self.end, r["start"] + longest) or not whole and len(r["times"]) > self.iterations:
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
        lapack, first = False, not self.whole and os.environ.get("GH200_CELLS_TRY_LAPACK", "1") == "1"
        tried = set()
        while time.time() < self.end and not self.gpu.stopped:
            with self.lock:
                if not self.jobs:
                    return
                job = self.jobs.pop(0)
            try:
                turn = self.turn() if self.whole else self.longest
                both = self.trial and job["id"] not in tried
                if self.whole:
                    lapack = job["id"] in self.lapack
                r = self.one(i, job, lapack, self.whole, turn / 1.6 if both else turn)
                out = [r]
                if first or both:
                    # eigen-value problems on the GPU or on the host cores: what is faster is not known
                    out.append(self.one(i, job, True, False, turn - (r["end"] - r["start"]) if both else turn))
                    a, b = [interval(x) for x in out]
                    lapack = bool(b and (not a or b < a))
                    out[0 if lapack else 1]["trial"] = True
                    tried.add(job["id"])
                    if lapack and self.whole:
                        self.lapack = set(self.lapack) | {job["id"]}
                first = False
            except Exception as e:  # the other processes go on
                out = [{"id": job["id"], "status": "failed", "reason": repr(e), "times": [], "start": 0, "end": 0}]
            with self.lock:
                self.results += out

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
        mark("start", gpu, name)
        c = Copies(gpu, jobs, num, seconds, mps, folder, *settings)
        info["start"] = time.time()
        c.run()
        info["end"] = time.time()
        mark("end", gpu, name)
        info["results"] = c.results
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
    crystals = any(x.startswith(("sizes", "stream", "scf")) for x in names)
    cells = "cells" in names or "relax" in names
    folder = cells_folder() if cells else None
    if cells and not folder:
        print("no folder with cells (GH200_CELLS_DIR or gh200_cells in SCRATCH): the runs with them are SKIPPED")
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
    large = [d for d in jobs if atoms_of(d) >= 24]
    names = [x for x in names if (cells if x in ("cells", "relax") else jobs or x == "kernels")]
    if not os.environ.get("STACKED_TEST"):
        names = [x for x in names if x != "kernels"]
    if not names:
        print("nothing to do")
        return 0
    # seconds for one share
    unit = number("GH200_CELLS_SECONDS", 300)
    if os.environ.get("GH200_MINUTES"):
        left = 60 * number("GH200_MINUTES", 15.0) - number("GH200_CELLS_USED", 0) - 45 - 15 * len(names)
        left -= 60 * ("kernels" in names)
        unit = min(unit, int(left / max(1, sum(RUNS.get(x, 1) for x in names))))
        if unit < 20:
            sys.exit("PROBLEM: not enough time, increase GH200_MINUTES")
    gpu = Gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], sorted(os.sched_getaffinity(0)), work,
              number("GH200_CELLS_HOST_LIMIT", 105.0))
    code = 0

    def leave(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    try:
        for name in names:
            t0, seconds = time.time(), unit * RUNS.get(name, 1)
            gpu.stopped = ""
            try:
                if name == "kernels":
                    run_kernels(gpu, 60)
                elif name == "sizes":
                    run_sizes(gpu, jobs, seconds)
                elif name == "cells":
                    run_cells(gpu, cells, seconds)
                elif name == "relax":
                    run_relax(gpu, cells, seconds)
                elif name in ("stream", "stream_1"):
                    run_stream(gpu, large, seconds, name == "stream_1")
                else:
                    run_scf(gpu, large, int(name[4:]), seconds, os.path.join(work, name))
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


def stream_table(folder):
    """prints the results of sirius.stream; seconds per iteration, crystals with SCF iterations and work"""
    if not os.path.exists(folder + "/info"):
        print("sirius.stream was not started")
        return None, {}
    info = json.load(open(folder + "/info"))
    log = open(folder + "/log", errors="replace").read()
    rows = progress(log)
    done, left = read(folder + "/out.jsonl"), read(folder + "/out.jsonl.unfinished")
    bad = [r for r in done if r["status"] == "failed"]
    if info.get("stopped"):
        print("PROBLEM: sirius.stream was stopped: %s; increase GH200_CELLS_HOST_LIMIT if the host has more" % info["stopped"])
    for r in bad[:10]:
        print("PROBLEM: %s: %s" % (r["id"], r.get("reason", "")))
    rows = [r for r in rows if r[0] <= info["seconds"]]
    if len(rows) < 2 or not rows[-1][4]:
        print("PROBLEM: no SCF iterations of sirius.stream, end of its log:\n" + "\n".join(log.split("\n")[-15:]))
        return None, {}
    # the first half of the time contains the start: all crystals begin at once
    a = next(r for r in rows if r[0] >= min(info["seconds"], rows[-1][0]) / 2)
    b = rows[-1]
    if b[0] <= a[0] or b[4] <= a[4]:
        a = rows[0]
    dt, n = b[0] - a[0], b[4] - a[4]
    per = dt / n if n else None
    print("sirius.stream, second half of the run (%.0f s): %.0f SCF iterations, %s GPU-seconds per SCF iteration" %
          (dt, n, text(per)))
    print("  with the start (%.0f s): %.0f SCF iterations, %.2f GPU-seconds per SCF iteration; %i crystals finished" %
          (b[0], b[4], b[0] / b[4], len(done) - len(bad)))
    print("  device: its thread is busy %.0f%% of the time, waits for the device %.0f%%; nvidia-smi: use %s%%" %
          (100 * (b[5] - a[5]) / dt, 100 * (b[6] - a[6]) / dt, text(info.get("use"), "%.0f")))
    print("  host: %.1f of %i threads busy, %.2f core-seconds per SCF iteration" %
          ((b[7] - a[7]) / dt, info["cores"], (b[7] - a[7]) / n if n else 0))
    print("  crystals at once on the device: %.1f on average, %.0f at most; %.0f wait for it at the end" %
          (sum(r[1] for r in rows) / len(rows), max(r[1] for r in rows), b[2]))
    size = [r["size"] for r in left if "size" in r] + [r["size"] for r in done if "size" in r]
    if size:
        mean = {k: sum(s[k] for s in size) / len(size) for k in ("device_stored_GB", "device_work_GB", "host_GB")}
        print("  memory per crystal, average: device %.2f GB and a share of the work space (%.2f GB if alone), host %.1f GB "
              "in the estimate of the program" % (mean["device_stored_GB"], mean["device_work_GB"], mean["host_GB"]))
        known = sum(r["size"]["host_GB"] for r in left if "size" in r)
        print("  memory, largest: device %.1f GB, host %.1f GB (nvidia-smi %s GB, all processes on the host %.1f GB); estimate "
              "for the %i crystals which were there at the end: host %.1f GB" %
              (b[9], b[11], text(info.get("device_peak"), "%.1f"), info["host_peak"], len(left), known))
    parts = {}
    steps, work = {}, {}
    print("\n%-22s %5s %4s %5s %7s %4s %7s %8s %8s %8s | %s" %
          ("crystal", "atoms", "k", "bands", "waves", "SCF", "H/band", "dev. GB", "work GB", "host GB",
           "host, s per iteration: density mixer potential other; setup, s"))
    for r in sorted(left + done, key=lambda r: r["id"]):
        n = r.get("num_scf_steps", 0)
        steps[kind(r["id"])] = steps.get(kind(r["id"]), 0) + n
        t = r.get("timings", {})
        for k, v in t.items():
            parts[k] = parts.get(k, 0) + v
        if "size" not in r:
            continue
        s = r["size"]
        bands = s["bands"] * s["kpoints"] * s["spins"]
        # operations on the device up to a factor: matrix products and Fourier transforms cost the same at about 150 bands
        work[kind(r["id"])] = bands * s["plane_waves"] * (s["bands"] + 150)
        host = [t.get("density_host", 0), t.get("mixer", 0), t.get("potential", 0),
                t.get("occupancies", 0) + t.get("hamiltonian", 0)]
        print("%-22s %5i %4i %5i %7i %4i %7s %8.2f %8.2f %8.1f | %s; %.1f" %
              (r["id"], s["atoms"], s["kpoints"] * s["spins"], s["bands"], s["plane_waves"], n,
               text(r.get("counters", {}).get("h_applied", 0) / bands / n if n else None, "%.1f"), s["device_stored_GB"],
               s["device_work_GB"], s["host_GB"], " ".join("%7.2f" % (x / n if n else 0) for x in host), t.get("setup", 0)))
    print("seconds of all crystals in their stages (device: one stage serves many crystals): " +
          ", ".join("%s %.0f" % (k, v) for k, v in sorted(parts.items(), key=lambda x: -x[1]) if v >= 0.5))
    total = sum(steps.values())
    if total:
        atoms = {kind(r["id"]): r["size"]["atoms"] for r in left + done if "size" in r}
        print("%i different crystals of the list, average %.0f atoms weighted with the SCF iterations: small crystals make more of "
              "them" % (len(atoms), sum(steps[k] * v for k, v in atoms.items()) / total))
    print("H/band: how many times the Hamiltonian was applied to each band in one SCF iteration")
    return per, {k: (v, work[k]) for k, v in steps.items() if v and k in work}


def scf_table(folder):
    """prints the results of N processes of sirius.scf; GPU-seconds per iteration for each crystal"""
    if not os.path.exists(folder + "/info"):
        print("%s was not started" % os.path.basename(folder))
        return 0, {}
    info = json.load(open(folder + "/info"))
    num = info["num"]
    if info["error"]:
        print("PROBLEM: %i x sirius.scf: %s" % (num, info["error"]))
        return num, {}
    if info["stopped"]:
        print("PROBLEM: %i x sirius.scf was stopped: %s" % (num, info["stopped"]))
    found, lapack = {}, 0
    print("%-18s %-7s %4s %12s %14s %9s %8s %8s" % ("%i x sirius.scf" % num, "eigen", "SCF", "s/iteration",
                                                     "GPU-s/iteration", "first, s", "dev. GB", "host GB"))
    for r in info["results"]:
        t = interval(r)
        first = r["times"][0] - r["start"] if r["times"] else None
        note = ""
        if r["status"] == "failed":
            note = "FAILED: " + r.get("reason", "")
        elif r.get("unit") == "cpu" and r["times"]:
            note = "NOT ON THE GPU"
        elif t is None:
            note = "less than two iterations in the time"
        elif r.get("trial"):
            note = "trial, not counted"
        else:
            found[r["id"]] = t / num
            lapack += r["lapack"]
        # with several processes nvidia-smi sees the memory of all of them
        print("%-18s %-7s %4i %12s %14s %9s %8s %8.1f %s" %
              (r["id"], "host" if r.get("lapack") else "GPU", len(r["times"]), text(t), text(t and t / num), text(first, "%.1f"),
               text(r.get("device") if num == 1 else None, "%.1f"), r.get("rss", 0), note))
    n = sum(len(r["times"]) for r in info["results"])
    t = info["end"] - info["start"]
    print("%i x sirius.scf: %i crystals measured, %i with eigen-solver on the host; use of the GPU %s%%, largest memory of the "
          "GPU %s GB, of the host %.1f GB" % (num, len(found), lapack, text(info.get("use"), "%.0f"),
                                              text(info.get("device_peak"), "%.1f"), info["host_peak"]))
    if n:
        print("  all iterations with starts and trials: %i in %.0f s, %.2f GPU-seconds per SCF iteration" % (n, t, t / n))
    return num, found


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
    rows = [r for r in progress(open(folder + "/log", errors="replace").read()) if r[0] <= info["seconds"]]
    # without the end, if all crystals are finished before
    num = len(read(folder + "/in.jsonl"))
    rows = [r for r in rows if r[3] + r[1] < num] or rows
    r = {"steps": {}, "size": {}, "energy": {}, "per": None, "use": info["use"], "power": info.get("power"), "num": num,
         "failed": [x for x in done if x["status"] == "failed"], "stopped": info["stopped"], "done": len(done)}
    for x in done + left:
        if "size" in x:
            s, k = x["size"], kind(x["id"])
            w = s["bands"] * s["kpoints"] * s["spins"] * s["plane_waves"] * (s["bands"] + 150)
            r["steps"][k] = (r["steps"].get(k, (0, 0))[0] + x.get("num_scf_steps", 0), w)
            r["size"][k] = s
            if x["id"].endswith("-0") and x["status"] == "ok":
                r["energy"][k] = x.get("energy")
    r["steps"] = {k: v for k, v in r["steps"].items() if v[0]}
    if len(rows) > 1 and rows[-1][4]:
        a, b = next(x for x in rows if x[0] >= rows[-1][0] / 2), rows[-1]
        if b[4] > a[4]:
            dt = b[0] - a[0]
            r.update({"per": dt / (b[4] - a[4]), "hour": 3600 * (b[3] - a[3]) / dt, "busy": 100 * (b[5] - a[5]) / dt})
        r.update({"all": b[0] / b[4], "once": max(x[1] for x in rows), "device": b[9], "host": b[11]})
    return r


def class_scf(folder):
    """N processes of sirius.scf for a class: GPU-seconds of each crystal for an iteration, without and with the start"""
    if not os.path.exists(folder + "/info"):
        return None
    info = json.load(open(folder + "/info"))
    good = [x for x in info["results"] if x.get("unit") == "gpu" and not x.get("trial") and len(x["times"]) > 1]
    r = {"num": info["num"], "error": info["error"], "stopped": info["stopped"], "times": {}, "whole": {}, "calc": {}, "energy": {},
         "failed": [x for x in info["results"] if x["status"] == "failed"], "lapack": sum(x["lapack"] for x in good),
         "measured": len(good), "cpu": any(x.get("unit") == "cpu" and x["times"] for x in info["results"])}
    for k in set(x["id"] for x in good):
        here = [x for x in good if x["id"] == k]
        r["times"][k] = average(interval(x) for x in here) / info["num"]
        r["whole"][k] = average((x["end"] - x["start"]) / len(x["times"]) for x in here) / info["num"]
        ready = [x for x in here if x["status"] == "ok"]
        if ready:
            r["calc"][k] = average(x["end"] - x["start"] for x in ready) / info["num"]
            r["energy"][k] = next((x["energy"] for x in ready if "energy" in x), None)
    r["start"] = average(x["times"][0] - x["start"] for x in good)
    for x in ("use", "power"):
        y = [(z["end"] - z["times"][0], z[x]) for z in good if z.get(x) is not None]
        r[x] = sum(a * b for a, b in y) / sum(a for a, _ in y) if y else None
    return r


def sizes_table(work):
    base, code, lines, note = os.path.join(work, "sizes"), 0, [], []
    print("\nThe same crystals in classes of their number of atoms, two spins, first geometry only. SCF iterations of sirius.scf:")
    print("%-22s %5s %6s %5s %7s | %s" % ("crystal", "atoms", "k*spin", "bands", "waves", "GPU-s for an iteration of 1 and "
                                                                                 "of several processes at once"))
    for lo, hi, _, procs, _, _ in CLASSES:
        folder = os.path.join(base, class_name(lo, hi))
        if not os.path.isdir(folder):
            continue
        s = class_stream(folder + "/stream")
        runs = sorted((x for x in os.listdir(folder) if x.startswith("scf_")), key=lambda x: int(x[4:]))
        scf = [x for x in (class_scf(os.path.join(folder, y)) for y in runs) if x]
        if not s:
            print("PROBLEM: %s atoms: sirius.stream was not started" % class_name(lo, hi))
            code = 1
            continue
        for k, x in sorted(s["size"].items(), key=lambda y: y[1]["atoms"]):
            print("%-22s %5i %6i %5i %7i | %s" % (k, x["atoms"], x["kpoints"] * x["spins"], x["bands"], x["plane_waves"],
                                                 "  ".join("%7s" % text(y["times"].get(k), "%.3f") for y in scf)))
        for x, name in [(s, "sirius.stream")] + [(y, "%i x sirius.scf" % y["num"]) for y in scf]:
            problems = ["stopped: " + x["stopped"]] if x["stopped"] else []
            if x.get("error"):
                problems.append("MPS can't be started: " + x["error"])
            if x.get("cpu"):
                problems.append("NOT ON THE GPU")
            if x["failed"]:
                problems.append("%i calculations failed, the first: %s" % (len(x["failed"]), x["failed"][0].get("reason", "")))
            note += ["PROBLEM: %s atoms, %s: %s" % (class_name(lo, hi), name, y) for y in problems]
            code = code or bool(problems)
        if s["per"] is None:
            note.append("PROBLEM: %s atoms: sirius.stream has no SCF iterations in the time" % class_name(lo, hi))
            code = 1
        if s["done"] == s["num"]:
            note.append("%s atoms: sirius.stream has finished its list before the end of the time" % class_name(lo, hi))
        diff = [abs(s["energy"][k] - y["energy"][k]) for y in scf for k in y["energy"]
                if s["energy"].get(k) is not None and y["energy"][k] is not None]
        if diff:
            bad = max(diff) > 1e-5
            code = code or bad
            note.append("%s%s atoms: largest difference of the energies of both programs %.1e Ha, %i calculations" %
                        ("PROBLEM: " if bad else "", class_name(lo, hi), max(diff), len(diff)))
        lines.append((class_name(lo, hi), "sirius.stream", s["per"], s.get("all"), s.get("hour"), s["use"], s["power"], None, None,
                      "%i at once, device thread busy %.0f%%, device %.1f GB, host %.1f GB" %
                      (s["once"], s.get("busy", 0), s["device"], s["host"]) if "once" in s else ""))
        for y in scf:
            x, common, share = mixture(s["steps"], y["times"])
            whole = mixture(s["steps"], y["whole"])[0]
            hour = 3600 / average(y["calc"].values()) if y["calc"] and len(y["calc"]) == len(s["steps"]) else None
            lines.append((class_name(lo, hi), "%i x sirius.scf" % y["num"], x, whole, hour, y["use"], y["power"],
                          x / s["per"] if x and s["per"] else None, whole / s["all"] if whole and s.get("all") else None,
                          "%i of %i crystals, %i of %i runs with LAPACK, %s s to the first iteration" %
                          (common, len(s["steps"]), y["lapack"], y["measured"], text(y["start"], "%.1f"))))
    print("\nSUMMARY by the number of atoms. GPU-s: GPU-seconds for one SCF iteration of one crystal, for the same mixture of crystals")
    print("%-6s %-15s %8s %10s %10s %6s %7s %7s %10s" % ("atoms", "", "GPU-s", "with start", "crystals/h", "use, %", "power,W",
                                                         "ratio", "with start"))
    for x in lines:
        print("%-6s %-15s %8s %10s %10s %6s %7s %7s %10s  %s" %
              (x[0], x[1], text(x[2], "%.3f"), text(x[3], "%.3f"), text(x[4], "%.0f"), text(x[5], "%.0f"), text(x[6], "%.0f"),
               text(x[7]), text(x[8]), x[9]))
    print("  ratio: time of sirius.scf / time of sirius.stream; with start: the start of the programs is counted\n"
          "  crystals/h: finished SCF calculations in a GPU-hour, - if a crystal is not finished in the time\n"
          "  use: share of the time with a kernel on the GPU (nvidia-smi), also a small one which does not fill it: see the power\n"
          "  crystals without a time of sirius.scf are scaled with bands x k x plane waves x (bands + 150)")
    for x in note:
        print(x)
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
    rows = progress(open(folder + "/log", errors="replace").read())
    res = read(folder + "/out.jsonl") + read(folder + "/out.jsonl.unfinished")
    num = len(read(folder + "/in.jsonl"))
    once = max([r[1] for r in rows] or [0])
    # all copies are past their first iteration and none is finished
    a = [r for r in rows if r[1] == once and r[4] >= num and not r[3]]
    a = [r for i, r in enumerate(a) if not i or r[4] > a[i - 1][4]]
    per = (a[-1][0] - a[0][0]) / (a[-1][4] - a[0][4]) if len(a) > 1 else None
    status = "STOPPED: " + info["stopped"] if info["stopped"] else reason(res[0]) if res else "FAILED"
    return {"per": per, "n": max([r[4] for r in rows] or [0]), "once": once, "status": status, "res": res, "info": info,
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
            if status:
                code = 1
            print("%-9s %-26s %9i %11s %8s %8.1f %8.1f %9.1f  %s" %
                  (x, title, r["n"], text(r["per"]), text(r["busy"], "%.0f"), t.get("setup", 0), r["device"], r["host"], status))
            if kind == "alone" and r["res"]:
                energy = r["res"][0].get("energy")
        for name in sorted((y for y in os.listdir(os.path.join(base, x)) if y.startswith("scf_")), key=lambda y: int(y[4:])):
            r = class_scf(os.path.join(base, x, name))
            if not r:
                continue
            status = "FAILED" if r["failed"] else "MPS can't be started" if r["error"] else "NOT ON THE GPU" if r["cpu"] else \
                "STOPPED: " + r["stopped"] if r["stopped"] else "less than two iterations in the time" if not r["measured"] else ""
            code = code or bool(status) and not status.startswith("less")
            e = next(iter(r["energy"].values()), None)
            if name == "scf_1" and None not in (e, energy):
                status += "energy after the same number of iterations: difference to sirius.stream %.1e Ha" % abs(energy - e)
            info = json.load(open(os.path.join(base, x, name, "info")))
            print("%-9s %-26s %9i %11s %8s %8s %8s %9.1f  %s" %
                  (x, "%i x sirius.scf" % r["num"], sum(len(y["times"]) for y in info["results"]), text(average(r["times"].values())),
                   text(r["use"], "%.0f"), text(r["start"], "%.1f"), text(info.get("device_peak"), "%.1f"), info["host_peak"], status))
    rows = [(x, cell_run(os.path.join(base, x, "relax"))) for x in names]
    if any(r for _, r in rows):
        print("\nRelaxations of the cell in sirius.stream, one crystal at a time on the GPU")
    for x, r in rows:
        if not r:
            continue
        d = r["res"][0] if r["res"] else {}
        h = d.get("relaxation", [])
        print("%s: %s; %i geometries, %i SCF iterations, %.0f GPU-seconds, %s for each iteration" %
              (x, "relaxed" if r["status"] == "ok" else r["status"], len(h), r["n"], r["seconds"],
               text(r["seconds"] / r["n"] if r["n"] else None)))
        code = code or r["status"].startswith(("FAILED", "STOPPED"))
        if not h:
            continue
        print("  SCF iterations of the geometries: " + " ".join("%i" % y["scf_steps"] for y in h) +
              ("; stopped at the limit of %i steps of this run" % FEW_STEPS[x] if len(h) == FEW_STEPS.get(x) else ""))
        # a geometry like an earlier one, although there was another one between them
        e = [(y["free_energy"], y.get("volume", 0)) for y in h]
        same = [(i, j) for i in range(len(e)) for j in range(i + 2, len(e))
                if abs(e[i][0] - e[j][0]) < 1e-5 and abs(e[i][1] - e[j][1]) < 1e-5 * e[i][1] and
                max(abs(e[k][0] - e[i][0]) for k in range(i + 1, j)) > 1e-4]
        up = sum(b[0] > a[0] + 1e-6 for a, b in zip(e, e[1:]))
        print("  goes around in a circle: %s; steps to a higher energy: %i of %i" %
              ("YES, geometry %i is again geometry %i" % (same[0][1] + 1, same[0][0] + 1) if same else "no", up, len(e) - 1))
    return code


def tables(work):
    code = 0
    if os.path.isdir(work + "/kernels"):
        print("eigen-value problems of the size of these crystals, 16 at once (a kernel benchmark, random matrices):")
        for method in ("batched", "single"):
            name = work + "/kernels/%s.log" % method
            rows = [x for x in open(name) if re.match(r"\s*heevd \d", x)] if os.path.exists(name) else []
            for x in rows[:3]:
                print("  cuSOLVER %-8s %s" % (method, " ".join(x.split())))
            if not rows:
                print("  cuSOLVER %-8s no result" % method)
        print("  columns: ms for all, jobs, us per job, TFlop/s, launches")
    if os.path.isdir(work + "/sizes"):
        code = sizes_table(work)
    if os.path.isdir(work + "/cells"):
        code = cells_table(work) or code
    streams = [x for x in ("stream", "stream_1") if os.path.exists(work + "/%s/info" % x)]
    found = {}
    for x in streams:
        print("\nreal crystals from crystals.jsonl, %s" %
              ("all with two spins" if x == "stream" else "those without magnetic moments, with one spin"))
        found[x] = stream_table(work + "/" + x)
        code = code or not found[x][0]
    scf = []
    for name in sorted((x for x in os.listdir(work) if re.match(r"scf_\d+$", x)), key=lambda x: int(x[4:])):
        print("")
        scf.append(scf_table(os.path.join(work, name)))
        code = code or not scf[-1][1]
    if not found and not scf:
        return int(code)
    print("\nSUMMARY of the real crystals: GPU-seconds per SCF iteration, set-up, forces and stress are not included")
    for x in streams:
        print("  %-26s %8s" % ("sirius.stream" + (", one spin" if x == "stream_1" else ""), text(found[x][0])))
    per, steps = found.get("stream", (None, {}))
    for num, times in scf:
        x, common, share = mixture(steps, times)
        if not common:
            print("  %-26s %8s average of %i crystals, not the mixture of sirius.stream" %
                  ("%i x sirius.scf" % num, text(sum(times.values()) / len(times) if times else None), len(times)))
            continue
        print("  %-26s %8s for the mixture of sirius.stream: %i of its %i crystals are measured, %.0f%% of its SCF\n"
              "%38sthe others are scaled with bands x plane waves x (bands + 150)%s" %
              ("%i x sirius.scf" % num, text(x), common, len(steps), share, "",
               "; sirius.stream is %.2f times faster" % (x / per) if per else ""))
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
