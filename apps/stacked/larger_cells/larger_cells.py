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

# the runs of each part and their shares of the time
PARTS = {"": "small large whole check cells", "1": "small whole check", "2": "large cells"}
SHARES = {"small": 4.0, "large": 4.0, "whole": 1.1, "check": 0.9, "cells": 2.2}
# classes of the runs "small" and "large": smallest and largest number of atoms, crystals, processes of sirius.scf at once,
# number of SCF iterations of each calculation
CLASSES = {"small": ((2, 8, 4, 8, 8), (9, 16, 4, 8, 8)), "large": ((17, 23, 4, 4, 6), (24, 60, 3, 3, 5))}
# hundreds of k-points: one SCF iteration of sirius.scf needs so long that there would be no time for it. All programs
# calculate these crystals with a coarser grid, which has 1/4 to 1/8 of the k-points; what else is large in them stays
GRIDS = {"CrRh2Se4": [6, 6, 4], "F8Mg2Sr2": [6, 6, 4], "Al8Mn4Sc": [5, 5, 4], "Cr2Mn2O12Y4": [4, 4, 3],
         "In8Lu10Ni4": [3, 2, 6]}
TENSOR = "SIRIUS_STACKED_GEMM_TILE=tensor64x64"
# the list of a class once more with other options, in this order while there is time: name, option or variable of the environment,
# class. Only SCF iterations, without forces and stress; one host thread for each crystal; matrix products with the tensor cores;
# one stack; high priority for the small launches of the eigen-solver; the open stack. The order is that of their importance
OTHERS = (("stream_scf", "", "24-60"), ("stream_scf", "", "09-16"), ("stream_scf", "", "02-08"),
          ("stream_cores", "--omp_threads=1", "24-60"), ("stream_tensor", TENSOR, "24-60"), ("stream_1", "--stacks=1", "24-60"),
          ("stream_priority", "SIRIUS_STACKED_PRIORITY=1", "24-60"), ("stream_scf", "", "17-23"),
          ("stream_cores", "--omp_threads=1", "09-16"), ("stream_tensor", TENSOR, "09-16"), ("stream_open", "--open_stack=yes", "09-16"),
          ("stream_cores", "--omp_threads=1", "17-23"))
# crystals of the run "whole": up to convergence with forces and stress. They are small and converge in both programs in about
# 20 SCF iterations, others would need too much time
WHOLE = ("Al2O8P2", "Au4Br4", "CsCu3O2")
# seconds of the device for copies of one crystal and for the crystals of a class together in sirius.stream. The first number
# is that of the same work in sirius.scf: it is less in sirius.stream if it is faster
STACK, MIXTURE = 35, 140
# smallest number of crystals in the list of a class: if only a part of them fits on the device, others take the places of
# finished ones, otherwise the list is start and tail
SHORTEST = 18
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
    """GB of host memory of the processes which are in the sessions of these processes: sum of the resident memory, and their
    numbers"""
    total, found = 0, []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open("/proc/%s/stat" % p) as f:
                    session = int(f.read().rpartition(")")[2].split()[3])
                if session in pids:
                    with open("/proc/%s/status" % p) as f:
                        m = re.search(r"VmRSS:\s+(\d+)", f.read())
                    total += int(m.group(1)) * 1024e-9 if m else 0
                    found.append(p)
            except (OSError, ValueError, IndexError):
                pass  # it has just ended
    return total, found


def shared_memory(pids):
    """GB of host memory of these processes, a page which several of them have counts only once; None if it is not known"""
    total = 0
    for p in pids:
        try:
            with open("/proc/%s/smaps_rollup" % p) as f:
                total += int(re.search(r"^Pss:\s+(\d+)", f.read(), re.M).group(1)) * 1024e-9
        except (OSError, AttributeError):
            pass
    return total or None


class Node:
    """Memory of the NUMA node to which the cores belong, on a GH200 that of one module without the memory of the GPU."""

    def __init__(self, cores):
        self.file = "/proc/meminfo"
        base = "/sys/devices/system/node"
        for x in os.listdir(base) if os.path.isdir(base) else []:
            try:
                if x.startswith("node") and os.path.isdir("%s/%s/cpu%i" % (base, x, cores[0])):
                    self.file = "%s/%s/meminfo" % (base, x)
            except OSError:
                pass

    def read(self):
        """GB: all, and what programs can still get: free pages and those of files which are also on the disk"""
        with open(self.file) as f:
            d = {m.group(1): int(m.group(2)) * 1024e-9 for m in re.finditer(r"(\S+):\s+(\d+) kB", f.read())}
        return d.get("MemTotal", 0), d.get("MemFree", 0) + d.get("Active(file)", 0) + d.get("Inactive(file)", 0) + \
            d.get("SReclaimable", 0)


class Gpu:
    """One GPU with its host cores: programs, memory, use."""

    def __init__(self, name, cores, work, host_free):
        """host_free: a run is stopped if there is less free host memory in GB"""
        self.name, self.cores, self.work, self.host_free = name, cores, work, host_free
        self.node = Node(cores)
        self.lock = threading.Lock()
        self.running = set()
        self.samples = []  # time, use in %, memory in GB, power in W or None
        self.clear_host()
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

    def clear_host(self):
        """before a run: largest sum of the resident memory and of the memory without counting pages twice, free memory of the
        node now and its smallest value"""
        self.host = {"rss": 0.0, "pss": None, "before": self.node.read()[1], "free": self.node.read()[1]}

    def watch(self):
        """a run is stopped before the host memory of the module is used up: then the system would kill a program, perhaps
        that of another run"""
        since, seen, last = 0, 0, None
        while True:
            with self.lock:
                pids = {p.pid for p in self.running}
            if pids:
                h, free = self.host, self.node.read()[1]
                seen, last = seen if h is last else 0, h
                rss, found = group_memory(pids)
                h["rss"], h["free"] = max(h["rss"], rss), min(h["free"], free)
                if rss > 1.05 * seen:
                    # this takes longer: only for a new largest value
                    h["pss"], seen = shared_memory(found) or h["pss"], rss
                if free < self.host_free and not self.stopped:
                    self.stopped = "less than %.0f GB of host memory were free" % self.host_free
                    since = time.time()
                    with self.lock:
                        for p in self.running:
                            p.terminate()  # sirius.stream writes what it knows about its crystals
                if self.stopped and (free < 0.5 * self.host_free or time.time() > since + 30):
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
    d = json.loads(json.dumps({k: v for k, v in d.items() if k not in ("magnetic", "accuracy", "density_tol_relax", "coarse")}))
    d["id"] = changes.pop("id", d["id"])
    d["task"] = changes.pop("task", d["task"])
    d["vcsqnm"]["num_steps"] = changes.pop("num_steps", d["vcsqnm"]["num_steps"])
    d["unit_cell"]["lattice_vectors_scale"] *= changes.pop("scale", 1.0)
    d["parameters"].update(changes)
    return d


def stream(gpu, folder, jobs, seconds, options=()):
    """one run of sirius.stream; what is known about it is in the file info. options: NAME=VALUE without -- is a variable of the
    environment"""
    os.makedirs(folder)
    with open(os.path.join(folder, "in.jsonl"), "w") as f:
        for d in jobs:
            f.write(json.dumps(d) + "\n")
    info = {"seconds": seconds, "cores": len(gpu.cores), "options": " ".join(options)}
    gpu.clear_host()
    name = "larger cells: " + os.path.relpath(folder, gpu.work).replace("/", " ")
    if "sizes" not in name:
        mark("start", gpu, name)
    info["start"] = time.time()
    p = gpu.start([os.environ["SIRIUS_STREAM"], "--input=in.jsonl", "--output=out.jsonl", "--backend=cuda", "--progress=0.2",
                   "--threads=%i" % len(gpu.cores), "--host_memory=%i" % number("GH200_CELLS_HOST_MEMORY", 90),
                   "--quiet", "--overwrite"] + [x for x in options if x.startswith("--")] + shlex.split(
                       os.environ.get("GH200_CELLS_STREAM_OPTIONS") or os.environ.get("GH200_STREAM_OPTIONS", "")),
                  folder, gpu.cores, dict([x.split("=") for x in options if not x.startswith("--")], OMP_NUM_THREADS="1",
                                          CUDA_MPS_PIPE_DIRECTORY=folder + "/no_mps"), "log")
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
    # while the device works, or the second half
    rows = progress(open(os.path.join(folder, "log"), errors="replace").read())
    window = [info["start"] + x for x in rows[-1][12:]] if rows and rows[-1][13] > rows[-1][12] else \
        [info["start"] + seconds / 2, info.get("end", 0)]
    info["use"], info["device_peak"] = gpu.between(*window)
    info["power"] = gpu.power(*window)
    info.update({"host_peak": gpu.host["rss"], "host": gpu.host, "stopped": gpu.stopped})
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


def crystals_of(jobs, name):
    """classes of a run with their crystals: name, crystals, processes of sirius.scf, SCF iterations"""
    r = []
    for lo, hi, num, procs, most in CLASSES[name]:
        # jobs has a random order, which is always the same
        num = number("GH200_CELLS_LARGE", num) if hi == 60 else num
        here = sorted([d for d in jobs if lo <= atoms_of(d) <= hi][:num], key=effort)
        if here:
            r.append((class_name(lo, hi), here, number("GH200_CELLS_PROCESSES", procs), number("GH200_CELLS_LIMIT", most)))
    return r


def mark_window(gpu, name, start, end):
    """seconds with SCF iterations of a run for the table of gh200_gssr.py, which joins those with the same name"""
    if os.environ.get("GH200_MARKS") and end > start:
        with open(os.environ["GH200_MARKS"], "a") as f:
            for t, what in ((start, "start"), (end, "end")):
                f.write("%.6f %s %s size: %s\n" % (t, what, gpu.name, name))


def trials(gpu, jobs):
    """one or two SCF iterations of the smallest crystal in each way, before the time of the long runs is spent on something
    which does not work at all: the ways which work"""
    small, most = min(jobs, key=effort), max(c[3] for x in CLASSES.values() for c in x)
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
            info = run_scf(gpu, [clean_job(small, **few)] * num, num, TRIAL, folder, num)
            res = info["results"]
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


def copies_of(d, num, most):
    """cells which differ by less than 0.5%: no crystal is there twice; copy 0 is the crystal of sirius.scf"""
    return [clean_job(d, id="%s-%i" % (d["id"], i), scale=1 + 0.01 * ((0.618034 * i + 0.5) % 1 - 0.5), task="energy",
                      num_dft_iter=most) for i in range(num)]


def short(option):
    """name of an option of sirius.stream or of a variable of the environment in the tables"""
    return "tensor cores" if option == TENSOR else option.lstrip("-").replace("SIRIUS_STACKED_", "")


def only_scf(jobs):
    """without forces and stress: the same work as what is measured of sirius.scf from its first to its last SCF iteration"""
    return [dict(d, control=dict(d["control"], print_forces=False, print_stress=False)) for d in jobs]


class Plan:
    """Seconds for each step: a step can take some times its share of what is left, what it does not need is for the others."""

    def __init__(self, seconds, shares):
        self.end, self.shares = time.time() + seconds, float(shares)

    def turn(self, share, times=2):
        left = self.end - time.time()
        r = min(left, times * left * share / max(share, self.shares))
        self.shares -= share
        return max(1, r)


def one_thread():
    """True if a crystal in sirius.stream has only one host thread without --omp_threads"""
    p = subprocess.run(shlex.split(os.environ.get("LAUNCH", "")) + [os.environ["SIRIUS_STREAM"], "--help"], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, universal_newlines=True)
    return bool(re.search(r"--omp_threads=N[^-]*\(default:? 1\)", p.stdout))


def run_sizes(gpu, name, jobs, seconds):
    """The same work in all programs: each crystal makes a fixed number of SCF iterations. For each class
    - each crystal alone in several sirius.scf, which all calculate it at the same time, and in one,
    - each crystal in sirius.stream: a list of copies of it, without forces and stress,
    - all crystals of the class with a time in these ways in sirius.stream, the same number of copies of each, complete
      calculations with forces and stress.
    Then, while there is time, the last one without forces and stress and with other options. False: a trial has failed"""
    end = time.time() + seconds
    good = trials(gpu, jobs)
    if () not in good or not {0, 1} & set(good):
        print("PROBLEM: the long runs are NOT STARTED: without %s there is nothing to compare" %
              ("sirius.scf" if () in good else "sirius.stream"))
        return False
    if len(good) < 3:
        print("the long runs are without %s" % ("one sirius.scf" if 1 not in good else "several sirius.scf"), flush=True)
    classes = crystals_of(jobs, name)
    plan = Plan(end - time.time(), sum(len(c[1]) * 3.5 + 5 for c in classes))
    again = {}

    def say(what, t0, more):
        print("%s: %s, %.0f s%s" % (what, more, time.time() - t0, gpu.stopped and ", STOPPED: " + gpu.stopped), flush=True)

    def mixture(name, todo, key, seconds, *options):
        folder = os.path.join(gpu.work, "sizes", name, key)
        program = "sirius.stream" + (", only SCF" if key == "stream_scf" else ", complete") + "".join(
            ", " + short(x) for x in options)
        gpu.stopped, t0 = "", time.time()
        info = stream(gpu, folder, todo, seconds, options)
        r = work_stream(folder)
        if r["per"]:
            mark_window(gpu, "%s atoms, %s" % (name, program), *[info["start"] + x for x in r["window"]])
        say("%s atoms, %s, %i crystals" % (name, program, len(todo)), t0,
            "%s GPU-s/SCF it." % text(r["per"], "%.3f"))
        return time.time() - t0

    for name, here, procs, most in classes:
        base = os.path.join(gpu.work, "sizes", name)
        os.makedirs(base)
        ways = [n for n in ([procs] if procs > 1 and 0 in good else []) + ([1] if 1 in good else [])]
        # what the tables need to know
        json.dump({"most": most, "ways": ways, "crystals": [[d["id"], atoms_of(d), d.get("coarse", False)] for d in here]},
                  open(base + "/class", "w"))
        times = {}
        for n, share in zip(ways, (1.5, 1) if len(ways) > 1 else (2.5,)):
            for d in here:
                # a crystal without a time in the first way is lost for all others
                limit = plan.turn(share, 3 if n == ways[0] else 2)
                if gpu.stopped == "stopped" or n != ways[0] and not times.get(d["id"]):
                    continue  # it has no time in the way before
                gpu.stopped, t0 = "", time.time()
                folder = "%s/scf_%i/%s" % (base, n, d["id"])
                run_scf(gpu, [clean_job(d, task="energy", num_dft_iter=most)] * n, n, limit, folder, n, most if n == 1 else 0)
                r = work_scf(folder)
                times[d["id"]] = min(times.get(d["id"], 1e9), r["per"]) if r["per"] else None
                if r["per"]:
                    mark_window(gpu, "%s atoms, %i x sirius.scf" % (name, n), *r["window"])
                say("%s atoms, %s, %i x sirius.scf" % (name, d["id"], n), t0,
                    r["why"] or "%s GPU-s/SCF it." % text(r["per"], "%.3f"))
        stacks = {}
        for d in here:
            limit, t = plan.turn(1), times.get(d["id"])
            if gpu.stopped == "stopped" or not t:
                continue
            gpu.stopped, t0 = "", time.time()
            num = number("GH200_CELLS_STACK", int(min(400, max(min(4, procs), min(STACK, 1.5 * limit) / (most * t)))))
            folder = "%s/stack/%s" % (base, d["id"])
            info = stream(gpu, folder, only_scf(copies_of(d, num, most)), limit)
            r = work_stream(folder)
            if enough(r, most):
                stacks[d["id"]] = r["per"]
                mark_window(gpu, "%s atoms, sirius.stream, one crystal" % name, *[info["start"] + x for x in r["window"]])
            say("%s atoms, %i x %s, sirius.stream" % (name, num, d["id"]), t0, "%s GPU-s/SCF it." % text(r["per"], "%.3f"))
        limit = plan.turn(5)
        if stacks and gpu.stopped != "stopped":
            # as many seconds as in the plan, from the times of the stacks. Together the crystals need less than that
            one = most * sum(stacks.values())
            shortest = min(-(-SHORTEST // len(stacks)), limit / (0.9 * one))
            num = number("GH200_CELLS_MIXTURE", int(min(200, max(3, shortest, min(MIXTURE, limit / 1.5) / one))))
            todo = [x for d in here if d["id"] in stacks for x in copies_of(d, num, most)]
            # random, because a list of a real project has no order
            random.Random(2).shuffle(todo)
            again[name] = (todo, mixture(name, todo, "stream", limit))
    for key, option, name in OTHERS:
        todo, t = again.get(name, ((), 0))
        if key == "stream_cores" and one_thread():
            option = "--omp_threads=0"  # what is not the default: idle cores work for the crystals
        if todo and gpu.stopped != "stopped" and plan.end - time.time() > 1.15 * t + 5:
            mixture(name, only_scf(todo) if key == "stream_scf" else todo, key, plan.end - time.time() - 3, *([option] if option else []))
    return len(good) == 3 or number("GH200_CELLS_PROCESSES", 2) == 1


def run_whole(gpu, jobs, seconds):
    """Whole calculations up to convergence, with start of the program, forces and stress: each crystal in several sirius.scf at
    the same time, then a list with copies of all these crystals in sirius.stream"""
    base, plan = os.path.join(gpu.work, "whole"), Plan(seconds, 1.2 * len(jobs) + 2)
    procs, few = number("GH200_CELLS_PROCESSES", 8), {"task": "energy", "num_dft_iter": CONVERGED}
    os.makedirs(base)
    each = {}
    for d in jobs:
        limit = plan.turn(1.2)
        if gpu.stopped == "stopped":
            break
        gpu.stopped = ""
        run_scf(gpu, [clean_job(d, **few)] * procs, procs, limit, "%s/scf/%s" % (base, d["id"]), procs)
        r = work_scf("%s/scf/%s" % (base, d["id"]))
        if r["per"] and r["hour"]:
            each[d["id"]] = 3600 / r["hour"]
        print("whole calculations, %s, %i x sirius.scf: %s" % (
            d["id"], procs, "%.2f GPU-s for each" % each[d["id"]] if d["id"] in each else r["why"] or "not finished in the time"), flush=True)
    limit = plan.turn(2)
    if each and gpu.stopped != "stopped":
        gpu.stopped = ""
        # about three times faster than sirius.scf
        num = number("GH200_CELLS_MIXTURE", int(min(200, max(3, limit / 1.5 * 3 / sum(each.values())))))
        todo = [x for d in jobs if d["id"] in each for x in copies_of(d, num, CONVERGED)]
        random.Random(3).shuffle(todo)
        info = stream(gpu, base + "/stream", todo, limit)
        print("whole calculations, sirius.stream, %i crystals: %.0f s" % (len(todo), info.get("end", 0) - info["start"]), flush=True)


def run_check(gpu, jobs, seconds):
    """the crystals which converge in sirius.scf in this time also in sirius.stream: are the results the same?"""
    end = time.time() + seconds
    folder = os.path.join(gpu.work, "check")
    few = {"task": "energy", "num_dft_iter": CONVERGED}
    gpu.stopped = ""
    for num in (number("GH200_CELLS_PROCESSES", 8), 1):
        shutil.rmtree(folder + "/scf", ignore_errors=True)
        info = run_scf(gpu, [clean_job(d, **few) for d in jobs], num, 0.55 * seconds, folder + "/scf", len(jobs))
        if not info["error"]:
            break  # otherwise without MPS
    res = info["results"]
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
    """N processes of sirius.scf share one GPU, each takes the next crystal"""

    def __init__(self, gpu, jobs, num, seconds, mps, folder, first, most=0):
        """first: a calculation can go on to its end if there is time for the first so many jobs; most: it is stopped after so
        many SCF iterations, without forces and stress"""
        self.gpu, self.jobs, self.num, self.mps, self.folder = gpu, list(jobs), num, mps, folder
        self.first, self.most = first, most
        self.end = time.time() + seconds
        self.lock = threading.Lock()
        self.results = []
        self.failures = 0

    def turn(self):
        """seconds for the next crystal: the time is divided between those which had no turn"""
        left = self.end - time.time()
        with self.lock:
            self.first -= 1
            return left if self.first + 1 < self.num else left * self.num / (self.first + 1)

    def one(self, i, job, longest):
        gpu, n = self.gpu, len(self.gpu.cores)
        folder = os.path.join(self.folder, "%i" % i)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        d = {k: v for k, v in clean_job(job).items() if k not in ("id", "task")}
        d["control"] = dict(d["control"], processing_unit="gpu")
        json.dump(d, open(os.path.join(folder, "sirius.json"), "w"))
        a = i * n // self.num
        cores = gpu.cores[a:max(a + 1, (i + 1) * n // self.num)]
        env = {"OMP_NUM_THREADS": str(len(cores))}
        env.update(self.mps.env if self.mps else {"CUDA_MPS_PIPE_DIRECTORY": folder + "/no_mps"})
        r = {"id": job["id"], "start": time.time(), "begin": None, "times": [], "rss": 0, "status": "stopped"}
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
            if r["begin"] is None and "density tolerance " in text:
                r["begin"] = now  # of the SCF iterations, everything before is the start of the program
            r["times"] += [now] * (len(re.findall(r"iteration : +\d+", text)) - len(r["times"]))
            try:
                with open("/proc/%i/status" % p.pid) as f:
                    m = re.search(r"VmHWM:\s+(\d+)", f.read())
                r["rss"] = max(r["rss"], int(m.group(1)) * 1024e-9 if m else 0)
            except OSError:
                pass
            if now > looked + 0.5:
                # also if the program was started by another one
                r["rss"], looked = max(r["rss"], group_memory({p.pid})[0]), now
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
            if now > min(self.end, r["start"] + longest) or self.most and len(r["times"]) >= self.most:
                break
            time.sleep(0.02)
        r["end"] = time.time()
        m = re.search(r"processing unit *: *(\w+)", text)
        r["unit"] = m.group(1).lower() if m else ""
        gpu.end(p, 0.1)  # nothing of its output is needed
        r["use"], r["device"] = gpu.between(r["begin"] or r["end"], r["times"][-1] if r["times"] else r["end"])
        return r

    def loop(self, i):
        while time.time() < self.end and not self.gpu.stopped:
            with self.lock:
                if not self.jobs or self.failures >= max(FAILURES, self.num):
                    return
                job = self.jobs.pop(0)
            try:
                r = self.one(i, job, self.turn())
            except Exception as e:  # the other processes go on
                r = {"id": job["id"], "status": "failed", "reason": repr(e), "begin": None, "times": [], "start": 0, "end": 0}
            with self.lock:
                self.results.append(r)
                self.failures = self.failures + 1 if r["status"] == "failed" else 0

    def run(self):
        threads = [threading.Thread(target=self.loop, args=(i,), daemon=True) for i in range(self.num)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


def run_scf(gpu, jobs, num, seconds, folder, *settings):
    """num processes of sirius.scf; settings: see Copies. What is known about them is in the file info"""
    os.makedirs(folder)
    info = {"num": num, "cores": len(gpu.cores), "error": "", "results": []}
    mps = Mps(gpu.name) if num > 1 else None
    gpu.clear_host()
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
        # while all of them make SCF iterations
        a = [r["begin"] for r in c.results if r["times"]] or [info["start"]]
        b = [r["times"][-1] for r in c.results if r["times"]] or [info["end"]]
        if min(b) <= max(a):
            a, b = [info["start"]], [info["end"]]
        info["use"], info["device_peak"] = gpu.between(max(a), min(b))
        info["power"] = gpu.power(max(a), min(b))
    if mps:
        mps.close()
    info.update({"host_peak": gpu.host["rss"], "host": gpu.host, "stopped": gpu.stopped})
    json.dump(info, open(os.path.join(folder, "info"), "w"))
    return info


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
    crystals, cells = bool(set(names) - {"cells"}), "cells" in names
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
    for d in jobs:
        grid = GRIDS.get(d["id"], d["parameters"]["ngridk"])
        if all(a <= b for a, b in zip(grid, d["parameters"]["ngridk"])) and grid != d["parameters"]["ngridk"]:
            d["parameters"]["ngridk"], d["coarse"] = grid, True
    seconds = number("GH200_CELLS_SECONDS", 900) * len(names)
    if os.environ.get("GH200_MINUTES"):
        # without the time to stop everything and for the tables
        left = 60 * number("GH200_MINUTES", 15.0) - number("GH200_CELLS_USED", 0) - 45 - 15 * len(names)
        seconds = min(number("GH200_CELLS_SECONDS", 3600) * len(names), left)
        if seconds < 60 * len(names):
            sys.exit("PROBLEM: not enough time, increase GH200_MINUTES")
    gpu = Gpu(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], sorted(os.sched_getaffinity(0)), work,
              number("GH200_CELLS_HOST_FREE", 8.0))
    print("host memory of the module: %.1f GB, %.1f GB free" % gpu.node.read(), flush=True)
    code, end = 0, time.time() + seconds

    def leave(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    try:
        for i, name in enumerate(names):
            t0 = time.time()
            # what a run does not need is for the next ones
            seconds = (end - t0) * SHARES[name] / sum(SHARES[x] for x in names[i:])
            gpu.stopped = ""
            try:
                if name == "check":
                    seen = WHOLE if "whole" in names else ()  # the results are compared there
                    run_check(gpu, sorted([d for x in ("small", "large") for c in crystals_of(jobs, x) if c[0] < "24"
                                           for d in c[1] if d["id"] not in seen], key=effort), seconds)
                elif name == "whole":
                    run_whole(gpu, in_order(jobs, WHOLE), seconds)
                elif name == "cells":
                    run_cells(gpu, cells, seconds)
                else:
                    code = int(not run_sizes(gpu, name, jobs, seconds)) or code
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
                      "host memory %s GB, largest %s GB, device works %s to %s s" % ((NUMBER,) * 14))


def progress(log):
    return [[float(x) for x in m.groups()] for m in PROGRESS.finditer(log)]


def united(log):
    """a crystal needs more than its part of the device memory: then sirius.stream goes on with one stack"""
    m = re.search(r"^one stack after ([\d.]+) s", log, re.M)
    return ", one stack after %s s" % m.group(1) if m else ""


def average(x):
    x = list(x)
    return sum(x) / len(x) if x else None


def deviation(x):
    """error of the average of these numbers from their spread"""
    a = average(x)
    return (sum((y - a) ** 2 for y in x) / (len(x) - 1) / len(x)) ** 0.5 if len(x) > 1 else 0.0


# times of kinds of calls in the log of sirius.stream, if it prints them: name, seconds
CALLS = re.compile(r"^(apply_local|add_density|gemm A\^H B|gemm A z|potrf|trsm|heevd|residuals|copy|projectors|transfers|between)"
                   r"\s+([\d.]+)\s+([\d.]+)%", re.M)


# batches of the eigen-solver: size of the matrices, calls, matrices
BATCHES = re.compile(r"^  n up to (\w+)\s+(\d+) calls\s+(\d+) matrices", re.M)
EIG_SECONDS = re.compile(r"^eigen-solver, seconds of the device threads: ([\d.]+) in .*, ([\d.]+) in calls of the library, "
                         r"([\d.]+) in waiting", re.M)
NO_CORE = re.compile(r"ready but without a core ([\d.]+)")


# stages of the SCF iterations on the host in sirius.stream
ITERATION = ("potential", "mixer", "density_host", "hamiltonian", "occupancies")


def parts_of(rows, times):
    """what happened between these times, from the rows of progress: seconds, use of the device thread in %, host cores with
    work, SCF iterations"""
    def at(t):
        return next((x for x in reversed(rows) if x[0] <= t), [t, 0, 0, 0, 0, 0, 0, 0])
    r = []
    for t0, t1 in zip(times[:-1], times[1:]):
        x, y = at(t0), at(t1)
        d = y[0] - x[0]
        r.append((t1 - t0, min(100, 100 * (y[5] - x[5]) / d), (y[7] - x[7]) / d, y[4] - x[4]) if d > 0 else (t1 - t0, None, None, 0))
    return r


def seconds_of(done):
    """seconds of a crystal in sirius.stream, average over the finished ones. For one SCF iteration: stages of the host, of the
    device and waiting; once for each crystal: set-up, forces and stress, others"""
    done = [x for x in done if x.get("timings") and x.get("num_scf_steps")]
    if not done:
        return None
    its = float(sum(x["num_scf_steps"] for x in done))

    def total(*names):
        return sum(x["timings"].get(k, 0) for x in done for k in names)
    # mean number of threads in the work on the host, if the program writes it
    host = [x["host"] for x in done if isinstance(x.get("host"), dict) and x["host"].get("seconds")]
    threads = sum(x["seconds"] * x["threads"] for x in host) / sum(x["seconds"] for x in host) if host else None
    return {"threads": threads, "host": [(k, total(k) / its) for k in ITERATION], "device": total("device_bands", "device_density") / its,
            "wait": total("wait_device") / its, "queue": total("wait_host") / its, "setup": total("setup") / len(done),
            "forces": total("forces", "stress") / len(done), "all": total("total") / len(done),
            "other": total("result", "finish", "device_open", "device_fetch", "device_close") / len(done)}


def work_stream(folder):
    """a list of crystals in sirius.stream, each with a fixed number of SCF iterations. per: seconds of the device for one
    iteration, all seconds from the first to the last work of the device divided by all iterations. In them are
    start: until 80% of the largest number of crystals at once are on the device, tail: after this is so for the last time;
    full: between them. lost: seconds which this would be shorter if the device had always the same load, for a speed proportional
    to the number of crystals, or to the use of the device thread if this is more. A long list has none of these: half of lost is
    in the error"""
    if not os.path.exists(folder + "/info"):
        return None
    info = json.load(open(folder + "/info"))
    done, left = read(folder + "/out.jsonl"), read(folder + "/out.jsonl.unfinished")
    log = open(folder + "/log", errors="replace").read()
    rows, num = progress(log), len(read(folder + "/in.jsonl"))
    r = {"steps": {}, "size": {}, "per": None, "use": info["use"], "power": info.get("power"), "num": num, "info": info,
         "failed": [x for x in done if x["status"] == "failed"], "stopped": info["stopped"], "done": len(done), "united": united(log),
         "cut": len(done) < num, "run": None, "first": {kind(x["id"]): x for x in done if x["id"].endswith("-0")}}
    for x in done + left:
        if "size" in x:
            k = kind(x["id"])
            r["steps"][k] = r["steps"].get(k, 0) + x.get("num_scf_steps", 0)
            r["size"][k] = x["size"]
    if rows and rows[-1][4] and rows[-1][13] > rows[-1][12]:
        a, b, its = rows[-1][12], rows[-1][13], rows[-1][4]
        rows = [x for x in rows if x[0] <= b] or rows
        once = max(x[1] for x in rows)
        full = [x[0] for x in rows if x[1] >= 0.8 * once]
        lost, t = 0.0, a
        for x in rows:
            # the number at the end of each part, up to the last one: crystals come fast and leave slowly
            lost += max(0.0, x[0] - t) * (1 - min(x[1], once) / once)
            t = max(t, x[0])
        lost += max(0.0, b - t) * (1 - rows[-1][1] / once)
        cuts = [a, min(b, max(a, full[0])), min(b, full[-1]), b]
        parts = parts_of(rows, cuts)
        if parts[1][1]:
            lost = max(lost, sum(p[0] * (1 - min(1, p[1] / parts[1][1])) for p in (parts[0], parts[2]) if p[1] is not None))
        r.update({"parts": parts, "steady": (cuts[2] - cuts[1]) / parts[1][3] if parts[1][3] else None, "crystal": seconds_of(done)})
        # the whole program, only if all crystals are finished
        r["run"] = (info["end"] - info["start"]) / num if len(done) == num and info.get("end") else None
        r.update({"per": (b - a) / its, "its": its, "window": (a, b), "start": full[0] - a, "tail": b - full[-1], "lost": lost,
                  "error": 0.5 * lost / (b - a), "busy": 100 * rows[-1][5] / (b - a), "once": once, "device": rows[-1][9],
                  "host": rows[-1][11], "calls": [(m.group(1), float(m.group(2)) / its) for m in CALLS.finditer(log)],
                  "batches": [(m.group(1), int(m.group(2)) / its, int(m.group(3)) / its) for m in BATCHES.finditer(log)],
                  "eig": [float(x) / its for m in EIG_SECONDS.finditer(log) for x in m.groups()],
                  "no_core": sum(float(x) for x in NO_CORE.findall(log)) / its})
    return r


def enough(r, most):
    """True if copies of a crystal have a time in sirius.stream: also if the end was cut off, as for sirius.scf"""
    return bool(r and r["per"] and not r["failed"] and r["its"] >= min(3, most) * r["num"])


def work_scf(folder):
    """N processes of sirius.scf with the same crystal. per: average time of a process from the begin of its first SCF iteration
    to the end of the last one, divided by their number and by N. The other processes work all the time if all begin and end
    together. If not, the time is too short: half of the difference to all seconds with work of any process is in the error,
    and the spread of the processes, for one process that of its iterations"""
    if not os.path.exists(folder + "/info"):
        return {"per": None, "why": "never started", "problem": ""}
    info = json.load(open(folder + "/info"))
    job = folder + "/0/sirius.json"
    most = json.load(open(job))["parameters"]["num_dft_iter"] if os.path.exists(job) else 0
    res, num = info["results"], info["num"]
    r = {"per": None, "why": "", "problem": "", "num": num, "info": info, "hour": None, "last": None}
    failed = [x for x in res if x["status"] == "failed"]
    its = min([len(x["times"]) if x["begin"] else 0 for x in res] or [0]) if len(res) == num else 0
    if info["error"]:
        r["problem"] = "MPS can't be started: " + info["error"]
    elif failed:
        r["problem"] = "%i of %i calculations failed, the first: %s" % (len(failed), num, failed[0].get("reason", ""))
    elif any(x.get("unit") == "cpu" for x in res):
        r["problem"] = "NOT ON THE GPU"
    elif info["stopped"]:
        r["problem"] = "stopped: " + info["stopped"]
    elif its < min(3, most):
        x = min(res, key=lambda x: len(x["times"])) if res else None
        r["why"] = "no time: stopped after %.0f s with %i SCF iterations%s" % (
            x["end"] - x["start"], its, "" if x["begin"] else ", the start was not finished") if x else "never started"
    r["why"] = r["problem"] or r["why"]
    if r["why"]:
        return r
    t = [x["times"][its - 1] - x["begin"] for x in res]
    a, b = min(x["begin"] for x in res), max(x["times"][its - 1] for x in res)
    if num > 1:
        spread = deviation(t) / average(t)
    else:
        x = res[0]["times"][:its]
        x = [v - u for u, v in zip(x[:-1], x[1:])]
        spread = deviation(x) / average(x) if x else 0.0
    r.update({"per": average(t) / its / num, "its": its, "less": its < most and not any(x.get("converged") for x in res),
              "window": (a, b), "error": (spread ** 2 + (0.5 * ((b - a) / average(t) - 1)) ** 2) ** 0.5,
              "start": average(x["begin"] - x["start"] for x in res), "use": info["use"], "power": info.get("power")})
    ready = [x for x in res if x["status"] == "ok" and "energy" in x]
    if ready:
        r["last"] = ready[0]
        if len(ready) == num:
            r["hour"] = 3600 * num / average(x["end"] - x["start"] for x in ready)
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


def host_text(h):
    """sum of the resident memory, the same without pages which are counted several times, what the node has lost"""
    return "%.1f/%s/%.1f" % (h["rss"], text(h["pss"], "%.1f"), h["before"] - h["free"])


def ratio(a, b, *errors):
    """a / b with its error"""
    return "%.2f +- %.2f" % (a / b, a / b * sum(e * e for e in errors) ** 0.5)


def times_table(times):
    """where the time of the lists goes: times is a list of atoms, program, result of work_stream"""
    if not times:
        return
    print("\nParts of the runs of sirius.stream: until 80%% of the largest number of crystals at once are there, full, after the last time\n"
          "with so many. busy: use of the device threads in %%, cores: host cores with work of %i, its.: SCF iterations; GPU-s/SCF it. of\n"
          "the full part: easy crystals have more iterations in it than in the whole list" % times[0][2]["info"].get("cores", 0))
    print("%-5s %-24s %8s" % ("atoms", "", "before") + "".join(" | %-28s" % x for x in ("start", "full", "tail")) + " | %s" % "full:")
    print("%-5s %-24s %8s" % ("", "", "s") + " | %7s %6s %6s %6s" % ("s", "busy", "cores", "its.") * 3 + " | GPU-s/SCF it.")
    for name, program, x in times:
        print("%-5s %-24s %8.1f" % (name, program, x["window"][0]) + "".join(
            " | %7.1f %6s %6s %6i" % (p[0], text(p[1], "%.0f"), text(p[2], "%.1f"), p[3]) for p in x["parts"]) +
            " | %s" % text(x["steady"], "%.3f"))
    print("\nSeconds of one crystal in sirius.stream, average. For each SCF iteration: stages on the host, one thread for each crystal with\n"
          "--omp_threads=1, threads: mean number of them; device: its stack is on the device; waiting: for the device thread, queue: for a\n"
          "host thread, both also before the first and after the last iteration. Once: set-up, forces and stress, others (first and last copies, output)")
    print("%-5s %-24s" % ("atoms", "") + "".join(" %11s" % k for k in ITERATION) + " | %8s %8s %8s %8s %8s | %8s %8s %8s | %8s %8s" % (
        "host", "threads", "device", "waiting", "queue", "set-up", "forces", "others", "all", "set-up %"))
    for name, program, x in times:
        t = x["crystal"]
        if t:
            print("%-5s %-24s" % (name, program) + "".join(" %11.3f" % v for _, v in t["host"]) +
                  " | %8.3f %8s %8.3f %8.3f %8.3f | %8.2f %8.2f %8.2f | %8.1f %8.0f" % (
                      sum(v for _, v in t["host"]), text(t["threads"], "%.1f"), t["device"], t["wait"], t["queue"], t["setup"], t["forces"], t["other"], t["all"],
                      100 * t["setup"] / t["all"] if t["all"] else 0))


def whole_table(work):
    """whole calculations up to convergence"""
    base, code = work + "/whole", 0
    names = [x for x in WHOLE if os.path.exists("%s/scf/%s/info" % (base, x))]
    s = work_stream(base + "/stream")
    if not names:
        return 0
    done = {x["id"]: x for x in read(base + "/stream/out.jsonl")}
    print("\nWhole calculations up to convergence with start, forces and stress. seconds: average time of one sirius.scf while N work at\n"
          "the same time; GPU-s: this divided by N; SCF iterations of the same crystal in both programs, largest differences in Ha and bohr")
    print("%-13s %2s %8s %8s | %-15s %8s %8s %8s" % ("crystal", "N", "seconds", "GPU-s", "SCF stream, scf", "energy", "forces", "stress"))
    each, its = {}, {}
    for k in names:
        x, y = work_scf("%s/scf/%s" % (base, k)), done.get(k + "-0")
        z, d, status = x["last"] if x["per"] else None, (None,) * 3, ""
        if x["per"] and x["hour"] and z.get("converged"):
            each[k], its[k] = 3600 / x["hour"], len(z["times"])
        if x["problem"]:
            status = "PROBLEM: sirius.scf: " + x["problem"]
        elif k not in each:
            status = x["why"] or "sirius.scf: no convergence in the time"
        elif y is None:
            status = "sirius.stream is not finished in the time"
        elif y["status"] != "ok":
            status = "PROBLEM: sirius.stream: " + y.get("reason", y["status"])
        else:
            d = differences(y, z)
            status = "PROBLEM: other results" if any(a is not None and not a <= b for a, b in zip(d, LIMITS)) else ""
        code = code or status.startswith("PROBLEM")
        print("%-13s %2s %8s %8s | %7s %7s %8s %8s %8s  %s" % (
            k, x.get("num", "-"), text(each[k] * x["num"] if k in each else None, "%.1f"), text(each.get(k)),
            y.get("num_scf_steps", "-") if y else "-", its.get(k, "-"), *[text(a, "%.0e") for a in d], status))
    if not s:
        return code
    good = [x for x in done.values() if x["status"] == "ok" and kind(x["id"]) in each]
    failed = [x for x in done.values() if x["status"] == "failed"]
    if failed or s["stopped"]:
        code = 1
        print("PROBLEM: sirius.stream: %s" % (s["stopped"] or "%i crystals failed, the first: %s" % (len(failed), failed[0].get("reason", ""))))
    if not good:
        return code
    # all of its time: start and end of the program too
    wall = s["info"]["end"] - s["info"]["start"]
    scf = sum(each[kind(x["id"])] for x in good)
    print("sirius.stream: %i of %i crystals converged%s, %i at once, %.1f s from the start to the end of the program: %.2f GPU-s for each, "
          "%.0f per hour" % (len(good), s["num"], ", NOT FINISHED in the time" if s["cut"] else "", s.get("once", 0), wall,
                             wall / len(good), 3600 * len(good) / wall))
    print("sirius.scf:    %.1f s for the same crystals: %.2f GPU-s for each, %.0f per hour" % (scf, scf / len(good), 3600 * len(good) / scf))
    print("gain for whole calculations: %.2f; SCF iterations of each crystal: %.1f in sirius.stream, %.1f in sirius.scf" % (
        scf / wall, average(x["num_scf_steps"] for x in good), average(its[kind(x["id"])] for x in good)))
    if s["per"]:
        times_table([("", "whole calculations", s)])
    return code


def sizes_table(work):
    base, code, note, calls, times, batches, measured = os.path.join(work, "sizes"), 0, [], [], [], [], 0
    names = sorted(os.listdir(base))
    data = {}
    for name in names:
        c = json.load(open("%s/%s/class" % (base, name)))
        c["scf"] = {n: {k: work_scf("%s/%s/scf_%i/%s" % (base, name, n, k)) for k, _, _ in c["crystals"]} for n in c["ways"]}
        c["stack"] = {k: work_stream("%s/%s/stack/%s" % (base, name, k)) for k, _, _ in c["crystals"]}
        c["all"] = {x: work_stream("%s/%s/%s" % (base, name, x)) for x in ["stream"] + [x[0] for x in OTHERS]}
        data[name] = c
    print("\nThe same crystals, settings and SCF iterations in both programs, first geometry, two spins; GPU-s: seconds of the GPU for")
    print("one SCF iteration, the first one included, +- %. Forces, stress and the start of the program are NOT in these times.")
    print("sirius.stream: a list of copies of one crystal without forces and stress, all seconds from the first")
    print("to the last work of the GPU; N x sirius.scf: N processes with this crystal at the same time, 1: one process")
    print("k: k-points x spins, *: a coarser grid than for production in all programs; its.: SCF iterations; gain: sirius.stream")
    print("against the faster way to use sirius.scf; difference to sirius.scf after these iterations in Ha and bohr, from the list")
    print("with forces and stress")
    print("%-13s %5s %5s %5s %6s %4s | %-19s | %2s %-16s %-12s | %-13s | %s" % (
        "crystal", "atoms", "k", "bands", "waves", "its.", "copies, at once, GB", "N", "GPU-s: stream", "N x scf    1", "gain",
        "energy  forces  stress"))
    for name in names:
        c = data[name]
        for k, atoms, coarse in c["crystals"]:
            s, ways = c["stack"][k], [(n, c["scf"][n][k]) for n in c["ways"]]
            good = [(x["per"], x["error"], n) for n, x in ways if x["per"]]
            c.setdefault("best", {})[k] = min(good) if good and len(good) == len(ways) and enough(s, c["most"]) else None
            z = s["size"].get(k, {}) if s else {}
            whole = c["all"]["stream"]
            a, b = whole["first"].get(k) if whole else None, next((x["last"] for _, x in ways if x["per"] and x["last"]), None)
            same = a and b and a["status"] != "failed" and a["num_scf_steps"] == len(b["times"])
            print("%-13s %5i %5s %5s %6s %4i | %6s %4s %7s | %2i %-16s %-12s %-6s | %-13s | %s" % (
                k, atoms, "%i%s" % (z["kpoints"] * z["spins"], "*" if coarse else "") if z else "-", z.get("bands", "-"),
                z.get("plane_waves", "-"), c["most"], s["num"] if s else "-", "%.0f" % s["once"] if s and s["per"] else "-",
                "%.1f" % s["device"] if s and s["per"] else "-", c["ways"][0],
                "%.3f +- %.0f%%" % (s["per"], 100 * s["error"]) if s and s["per"] else "-",
                *(["%.3f +- %.0f%%" % (x["per"], 100 * x["error"]) if x["per"] else "-" for _, x in ways[:1]] +
                  ["%.3f" % x["per"] if x["per"] else "-" for _, x in ways[1:]] + ["", ""])[:2],
                ratio(c["best"][k][0], s["per"], c["best"][k][1], s["error"]) if c["best"][k] else "-",
                "  ".join("%6s" % text(x, "%.0e") for x in differences(a, b)) if same else ""))
            for n, x in ways:
                if x["why"] and not (x["why"] == "never started" and not c["scf"][c["ways"][0]][k]["per"]):
                    note.append("%s%s atoms, %s, %i x sirius.scf: %s" % ("PROBLEM: " if x["problem"] else "", name, k, n, x["why"]))
                    code = code or bool(x["problem"])
                elif x["per"] and x["less"]:
                    note.append("%s atoms, %s, %i x sirius.scf: the time is that of the first %i SCF iterations" % (name, k, n, x["its"]))
            for y, what in [(s, "%s in sirius.stream" % k)] + [(c["all"][z], "all in sirius.stream (%s)" % z) for z in c["all"]
                                                               if k == c["crystals"][0][0]]:
                if y and (y["failed"] or y["stopped"] or not y["per"]):
                    code = 1
                    note.append("PROBLEM: %s atoms, %s: %s" % (name, what, "stopped: " + y["stopped"] if y["stopped"] else
                                                               "%i crystals failed, the first: %s" % (
                                                                   len(y["failed"]), y["failed"][0].get("reason", ""))
                                                               if y["failed"] else "no SCF iteration in the time"))
                elif y and y["cut"]:
                    note.append("%s atoms, %s: not finished in the time, %i of %i crystals, %.1f SCF iterations of each" % (
                        name, what, y["done"], y["num"], y["its"] / float(y["num"])))
    print("\nSUMMARY by the number of atoms, one GPU: only crystals with a time in all ways, the same number of SCF iterations of each.\n"
          "Two different times. SCF ITERATIONS: only them, without start of the program, forces and stress. COMPLETE: from the start to the\n"
          "end of the program with forces and stress, for a calculation with this number of SCF iterations")
    print("%-5s %-34s | %-49s | %-35s | %4s %5s" % ("atoms", "", "SCF ITERATIONS", "COMPLETE", "use", "power"))
    print("%-5s %-34s | %8s %-15s %7s %-16s | %-15s %6s %-12s | %4s %5s" % (
        "", "", "its./", "GPU-s/it.", "J/it.", "gain", "GPU-s/run", "runs/", "gain", "%", "W"))
    print("%-5s %-34s | %8s %-15s %7s %-16s | %-15s %6s %-12s |" % ("", "", "GPU-s", "", "", "", "", "hour", ""))
    for name in names:
        c = data[name]
        s = c["all"]["stream"]
        used = [k for k, _, _ in c["crystals"] if c["best"].get(k)]
        note.append("%s atoms: %i of %i crystals have a time in all ways" % (name, len(used), len(c["crystals"])))
        if len(used) < min(4, len(c["crystals"])):
            note[-1] += ", without %s" % ", ".join(k for k, _, _ in c["crystals"] if k not in used)
        if not s or not s["per"]:
            continue
        # work of each crystal, as it was done by sirius.stream
        steps = {k: s["steps"].get(k, 0) for k in used}
        total = float(sum(steps.values())) or 1.0
        rows, label = [], {"stream": "sirius.stream", "stream_scf": "sirius.stream, only SCF"}
        for key in sorted(c["all"], key=lambda k: k != "stream_scf"):
            x = c["all"][key]
            program = label.get(key) or "  " + short(x["info"]["options"]) if x else ""
            if x and x["per"]:
                only = key == "stream_scf"
                rows.append([program, x["per"] if only else None, None if only else x["run"], x["error"], x["use"], x["power"],
                             "%i crystals, %i at once; %.1f s before the GPU works, then %.1f s, in them start %.1f s, tail %.1f s, "
                             "%.0f%% lost; device thread busy %.0f%%, device %.1f GB%s" %
                             (x["num"], x["once"], x["window"][0], x["window"][1] - x["window"][0], x["start"], x["tail"],
                              100 * x["lost"] / (x["window"][1] - x["window"][0]), x["busy"], x["device"], x["united"]) +
                             ("; NOT FINISHED" if x["cut"] else ""), x["info"]["host"]])
                if x["calls"]:
                    calls.append((name, program.strip(), x["calls"]))
                if x["batches"]:
                    batches.append((name, program.strip(), x))
                times.append((name, program.strip(), x))
        one = c["all"]["stream_1"]
        if s["calls"] and one and one["calls"] and not s["cut"] and not one["cut"]:
            # the same work: 1 if calls of two stacks at once do not slow each other down, 2 if they gain nothing
            b = dict(one["calls"])
            calls.append((name, "  two stacks / one", [(k, t / b[k]) for k, t in s["calls"] if b.get(k)]))
        for key in list(c["all"])[1:]:
            if not c["all"][key]:
                continue
            a, b = ({x["id"]: x for x in read("%s/%s/%s/out.jsonl" % (base, name, y))} for y in ("stream", key))
            same = [k for k in a if k in b and "energy" in a[k] and "energy" in b[k] and a[k]["num_scf_steps"] == b[k]["num_scf_steps"]]
            d = {k: abs(a[k]["energy"] - b[k]["energy"]) for k in same}
            bad = sorted((k for k in same if d[k] > LIMITS[0]), key=lambda k: -d[k])
            note.append("%s atoms, %s: %i crystals with the same number of SCF iterations, largest difference of the energy "
                        "%.1e Ha%s" % (name, short(c["all"][key]["info"]["options"]) or "only SCF", len(same), max(d.values()) if d else 0,
                                       ", above %.0e: %s" % (LIMITS[0], ", ".join("%s %.1e" % (k, d[k]) for k in bad)) if bad else ""))
        if used:
            x = {k: c["stack"][k] for k in used}
            per = sum(n * x[k]["per"] for k, n in steps.items()) / total
            rows.insert(0, ["sirius.stream, only SCF, one by one", per, None, sum(
                n * x[k]["per"] * x[k]["error"] for k, n in steps.items()) / total / per, None, None,
                "%i lists with copies of one crystal, %s copies" % (len(used), ", ".join(str(x[k]["num"]) for k in used)), None])
        scf = []
        for n in c["ways"]:
            x = {k: c["scf"][n][k] for k in used}
            if not used:
                continue
            per = sum(m * x[k]["per"] for k, m in steps.items()) / total
            e = sum((m * x[k]["per"] * x[k]["error"]) ** 2 for k, m in steps.items()) ** 0.5 / total / per
            weight = {k: m * x[k]["per"] for k, m in steps.items()}
            mean = [None if any(x[k][y] is None for k in used) else sum(weight[k] * x[k][y] for k in used) / sum(weight.values())
                    for y in ("use", "power")]
            hour = 1 / average(1 / x[k]["hour"] for k in used) if all(x[k]["hour"] for k in used) else None
            worst = max((x[k]["info"]["host"] for k in used), key=lambda h: h["rss"])
            scf.append(["%i x sirius.scf" % n, per, 3600 / hour if hour else None, e] + mean + ["%i crystals, start %.1f s" % (
                len(used), average(x[k]["start"] for k in used)), worst])
        best = min(scf, key=lambda x: x[1]) if scf else None
        fast = min([x for x in scf if x[2]], key=lambda x: x[2]) if any(x[2] for x in scf) else None
        measured += bool(best)
        for x in rows + scf:
            program, per, run, e, use, power, more, host = x
            mine = x not in scf
            print("%-5s %-35s| %8s %-15s %7s %-16s | %-15s %6s %-12s | %4s %5s  %s%s" % (
                name, program + (" <" if x is best else ""), "%.2f" % (1 / per) if per else "",
                "%.3f +- %.0f%%" % (per, 100 * e) if per else "", text(per * power if power else None, "%.0f") if per else "",
                ratio(best[1], per, e, best[3]) if mine and per and best else "",
                "%.2f%s" % (run, " +- %.0f%%" % (100 * e) if mine else "") if run else "", "%.0f" % (3600 / run) if run else "",
                "%.2f" % (fast[2] / run) if mine and run and fast else "", text(use, "%.0f"), text(power, "%.0f"),
                more, "; host %s GB" % host_text(host) if host else ""))
    print("  <: the faster way to use sirius.scf for SCF iterations; gain: sirius.stream against the faster way for the same time\n"
          "  SCF ITERATIONS: sirius.stream, only SCF: forces and stress are switched off; all seconds from the first to the last work of the\n"
          "  GPU. sirius.scf: from the begin of the first to the end of the last SCF iteration\n"
          "  COMPLETE: both programs with their start, forces and stress. sirius.stream: seconds of the whole list / crystals; sirius.scf:\n"
          "  average time of a process / N. A real calculation has more SCF iterations, see the table of whole calculations\n"
          "  start and tail of the lists are in both times of sirius.stream, a long list does not have them: lost is their part without\n"
          "  crystals or with less work for the device thread, half of it is in the error. Error of sirius.scf: spread of the processes, and\n"
          "  half of the time in which not all of them work\n"
          "  no error has the deviation of the machine from run to run\n"
          "  use: a kernel is on the GPU, it can be a small one (nvidia-smi); SM active, FP64 active and use of the memory are in the\n"
          "  table of the GPU Saturation Scorer under the same names; J: energy of the GPU\n"
          "  host: largest resident memory (VmRSS) of all processes, without counting a page twice (Pss), decrease of the free memory of\n"
          "  the NUMA node")
    if calls:
        kinds = [k for k in dict.fromkeys(k for _, _, x in calls for k, _ in x)]
        print("\nGPU-s for one SCF iteration by kind of call in sirius.stream, sum over the stacks; between: a stack has no work on the GPU;\n"
              "two stacks / one: 1 if calls of both at once do not slow each other down, 2 if they gain nothing")
        print("%-5s %-24s" % ("atoms", "") + "".join(" %11s" % k for k in kinds))
        for name, program, x in calls:
            print("%-5s %-24s" % (name, program) + "".join(" %11s" % text(dict(x).get(k), "%.4f") for k in kinds))
    if batches:
        sizes = [k for k in ("32", "128", "256", "512", "1024", "any") if any(k == y[0] for _, _, x in batches for y in x["batches"])]
        print("\nEigen-solver for one SCF iteration: matrices / calls of the library by the size after padding, up to n; then seconds of\n"
              "the device threads: questions for the work space, calls of the library, waiting; last: ready to run, but without a core")
        print("%-5s %-24s" % ("atoms", "") + "".join(" %15s" % ("n %s" % k) for k in sizes) + " %10s %8s %8s %8s" % (
            "questions", "calls", "waiting", "no core"))
        for name, program, x in batches:
            b = {k: "%.1f / %.2f" % (m, c) for k, c, m in x["batches"]}
            print("%-5s %-24s" % (name, program) + "".join(" %15s" % b.get(k, "-") for k in sizes) + " %10s %8s %8s %8.4f" % (
                tuple("%.4f" % y for y in x["eig"]) + (x["no_core"],) if len(x["eig"]) == 3 else ("-", "-", "-", x["no_core"])))
    times_table(times)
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
            folder = os.path.join(base, x, name)
            if not os.path.exists(folder + "/info"):
                continue
            info = json.load(open(folder + "/info"))
            res = info["results"]
            good = [y for y in res if len(y["times"]) > 1]
            status = "FAILED" if any(y["status"] == "failed" for y in res) else "MPS can't be started" if info["error"] else \
                "NOT ON THE GPU" if any(y.get("unit") == "cpu" and y["times"] for y in res) else \
                "STOPPED: " + info["stopped"] if info["stopped"] else "less than two iterations in the time" if not good else ""
            code = code or bool(status) and not status.startswith("less")
            e = next((y["energy"] for y in res if "energy" in y), None)
            if name == "scf_1" and None not in (e, energy):
                status += "energy after the same number of iterations: difference to sirius.stream %.1e Ha" % abs(energy - e)
            per = average(interval(y) for y in good)
            print("%-9s %-26s %9i %11s %8s %8s %8s %9.1f  %s" %
                  (x, "%i x sirius.scf" % info["num"], sum(len(y["times"]) for y in res), text(per / info["num"] if per else None),
                   text(info.get("use"), "%.0f"), text(average(y["begin"] - y["start"] for y in good if y["begin"]), "%.1f"),
                   text(info.get("device_peak"), "%.1f"), info["host_peak"], status))
    return code


def tables(work):
    code = 0
    if os.path.isdir(work + "/sizes"):
        code = sizes_table(work)
    code = whole_table(work) or code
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
