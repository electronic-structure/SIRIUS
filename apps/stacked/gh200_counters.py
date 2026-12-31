#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""What limits the kernels of the stacked engine: counters of the GPU, read by ncu (Nsight Compute, a part of CUDA).

  gh200_counters.py TEST_BIN FOLDER SECONDS

TEST_BIN is test_stacked_backend for CUDA, FOLDER takes the temporary files, all runs together stop after SECONDS. This
is only for information: if ncu is missing or not allowed to read the counters, one line says so. The exit code is
always 0. ncu repeats each launch several times, and the launches run alone: only the numbers of one kernel mean
something, not the sum over the kernels.
"""

import csv, glob, os, re, shlex, shutil, signal, subprocess, sys, time

# versions of the kernels, box, bands, k-points; each run is short, the important ones come first
RUNS = (("planes", 45, 60, 16), ("planes", 72, 200, 4), ("planes_general", 45, 60, 16), ("planes_general", 72, 200, 4))
# MB of the GPU for the test. ncu saves all memory which a kernel could change and restores it before each repetition. With the
# usual 85% of the GPU there is no room for the copy on the device, it goes to the host for each kernel.
MEMORY = 6000
KERNELS = ".*(Plane_|Fft_plane_|Fft_yz_|[Gg][Ee][Mm][Mm]).*"
STALLS = {"long_scoreboard": "device memory or L1", "short_scoreboard": "shared memory", "barrier": "barrier",
          "math_pipe_throttle": "arithmetic units busy", "mio_throttle": "memory queue full", "wait": "fixed latency",
          "no_instruction": "no instruction", "imc_miss": "constants", "not_selected": "other warp was taken",
          "selected": "works", "dispatch_stall": "dispatch", "lg_throttle": "L1 queue full"}
METRICS = {"time": "gpu__time_duration.sum",
           "bytes": "dram__bytes.sum",
           "dram": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
           "warps": "sm__warps_active.avg.per_cycle_active",
           "active": "sm__cycles_active.avg",
           "elapsed": "sm__cycles_elapsed.avg",
           "inst": "sm__inst_executed.avg",
           "dp": "sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active",
           "conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.avg"}
STALL_METRIC = "smsp__average_warps_issue_stalled_%s_per_issue_active.ratio"


def find_ncu():
    folders = [os.path.join(os.environ[v], "bin") for v in ("CUDA_HOME", "CUDA_ROOT", "CUDA_PATH") if os.environ.get(v)]
    if shutil.which("nvcc"):
        folders.append(os.path.dirname(os.path.realpath(shutil.which("nvcc"))))
    names = [shutil.which("ncu")] + [os.path.join(f, "ncu") for f in folders]
    for f in folders:
        names += sorted(glob.glob(os.path.join(f, "..", "nsight-compute*", "ncu")), reverse=True)
    return next((n for n in names if n and os.access(n, os.X_OK)), None)


def existing(ncu, metrics, folder):
    """Not every GPU and version of ncu has all metrics, and one unknown name stops the measurement."""
    try:
        out = subprocess.run(shlex.split(os.environ.get("LAUNCH", "")) + [ncu, "--query-metrics"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=30, env=dict(os.environ, HOME=folder, TMPDIR=folder))
        words = set(re.findall(r"[a-z0-9]\w*__\w+", out.stdout.decode(errors="replace")))
    except (OSError, subprocess.TimeoutExpired):
        words = set()
    # the names in this list have no .sum, .avg or .ratio at the end
    good = [m for m in metrics if m.split(".")[0] in words]
    if not good:
        return metrics
    if len(good) < len(metrics):
        print("not in the list of ncu: " + ", ".join(m for m in metrics if m not in good))
    return good


def number(row, name):
    try:
        return float(row[name].replace(",", ""))
    except (KeyError, ValueError, AttributeError):
        return float("nan")


def table(label, name):
    """Print the longest launch of each kernel."""
    lines = [x for x in open(name, errors="replace") if not x.startswith("==")]
    first = next((i for i, x in enumerate(lines) if x.startswith('"ID"')), None)
    if first is None:
        return False
    best = {}
    for row in csv.DictReader(lines[first:]):
        kernel = re.sub(r"\((int|bool)\)|sirius::stacked::gpu::", "", row.get("Kernel Name") or "").replace(", ", ",")
        m = re.search(r"(Fft_|Plane_)\w+(<[^<>()]*>)?", kernel)
        kernel = m.group(0) if m else kernel.split("(")[0][-36:]
        t = number(row, METRICS["time"])
        # the second line has the units
        if t > 0 and (kernel not in best or t > number(best[kernel], METRICS["time"])):
            best[kernel] = row
    for kernel, row in sorted(best.items(), key=lambda x: -number(x[1], METRICS["time"])):
        v = {k: number(row, m) for k, m in METRICS.items()}
        stalls = {k: number(row, STALL_METRIC % k) for k in STALLS}
        stalls = {k: x for k, x in stalls.items() if x > 0}
        total = sum(stalls.values()) or 1
        most = sorted(stalls.items(), key=lambda x: -x[1])[:5]
        print("%-22s %-36s %8.3f %6.2f %5.0f%% %7.1f %5.0f%% %6.2f %5.0f%% %8.2f  %s" %
              (label, kernel, v["time"] * 1e-6, v["bytes"] / v["time"] * 1e-3,
               v["dram"], v["warps"], 100 * v["active"] / v["elapsed"], v["inst"] / v["active"], v["dp"],
               v["conflicts"] / v["active"], ", ".join("%s %.0f%%" % (STALLS[k], 100 * x / total) for k, x in most)))
    return len(best) > 0


def run_ncu(ncu, options, test, env, folder, limit):
    """Run the test with ncu. Return the lines of the output of both, the exit code, None if the time was over."""
    out, text = os.path.join(folder, "counters.csv"), os.path.join(folder, "counters.txt")
    if os.path.exists(out):
        os.remove(out)
    command = shlex.split(os.environ.get("LAUNCH", "")) + [
        ncu, "--csv", "--page", "raw", "--print-fp", "--print-units", "base"]
    command += [out if x == "OUT" else x for x in options] + test
    code = None
    with open(text, "w") as f:
        p = subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = p.wait(limit)
        except subprocess.TimeoutExpired:
            for s in (signal.SIGINT, signal.SIGKILL):
                try:
                    os.killpg(p.pid, s)
                    p.wait(4)
                    break
                except (subprocess.TimeoutExpired, ProcessLookupError):
                    pass
    if not os.path.exists(out):
        os.rename(text, out)
    return [x.strip() for n in (out, text) if os.path.exists(n) for x in open(n, errors="replace")], code


def main():
    test, folder, seconds = sys.argv[1], os.path.abspath(sys.argv[2]), float(sys.argv[3])
    ncu = find_ncu()
    if ncu is None:
        print("no counters: ncu is not in this installation of CUDA")
        return
    end = time.time() + seconds
    metrics = list(METRICS.values()) + [STALL_METRIC % k for k in STALLS]
    good = existing(ncu, metrics, folder)
    # The first way measures only our kernels, each once for each size of a launch. If it finds nothing, the next one does the
    # same without the metrics which ncu does not know, and the last one takes the first launches of the program, whatever
    # they are, and writes to the screen instead of a file.
    ways = [["--log-file", "OUT", "--kernel-name-base", "demangled", "--kernel-name", "regex:" + KERNELS, "--filter-mode",
             "per-launch-config", "--launch-count", "1", "--metrics", ",".join(m)]
            for m in ([metrics] if len(good) == len(metrics) else [metrics, good])]
    ways.append(["--launch-count", "60", "--metrics", ",".join(good)])
    header = False
    for method, box, bands, kpoints in RUNS:
        # ncu keeps a lock and settings of the user in these folders
        env = dict(os.environ, SIRIUS_STACKED_FFT=method, SIRIUS_STACKED_GPU_MEMORY=str(MEMORY), TMPDIR=folder,
                   HOME=folder)
        command = [test, "--no_tests", "--bench", "--crystals=1", "--repeat=1", "--kpoints=%i" % kpoints,
                   "--box=%i" % box, "--bands=%i" % bands]
        while ways:
            limit = min(end - time.time() - 8, seconds / 2)
            if limit < 10:
                print("no time left for the other runs")
                return
            start = time.time()
            lines, code = run_ncu(ncu, ways[0], command, env, folder, limit)
            if not header and any(x.startswith('"ID"') for x in lines):
                header = True
                print("the longest launch of each kernel; DP: use of the units for double precision; conflicts: those of "
                      "banks\nin shared memory per cycle; then: what the warps do or wait for")
                print("%-22s %-36s %8s %6s %6s %7s %6s %6s %6s %8s" %
                      ("version, box", "kernel", "ms", "TB/s", "of max", "warps", "SM on", "IPC", "DP", "conflicts"))
            # one line for each kernel when it is ready
            count = sum("Profiling" in x and x.startswith("==PROF==") for x in lines)
            print("%s, box %i: %i launches were measured in %.0f s" % (method, box, count, time.time() - start))
            if table("%s, %i" % (method, box), os.path.join(folder, "counters.csv")):
                break
            why = [x for x in lines if x.startswith("==ERROR==")] or [x for x in lines if x.startswith("==WARNING==")]
            print("no counters: " + ("stopped after %.0f s" % limit if code is None else
                                     why[0][:200] if why else "ncu has ended with code %s" % code))
            # not the lines of the table: they have the name of the host
            own = [x for x in lines if x.startswith(("==", '"ID"', "No ", "Available")) or re.match(r"\d+\. ", x)]
            for x in own[:6] + own[6:][-6:]:
                print("  ncu: " + x.replace(folder, "WORK")[:160])
            if why and why[0].startswith("==ERROR==") and "ERR_NVGPUCTRPERM" in why[0]:
                return
            ways.pop(0)
        if not ways:
            return


try:
    main()
except Exception as e:
    print("no counters: %s: %s" % (type(e).__name__, e))
