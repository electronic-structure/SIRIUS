#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Use of the GPUs in the runs of gh200_node.sh, from the numbers of gssr-record (GPU Saturation Scorer of CSCS).

gh200_gssr.py check FOLDER              which metrics are recorded?
gh200_gssr.py table FOLDER MARKS        mean values for each run
gh200_gssr.py cut FOLDER MARKS RUN OUT  only the seconds of this run, for gssr-analyze
gh200_gssr.py busiest FOLDER OUT [T0 T1]  only the GPU with the most work, or only its seconds T0 to T1, for a run on one
                                        GPU without MARKS: gssr-record takes all GPUs of the node
gh200_gssr.py clean FOLDER              repair the results and keep only known entries in the description of the job

A line of MARKS is: seconds since 1970, "start" or "end", number of the GPU, name of the run.
"""
import csv, glob, json, os, re, sys
from datetime import datetime

# title, metric, factor, digits
COLUMNS = [("GPU use", "DEV_GPU_UTIL", 1, 0), ("SM act.", "PROF_SM_ACTIVE", 100, 0),
           ("SM occ.", "PROF_SM_OCCUPANCY", 100, 1), ("FP64", "PROF_PIPE_FP64_ACTIVE", 100, 1),
           ("DRAM", "PROF_DRAM_ACTIVE", 100, 1), ("C2C out", "PROF_C2C_TX_ALL_BYTES", 1e-9, 2),
           ("C2C in", "PROF_C2C_RX_ALL_BYTES", 1e-9, 2), ("power", "DEV_POWER_USAGE", 1, 0)]
UNITS = ["%", "%", "%", "%", "%", "GB/s", "GB/s", "W"]
# number of complete seconds which are needed for a mean value
FEWEST = 3
# a run of this length must have them
LONG = 10


def column(metric):
    return "DCGM_FI_%s_avg" % metric


def files(folder):
    r = sorted(glob.glob(os.path.join(folder, "*", "step_*", "proc_*.csv")))
    if not r:
        sys.exit("GSSR: nothing was recorded")
    return r[-1], r[-1][:-4] + ".meta.txt"


def read_meta(name):
    """description of the job. gssr-record does not mask quotes in the command line, then it is not valid JSON."""
    text = open(name).read()
    try:
        return json.loads(text)
    except ValueError:
        return dict(re.findall(r'^ *"([a-z_-]+)": "([^"]*)",?$', text, re.M))


def read(folder):
    """list of (seconds since 1970, GPU, {metric: value or None}) and the names of the metrics in the file"""
    name, meta = files(folder)
    try:
        date = read_meta(meta)["date"]
        # the zone has no colon, the seconds are complete ones: the time is known up to one second
        begin = datetime.strptime(date, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except (OSError, ValueError, KeyError):
        sys.exit("GSSR: the time of the recording is not known")
    rows = []
    with open(name) as f:
        table = csv.DictReader(f)
        for r in table:
            try:
                value = {m: float(r[column(m)]) if r.get(column(m)) else None for _, m, _, _ in COLUMNS}
                rows.append((begin + float(r["timestamp"]), int(r["gpuId"]), value))
            except (TypeError, ValueError):
                pass  # the last line of a stopped program
        header = table.fieldnames or []
    return rows, header


def runs_of(name):
    """list of (name, GPU, start, end) in the order of the start"""
    r, is_open = [], {}
    for line in open(name) if os.path.exists(name) else []:
        x = line.rstrip("\n").split(" ", 3)
        try:
            t, gpu = float(x[0]), int(x[2])
            if x[1] == "start":
                is_open[gpu, x[3]] = len(r)
                r.append([x[3], gpu, t, None])
            elif x[1] == "end" and (gpu, x[3]) in is_open:
                r[is_open.pop((gpu, x[3]))][3] = t
        except (ValueError, IndexError):
            pass
    # a run which was killed has no end
    return [tuple(x) for x in r if x[3] is not None]


def means(rows, gpu, start, end):
    """mean values and number of complete seconds. A row belongs to the second before its time; the clock of the table
    can be late by one second."""
    inside = [v for t, g, v in rows if g == gpu and t - 1.5 >= start and t + 1 <= end]
    r = []
    for _, m, _, _ in COLUMNS:
        x = [v[m] for v in inside if v[m] is not None]
        r.append((sum(x) / len(x) if x else None, len(x)))
    return r, len(inside)


def joined(rows, runs):
    """all parts of a run with the same name as one line"""
    r = {}
    for name, gpu, start, end in runs:
        x = r.setdefault((name, gpu), [0, 0, [[0, 0] for _ in COLUMNS]])
        values, count = means(rows, gpu, start, end)
        x[0] += end - start
        x[1] += count
        for s, (value, n) in zip(x[2], values):
            s[0] += (value or 0) * n
            s[1] += n
    return [(name, gpu, s, count, [(a / n if n else None, n) for a, n in v]) for (name, gpu), (s, count, v) in r.items()]


def line(name, gpu, seconds, count, values, few):
    cells = []
    for (value, n), (_, _, factor, digits) in zip(values, COLUMNS):
        # a star: the value is missing in more than 10% of the seconds
        cells.append("-" if value is None else "%.*f%s" % (digits, value * factor, "*" if n < 0.9 * count else ""))
    text = " ".join("%8s" % c for c in cells)
    if few:
        # seconds are missing although the run was long enough
        text = "too short" if seconds < LONG else "NO DATA"
    print("%-71s %4s %6.0f %5s %s" % (name[:71], gpu, seconds, count, text))


def header():
    print("%-71s %4s %6s %5s %s" % ("", "", "", "used", " ".join("%8s" % t for t, _, _, _ in COLUMNS)))
    print("%-71s %4s %6s %5s %s" % ("run", "GPU", "s", "s", " ".join("%8s" % u for u in UNITS)))


def check(folder):
    rows, _ = read(folder)
    if not rows:
        print("GSSR: gssr-record has written no values")
        return 1
    missing = [t for t, m, _, _ in COLUMNS if all(v[m] is None for _, _, v in rows)]
    print("GSSR: works, %i GPUs%s" % (len({g for _, g, _ in rows}),
                                     ", but no values of: " + ", ".join(missing) if missing else ", all metrics"))
    return len(missing) == len(COLUMNS)


def table(folder, marks):
    rows, names = read(folder)
    runs = runs_of(marks)
    if not rows or not runs:
        print("GSSR: %s" % ("no runs are marked" if rows else "no values were recorded"))
        return 1
    header()
    groups = [("sirius.stream and sirius.scf, each on one module", "compare: "),
              ("one long list, one and four modules", "node: "), ("trials before the runs of sirius.scf", "trial: "),
              ("private cells", "larger cells: "),
              ("other runs", "")]
    done = set()
    notes = []
    sizes = [r for r in runs if r[0].startswith("size: ")]
    if sizes:
        print("classes of the number of atoms, only the time with SCF iterations")
    for name, gpu, seconds, count, values in joined(rows, sizes):
        line("  " + name[6:], gpu, seconds, count, values, count < FEWEST)
    runs = [r for r in runs if r not in sizes]
    for title, prefix in groups:
        mine = [i for i, r in enumerate(runs) if i not in done and r[0].startswith(prefix)]
        # by GPU and time; the runs on all modules stay together
        mine.sort(key=lambda i: ((runs[i][0][:9] != "node: one", runs[i][0]) if prefix == "node: " else (),
                                 runs[i][1:3]))
        done.update(mine)
        if mine:
            print(title)
        by_name, expected = {}, {}
        for i in mine:
            name, gpu, start, end = runs[i]
            by_name.setdefault(name, [])
            expected[name] = expected.get(name, 0) + 1
            values, count = means(rows, gpu, start, end)
            few = count < FEWEST
            line("  " + name[len(prefix):], gpu, end - start, count, values, few)
            if few:
                if end - start >= LONG:
                    notes.append("%s, GPU %i: nothing was recorded" % (name, gpu))
                continue
            by_name[name].append((end - start, count, values))
            lost = [t for (t, _, _, _), (v, _) in zip(COLUMNS, values) if v is None]
            if lost:
                notes.append("%s, GPU %i: no values of %s" % (name, gpu, ", ".join(lost)))
            use, active = values[0][0], values[1][0]
            if use is not None and active is not None and use > 5 and active == 0:
                notes.append("%s, GPU %i: SM act. is 0 on a GPU in use, the profiling metrics are probably WRONG" %
                             (name, gpu))
        for name, x in by_name.items():
            if prefix == "node: " and len(x) > 1:
                mean = []
                for k in range(len(COLUMNS)):
                    y = [v[k] for _, _, v in x if v[k][0] is not None]
                    # a star if a GPU is not in the mean value
                    mean.append((sum(v for v, _ in y) / len(y) if y else None,
                                 min(n for _, n in y) if len(y) == expected[name] else 0))
                line("  %s, mean" % name[len(prefix):], "all", max(s for s, _, _ in x), min(n for _, n, _ in x), mean,
                     False)
    never = [(t, m) for t, m, _, _ in COLUMNS if all(v[m] is None for _, _, v in rows)]
    print("GPU use: like nvidia-smi, a kernel was running. SM act.: units with work. SM occ.: part of the possible")
    print("threads.")
    print("FP64: time in which the units for double precision start instructions. DRAM: transfers of the device memory.")
    print("C2C: between host and device, seen from the GPU. used s: complete seconds in the mean values; too short: less")
    print("than %i of them. -: no value, *: no value in more than 10%% of the seconds or for a GPU." % FEWEST)
    for t, m in never:
        why = "this DCGM does not know it" if column(m) not in names else "DCGM has given no value in the whole job"
        print("MISSING in all runs: %s, %s" % (t, why))
    lost_all = [t for t, _ in never]
    for n in notes:
        head, _, lost = n.partition(": no values of ")
        lost = [x for x in lost.split(", ") if x and x not in lost_all]
        if lost or not _:
            print("CHECK: " + (head + ": no values of " + ", ".join(lost) if _ else n))
    # is GPU 0 of nvidia-smi and CUDA also GPU 0 of DCGM? Only one GPU has work in this run.
    for name, gpu, start, end in runs:
        if name == "node: one module":
            use = {g: means(rows, g, start, end)[0][0][0] or 0 for g in {g for _, g, _ in rows}}
            best = max(use, key=use.get)
            if means(rows, gpu, start, end)[1] >= FEWEST and use[best] > use.get(gpu, 0) + 10:
                print("CHECK: GPU %i should have worked in the run on one module, DCGM has seen work on GPU %i: the numbers"
                      % (gpu, best))
                print("       of the GPUs are different in CUDA and DCGM, the lines of the table are MIXED UP")
    return 0


KEPT = ("gssr-record-version", "date", "cluster", "jobid", "jobname", "nnodes", "ntasks", "ngpus", "step_nnodes",
        "step_ntasks")


def write_meta(name, d, executable, arguments):
    d = {k: v for k, v in d.items() if k in KEPT}
    d.update({"executable": executable, "arguments": arguments})
    with open(name, "w") as f:
        json.dump(d, f, indent=4)
        f.write("\n")


def clean(folder):
    """the recorder runs next to the script and not around it, its own command line is not interesting. If it was stopped by a
    signal the last second is there twice, gssr-analyze does not accept this."""
    name, meta = files(folder)
    lines, seen = [], set()
    for text in open(name):
        key = tuple(text.split(",", 2)[:2])
        if key not in seen and text.endswith("\n"):
            seen.add(key)
            lines.append(text)
    with open(name, "w") as f:
        f.writelines(lines)
    write_meta(meta, read_meta(meta), "gh200_node.sh", "")
    return 0


def cut(folder, marks, run, out):
    name, meta = files(folder)
    rows, _ = read(folder)
    mine = [r for r in runs_of(marks) if r[0] == run]
    if not mine or not rows:
        print("GSSR: the run '%s' is not in the recording" % run)
        return 1
    d = read_meta(meta)
    begin = datetime.strptime(d["date"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    first = int(min(r[2] for r in mine) - begin)
    last = int(max(r[3] for r in mine) - begin) + 1
    d["executable"], d["arguments"] = "sirius.stream", "one process on each GPU, a part of a recording of gh200_node.sh"
    copy_part(folder, out, first, last, {r[1] for r in mine}, d)
    return 0


def copy_part(folder, out, first, last, gpus, d):
    """seconds first to last of these GPUs, with a new begin of the time"""
    name, _ = files(folder)
    begin = datetime.strptime(d["date"], "%Y-%m-%dT%H:%M:%S%z")
    target = os.path.join(out, os.path.relpath(name, folder))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(name) as f, open(target, "w") as g:
        g.write(f.readline())
        for text in f:
            t, gpu, rest = text.split(",", 2)
            if first < int(t) <= last and int(gpu) in gpus:
                g.write("%i,%s,%s" % (int(t) - int(first), gpu, rest))
    d["date"] = datetime.fromtimestamp(begin.timestamp() + first, begin.tzinfo).strftime("%Y-%m-%dT%H:%M:%S%z")
    write_meta(target[:-4] + ".meta.txt", d, d.get("executable", ""), d.get("arguments", ""))


def busiest(folder, out, t0="0", t1="1e9"):
    rows, _ = read(folder)
    if not rows:
        print("GSSR: no values were recorded")
        return 1
    begin = datetime.strptime(read_meta(files(folder)[1])["date"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    t0, t1 = float(t0), min(float(t1), max(r[0] for r in rows) - begin)
    work = {}
    for _, gpu, v in rows:
        work[gpu] = work.get(gpu, 0) + (v["DEV_GPU_UTIL"] or 0)
    gpu = max(work, key=work.get)
    header()
    # the same rows as in the copy
    values, count = means([r for r in rows if t0 < r[0] - begin <= t1], gpu, 0, float("inf"))
    line("seconds %.0f to %.0f" % (t0, t1), gpu, t1 - t0, count, values, count < FEWEST)
    copy_part(folder, out, t0, t1, {gpu}, read_meta(files(folder)[1]))
    return 0


if __name__ == "__main__":
    commands = {"check": (check, 1, 1), "table": (table, 2, 2), "cut": (cut, 4, 4), "clean": (clean, 1, 1),
                "busiest": (busiest, 2, 4)}
    call, fewest, most = commands.get(sys.argv[1] if len(sys.argv) > 1 else "", (None, 0, 0))
    if not call or not fewest <= len(sys.argv) - 2 <= most:
        sys.exit(__doc__)
    sys.exit(call(*sys.argv[2:]))
