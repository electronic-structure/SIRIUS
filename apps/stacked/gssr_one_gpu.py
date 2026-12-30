#!/usr/bin/env python3
"""gssr_one_gpu.py IN OUT [T0 T1]: copy the data of gssr-record, only the busiest GPU of each file, optionally only seconds T0..T1."""
import csv, os, shutil, sys

src, dst = sys.argv[1:3]
t0, t1 = map(float, sys.argv[3:5]) if len(sys.argv) > 4 else (0, float("inf"))
for folder, _, files in os.walk(src):
    out = os.path.join(dst, os.path.relpath(folder, src))
    os.makedirs(out, exist_ok=True)
    for name in files:
        if not name.endswith(".csv"):
            shutil.copy(os.path.join(folder, name), out)
            continue
        rows = list(csv.DictReader(open(os.path.join(folder, name))))
        util = {}
        for r in rows:
            util[r["gpuId"]] = util.get(r["gpuId"], 0) + float(r["DCGM_FI_DEV_GPU_UTIL_avg"])
        gpu = max(util, key=util.get)
        keep = [r for r in rows if r["gpuId"] == gpu and t0 <= float(r["timestamp"]) <= t1]
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(keep)
        mean = lambda k: sum(float(r[k]) for r in keep) / len(keep)
        print("%s: GPU %s, %i samples, util %.0f%%, SM active %.0f%%, SM occupancy %.0f%%, fp64 %.1f%%, DRAM %.1f%%, %.0f W" % (
            name, gpu, len(keep), mean("DCGM_FI_DEV_GPU_UTIL_avg"), 100 * mean("DCGM_FI_PROF_SM_ACTIVE_avg"),
            100 * mean("DCGM_FI_PROF_SM_OCCUPANCY_avg"), 100 * mean("DCGM_FI_PROF_PIPE_FP64_ACTIVE_avg"),
            100 * mean("DCGM_FI_PROF_DRAM_ACTIVE_avg"), mean("DCGM_FI_DEV_POWER_USAGE_avg")))
