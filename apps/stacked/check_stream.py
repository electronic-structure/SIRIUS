#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Checks of the program sirius.stream.

  accuracy    energy, forces and stress against sirius.scf (reference is computed once and kept)
  mixed       same crystals alone, together and in the opposite order, on the stacked path as well
  relax       relaxation of the cell (or atoms): the symmetry of the start is kept and energy, forces and stress of the
              result are the same as in a new calculation of sirius.scf at the final geometry; use fcc, bcc,
              hexagonal and rhombohedral primitive cells here
  broken      wrong inputs between good ones: every one is reported, the neighbours do not change
  resume      the program is stopped (politely and by kill -9) and started again
  memory      a long list: the memory of the process must stay flat
  throughput  crystals per hour against several copies of sirius.scf, one per core, on the same list

Example: check_stream.py accuracy --scf=old/sirius.scf --stream=new/sirius.stream --work=/tmp/w verification/test23 ...
Inputs are folders with sirius.json.
"""
import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time


def load_input(folder, args):
    d = json.load(open(os.path.join(folder, "sirius.json")))
    files = d["unit_cell"]["atom_files"]
    for k in files:
        files[k] = os.path.abspath(os.path.join(folder, files[k]))
    p = d["parameters"]
    if args.density_tol:
        p["density_tol"] = args.density_tol
    if args.energy_tol:
        p["energy_tol"] = args.energy_tol
    c = d.setdefault("control", {})
    c.update({"processing_unit": "cpu", "verbosity": 1, "print_forces": True, "print_stress": True,
              "std_evp_solver_name": "lapack", "gen_evp_solver_name": "lapack"})
    c.pop("mpi_grid_dims", None)
    if p.get("so_correction"):
        # sirius.scf stops with an error
        c.update({"print_forces": False, "print_stress": False})
    return d


def name_of(folder):
    return os.path.basename(os.path.normpath(folder))


def run_scf(args, folder, kind="ref"):
    """Reference of one input; returns the dictionary ground_state."""
    name = name_of(folder)
    if not args.scf:
        out = os.path.join(folder, "output.json")
        return json.load(open(out))["ground_state"] if os.path.exists(out) else None
    work = os.path.join(args.work, kind, name)
    out = os.path.join(work, "output.json")
    os.makedirs(work, exist_ok=True)
    d = load_input(folder, args)
    fin = os.path.join(work, "sirius.json")
    same = os.path.exists(fin) and json.load(open(fin)) == d
    if not (same and os.path.exists(out)):
        json.dump(d, open(fin, "w"), indent=1)
        env = dict(os.environ, OMP_NUM_THREADS="1")
        with open(os.path.join(work, "log"), "w") as log:
            subprocess.run([args.scf, "--output=output.json"], cwd=work, env=env, stdout=log, stderr=log)
    if not os.path.exists(out):
        return None
    return json.load(open(out))["ground_state"]


def read_results(name):
    result = {}
    if os.path.exists(name):
        for line in open(name):
            if line.strip():
                d = json.loads(line)
                result[d["id"]] = d
    return result


def run_stream(args, tag, jobs, options=(), wait=True, keep=False):
    """jobs: list of dictionaries or raw strings"""
    os.makedirs(args.work, exist_ok=True)
    fin = os.path.join(args.work, tag + ".jsonl")
    out = os.path.join(args.work, tag + ".out.jsonl")
    with open(fin, "w") as f:
        for j in jobs:
            f.write((j if isinstance(j, str) else json.dumps(j)) + "\n")
    cmd = [args.stream, "--input=" + fin, "--output=" + out, "--threads=%i" % args.threads] + list(options)
    if not keep:
        cmd.append("--overwrite")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    log = open(os.path.join(args.work, tag + ".log"), "a" if keep else "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    if not wait:
        return p, out
    p.wait()
    if p.returncode:
        print("%s: exit code %i" % (tag, p.returncode))
    return read_results(out)


def flat(x):
    return sum((flat(y) for y in x), []) if isinstance(x, list) else [x]


def max_diff(a, b):
    if a is None or b is None:
        return float("nan")
    a, b = flat(a), flat(b)
    return max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else float("inf")


def compare(name, a, b, tol):
    """a: reference, b: result of the stream"""
    if a is not None and a.get("converged") is False:
        print("%-14s FAIL no reference: SCF of sirius.scf is not converged; the result of the stream: %s" %
              (name, None if b is None else b["status"]))
        return False
    if a is None or b is None or b["status"] != "ok":
        print("%-14s FAIL no result: %s" % (name, None if b is None else b.get("reason")))
        return False
    ea = a["energy"]["total"] if isinstance(a["energy"], dict) else a["energy"]
    de = abs(ea - b["energy"])
    df = max_diff(a.get("forces"), b.get("forces")) if a.get("forces") else 0
    ds = max_diff(a.get("stress"), b.get("stress")) if a.get("stress") else 0
    dm = 0
    if a.get("magnetisation"):
        dm = max_diff(a["magnetisation"]["total"], b["magnetisation"]["total"])
    ok = de < tol and df < tol and ds < tol
    print("%-14s %s  dE %.1e  dF %.1e  dS %.1e  dM %.1e  SCF steps %s / %s" %
          (name, "ok  " if ok else "FAIL", de, df, ds, dm,
           a.get("num_scf_iterations", -1) + 1 if "num_scf_iterations" in a else a.get("num_scf_steps"),
           b["num_scf_steps"]))
    return ok


def jobs_of(args):
    return [dict(load_input(f, args), id=name_of(f)) for f in args.folders]


def accuracy(args):
    ref = {name_of(f): run_scf(args, f) for f in args.folders}
    res = run_stream(args, "accuracy", jobs_of(args), args.options)
    ok = [compare(n, ref[n], res.get(n), args.tol) for n in ref]
    return all(ok)


def mixed(args):
    jobs = jobs_of(args)
    alone = {}
    for j in jobs:
        alone.update(run_stream(args, "alone", [j], args.options))
    ok = True
    n = str(len(jobs))
    for tag, order, options in (("together", jobs, []), ("reversed", jobs[::-1], []),
                                ("stacked", jobs, ["--stack=yes", "--max_active=" + n]),
                                ("stacked reversed", jobs[::-1], ["--stack=yes", "--max_active=" + n])):
        print("alone against " + tag)
        res = run_stream(args, tag.replace(" ", "_"), order, list(args.options) + options)
        for j in jobs:
            ok = compare(j["id"], alone.get(j["id"]), res.get(j["id"]), args.tol) and ok
    return ok


def relax(args):
    jobs = []
    for x in args.scale or [1.0]:
        for j in jobs_of(args):
            uc = j["unit_cell"]
            uc["lattice_vectors_scale"] = uc.get("lattice_vectors_scale", 1.0) * x
            # The solver ignores residuals below this value, by default 1e-6. This leaves an error of the same size in the
            # forces (1.7e-6 for TiS2), too large for a comparison of two ways to the same geometry.
            j.setdefault("iterative_solver", {})["residual_tolerance"] = 1e-9
            jobs.append(dict(j, task=args.task, id=j["id"] + ("" if x == 1.0 else "_x%g" % x)))
    res = run_stream(args, "relax", jobs, args.options)
    ok = True
    for j in jobs:
        r = res.get(j["id"])
        if r is None or r["status"] != "ok":
            print("%-14s FAIL %s" % (j["id"], None if r is None else r.get("reason")))
            ok = False
            continue
        folder = os.path.join(args.work, "final", j["id"])
        os.makedirs(folder, exist_ok=True)
        d = json.loads(json.dumps({k: v for k, v in j.items() if k not in ("id", "task", "relax_hint", "prerelax")}))
        uc = d["unit_cell"]
        uc["lattice_vectors"] = r["lattice_vectors"]
        uc["lattice_vectors_scale"] = 1.0
        uc["atom_coordinate_units"] = "lattice"
        pos = iter(r["positions"])
        for label in uc["atom_types"]:
            uc["atoms"][label] = [next(pos) + a[3:] for a in uc["atoms"][label]]
        json.dump(d, open(os.path.join(folder, "sirius.json"), "w"), indent=1)
        ok = compare(j["id"], run_scf(args, folder, "final_ref"), r, args.tol) and ok
        same = r["num_symmetry"] >= r["num_symmetry_start"]
        ok = ok and same
        print("%-14s %s  symmetry operations %i -> %i, k-points %i, relaxation steps %i, SCF steps %i, basis sets %i" %
              ("", "ok  " if same else "FAIL", r["num_symmetry_start"], r["num_symmetry"], r["num_kpoints"],
               r["num_relax_steps"], r["num_scf_steps"], r["num_basis_sets"]))
    return ok


def broken_jobs(good):
    """List of (job, text which must be in the reason)."""
    text = json.dumps(good)

    def change(name, f):
        d = json.loads(text)
        f(d)
        d["id"] = name
        return d

    label = good["unit_cell"]["atom_types"][0]

    def set_position(d, value):
        d["unit_cell"]["atoms"][label][0] = value

    def add_atom(d):
        p = list(d["unit_cell"]["atoms"][label][0])
        p[0] += 0.001
        d["unit_cell"]["atoms"][label].append(p)

    def no_convergence(d):
        d["parameters"]["num_dft_iter"] = 3

    bad_species = os.path.join(os.path.dirname(good["unit_cell"]["atom_files"][label]), "sirius.json")
    nan = json.loads(text)
    nan["id"] = "nan position"
    nan["unit_cell"]["atoms"][label][0] = ["x", 0, 0]
    return [
        (change("no species file", lambda d: d["unit_cell"]["atom_files"].update({label: "/no/such/file.json"})),
         "not found"),
        (change("wrong species file", lambda d: d["unit_cell"]["atom_files"].update({label: bad_species})),
         "species file"),
        (change("overlapping atoms", add_atom), "overlap"),
        (json.dumps(nan).replace('"x"', "NaN"), "JSON"),
        (change("null position", lambda d: set_position(d, [None, 0, 0])), "not a finite number"),
        (change("too many electrons", lambda d: d["parameters"].update({"extra_charge": -1000})), "electrons"),
        (change("no electrons", lambda d: d["parameters"].update({"extra_charge": 1000})), "electrons"),
        (change("flat cell", lambda d: d["unit_cell"].update({"lattice_vectors": [[1, 0, 0], [0, 1, 0], [1, 1, 0]]})),
         "volume"),
        (change("no unit cell", lambda d: d.pop("unit_cell")), "unit_cell"),
        (change("wrong functional", lambda d: d["parameters"].update({"xc_functionals": ["XC_NOT_THERE"]})), "XC_NOT_THERE"),
        (change("no convergence", no_convergence), "not converged"),
        ('{"id": "cut line", "parameters": {"gk_cu', "JSON"),
        ({"id": "no file", "path": "no/such/folder"}, "can't open"),
        (change("wrong task", lambda d: d.update({"task": "phonons"})), "task"),
    ]


def broken(args):
    jobs = jobs_of(args)
    ok = True
    for options in ([], ["--stack=yes"]):
        good = run_stream(args, "good", jobs, list(args.options) + options)
        bad = broken_jobs(jobs[0])
        mix = []
        for i, (b, _) in enumerate(bad):
            mix.append(b)
            if i < len(jobs):
                mix.append(jobs[i])
        mix += jobs[len(bad):]
        res = run_stream(args, "broken", mix, list(args.options) + options)
        for b, text in bad:
            name = b["id"] if isinstance(b, dict) else b.split('"id": "')[1].split('"')[0]
            r = res.get(name, {"status": "missing"})
            good_answer = r["status"] in ("failed", "not_converged") and text in r.get("reason", "")
            ok = ok and good_answer
            print("%-20s %s %-13s %s" % (name, "ok  " if good_answer else "FAIL", r["status"],
                                         r.get("reason", "")[:150]))
        for j in jobs:
            same = compare(j["id"], good.get(j["id"]), res.get(j["id"]), args.tol)
            ok = ok and same
    return ok


def resume(args):
    jobs = jobs_of(args)
    ref = run_stream(args, "reference", jobs, args.options)
    p, out = run_stream(args, "resumed", jobs, args.options, wait=False)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        n = len(read_results(out)) if os.path.exists(out) else 0
        while p.poll() is None and (len(open(out).readlines()) if os.path.exists(out) else 0) < n + 1:
            time.sleep(0.2)
        time.sleep(0.5)
        p.send_signal(sig)
        p.wait()
        time.sleep(3)
        print("stopped by %s with %i results" % (sig.name, len(read_results(out))))
        p, out = run_stream(args, "resumed", jobs, args.options, wait=False, keep=True)
    p.wait()
    lines = [json.loads(s)["id"] for s in open(out) if s.strip()]
    print("results %i, different %i, expected %i" % (len(lines), len(set(lines)), len(jobs)))
    res = read_results(out)
    ok = []
    for j in jobs:
        tol = args.tol
        if "num_relax_steps" in ref.get(j["id"], {}):
            # A stopped relaxation continues from its last geometry with a new Hessian. It ends in the same minimum, but
            # only as exactly as asked for: both results have forces below the target, they are not identical.
            tol = max(tol, j.get("vcsqnm", {}).get("forces_tol", 1e-4))
        ok.append(compare(j["id"], ref.get(j["id"]), res.get(j["id"]), tol))
    return all(ok) and len(lines) == len(jobs)


def rss_mb(pid):
    try:
        for line in open("/proc/%i/status" % pid):
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0


def memory(args):
    jobs = []
    for i in range(args.repeat):
        for j in jobs_of(args):
            jobs.append(dict(j, id="%s-%i" % (j["id"], i)))
    # not all of them at once, or there is nothing to compare: they would be finished together
    p, out = run_stream(args, "memory", jobs, ["--max_active=4"] + list(args.options) + ["--no_watch"], wait=False)
    samples = []
    while p.poll() is None:
        time.sleep(1)
        samples.append((len(open(out).readlines()) if os.path.exists(out) else 0, rss_mb(p.pid)))
    samples = samples[:-1]
    n = len(jobs)
    peaks = []
    for k in range(5):
        part = [m for c, m in samples if n * k / 5 <= c < n * (k + 1) / 5]
        peaks.append(max(part) if part else float("nan"))
    print("largest memory (MB) in five parts of a list of %i crystals:" % n, " ".join("%.0f" % x for x in peaks))
    return peaks[4] < peaks[1] * 1.1 + 20


def cpu_time():
    # processor time of all finished child processes; it depends less on other users of the machine than wall time
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def throughput(args):
    jobs = []
    for i in range(args.repeat):
        for f in args.folders:
            jobs.append((f, dict(load_input(f, args), id="%s-%i" % (name_of(f), i))))
    print("load before:", os.getloadavg())
    # several copies of the old program take inputs from the same list
    base = os.path.join(args.work, "old")
    cpu0 = cpu_time()
    t0 = time.time()
    todo = list(jobs)
    running = {}
    while todo or running:
        for c in range(args.threads):
            if c in running and running[c].poll() is None:
                continue
            running.pop(c, None)
            if todo:
                f, j = todo.pop(0)
                w = os.path.join(base, j["id"].replace("/", "_"))
                os.makedirs(w, exist_ok=True)
                d = {k: v for k, v in j.items() if k != "id"}
                json.dump(d, open(os.path.join(w, "sirius.json"), "w"))
                log = open(os.path.join(w, "log"), "w")
                running[c] = subprocess.Popen([args.scf, "--output=output.json"], cwd=w, stdout=log, stderr=log,
                                              env=dict(os.environ, OMP_NUM_THREADS="1"))
        time.sleep(0.05)
    t_old = time.time() - t0
    cpu1 = cpu_time()
    print("load between:", os.getloadavg())
    t0 = time.time()
    res = run_stream(args, "throughput", [j for _, j in jobs], args.options)
    t_new = time.time() - t0
    cpu2 = cpu_time()
    print("load after:", os.getloadavg())
    n_ok = sum(r["status"] == "ok" for r in res.values())
    print("%i crystals (%i ok): %i copies of the old program %.1f s, stream with %i threads %.1f s" %
          (len(jobs), n_ok, args.threads, t_old, args.threads, t_new))
    print("crystals per hour: old %.0f, stream %.0f, ratio %.2f" %
          (3600 * len(jobs) / t_old, 3600 * n_ok / t_new, t_old / t_new))
    print("processor time: old %.1f s, stream %.1f s, ratio %.2f" %
          (cpu1 - cpu0, cpu2 - cpu1, (cpu1 - cpu0) / (cpu2 - cpu1)))
    return n_ok == len(jobs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["accuracy", "mixed", "relax", "broken", "resume", "memory", "throughput"])
    p.add_argument("folders", nargs="+")
    p.add_argument("--scf", help="sirius.scf of the present code; without it the reference is output.json in each folder")
    p.add_argument("--stream", required=True, help="sirius.stream")
    p.add_argument("--work", required=True, help="folder for inputs and results")
    p.add_argument("--task", default="relax_cell", help="for relax: relax_cell or relax_atoms")
    p.add_argument("--scale", type=float, action="append",
                   help="for relax: start from a cell scaled by this number (tests of large strains); can be repeated")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--density_tol", type=float, default=1e-9, help="0: as in the input")
    p.add_argument("--energy_tol", type=float, default=1e-10, help="0: as in the input")
    p.add_argument("--repeat", type=int, default=10, help="copies of each crystal for memory and throughput")
    p.add_argument("--option", dest="options", action="append", default=[], help="passed to sirius.stream")
    args = p.parse_args()
    args.work = os.path.abspath(args.work)
    ok = globals()[args.check](args)
    print("PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
