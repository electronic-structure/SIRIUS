#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Inputs of pw.x (Quantum ESPRESSO) for sirius.stream.

  pw_input.py CASES OUT CONVERTER

CASES       folder with one folder for each case: *.in with the input and pseudo/ with the UPF files
OUT         folder for the result: cells.jsonl and species of each case
CONVERTER   unpacked upf_to_json, see make_species.py

A case with the folder 12at_a has the name cell12a in the result. Python 3.6 without other packages is enough. The screen
shows only names of cases and general reasons why one is left out: inputs may be private.

Taken from the input: cell, atoms, cut-offs, k-points, smearing, number of bands, one or two spins with the starting
moments, mixing, tolerances. Only ibrav = 0, automatic k-points, no Hubbard correction, no noncollinear spins. pw.x starts
with conv_thr and makes it up to 100 times smaller in a relaxation: "density_tol" is conv_thr and "density_tol_relax" is
conv_thr / 100.
"""
import contextlib
import glob
import io
import json
import math
import os
import re
import sys

BOHR = 0.529177210903
KBAR = 2.94210119e5  # Ha/bohr^3
SMEARING = {"cold": "cold", "marzari-vanderbilt": "cold", "mv": "cold", "m-v": "cold", "gaussian": "gaussian",
            "gauss": "gaussian", "gaussian smearing": "gaussian", "fermi-dirac": "fermi_dirac", "f-d": "fermi_dirac",
            "fd": "fermi_dirac", "methfessel-paxton": "methfessel_paxton", "m-p": "methfessel_paxton",
            "mp": "methfessel_paxton"}


class Problem(Exception):
    """a reason which may be printed"""


def number(x):
    return float(x.lower().replace("d", "e"))


def case_name(folder):
    m = re.match(r"(\d+)at_?([A-Za-z0-9]{0,3})$", folder)
    return "cell" + m.group(1) + m.group(2) if m else None


def inverse(a):
    """inverse of a 3x3 matrix"""
    c = [[a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3] - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3]
          for i in range(3)] for j in range(3)]
    det = sum(a[0][j] * c[j][0] for j in range(3))
    return [[x / det for x in row] for row in c]


def convert(folder, name, out, upf_to_json):
    files = sorted(glob.glob(os.path.join(folder, "*.in")))
    if len(files) != 1:
        raise Problem("there must be one file *.in")
    with open(files[0], errors="replace") as f:
        lines = [line.split("!")[0].rstrip() for line in f]
    v, cards = {}, {}
    inside = False
    for i, line in enumerate(lines):
        word = line.split()
        if line.strip().startswith("&"):
            inside = True
        elif line.strip() == "/":
            inside = False
        elif inside:
            for k, x in re.findall(r"(\w+(?:\(\d+\))?)\s*=\s*('[^']*'|\"[^\"]*\"|[^,\s]+)", line):
                v[k.lower()] = x.strip("'\"").strip()
        elif word and word[0].isupper() and len(word[0]) > 3:
            cards[word[0]] = (word[1].strip("{}()").lower() if len(word) > 1 else "", [x for x in lines[i + 1:] if x.strip()])

    if v.get("ibrav") != "0" or "CELL_PARAMETERS" not in cards or "K_POINTS" not in cards:
        raise Problem("only ibrav = 0 with CELL_PARAMETERS and K_POINTS")
    if "HUBBARD" in cards or v.get("lda_plus_u", "").lower() in (".true.", "t", ".t."):
        raise Problem("Hubbard correction")
    if v.get("noncolin", "").lower() in (".true.", "t", ".t."):
        raise Problem("noncollinear spins")
    units = {"angstrom": 1 / BOHR, "bohr": 1.0}
    unit, rows = cards["CELL_PARAMETERS"]
    if unit not in units:
        raise Problem("unit of the cell")
    a = [[number(x) * units[unit] for x in r.split()[:3]] for r in rows[:3]]
    kind, rows = cards["K_POINTS"]
    k = [0] * 6 if kind == "gamma" else [int(x) for x in rows[0].split()[:6]] if kind == "automatic" else None
    if k is None:
        raise Problem("only automatic k-points")
    k = k if kind == "automatic" else [1, 1, 1, 0, 0, 0]

    spins = int(v.get("nspin", "1"))
    electrons, pbesol = 0.0, set()
    labels, start, zval = [], {}, {}
    os.makedirs(os.path.join(out, "species_" + name), exist_ok=True)
    atom_files = {}
    for i, row in enumerate(cards["ATOMIC_SPECIES"][1][:int(v["ntyp"])]):
        label, _, upf = row.split()[:3]
        path = os.path.join(folder, "pseudo", upf)
        if not os.path.exists(path):
            raise Problem("a pseudopotential is missing")
        with open(path, errors="replace") as f:
            text = f.read()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            d = upf_to_json(text, upf)
        atom_files[label] = os.path.join(out, "species_" + name, "%i.json" % (i + 1))
        with open(atom_files[label], "w") as f:
            json.dump(d, f)
        labels.append(label)
        zval[label] = d["pseudo_potential"]["header"]["z_valence"]
        start[label] = number(v.get("starting_magnetization(%i)" % (i + 1), "0")) * zval[label] if spins == 2 else 0
        m = re.search(r"functional\s*=\s*\"([^\"]*)\"", text) or re.search(r"\n(.*)Exchange-Correlation functional", text)
        functional = " ".join(m.group(1).upper().split()) if m else ""
        pbesol.add("PBESOL" in functional or "PSX" in functional)
    if len(pbesol) != 1:
        raise Problem("pseudopotentials with different functionals")
    x = ["XC_GGA_X_PBE_SOL", "XC_GGA_C_PBE_SOL"] if pbesol.pop() else ["XC_GGA_X_PBE", "XC_GGA_C_PBE"]

    unit, rows = cards["ATOMIC_POSITIONS"]
    if unit not in units and unit != "crystal":
        raise Problem("unit of the positions")
    inv = inverse(a)
    atoms = {label: [] for label in labels}
    for row in rows[:int(v["nat"])]:
        r = [number(y) for y in row.split()[1:4]]
        if unit != "crystal":
            r = [y * units[unit] for y in r]
            r = [sum(r[i] * inv[i][j] for i in range(3)) for j in range(3)]
        label = row.split()[0]
        atoms[label].append(r + ([0.0, 0.0, start[label]] if spins == 2 else []))
        electrons += zval[label]
    if "nbnd" in v:
        bands = int(v["nbnd"])
    else:
        # as pw.x with smearing
        half = int(math.ceil(electrons / 2 - 1e-9))
        bands = max(int(math.floor(1.2 * half + 0.5)), half + 4)
    if v.get("occupations", "").lower() != "smearing" or v.get("smearing", "gaussian").lower() not in SMEARING:
        raise Problem("only occupations with smearing")

    ecut = number(v["ecutwfc"])
    beta = number(v.get("mixing_beta", "0.7"))
    tol = number(v.get("conv_thr", "1e-6"))
    return {
        "id": name,
        "task": "relax_cell" if v.get("calculation") == "vc-relax" else "energy",
        "density_tol_relax": tol / 100,
        "control": {"processing_unit": "cpu", "verbosity": 1, "print_forces": True, "print_stress": True},
        "parameters": {"electronic_structure_method": "pseudopotential", "xc_functionals": x,
                       "smearing": SMEARING[v.get("smearing", "gaussian").lower()], "smearing_width": number(v["degauss"]) / 2,
                       "use_symmetry": v.get("nosym", ".false.").lower() not in (".true.", "t", ".t."),
                       "num_mag_dims": 1 if spins == 2 else 0, "num_bands": bands, "gk_cutoff": math.sqrt(ecut),
                       "pw_cutoff": math.sqrt(number(v.get("ecutrho", str(4 * ecut)))), "density_tol": tol,
                       "energy_tol": 1e-4, "num_dft_iter": int(v.get("electron_maxstep", "100")), "ngridk": k[:3],
                       "shiftk": k[3:]},
        "mixer": {"type": "anderson", "beta": beta, "max_history": 8, "use_hartree": True},
        "vcsqnm": {"forces_tol": number(v.get("forc_conv_thr", "1e-3")) / 2,
                   "stress_tol": number(v.get("press_conv_thr", "0.5")) / KBAR, "num_steps": int(v.get("nstep", "50"))},
        "unit_cell": {"lattice_vectors": a, "lattice_vectors_scale": 1.0, "atom_types": labels, "atom_files": atom_files,
                      "atoms": atoms, "atom_coordinate_units": "lattice"}}


def main(cases, out, converter):
    sys.path.insert(0, os.path.abspath(converter))
    from upf_to_json import upf_to_json

    out = os.path.abspath(out)
    done = []
    for folder in sorted(os.listdir(cases)):
        name = case_name(folder)
        if not name:
            continue
        try:
            done.append(convert(os.path.join(cases, folder), name, out, upf_to_json))
        except Problem as e:
            print("PROBLEM: %s is left out: %s" % (name, e))
        except Exception as e:  # the text of the error could show the input
            print("PROBLEM: %s is left out: its input can't be read (%s)" % (name, type(e).__name__))
    with open(os.path.join(out, "cells.jsonl"), "w") as f:
        for d in done:
            f.write(json.dumps(d) + "\n")
    print("%i cells: %s" % (len(done), " ".join(d["id"] for d in done)))
    return not done


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
