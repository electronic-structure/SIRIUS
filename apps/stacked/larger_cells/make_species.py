#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Pseudopotentials for lists of crystals: download SSSP 1.3.0 PBEsol efficiency and convert it.

  make_species.py FOLDER LIST...      writes FOLDER/species/*.json and copies of the lists with absolute paths
  make_species.py FOLDER              only the converter of UPF files

The files are not in this repository because they have other licences (see README.md). Python 3.6 is enough. Files which are
already in FOLDER are not downloaded again.
"""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile

SOURCES = {
    # SSSP 1.3.0 as distributed by PseudoLibrary (github.com/JuliaMolSim/PseudoLibrary)
    "sssp": ("https://github.com/JuliaMolSim/PseudoLibrary/releases/download/v0.2.2/"
             "sssp.mixed.sr.pbesol.v1_3_0.efficiency.upf.tar.gz",
             "e41eedfee823c5c4073fa70ff9beacb2431614e7936cad18991b280cc64ec182"),
    # converter, BSD-2-Clause
    "converter": ("https://files.pythonhosted.org/packages/fa/b7/"
                  "146849c3acb019a0fe3f927ecf977535c1131f97ade366d84e76c2347c59/upf_to_json-1.2.0-py3-none-any.whl",
                  "0da5ac7fcd31b65e9c957465f2c63bdba233826640f60d1d5642e46f200c2b60"),
}


def download(folder, what):
    url, sha = SOURCES[what]
    name = os.path.join(folder, os.path.basename(url))

    def good():
        if not os.path.exists(name):
            return False
        with open(name, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest() == sha

    for i in range(5):
        if good():
            return name
        # go on where a broken transfer has stopped, the last times from the beginning
        if i > 2 and os.path.exists(name):
            os.remove(name)
        subprocess.call(["curl", "-sSfL", "--connect-timeout", "20", "--max-time", "120", "-C", "-", "-o", name, url])
        if not good():
            time.sleep(2)
    if not good():
        sys.exit("can't download %s or it is not the expected file" % url)
    return name


def main(folder, lists):
    folder = os.path.abspath(folder)
    species = os.path.join(folder, "species")
    os.makedirs(species, exist_ok=True)
    jobs = {}
    for name in lists:
        with open(name) as f:
            jobs[os.path.basename(name)] = [json.loads(line) for line in f]
    elements = sorted(set(e for x in jobs.values() for d in x for e in d["unit_cell"]["atom_types"]))
    todo = [e for e in elements if not os.path.exists(os.path.join(species, e + ".json"))]
    if todo or not lists:
        with zipfile.ZipFile(download(folder, "converter")) as z:
            z.extractall(os.path.join(folder, "converter"))
        sys.path.insert(0, os.path.join(folder, "converter"))
    if todo:
        from upf_to_json import upf_to_json

        with tarfile.open(download(folder, "sssp")) as t:
            files = {os.path.basename(m.name): m for m in t.getmembers()}
            for e in todo:
                text = io.TextIOWrapper(t.extractfile(files[e + ".upf"]), encoding="utf-8", errors="replace").read()
                name = os.path.join(species, e + ".json")
                with open(name + ".part", "w") as f:
                    # its many warnings about missing attributes are of no use
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        d = upf_to_json(text, e + ".upf")
                    json.dump(d, f)
                os.rename(name + ".part", name)
    for name, x in jobs.items():
        with open(os.path.join(folder, name), "w") as f:
            for d in x:
                uc = d["unit_cell"]
                uc["atom_files"] = {e: os.path.join(species, e + ".json") for e in uc["atom_types"]}
                f.write(json.dumps(d) + "\n")
    if lists:
        print("%i crystals, %i species" % (sum(len(x) for x in jobs.values()), len(elements)))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
