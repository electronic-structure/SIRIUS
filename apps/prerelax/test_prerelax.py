# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests of prerelax.py on a pair potential; no weights and no torch needed. Run with: pytest test_prerelax.py"""

import copy
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prerelax as pr
from prerelax_models import ELEMENTS, MorseModel

VERIFICATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "verification")
PBE = ["XC_GGA_X_PBE", "XC_GGA_C_PBE"]


def make(id, lattice, atoms, task=6, **uc):
    """Input line; lattice in bohr."""
    return {
        "id": id,
        "task": task,
        "parameters": {"xc_functionals": PBE, "ngridk": [2, 2, 2]},
        "unit_cell": {
            "lattice_vectors": lattice,
            "atom_types": list(atoms),
            "atom_files": {},
            "atoms": atoms,
            **uc,
        },
    }


def nacl(a=10.2, id="NaCl", **kw):
    h = a / 2
    return make(id, [[0, h, h], [h, 0, h], [h, h, 0]], {"Na": [[0, 0, 0]], "Cl": [[0.5, 0.5, 0.5]]}, **kw)


def rutile(a=6.2, c=6.45, u=0.345, id="TiO2", **kw):
    """Rutile structure near the minimum of the pair potential, which is not that of the real TiO2."""
    atoms = {
        "Ti": [[0, 0, 0], [0.5, 0.5, 0.5]],
        "O": [[u, u, 0], [-u, -u, 0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]],
    }
    return make(id, [[a, 0, 0], [0, a, 0], [0, 0, c]], atoms, **kw)


def low_symmetry(id="P1", seed=1, **kw):
    rng = np.random.default_rng(seed)
    d = rutile(id=id, **kw)
    d["unit_cell"]["lattice_vectors"] = (np.diag([6.2, 6.3, 6.45]) + 0.1 * rng.normal(size=(3, 3))).tolist()
    for v in d["unit_cell"]["atoms"].values():
        for r in v:
            r[:] = (np.array(r) + 0.01 * rng.normal(size=3)).tolist()
    return d


def run(entries, model=None, **kw):
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    return [json.loads(l) if l[:1] == "{" else l for l in pr.run_stream(lines, model or MorseModel(), **kw)]


def cell(d):
    c = pr.Crystal(d)
    return c.lattice, c.frac


# --- units and conventions -------------------------------------------------------------------------------------------


def test_constants_match_sirius():
    src = open(os.path.join(VERIFICATION, "..", "src", "core", "constants.hpp")).read()
    assert f"bohr_radius = {pr.BOHR};" in src
    assert f"ha2ev = {pr.HA2EV};" in src


def test_position_units_are_equivalent():
    ref = rutile()
    lat, frac = cell(ref)
    for units, factor in (("au", 1 / pr.BOHR), ("A", 1.0)):
        d = copy.deepcopy(ref)
        rows = iter((frac @ lat * factor).tolist())
        d["unit_cell"]["atoms"] = {k: [next(rows) for _ in v] for k, v in ref["unit_cell"]["atoms"].items()}
        d["unit_cell"]["atom_coordinate_units"] = units
        l2, f2 = cell(d)
        assert np.allclose(l2, lat, atol=1e-14) and np.allclose(f2, frac, atol=1e-14)


def test_lattice_scale():
    d = rutile()
    e = copy.deepcopy(d)
    e["unit_cell"]["lattice_vectors"] = (np.array(d["unit_cell"]["lattice_vectors"]) / 7.3).tolist()
    e["unit_cell"]["lattice_vectors_scale"] = 7.3
    assert np.allclose(cell(d)[0], cell(e)[0], atol=1e-14)


@pytest.mark.parametrize("units", ["lattice", "au", "A"])
def test_write_read_round_trip(units):
    d = low_symmetry(atom_coordinate_units=units, lattice_vectors_scale=1.1)
    if units != "lattice":
        for v in d["unit_cell"]["atoms"].values():
            for r in v:
                r[:] = [5 * x for x in r]
    d["unit_cell"]["atoms"]["Ti"][1] += [0.0, 0.0, 1.5]
    c = pr.Crystal(d)
    e = pr.write_geometry(d, c, c.lattice, c.frac)
    c2 = pr.Crystal(e)
    assert np.allclose(c.lattice, c2.lattice, atol=1e-13) and np.allclose(c.frac, c2.frac, atol=1e-13)
    assert e["unit_cell"]["atoms"]["Ti"][1][3:] == [0.0, 0.0, 1.5]
    assert c.labels == c2.labels and c.moments == c2.moments
    assert "lattice_vectors_scale" in d["unit_cell"] and d["unit_cell"]["lattice_vectors_scale"] == 1.1


def test_verification_inputs_are_understood():
    n = 0
    for name in sorted(os.listdir(VERIFICATION)):
        fname = os.path.join(VERIFICATION, name, "sirius.json")
        if os.path.exists(fname):
            d = json.load(open(fname))
            c = pr.Crystal(d, os.path.dirname(fname))
            assert c.num_atoms == sum(len(v) for v in d["unit_cell"]["atoms"].values())
            # nothing is closer than half a covalent bond if the units are right
            assert pr.closest_contact(c.numbers(), c.lattice, c.frac @ c.lattice) > 0.55, name
            n += 1
    assert n > 20


def test_element_from_species_file(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"pseudo_potential": {"header": {"element": "Al"}}}))
    (tmp_path / "y.UPF").write_text('<UPF version="2.0.1"><PP_HEADER generated="x"\n element="Ti"\n/></UPF>')
    assert pr.element_of_label("A", str(tmp_path / "x.json")) == "Al"
    assert pr.element_of_label("Fe1", str(tmp_path / "y.UPF")) == "Ti"
    assert pr.element_of_label("Fe1", str(tmp_path / "missing")) == "Fe"
    with pytest.raises(pr.BadInput):
        pr.element_of_label("Xx")


# --- modes -----------------------------------------------------------------------------------------------------------


def test_number_of_modes():
    for d, n_cell, n_atoms in ((nacl(), 1, 0), (rutile(), 2, 1)):
        c = pr.Crystal(d)
        assert len(pr.Modes(c.lattice, c.frac, c.kinds())) == n_cell + n_atoms
        assert len(pr.Modes(c.lattice, c.frac, c.kinds(), relax_cell=False)) == n_atoms
    c = pr.Crystal(low_symmetry())
    assert len(pr.Modes(c.lattice, c.frac, c.kinds())) == 6 + 3 * 6 - 3


def test_gradient_against_energy():
    model = MorseModel()
    for d in (rutile(), low_symmetry()):
        c = pr.Crystal(d)
        m = pr.Modes(c.lattice, c.frac, c.kinds())
        q = 0.05 * np.random.default_rng(0).normal(size=len(m))
        energy = lambda x: model.evaluate([(c.numbers(), *m.geometry(x))])[0]
        _, f, s = energy(q)
        g = m.gradient(q, f, s)
        for k in range(len(m)):
            h = 1e-4 * np.eye(len(m))[k]
            assert abs((energy(q + h)[0] - energy(q - h)[0]) / 2e-4 - g[k]) < 1e-3


def test_magnetic_order_lowers_symmetry():
    a = 5.4
    d = make("Al2", np.diag([a, a, a]).tolist(), {"Al": [[0, 0, 0], [0.5, 0.5, 0.5]]})
    c = pr.Crystal(d)
    assert len(set(c.kinds())) == 1
    d["unit_cell"]["atoms"]["Al"] = [[0, 0, 0, 0, 0, 1], [0.5, 0.5, 0.5, 0, 0, -1]]
    assert len(set(pr.Crystal(d).kinds())) == 2


# --- relaxation ------------------------------------------------------------------------------------------------------


def test_relaxes_to_minimum_and_keeps_the_rest():
    d = rutile(id="x")
    d["mixer"] = {"beta": 0.5}
    d["user"] = [1, {"a": None}]
    (out,) = run([d])
    assert out["prerelax"]["status"] == "relaxed", out["prerelax"]
    c = pr.Crystal(out)
    _, f, s = MorseModel().evaluate([(c.numbers(), c.lattice, c.frac @ c.lattice)])[0]
    assert np.abs(f).max() < 0.006 and np.abs(s).max() < 0.05 * pr.GPA
    for k in d:
        if k != "unit_cell":
            assert out[k] == d[k]
    assert set(out) == set(d) | {"prerelax", "relax_hint"}
    assert out["prerelax"]["original"]["atoms"] == d["unit_cell"]["atoms"]
    assert out["unit_cell"]["atom_types"] == d["unit_cell"]["atom_types"]


def test_symmetry_is_kept():
    for d in (nacl(), rutile()):
        (out,) = run([d])
        assert out["prerelax"]["status"] == "relaxed", out["prerelax"]
        a, b = pr.Crystal(d), pr.Crystal(out)
        n0 = pr.num_symmetries(a.lattice, a.frac, a.kinds(), 1e-6)
        n1 = pr.num_symmetries(b.lattice, b.frac, b.kinds(), 1e-6)
        assert n0 == n1 > 1


def test_atoms_only_keeps_cell():
    d = rutile(task=5)
    (out,) = run([d])
    assert out["prerelax"]["status"] == "relaxed", out["prerelax"]
    assert np.allclose(cell(d)[0], cell(out)[0], atol=1e-13)
    assert not np.allclose(cell(d)[1], cell(out)[1], atol=1e-4)
    (out,) = run([nacl(task=5)])
    assert out["prerelax"]["status"] == "kept"


def test_batch_equals_single_and_order_is_kept():
    entries = [nacl(a, id=f"n{i}") for i, a in enumerate((9.8, 10.2, 10.6))]
    entries += [rutile(id="r"), low_symmetry(id="p"), "not json", nacl(id="scf", task=0), low_symmetry("p2", 5)]
    alone = [run([e])[0] for e in entries]
    for order in (range(len(entries)), reversed(range(len(entries)))):
        order = list(order)
        model = MorseModel()
        for max_atoms in (4, 1000):
            assert run([entries[i] for i in order], model, max_atoms=max_atoms) == [alone[i] for i in order]


def test_hessian_gives_newton_step(monkeypatch):
    """One step with the hint from a slightly displaced geometry must land very close to the minimum."""
    monkeypatch.setattr(pr, "_check_result", lambda *args: None)  # the pair potential likes symmetric crystals
    (out,) = run([low_symmetry()])
    assert out["prerelax"]["status"] == "relaxed", out["prerelax"]
    hint = out["relax_hint"]
    c = pr.Crystal(out)
    n = len(hint["hessian"])
    strain = np.zeros((n, 3, 3))
    for k, row in enumerate(hint["strain"]):
        xx, yy, zz, yz, xz, xy = row
        strain[k] = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
    atoms = np.array(hint["atoms"])
    h = np.array(hint["hessian"])
    # everything in Hartree and bohr, as the engine sees it
    lat, pos = c.lattice / pr.BOHR, c.frac @ c.lattice / pr.BOHR

    def grad(q):
        f = np.eye(3) + np.einsum("k,kab->ab", q, strain)
        l, r = lat @ f, (pos + np.einsum("k,kia->ia", q, atoms)) @ f
        _, force, s = MorseModel().evaluate([(c.numbers(), l * pr.BOHR, r * pr.BOHR)])[0]
        force = force * pr.BOHR / pr.HA2EV
        s = s * pr.BOHR**3 / pr.HA2EV
        return np.einsum("kab,ab->k", strain, np.linalg.det(l) * s @ np.linalg.inv(f)) - np.einsum(
            "kia,ia->k", atoms, force @ f
        )

    # relax fully with the hint first, the output is only converged to the tolerance of the tool
    q0 = np.zeros(n)
    for _ in range(30):
        q0 = q0 - np.linalg.solve(h, grad(q0))
    assert np.abs(grad(q0)).max() < 1e-9
    dq = 0.02 * np.random.default_rng(3).normal(size=n)
    q1 = q0 + dq - np.linalg.solve(h, grad(q0 + dq))
    assert np.linalg.norm(q1 - q0) < 0.15 * np.linalg.norm(dq)


# --- refusals --------------------------------------------------------------------------------------------------------


def unchanged(d, out, status="refused"):
    assert out["prerelax"]["status"] == status, out["prerelax"]
    assert out["prerelax"]["reason"]
    assert {k: v for k, v in out.items() if k not in ("prerelax", "relax_hint")} == d


def test_unreadable_lines_pass_unchanged():
    lines = ["{broken", '{"path": "no_such_file.json"}', '"text"', "[1, 2]", '{"path": 3}']
    assert list(pr.run_stream(lines, MorseModel())) == lines


def test_bad_inputs_pass_with_note():
    bad = []
    d = nacl(id="elem")
    d["unit_cell"]["atom_types"][0] = "Xe"
    d["unit_cell"]["atoms"] = {"Xe": [[0, 0, 0]], "Cl": [[0.5, 0.5, 0.5]]}
    bad.append(d)
    bad.append(nacl(id="close", a=4.0))
    bad.append(rutile(id="same", u=0.0))
    d = nacl(id="flat")
    d["unit_cell"]["lattice_vectors"][2] = d["unit_cell"]["lattice_vectors"][1]
    bad.append(d)
    d = nacl(id="nocell")
    del d["unit_cell"]["lattice_vectors"]
    bad.append(d)
    d = nacl(id="text")
    d["unit_cell"]["atoms"]["Na"] = [["a", 0, 0]]
    bad.append(d)
    d = nacl(id="charged")
    d["parameters"]["extra_charge"] = 1
    bad.append(d)
    bad.append({"id": "empty", "task": 6})
    good = nacl(id="good")
    out = run(bad + [good])
    for a, b in zip(bad, out):
        unchanged(a, b)
    assert out[-1] == run([good])[0]


def test_suspicious_results_are_refused():
    # too large change of volume
    d = nacl(a=12.5)
    unchanged(d, run([d])[0])

    # no convergence
    class Noise(MorseModel):
        def evaluate(self, geometries):
            r = np.random.default_rng(len(geometries))
            return [(e + r.normal(), f, s + 0.1 * r.normal() * np.eye(3)) for e, f, s in super().evaluate(geometries)]

    d = rutile()
    out = run([d], Noise())[0]
    unchanged(d, out)
    assert "settle" in out["prerelax"]["reason"]

    class NaN(MorseModel):
        def evaluate(self, geometries):
            return [(float("nan"), f, s) for _, f, s in super().evaluate(geometries)]

    unchanged(d, run([d], NaN())[0])


def test_symmetry_change_is_refused():
    """A model that pulls a distorted crystal into a more symmetric one must not decide that."""

    class ToCenter(MorseModel):
        def evaluate(self, geometries):
            out = []
            for z, l, p in geometries:
                u = p[1] - p[0] - 0.5 * l.sum(axis=0)
                out.append((u @ u, np.array([2 * u, -2 * u]), np.zeros((3, 3))))
            return out

    d = nacl(task=5)
    d["unit_cell"]["atoms"]["Cl"] = [[0.53, 0.53, 0.53]]
    out = run([d], ToCenter())[0]
    unchanged(d, out)
    assert "symmetry" in out["prerelax"]["reason"]


def test_model_failure_hits_only_one_crystal():
    class Fails(MorseModel):
        def evaluate(self, geometries):
            if any(ELEMENTS[z] == "Ti" for g in geometries for z in g[0]):
                raise RuntimeError("out of memory")
            return super().evaluate(geometries)

    good, bad = nacl(), rutile()
    out = run([good, bad, good], Fails())
    assert out[0] == out[2] == run([good])[0]
    unchanged(bad, out[1])


def test_functionals():
    d = nacl()
    d["parameters"]["xc_functionals"] = ["XC_FUNC_VDWDF2"]
    out = run([d])[0]
    unchanged(d, out, "kept")
    assert "relax_hint" in out
    e = nacl()
    e["parameters"]["xc_functionals"] = ["XC_GGA_X_PBE_SOL", "XC_GGA_C_PBE_SOL"]
    pbe, sol = run([nacl(), e])
    v = [abs(np.linalg.det(cell(x)[0])) for x in (pbe, sol)]
    assert 0.94 < v[1] / v[0] < 0.98


def test_paths_and_main(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "a")
    d = nacl()
    del d["id"], d["task"]
    d["unit_cell"]["atom_files"] = {"Na": "na.json", "Cl": "cl.json"}
    (tmp_path / "a" / "sirius.json").write_text(json.dumps(d))
    lines = [json.dumps({"path": "a/sirius.json"})]
    over = {"parameters": {"ngridk": [3, 3, 3]}}
    lines.append(json.dumps({"id": 7, "task": "relax_cell", "path": "a/sirius.json", **over}))
    lines.append(json.dumps({"id": 8, "task": "relax-cell", "path": "a"}))
    (tmp_path / "in.jsonl").write_text("\n".join(lines) + "\n\n")
    assert pr.main([str(tmp_path / "in.jsonl"), str(tmp_path / "out.jsonl"), "--model", "morse"]) == 0
    out = [json.loads(l) for l in open(tmp_path / "out.jsonl")]
    assert len(out) == 3
    assert out[0]["prerelax"]["status"] == "kept"  # no task
    assert out[1]["id"] == 7 and out[1]["prerelax"]["status"] == "relaxed"
    assert out[1]["parameters"] == {"xc_functionals": PBE, "ngridk": [3, 3, 3]}
    assert out[2]["prerelax"]["status"] == "relaxed" and "path" not in out[2]
    # the species files are found also when the stream moves to another folder
    d = nacl(task="relax_cell")
    d["unit_cell"]["atom_files"] = {"Na": "a/na.json", "Cl": "a/cl.json"}
    (tmp_path / "in.jsonl").write_text(json.dumps(d))
    pr.main([str(tmp_path / "in.jsonl"), str(tmp_path / "a" / "out.jsonl"), "--model", "morse"])
    moved = json.loads((tmp_path / "a" / "out.jsonl").read_text())
    assert moved["unit_cell"]["atom_files"]["Cl"] == str(tmp_path / "a" / "cl.json")
    assert out[1]["unit_cell"]["atom_files"]["Na"] == str(tmp_path / "a" / "na.json")


# --- real models, only when they are installed and their weights are given -------------------------------------------


@pytest.mark.parametrize("name", ["orb", "mace", "mattersim"])
def test_real_model(name):
    weights = os.environ.get(f"PRERELAX_{name.upper()}_WEIGHTS")
    if not weights:
        pytest.skip(f"PRERELAX_{name.upper()}_WEIGHTS is not set")
    from prerelax_models import create_model

    model = create_model(name, weights=weights)
    entries = [nacl(a=10.6), rutile(a=8.7, c=5.6, u=0.305)]
    alone = [run([e], model)[0] for e in entries]
    both = run(entries, model)
    for a, b in zip(alone, both):
        assert a["prerelax"]["status"] == b["prerelax"]["status"] == "relaxed", a["prerelax"]
        assert np.allclose(cell(a)[0], cell(b)[0], atol=1e-3)
    # PBE lattice constants: NaCl 5.70 A
    assert abs(cell(alone[0])[0][0, 1] * 2 - 5.70) < 0.05
