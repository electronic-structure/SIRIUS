#!/usr/bin/env python3
# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Bring a stream of crystals close to their relaxed shape before the DFT relaxation.

    prerelax.py in.jsonl out.jsonl --model orb --device cuda

Every line of the stream is a sirius.json dictionary (or {"path": ..} of one) with the additional keys "id" and "task",
as for sirius.stream.
Lattice and positions of the crystals that ask for a relaxation are improved with a machine-learned potential, many
crystals per model call. Two keys are added to the line:

  "prerelax"     what was done or why the crystal was left alone, and the original geometry
  "relax_hint"   Hessian of the model at the geometry of this line, a starting point for the DFT relaxation

Nothing is ever dropped: when in doubt the original geometry goes through. See README.md for the formats.
"""

import argparse
import copy
import json
import math
import os
import re
import sys

import numpy as np

# same values as in src/core/constants.hpp
BOHR = 0.52917721067  # Angstrom
HA2EV = 27.21138505

# names of sirius.stream and numbers of sirius.scf
TASKS = {"relax_atoms": "relax_atoms", "relax_cell": "relax_cell", "5": "relax_atoms", "6": "relax_cell"}

GPA = 0.0062415091258832585  # eV/A^3


class Refused(Exception):
    """The crystal is passed on with its original geometry."""


class TooFar(Refused):
    """The model minimum is suspiciously far away. The original geometry is kept, the Hessian there is still useful."""


class BadInput(Refused):
    """The input can't be understood. SIRIUS will tell what is wrong with it."""


# ---------------------------------------------------------------------------------------------------------------------
# reading and writing of the SIRIUS input
# ---------------------------------------------------------------------------------------------------------------------

_element_cache = {}


def element_of_label(label, fname=None):
    """Element of an atom type: from the species file if it can be read, else from the label (Fe, Fe1, Fe_up)."""
    from prerelax_models import ELEMENTS

    if fname:
        if fname not in _element_cache:
            _element_cache[fname] = _element_of_file(fname)
        if _element_cache[fname] in ELEMENTS[1:]:
            return _element_cache[fname]
    m = re.match(r"([A-Z][a-z]?)(?![a-z])", label)
    if m and m.group(1) in ELEMENTS[1:]:
        return m.group(1)
    raise BadInput(f"can't tell the element of atom type '{label}'")


def _element_of_file(fname):
    try:
        with open(fname, errors="replace") as f:
            head = f.read(1 << 16)
            if head.lstrip().startswith("{"):
                d = json.loads(head + f.read())
                if "pseudo_potential" in d:
                    return d["pseudo_potential"]["header"]["element"].strip()
                return d["symbol"].strip()  # full-potential species
        m = re.search(r'\belement\s*=\s*"\s*([A-Za-z]+)\s*"', head)
        return m.group(1).capitalize() if m else None
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None


def relaxation_task(entry, default=None):
    """'relax_atoms', 'relax_cell' or None if the crystal is not to be relaxed."""
    task = entry.get("task", default)
    return TASKS.get(str(task).lower().replace("-", "_").replace(" ", "_"))


class Crystal:
    """Geometry of one input in Angstrom. Atoms are in the order of SIRIUS: by atom type, then as listed."""

    def __init__(self, inp, base_dir="."):
        try:
            uc = inp["unit_cell"]
            self.lattice = np.array(uc["lattice_vectors"], dtype=float) * float(uc.get("lattice_vectors_scale", 1.0))
            self.lattice *= BOHR
            units = uc.get("atom_coordinate_units", "lattice")
            files = uc.get("atom_files", {})
            self.labels, rows = [], []
            for label in uc["atom_types"]:
                for row in uc["atoms"].get(label, []):
                    self.labels.append(label)
                    rows.append([float(x) for x in row])
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise BadInput(f"unit_cell is incomplete ({type(e).__name__}: {e})") from e

        if self.lattice.shape != (3, 3) or not np.all(np.isfinite(self.lattice)):
            raise BadInput("lattice_vectors must be a 3x3 matrix")
        if not rows or any(len(r) not in (3, 6) for r in rows):
            raise BadInput("no atoms or wrong number of coordinates")
        self.volume = abs(np.linalg.det(self.lattice))
        if self.volume < 1e-3:
            raise BadInput("lattice vectors are linearly dependent")
        pos = np.array([r[:3] for r in rows])
        if not np.all(np.isfinite(pos)):
            raise BadInput("atomic coordinates are not finite")
        if units == "lattice":
            self.frac = pos
        elif units in ("au", "A"):
            self.frac = (pos * (BOHR if units == "au" else 1.0)) @ np.linalg.inv(self.lattice)
        else:
            raise BadInput(f"unknown atom_coordinate_units '{units}'")
        self.moments = [r[3:] for r in rows]

        def path(label):
            f = files.get(label)
            return os.path.join(base_dir, f) if isinstance(f, str) else None

        self.symbols = [element_of_label(l, path(l)) for l in self.labels]

    @property
    def num_atoms(self):
        return len(self.labels)

    def numbers(self):
        from prerelax_models import ELEMENTS

        return np.array([ELEMENTS.index(s) for s in self.symbols])

    def kinds(self):
        """Integers that differ for atoms which symmetry must not exchange: other type or other starting moment."""
        keys = [(l, tuple(round(x, 4) for x in m) if any(m) else ()) for l, m in zip(self.labels, self.moments)]
        order = {k: i + 1 for i, k in enumerate(dict.fromkeys(keys))}
        return [order[k] for k in keys]


def write_geometry(inp, crystal, lattice, frac):
    """New input dictionary with this lattice (Angstrom) and these fractional positions. Moments are kept."""
    out = dict(inp)
    uc = dict(inp["unit_cell"])
    uc["lattice_vectors"] = (np.asarray(lattice) / BOHR).tolist()
    uc["lattice_vectors_scale"] = 1.0
    uc["atom_coordinate_units"] = "lattice"
    atoms = {label: [] for label in uc["atoms"]}
    for label, f, m in zip(crystal.labels, frac, crystal.moments):
        atoms[label].append([float(x) for x in f] + list(m))
    uc["atoms"] = atoms
    out["unit_cell"] = uc
    return out


# ---------------------------------------------------------------------------------------------------------------------
# degrees of freedom allowed by symmetry
# ---------------------------------------------------------------------------------------------------------------------

_S = math.sqrt(0.5)
# orthonormal basis of the symmetric 3x3 matrices
STRAIN_BASIS = np.zeros((6, 3, 3))
for _i, (_a, _b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
    STRAIN_BASIS[_i, _a, _b] = STRAIN_BASIS[_i, _b, _a] = 1.0 if _a == _b else _S


class Modes:
    """Collective coordinates q of all strains and displacements which keep the symmetry.

    Reference geometry: lattice h, positions r. With the coordinates q

        strain      e = sum_k q_k strain[k]         (symmetric, so the crystal is not rotated)
        displacem.  u = sum_k q_k atoms[k]
        lattice     h' = h (1 + e)
        positions   r' = (r + u) (1 + e)

    q is a length: strains are multiplied with sqrt(N) (V/N)^(1/3), so that one unit of any mode moves the atoms by
    a similar amount.
    """

    def __init__(self, lattice, frac, kinds, relax_cell=True, symprec=1e-4):
        import spglib

        self.lattice, self.frac = np.array(lattice), np.array(frac)
        n = len(frac)
        self.scale = math.sqrt(n) * (abs(np.linalg.det(lattice)) / n) ** (1 / 3)
        sym = None
        try:
            sym = spglib.get_symmetry((self.lattice, self.frac, kinds), symprec=symprec)
        except Exception:  # newer versions of spglib raise
            pass
        ops = zip(sym["rotations"], sym["translations"]) if sym is not None else [(np.eye(3, dtype=int), np.zeros(3))]

        dim = 6 + 3 * n
        proj = np.zeros((dim, dim))
        num_ops = 0
        lt = self.lattice.T
        lti = np.linalg.inv(lt)
        kinds = np.asarray(kinds)
        for w, t in ops:
            u, _, vt = np.linalg.svd(lt @ w @ lti)
            rot = u @ vt
            image = self.frac @ w.T + t
            d = image[:, None, :] - self.frac[None, :, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ self.lattice, axis=-1) + 1e3 * (kinds[:, None] != kinds[None, :])
            perm = np.argmin(dist, axis=1)
            if len(set(perm)) != n:
                continue
            m = np.zeros((dim, dim))
            m[:6, :6] = np.einsum("iab,ac,jcd,bd->ij", STRAIN_BASIS, rot, STRAIN_BASIS, rot)
            for i, j in enumerate(perm):
                m[6 + 3 * j : 9 + 3 * j, 6 + 3 * i : 9 + 3 * i] = rot
            proj += m
            num_ops += 1
        self.num_ops = num_ops
        proj /= num_ops
        # no uniform translation
        t = np.zeros((dim, dim))
        t[6:, 6:] = np.eye(3 * n) - np.kron(np.ones((n, n)) / n, np.eye(3))
        t[:6, :6] = np.eye(6) if relax_cell else 0.0
        proj = t @ proj @ t
        ev, vec = np.linalg.eigh(0.5 * (proj + proj.T))
        vec = vec[:, ev > 0.999].T
        # modes of pure strain first; the projector does not couple the two blocks
        strain = _independent(vec[:, :6])
        atoms = _independent(vec[:, 6:])
        self.strain = np.zeros((len(strain) + len(atoms), 3, 3))
        self.atoms = np.zeros((len(strain) + len(atoms), n, 3))
        self.strain[: len(strain)] = np.einsum("ki,iab->kab", strain, STRAIN_BASIS) / self.scale
        self.atoms[len(strain) :] = atoms.reshape(-1, n, 3)

    def __len__(self):
        return len(self.strain)

    def geometry(self, q):
        """Lattice and Cartesian positions at q."""
        f = np.eye(3) + np.einsum("k,kab->ab", q, self.strain)
        u = np.einsum("k,kia->ia", q, self.atoms)
        return self.lattice @ f, (self.frac @ self.lattice + u) @ f

    def moved(self, q):
        """The same modes around the geometry at q."""
        new = copy.copy(self)
        new.lattice, pos = self.geometry(q)
        new.frac = pos @ np.linalg.inv(new.lattice)
        return new

    def gradient(self, q, forces, stress):
        """dE/dq from forces and stress at q."""
        f = np.eye(3) + np.einsum("k,kab->ab", q, self.strain)
        volume = abs(np.linalg.det(self.lattice @ f))
        de = volume * stress @ np.linalg.inv(f)
        return np.einsum("kab,ab->k", self.strain, de) - np.einsum("kia,ia->k", self.atoms, forces @ f)

    def symmetrized(self, forces, stress):
        """Parts of forces and stress along the allowed modes. The rest can't be relaxed and must not be judged."""
        s = np.einsum("kab,ab->k", self.strain, stress) * self.scale
        a = np.einsum("kia,ia->k", self.atoms, forces)
        return np.einsum("k,kia->ia", a, self.atoms), np.einsum("k,kab->ab", s, self.strain) * self.scale


def _independent(rows):
    """Orthonormal basis of the space spanned by the rows, with a reproducible choice."""
    dim = rows.shape[1]
    proj = rows.T @ rows
    basis = []
    for i in range(dim):
        v = proj[:, i].copy()
        for _ in range(2):
            for b in basis:
                v -= (b @ v) * b
        if np.linalg.norm(v) > 1e-2 * max(np.linalg.norm(proj[:, i]), 1e-12) and np.linalg.norm(proj[:, i]) > 1e-2:
            basis.append(v / np.linalg.norm(v))
    return np.array(basis).reshape(-1, dim)


def num_symmetries(lattice, frac, kinds, symprec):
    import spglib

    try:
        sym = spglib.get_symmetry((lattice, frac, kinds), symprec=symprec)
        return len(sym["rotations"]) if sym is not None else 1
    except Exception:
        return 1


def space_group(lattice, frac, kinds, symprec):
    import spglib

    try:
        return str(spglib.get_spacegroup((lattice, frac, kinds), symprec=symprec))
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------------------------------------------------
# exchange-correlation functional
# ---------------------------------------------------------------------------------------------------------------------


def functional_family(inp):
    """'PBE', 'PBEsol', 'LDA' or None for anything else."""
    names = set(inp.get("parameters", {}).get("xc_functionals", []))
    if names == {"XC_GGA_X_PBE", "XC_GGA_C_PBE"}:
        return "PBE"
    if names == {"XC_GGA_X_PBE_SOL", "XC_GGA_C_PBE_SOL"}:
        return "PBEsol"
    if "XC_LDA_X" in names and len(names) == 2 and all(n.startswith("XC_LDA_") for n in names):
        return "LDA"
    return None


def volume_ratio(symbols, functional):
    """Volume at the minimum of the functional over that of PBE, estimated from per-element numbers."""
    if functional == "PBE":
        return 1.0
    from prerelax_functionals import LOG_VOLUME_RATIO

    table = LOG_VOLUME_RATIO[functional]
    return math.exp(sum(table.get(s, table["default"]) for s in symbols) / len(symbols))


# ---------------------------------------------------------------------------------------------------------------------
# relaxation of one crystal
# ---------------------------------------------------------------------------------------------------------------------


class Options:
    fmax = 0.005  # eV/A
    smax = 0.03 * GPA  # eV/A^3
    max_steps = 150
    max_move = 0.15  # A, largest step of an atom
    max_volume_change = 0.15
    max_strain = 0.10
    max_displacement = 0.6  # A
    max_energy_gain = 0.25  # eV/atom
    min_distance = 0.55  # in units of the sum of covalent radii
    symprec = 1e-4  # A, symmetry to be kept
    symprec_check = 0.03  # A, symmetry that must not change
    fd_step = 0.02  # A, for the Hessian
    max_modes = 60  # beyond this the Hessian of the optimiser is used instead of finite differences
    min_curvature = 0.1  # eV/A^2
    hessian = True
    any_functional = False
    keep_geometry = False


# Covalent radii of Cordero et al. (2008) in Angstrom, by atomic number, up to Cm.
COVALENT_RADII = (
    "0 .31 .28 1.28 .96 .84 .76 .71 .66 .57 .58 1.66 1.41 1.21 1.11 1.07 1.05 1.02 1.06 2.03 1.76 1.70 1.60 1.53 1.39 "
    "1.39 1.32 1.26 1.24 1.32 1.22 1.22 1.20 1.19 1.20 1.20 1.16 2.20 1.95 1.90 1.75 1.64 1.54 1.47 1.46 1.42 1.39 "
    "1.45 1.44 1.42 1.39 1.39 1.38 1.39 1.40 2.44 2.15 2.07 2.04 2.03 2.01 1.99 1.98 1.98 1.96 1.94 1.92 1.92 1.89 "
    "1.90 1.87 1.87 1.75 1.70 1.62 1.51 1.44 1.41 1.36 1.36 1.32 1.45 1.46 1.48 1.40 1.50 1.50 2.60 2.21 2.15 2.06 "
    "2.00 1.96 1.90 1.87 1.80 1.69"
).split()


def closest_contact(z, lattice, positions):
    """Smallest distance between two atoms in units of the sum of their covalent radii."""
    radii = np.array([float(COVALENT_RADII[i]) if i < len(COVALENT_RADII) else 1.5 for i in z])
    # images needed to see all pairs closer than 5 A
    recip = np.linalg.inv(lattice).T
    n = np.ceil(5.0 * np.linalg.norm(recip, axis=1)).astype(int)
    n = np.minimum(n, 6)
    t = np.array(np.meshgrid(*[np.arange(-i, i + 1) for i in n], indexing="ij")).reshape(3, -1).T
    f = positions @ np.linalg.inv(lattice)
    best = np.inf
    for i in range(len(z)):
        d = f - f[i]
        d -= np.round(d)
        r = np.linalg.norm((d[:, None, :] + t[None, :, :]) @ lattice, axis=-1)
        r[i, len(t) // 2] = np.inf
        best = min(best, np.min(r / (radii[i] + radii)[:, None]))
    return float(best)


def newton_step(b, g, floor):
    ev, vec = np.linalg.eigh(b)
    return -vec @ ((vec.T @ g) / np.maximum(np.abs(ev), floor))


def bfgs_update(b, s, y):
    sy = s @ y
    if sy <= 1e-3 * np.linalg.norm(s) * np.linalg.norm(y) or np.linalg.norm(s) < 1e-9:
        return b
    bs = b @ s
    return b + np.outer(y, y) / sy - np.outer(bs, bs) / (s @ bs)


def minimize(modes, z, q, b, opt, pressure=0.0):
    """Trust-region BFGS in the symmetric subspace. Generator: yields geometries, receives (energy, forces, stress)."""
    trust = opt.max_move
    best = None  # energy, q, gradient of the best point
    num_steps = 0
    first_energy = None
    while True:
        lattice, pos = modes.geometry(q)
        ((e, f, s),) = yield [(z, lattice, pos)]
        num_steps += 1
        if not (math.isfinite(e) and np.all(np.isfinite(f)) and np.all(np.isfinite(s))):
            raise Refused("the model returned numbers that are not finite")
        volume = abs(np.linalg.det(lattice))
        first_energy = e if first_energy is None else first_energy
        e += pressure * volume
        s = s + pressure * np.eye(3)
        g = modes.gradient(q, f, s)
        fs, ss = modes.symmetrized(f, s)
        if best is not None:
            b = bfgs_update(b, q - best[1], g - best[2])
        noise = 1e-5 * len(z)
        if best is None or e <= best[0] + noise:
            if best is not None:
                trust = min(1.5 * trust, 2 * opt.max_move)
            best = (e, q, g)
            converged = np.max(np.linalg.norm(fs, axis=1)) < opt.fmax and np.max(np.abs(ss)) < opt.smax
            if converged:
                return q, b, num_steps, first_energy, e - pressure * volume
        else:
            trust *= 0.3
        if num_steps >= opt.max_steps or trust < 1e-5:
            raise Refused(
                f"forces of the model do not settle: {np.max(np.linalg.norm(fs, axis=1)):.3f} eV/A, "
                f"{np.max(np.abs(ss)) / GPA:.2f} GPa after {num_steps} steps"
            )
        step = newton_step(b, best[2], opt.min_curvature)
        # length of the step: largest movement of an atom or of an average cell edge
        e_part = np.einsum("k,kab->ab", step, modes.strain) * modes.scale / math.sqrt(len(z))
        size = max(
            np.max(np.linalg.norm(np.einsum("k,kia->ia", step, modes.atoms), axis=1)), np.linalg.norm(e_part, 2)
        )
        q = best[1] + step * min(1.0, trust / max(size, 1e-12))


def hessian(modes, z, b, opt, pressure=0.0):
    """Hessian of the model at the reference geometry of the modes. Generator like minimize()."""
    n = len(modes)
    if n > opt.max_modes:
        h, source = b, "optimiser"
    else:
        shifts = [sign * opt.fd_step * np.eye(n)[k] for k in range(n) for sign in (1, -1)]
        results = yield [(z, *modes.geometry(x)) for x in shifts]
        g = [modes.gradient(x, f, s + pressure * np.eye(3)) for x, (_, f, s) in zip(shifts, results)]
        h = np.array([(g[2 * k] - g[2 * k + 1]) / (2 * opt.fd_step) for k in range(n)])
        h = 0.5 * (h + h.T)
        source = "finite differences"
    if not np.all(np.isfinite(h)):
        return None, source, 0
    # The matrix is used as a preconditioner and must be positive.
    ev, vec = np.linalg.eigh(h)
    num_soft = int(np.sum(ev < opt.min_curvature))
    ev = np.maximum(np.abs(ev), opt.min_curvature)
    return (vec * ev) @ vec.T, source, num_soft


def make_hint(modes, h, source, model_name):
    """The entry "relax_hint" of the stream, in Hartree and bohr."""
    return {
        "format": 1,
        "source": f"{model_name}, {source}",
        "strain": [
            [round(float(m[a, c]) * BOHR, 12) for a, c in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))]
            for m in modes.strain
        ],
        "atoms": [[[round(float(x), 12) for x in row] for row in m] for m in modes.atoms],
        "hessian": (h * BOHR**2 / HA2EV).tolist(),
    }


def prerelax(crystal, inp, model, opt, relax_cell=True):
    """Generator for one crystal: yields lists of geometries, receives lists of results, returns the new dictionary."""
    note = {"status": "kept", "model": model.name}
    cautions = []
    out = dict(inp)
    out.pop("relax_hint", None)

    def finish(reason=None):
        if reason:
            note["reason"] = reason
        if cautions:
            note["caution"] = cautions
        out["prerelax"] = note
        return out

    missing = sorted(set(crystal.symbols) - set(model.symbols))
    if missing:
        raise Refused(f"element not covered by the model: {', '.join(missing)}")
    param = inp.get("parameters", {})
    if float(param.get("extra_charge", 0) or 0) != 0:
        raise Refused("charged cell")

    z, kinds = crystal.numbers(), crystal.kinds()
    contact0 = closest_contact(z, crystal.lattice, crystal.frac @ crystal.lattice)
    if contact0 < opt.min_distance:
        raise Refused(f"atoms too close in the input: {contact0:.2f} of the sum of covalent radii")
    if crystal.volume / crystal.num_atoms > 200:
        raise Refused(f"input has {crystal.volume / crystal.num_atoms:.0f} A^3 per atom")

    modes = Modes(crystal.lattice, crystal.frac, kinds, relax_cell, opt.symprec)
    if len(modes) == 0:
        return finish("symmetry leaves nothing to relax")
    n_ops = num_symmetries(crystal.lattice, crystal.frac, kinds, opt.symprec_check)
    note["space_group"] = space_group(crystal.lattice, crystal.frac, kinds, opt.symprec_check)

    if set(crystal.symbols) & {"Cr", "Mn", "Fe", "Co", "Ni", "Eu", "Gd"} and int(param.get("num_mag_dims", 0) or 0) == 0:
        cautions.append("non-magnetic input, but the model was trained on spin-polarised data")
    with_u = set(crystal.symbols) & {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"} and set(crystal.symbols) & {"O", "F"}
    has_u = bool(inp.get("hubbard")) and bool(param.get("hubbard_correction", True))
    if bool(with_u) != has_u:
        cautions.append(
            "the model was trained with Hubbard U for this compound, the input has none"
            if with_u
            else "the input has a Hubbard U that the model does not know"
        )

    q = np.zeros(len(modes))
    b = 8.0 * np.eye(len(modes))
    pressure = 0.0
    functional = functional_family(inp)
    if opt.keep_geometry:
        note["reason"] = "geometry kept on request"
    elif functional is None and not opt.any_functional:
        note["reason"] = "geometry kept: exchange-correlation functional is not known to the model"
    else:
        ratio = volume_ratio(crystal.symbols, functional) if functional and relax_cell else 1.0
        q, b, num_steps, e0, e1 = yield from minimize(modes, z, q, b, opt)
        if ratio != 1.0:
            # Another functional than that of the model: put the crystal under the pressure that gives the expected
            # volume, so that the shape and the positions follow.
            lattice, pos = modes.geometry(q)
            ((_, _, s),) = yield [(z, lattice * ratio ** (1 / 3), pos * ratio ** (1 / 3))]
            pressure = -np.trace(s) / 3
            q, b, n, _, e1 = yield from minimize(modes, z, q, b, opt, pressure)
            num_steps += n + 1
            note["volume_ratio"] = {"functional": functional, "to_PBE": round(ratio, 4)}
        lattice, pos = modes.geometry(q)
        frac = pos @ np.linalg.inv(lattice)
        try:
            _check_result(crystal, z, kinds, n_ops, modes, q, lattice, pos, frac, e0, e1, opt)
        except TooFar as e:
            note.update(status="refused", reason=str(e))
            q, pressure = np.zeros(len(modes)), 0.0
        else:
            out = write_geometry(out, crystal, lattice, frac)
            u = np.einsum("k,kia->ia", q, modes.atoms)
            uc = inp["unit_cell"]
            note.update(
                status="relaxed",
                steps=num_steps,
                volume_change=round(abs(np.linalg.det(lattice)) / crystal.volume - 1, 5),
                max_displacement=round(float(np.max(np.linalg.norm(u, axis=1))) / BOHR, 5),
                energy_change=round((e1 - e0) / HA2EV, 7),
                original={
                    k: uc[k]
                    for k in ("lattice_vectors", "lattice_vectors_scale", "atom_coordinate_units", "atoms")
                    if k in uc
                },
            )

    if opt.hessian:
        h, source, num_soft = yield from hessian(modes.moved(q), z, b, opt, pressure)
        if h is not None:
            out["relax_hint"] = make_hint(modes, h, source, model.name)
            if num_soft:
                note["soft_modes"] = num_soft
    return finish()


def _check_result(crystal, z, kinds, n_ops, modes, q, lattice, pos, frac, e0, e1, opt):
    dv = abs(np.linalg.det(lattice)) / crystal.volume - 1
    if abs(dv) > opt.max_volume_change:
        raise TooFar(f"volume would change by {100 * dv:.1f} %")
    strain = np.linalg.norm(np.einsum("k,kab->ab", q, modes.strain), 2)
    if strain > opt.max_strain:
        raise TooFar(f"cell would be strained by {100 * strain:.1f} %")
    move = np.max(np.linalg.norm(np.einsum("k,kia->ia", q, modes.atoms), axis=1))
    if move > opt.max_displacement:
        raise TooFar(f"an atom would move by {move:.2f} A")
    contact = closest_contact(z, lattice, pos)
    if contact < opt.min_distance:
        raise Refused(f"atoms would come too close: {contact:.2f} of the sum of covalent radii")
    if (e0 - e1) / len(z) > opt.max_energy_gain:
        raise Refused(f"model energy drops by {(e0 - e1) / len(z):.2f} eV per atom")
    n = num_symmetries(lattice, frac, kinds, opt.symprec_check)
    if n != n_ops:
        raise Refused(f"number of symmetry operations would change from {n_ops} to {n}")


# ---------------------------------------------------------------------------------------------------------------------
# stream
# ---------------------------------------------------------------------------------------------------------------------


def merge(target, patch):
    """RFC 7396, the same as in sirius.stream."""
    if not isinstance(patch, dict):
        return patch
    target = dict(target) if isinstance(target, dict) else {}
    for k, v in patch.items():
        if v is None:
            target.pop(k, None)
        else:
            target[k] = merge(target.get(k), v)
    return target


def absolute_species(entry, folder):
    """Make the names of species files independent of the place of the stream."""
    files = entry.get("unit_cell", {}).get("atom_files", {})
    if files:
        entry["unit_cell"]["atom_files"] = {
            k: v if "{" in v else os.path.normpath(os.path.join(os.path.abspath(folder), v)) for k, v in files.items()
        }


def read_entry(line, base_dir):
    """Input dictionary of a line and the folder of its species files.

    A line with "path" (a file or a folder with sirius.json) is replaced by the content of the file, its other keys are
    merged over it.
    """
    entry = json.loads(line)
    if not isinstance(entry, dict):
        raise ValueError("not a dictionary")
    if "path" in entry:
        fname = os.path.join(base_dir, entry["path"])
        if os.path.isdir(fname):
            fname = os.path.join(fname, "sirius.json")
        with open(fname) as f:
            content = json.load(f)
        entry = merge(content, {k: v for k, v in entry.items() if k != "path"})
        base_dir = os.path.dirname(os.path.abspath(fname))
        absolute_species(entry, base_dir)
    return entry, base_dir


class Job:
    """One line of the stream on its way through the batch."""

    def __init__(self, line, base_dir, model, opt, default_task, move):
        self.output = line.rstrip("\n")
        self.gen = None
        self.request = None
        self.inp = None
        self.status = "unreadable"
        self.reason = ""
        self.model = model
        try:
            self.inp, base = read_entry(line, base_dir)
            if move:
                absolute_species(self.inp, base)
        except (ValueError, OSError, AttributeError, TypeError) as e:
            # the engine has to report it
            self.reason = str(e)
            return
        task = relaxation_task(self.inp, default_task)
        if task is None:
            self.status, self.reason = "kept", "task is not a relaxation"
            self._write(dict(self.inp, prerelax={"status": "kept", "reason": self.reason}))
            return
        try:
            self.gen = prerelax(Crystal(self.inp, base), self.inp, model, opt, task == "relax_cell")
            self._advance(None)
        except Exception as e:
            self._refuse(e)

    def _write(self, dictionary):
        self.output = json.dumps(dictionary)

    def _advance(self, results):
        self.request = None
        try:
            self.request = self.gen.send(results)
        except StopIteration as stop:
            self.gen = None
            self.status = stop.value["prerelax"]["status"]
            self.reason = stop.value["prerelax"].get("reason", "")
            self._write(stop.value)

    def advance(self, results):
        """Hand over the results of the last request. An error concerns this crystal only."""
        try:
            self._advance(results)
        except Exception as e:
            self._refuse(e)

    def _refuse(self, e):
        self.gen = self.request = None
        self.status = "refused"
        self.reason = str(e) if isinstance(e, Refused) else f"{type(e).__name__}: {e}"
        out = {k: v for k, v in self.inp.items() if k != "relax_hint"}
        out["prerelax"] = {"status": "refused", "reason": self.reason, "model": self.model.name}
        self._write(out)

    @property
    def done(self):
        return self.gen is None


def evaluate(model, geometries, max_atoms):
    """Results for all geometries, in calls of at most max_atoms atoms. A bad geometry gives an exception object."""
    results = [None] * len(geometries)
    # similar sizes together
    order = sorted(range(len(geometries)), key=lambda i: len(geometries[i][0]))
    chunks, size = [[]], 0
    for i in order:
        n = len(geometries[i][0])
        if chunks[-1] and size + n > max_atoms:
            chunks.append([])
            size = 0
        chunks[-1].append(i)
        size += n
    while chunks:
        chunk = chunks.pop()
        if not chunk:
            continue
        try:
            for i, r in zip(chunk, model.evaluate([geometries[i] for i in chunk])):
                results[i] = r
        except Exception as e:  # out of memory or one bad crystal: split until it is alone
            if len(chunk) == 1:
                results[chunk[0]] = e
            else:
                chunks += [chunk[: len(chunk) // 2], chunk[len(chunk) // 2 :]]
    return results


def run_stream(lines, model, opt=None, base_dir=".", max_atoms=1000, default_task=None, move=False, log=None):
    """Generator over the output lines, in the order of the input.

    default_task is for lines without "task"; with move the names of species files are made absolute.
    """
    opt = opt or Options()
    lines = iter(lines)
    queue = []  # jobs in input order; finished ones wait here for their turn
    active = []
    more = True
    while more or queue:
        # new crystals enter as long as there is room
        while more and sum(len(g[0]) for j in active for g in j.request) < max_atoms and len(queue) < 100000:
            line = next(lines, None)
            if line is None:
                more = False
                break
            if not line.strip():
                continue
            job = Job(line, base_dir, model, opt, default_task, move)
            queue.append(job)
            if not job.done:
                active.append(job)
        if active:
            geometries = [g for j in active for g in j.request]
            results = evaluate(model, geometries, max_atoms)
            i = 0
            for j in active:
                n = len(j.request)
                part = results[i : i + n]
                i += n
                err = next((r for r in part if isinstance(r, Exception)), None)
                if err is not None:
                    j._refuse(err)
                else:
                    j.advance(part)
            active = [j for j in active if not j.done]
        while queue and queue[0].done:
            job = queue.pop(0)
            if log:
                log(job)
            yield job.output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="stream of crystals, one per line; - for stdin")
    p.add_argument("output", help="improved stream; - for stdout")
    p.add_argument("--model", default="orb", help="orb, mace or mattersim (default: %(default)s)")
    p.add_argument("--weights", help="file with the weights; downloaded when not given")
    p.add_argument("--device", default="cpu", help="cpu or cuda (default: %(default)s)")
    p.add_argument("--dtype", default=None, help="float64 or float32 (default: that of the model)")
    p.add_argument("--max-atoms", type=int, default=1000, help="atoms per model call (default: %(default)s)")
    p.add_argument("--task", default="energy", help="task of lines without \"task\", as for sirius.stream")
    p.add_argument("--no-hessian", action="store_true", help="do not write relax_hint")
    p.add_argument("--hessian-only", action="store_true", help="write relax_hint but keep all geometries")
    p.add_argument("--any-functional", action="store_true", help="also move crystals with an unknown XC functional")
    a = p.parse_args(argv)

    from prerelax_models import create_model

    args = {"weights": a.weights, "device": a.device}
    if a.dtype:
        args["dtype"] = a.dtype
    model = create_model(a.model, **args)
    opt = Options()
    opt.hessian = not a.no_hessian
    opt.any_functional = a.any_functional
    opt.keep_geometry = a.hessian_only

    count = {}

    def log(job):
        count[job.status] = count.get(job.status, 0) + 1
        ident = job.inp.get("id", "?") if job.inp else "?"
        print(f"{ident}: {job.status}{': ' if job.reason else ''}{job.reason}", file=sys.stderr)

    fin = sys.stdin if a.input == "-" else open(a.input)
    fout = sys.stdout if a.output == "-" else open(a.output, "w")
    base = "." if a.input == "-" else os.path.dirname(os.path.abspath(a.input))
    # names of species files are relative to the folder of the stream
    move = a.output == "-" or os.path.dirname(os.path.abspath(a.output)) != os.path.abspath(base)
    with fin, fout:
        for line in run_stream(fin, model, opt, base, a.max_atoms, a.task, move, log):
            fout.write(line + "\n")
            fout.flush()
    print(", ".join(f"{v} {k}" for k, v in sorted(count.items())), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
