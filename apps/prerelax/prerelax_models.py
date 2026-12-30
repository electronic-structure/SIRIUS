# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Interatomic potentials behind one small interface.

A model has

  name       what is written into the notes of the stream
  symbols    chemical symbols it was trained on
  evaluate(geometries) -> [(energy, forces, stress), ...]

A geometry is (Z, lattice, positions): atomic numbers, lattice vectors as rows and Cartesian positions, in Angstrom.
Energies are in eV, forces in eV/A and stress = dE/dstrain / volume in eV/A^3 (positive when the crystal wants to
shrink, same sign as in SIRIUS). One call to evaluate() is one batched graph evaluation.

The heavy packages (torch and the model itself) are imported only when a model is created.
"""

import os

import numpy as np

ORB_URL = (
    "https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields/orb-v3/"
    "orb-v3-conservative-inf-omat-20250404.ckpt"
)
MACE_URL = (
    "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
)
MATTERSIM_URL = (
    "https://raw.githubusercontent.com/microsoft/mattersim/main/pretrained_models/mattersim-v1.0.0-5M.pth"
)

ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
    "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt "
    "Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()

# The 89 elements of the OMat24, Alexandria and Materials Project data sets.
ELEMENTS_89 = frozenset(e for e in ELEMENTS[1:95] if e not in ("Po", "At", "Rn", "Fr", "Ra"))


def _voigt_to_matrix(s):
    s = np.asarray(s, dtype=float).reshape(-1)
    if s.size == 9:
        return s.reshape(3, 3)
    xx, yy, zz, yz, xz, xy = s
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _ase_atoms(geometry):
    from ase import Atoms

    z, lattice, positions = geometry
    return Atoms(numbers=z, positions=positions, cell=lattice, pbc=True)


def _weights(path, url):
    """Local file with the weights. The download is explicit: nothing is fetched when a path is given."""
    if path:
        return path
    cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "sirius_prerelax")
    fname = os.path.join(cache, os.path.basename(url))
    if not os.path.exists(fname):
        import urllib.request

        os.makedirs(cache, exist_ok=True)
        urllib.request.urlretrieve(url, fname + ".part")
        os.replace(fname + ".part", fname)
    return fname


class OrbModel:
    """Orb-v3 conservative, OMat24 (Apache-2.0, code and weights)."""

    name = "orb-v3-conservative-inf-omat-20250404"
    symbols = ELEMENTS_89

    def __init__(self, weights=None, device="cpu", dtype="float64"):
        import torch
        from orb_models.forcefield import pretrained

        self.torch = torch
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.model, self.adapter = pretrained.orb_v3_conservative_inf_omat(
            weights_path=_weights(weights, ORB_URL),
            device=device,
            precision={"float64": "float64", "float32": "float32-highest"}[dtype],
            compile=False,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def evaluate(self, geometries):
        batch = self.adapter.from_ase_atoms_list(
            [_ase_atoms(g) for g in geometries],
            max_num_neighbors=self.max_num_neighbors(geometries),
            device=self.device,
            output_dtype=self.dtype,
            graph_construction_dtype=self.torch.float64,
        ) if len(geometries) > 1 else self.adapter.from_ase_atoms(
            _ase_atoms(geometries[0]),
            max_num_neighbors=self.max_num_neighbors(geometries),
            device=self.device,
            output_dtype=self.dtype,
            graph_construction_dtype=self.torch.float64,
        )
        out = self.model.predict(batch)
        e = out["energy"].detach().cpu().double().numpy().reshape(-1)
        f = out[self.model.grad_forces_name].detach().cpu().double().numpy()
        s = out[self.model.grad_stress_name].detach().cpu().double().numpy().reshape(len(geometries), -1)
        return _split(geometries, e, f, s)

    def max_num_neighbors(self, geometries):
        """All neighbours inside the 6 A sphere.

        The model was trained with at most 120, but cutting a shell of equivalent neighbours breaks the symmetry
        and makes the energy jump in dense crystals. The cutoff function makes the outer ones unimportant.
        """
        density = max(len(z) / abs(np.linalg.det(l)) for z, l, _ in geometries)
        return max(120, int(1.5 * density * 4.18879 * 6.5**3))


class MaceModel:
    """MACE-MPA-0 medium (MIT, code and weights)."""

    name = "mace-mpa-0-medium"
    symbols = ELEMENTS_89

    def __init__(self, weights=None, device="cpu", dtype="float64"):
        import torch
        from mace import data
        from mace.tools import torch_geometric, utils

        self.torch = torch
        self.data = data
        self.batch_of = torch_geometric.batch.Batch.from_data_list
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.model = torch.load(_weights(weights, MACE_URL), map_location=device, weights_only=False)
        self.model = self.model.to(self.dtype)
        self.z_table = utils.AtomicNumberTable([int(z) for z in self.model.atomic_numbers])
        self.cutoff = float(self.model.r_max)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def evaluate(self, geometries):
        old = self.torch.get_default_dtype()
        self.torch.set_default_dtype(self.dtype)
        try:
            graphs = [
                self.data.AtomicData.from_config(
                    self.data.config_from_atoms(_ase_atoms(g)), z_table=self.z_table, cutoff=self.cutoff
                )
                for g in geometries
            ]
            batch = self.batch_of(graphs).to(self.device)
            out = self.model(batch.to_dict(), compute_stress=True)
        finally:
            self.torch.set_default_dtype(old)
        return _split(geometries, *(out[k].detach().cpu().double().numpy() for k in ("energy", "forces", "stress")))


class MatterSimModel:
    """MatterSim-v1.0.0-5M (MIT, code and weights)."""

    name = "mattersim-v1.0.0-5M"
    symbols = ELEMENTS_89

    def __init__(self, weights=None, device="cpu", dtype="float32"):
        import torch
        from mattersim.datasets.utils.build import build_dataloader
        from mattersim.forcefield.potential import Potential, batch_to_dict

        self.torch = torch
        self.loader = build_dataloader
        self.to_dict = batch_to_dict
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.potential = Potential.from_checkpoint(
            load_path=_weights(weights, MATTERSIM_URL), device=device, load_training_state=False
        )
        self.potential.model.to(self.dtype)
        self.potential.model.eval()

    def evaluate(self, geometries):
        old = self.torch.get_default_dtype()
        self.torch.set_default_dtype(self.dtype)
        try:
            return self._evaluate(geometries)
        finally:
            self.torch.set_default_dtype(old)

    def _evaluate(self, geometries):
        args = self.potential.model.model_args
        batch = next(
            iter(
                self.loader(
                    [_ase_atoms(g) for g in geometries],
                    model_type=self.potential.model_name,
                    cutoff=args["cutoff"],
                    threebody_cutoff=args["threebody_cutoff"],
                    batch_size=len(geometries),
                    shuffle=False,
                    batch_converter=True,  # the default converter mixes up triplets when batch_size > 1
                    only_inference=1,
                )
            )
        )
        inp = self.to_dict(batch, device=self.device)
        for k, v in inp.items():
            if self.torch.is_tensor(v) and v.is_floating_point():
                inp[k] = v.to(self.dtype)
        out = self.potential.forward(inp, include_forces=True, include_stresses=True)
        s = out["stresses"].detach().cpu().double().numpy() * 0.0062415091258832585  # GPa to eV/A^3
        return _split(
            geometries,
            out["total_energy"].detach().cpu().double().numpy(),
            out["forces"].detach().cpu().double().numpy(),
            s,
        )


class MorseModel:
    """Pair potential on numpy only, for the tests and as an example of the interface. Not physics."""

    name = "morse-test"
    symbols = frozenset(["Na", "Cl", "Si", "O", "Ti", "Ba", "Al"])
    radius = {"Na": 1.45, "Cl": 1.35, "Si": 1.2, "O": 0.8, "Ti": 1.25, "Ba": 1.9, "Al": 1.4}
    charge = {"Na": 1, "Cl": -1, "Si": 2, "O": -1, "Ti": 2, "Ba": 1, "Al": 0}

    def __init__(self, weights=None, device="cpu", dtype="float64", cutoff=7.0):
        self.cutoff = cutoff
        self.num_calls = 0

    def evaluate(self, geometries):
        self.num_calls += 1
        return [self._one(*g) for g in geometries]

    def _one(self, z, lattice, positions):
        rad = np.array([self.radius[ELEMENTS[i]] for i in z])
        chg = np.array([self.charge[ELEMENTS[i]] for i in z])
        r0 = rad[:, None] + rad[None, :]
        depth = np.where(chg[:, None] * chg[None, :] < 0, 1.0, 0.1)
        r0 = np.where(chg[:, None] * chg[None, :] > 0, 1.5 * r0, r0)
        a = 1.3
        volume = abs(np.linalg.det(lattice))
        nmax = [int(np.ceil(self.cutoff * np.linalg.norm(np.cross(lattice[(i + 1) % 3], lattice[(i + 2) % 3])) / volume)) + 1
                for i in range(3)]
        t = np.array(np.meshgrid(*[np.arange(-n, n + 1) for n in nmax], indexing="ij")).reshape(3, -1).T @ lattice
        d = positions[None, :, None, :] - positions[:, None, None, :] + t[None, None, :, :]
        r = np.linalg.norm(d, axis=-1)
        mask = (r > 1e-8) & (r < self.cutoff)
        rr = np.where(mask, r, 1.0)
        x = np.exp(-a * (rr - r0[:, :, None]))
        v = depth[:, :, None] * (x * x - 2 * x)
        dv = depth[:, :, None] * (-2 * a) * (x * x - x)
        # smooth cutoff
        c = 0.5 * (1 + np.cos(np.pi * rr / self.cutoff))
        dc = -0.5 * np.pi / self.cutoff * np.sin(np.pi * rr / self.cutoff)
        e = 0.5 * np.sum(np.where(mask, v * c, 0))
        de = np.where(mask, dv * c + v * dc, 0) / rr
        forces = np.einsum("ijt,ijtx->ix", de, d)
        stress = 0.5 * np.einsum("ijt,ijtx,ijty->xy", de, d, d) / volume
        return e, forces, stress


def _split(geometries, energies, forces, stresses):
    result = []
    i = 0
    for k, (z, _, _) in enumerate(geometries):
        n = len(z)
        s = _voigt_to_matrix(stresses[k])
        result.append((float(energies[k]), np.array(forces[i : i + n], dtype=float), 0.5 * (s + s.T)))
        i += n
    return result


MODELS = {"orb": OrbModel, "mace": MaceModel, "mattersim": MatterSimModel, "morse": MorseModel}


def create_model(name, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}', use one of {', '.join(MODELS)}")
    return MODELS[name](**kwargs)
