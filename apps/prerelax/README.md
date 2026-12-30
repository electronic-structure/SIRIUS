# Pre-relaxation of a crystal stream

`prerelax.py` brings crystals close to their relaxed shape with a machine-learned potential before the DFT relaxation,
many crystals per model call, and hands the Hessian of the model to the DFT relaxation. DFT always has the last word:
the final structure is where the DFT forces and stress vanish.

    pip install torch orb-models spglib
    prerelax.py in.jsonl out.jsonl --device cuda
    prerelax.py - - < in.jsonl | engine        # works as a pipe

## Stream

The same as for `sirius.stream`: one crystal per line, a normal `sirius.json` dictionary with the extra keys `id` and
`task`, or a line with `path` (a file, or a folder with `sirius.json`; other keys are merged over it), which is
replaced by the content of the file. Only the tasks `relax_atoms` and `relax_cell` (or 5 and 6, the numbers of
`sirius.scf`) are touched. Names of species files become absolute if the output is in another folder. Order and number
of lines are kept, unreadable lines go through unchanged.

A relaxed crystal gets new `lattice_vectors` (bohr, scale 1) and `atoms` (lattice coordinates, not wrapped into the cell,
starting moments kept). The cell is strained but never rotated. Everything else stays as it was.

### `prerelax`: what happened

| key | |
|---|---|
| `status` | `relaxed`: new geometry; `kept`: nothing to do or not wanted; `refused`: the model or its answer is not trusted |
| `reason` | for `kept` and `refused` |
| `caution` | list of texts: magnetism or Hubbard U differ from the training data |
| `original` | the geometry entries of `unit_cell` before the change; start again from it if DFT fails |
| `volume_change`, `max_displacement` (bohr), `energy_change` (Ha), `steps`, `space_group`, `volume_ratio`, `soft_modes`, `model` | for information |

The original geometry is kept if an element is not covered, the cell is charged, atoms are too close before or after,
forces do not settle, the volume changes by more than 10 %, the cell is strained by more than 10 %, an atom moves more
than 0.6 A, the model energy drops by more than 0.25 eV per atom, or the number of symmetry operations (tolerance
0.03 A) changes. The last one matters: from a structure that became too symmetric DFT can't come back. The limits are
the attributes of `Options`.

### `relax_hint`: Hessian of the model

    {"format": 1, "source": "...",
     "strain": [[xx, yy, zz, yz, xz, xy], ...],     n modes: symmetric strain per unit of the mode (1/bohr)
     "atoms": [[[x, y, z], ...], ...],              n modes: Cartesian displacement of every atom per unit of the mode
     "hessian": [[...], ...]}                       n x n, Ha/bohr^2

It belongs to the geometry of the same line. With mode amplitudes q (bohr), lattice vectors h and positions r (both as
rows, Cartesian)

    e = sum_k q_k strain[k],  u = sum_k q_k atoms[k],  h' = h (1 + e),  r' = (r + u) (1 + e),
    E(q) = E + g q + q H q / 2,   dE/de = V sigma (1 + e)^-1,   dE/du = -F (1 + e)

where sigma is `Stress::stress_total()` and F are the forces. The modes span everything that symmetry allows (1 for a
cubic salt, 3 for rutile, 3N+3 without symmetry). Atoms are ordered as in SIRIUS: by `atom_types`, then as listed.
The matrix is always positive definite.

In C++ `src/stacked/relax_hint.hpp` has

- `hessian_from_hint()`: the full matrix for 3N positions and 6 strains, to start any quasi-Newton optimiser; directions
  outside the modes keep the curvature of a guess. Do not rescale the matrix after the first step.
- `Hinted_optimizer`: a complete optimiser with the arguments of vcsqnm. It keeps the symmetry of the crystal.
  `sirius.scf --task=5` or `6` uses it when the input file has `relax_hint`; `{}` starts from a plain guess.

## Models

| `--model` | potential | licence (code and weights) |
|---|---|---|
| `orb` (default) | Orb-v3 conservative, OMat24 | Apache-2.0 |
| `mattersim` | MatterSim-v1.0.0-5M | MIT |
| `mace` | MACE-MPA-0 medium | MIT |

All cover 89 elements (H to Cm without Po, At, Rn, Fr, Ra). Weights are downloaded once from the authors' pages, or given with
`--weights`. Another potential needs one class with `evaluate()` in `prerelax_models.py`.

The models were trained on PBE, with Hubbard U for oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V, W. For PBEsol and LDA inputs
the cell is relaxed under the pressure that gives the volume expected for that functional (`prerelax_functionals.py`).
For any other functional the geometry is kept and only the Hessian is written.

## What it saves

11 crystals of 2-6 atoms from experimental cells, relaxed by DFT with `Hinted_optimizer` on a CPU to 4e-5 Ha/bohr and 4e-6 Ha/bohr^3;
default potential. Without the model the first Hessian is made of springs between neighbours.

| | relaxation steps | SCF iterations | saving |
|---|---|---|---|
| 9 crystals with accepted geometry | 50 -> 27 | 825 -> 423 | 1.95 (1.04 to 2.91) |
| 2 refused (TiS2, PbTiO3), Hessian only | 16 -> 14 | 344 -> 292 | 1.18 (0.85 to 1.36) |
| all 11 | 66 -> 41 | 1169 -> 715 | 1.63 |

Final volumes agree to 0.2 %, energies to 0.3 mHa per cell; the rest is the basis, which is frozen at the start of a
relaxation. A restart with a fresh basis brings the energies to 0.003 mHa but costs the same with and without the model and
lowers the saving (1.70 for the 9 accepted crystals). The cutoffs must be good enough: in a poor basis DFT relaxes to
another cell than the one the model aims at, and the saving is lost.

### In `sirius.stream`

27 crystals of 1-7 atoms (14 from cells stretched by 2 % or by the 2 % / 1.5 % of the test set, 13 from experimental cells),
relaxed to 1e-4 Ha/bohr and 1e-5 Ha/bohr^3 on a CPU, same cutoffs and k-points with and without the model. One (NiF2) ran
into the limit of SCF steps in all runs and is left out of the sums. "Hint" follows the rules of `src/stacked/README.md`.
In brackets: geometric mean over crystals and its 95 % interval from resampling the crystals.

| 26 crystals | SCF steps | applications of H | shorter / same / longer (SCF steps) |
|---|---|---|---|
| without the model | 1759 | 1.62 M | |
| hint | 1669, -5 % (0.94, 0.89 to 0.98) | 1.53 M | 10 / 13 / 3 |
| new geometry and hint | 1474, -16 % (0.78, 0.70 to 0.87) | 1.31 M | 20 / 3 / 3 |

The model refused 7 of 27 geometries. On one CPU core it took 138 s for all crystals (60 s for Hessians only), about what it
saved (162 s and 57 s): without a GPU for the model the gain is small and the hint alone brings nothing.

The rule about k-points comes from Mg. With 4x4x2 k-points the hint made it slower (62 SCF steps instead of 53): at this mesh
the energy falls from c/a = 1.62 of the start to a false minimum at 1.85, with hardly any curvature on the way. The Hessian
of the model belongs to the real minimum (1.64 with 8x8x4 points). With 8x8x4 points springs and hint need the same
number of relaxation steps.

## Tests

`pytest test_prerelax.py` needs numpy, spglib and pytest. Tests with real models run when `PRERELAX_ORB_WEIGHTS` etc. are
set. The C++ side is tested by `apps/unit_tests/test_relax_hint.cpp`.
