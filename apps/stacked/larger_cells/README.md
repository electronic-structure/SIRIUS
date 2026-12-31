# Crystals with 2 to 60 atoms

Input of `../gh200_large.sh`. Question: from which size on does one crystal fill a GPU, and how much faster is the stacked engine
than one or several processes of `sirius.scf` below it? The crystals in the tests of this repository have small cut-offs and few
k-points, their gain says little about calculations for production.

| file | |
|---|---|
| `crystals.jsonl` | 36 inputs for `sirius.stream`, one in a line, with the additional entries "magnetic" and "accuracy" |
| `make_species.py` | downloads the pseudopotentials and converts them |
| `pw_input.py` | makes inputs of `sirius.stream` from inputs of pw.x (Quantum ESPRESSO) |
| `larger_cells.py` | runs and tables of `../gh200_large.sh` |

## Cells of GH200_CELLS_DIR

A folder which is not in this repository, for inputs which can't be public. It has one folder for each cell with its input `*.in`
for pw.x and `pseudo/` with the UPF files. The folder `12at_a` is called cell12a in the results. The folder is only read. Everything
that is made of it is in one temporary folder, which is removed at the end, also after a failure or at the time limit. The log has
times, numbers of iterations, memory, status and differences between the two programs, and nothing about the crystals.

## Choice of the crystals in the list

Drawn at random from the open data of the Materials Project: four crystals from each of the ranges 2-8, 9-16, 17-23, 24-29, 30-35,
36-41, 42-47, 48-53 and 54-60 atoms, of these two insulators, one metal and one with magnetic moments on V, Cr, Mn, Fe, Co or Ni.
Only crystals which are known from experiments, no open f shells, each set of elements only once. Two draws were skipped,
"magnetic" crystals without moments on these elements. **No crystal was replaced because it is slow or large.** The run "sizes"
takes the four crystals of each small class and three of those with 24 to 60 atoms, also chosen at random (`run_sizes`).

The run begins with a trial of each way for the smallest crystal. If sirius.stream or sirius.scf fails there, the long runs are
not started; if only several sirius.scf fail, the rest goes on without them. In each class sirius.stream runs with its
default settings (two stacks), which give the gain, and with one stack (`--stacks=1`), then one sirius.scf and several of them with
MPS. A crystal without a time is named with the reason.

Both programs calculate the first geometry with the same largest number of SCF iterations, 5 to 10. Then the small crystals are
calculated up to convergence in both programs and energy, forces and stress are compared.

Cell and atoms are distorted at random, strain up to 1.5% and shifts up to 0.04 Angstrom, with the symmetry of the crystal
kept: a relaxation has work to do.

Settings: SSSP 1.3 efficiency (PBEsol) with its recommended cut-offs, the largest one of the elements; two spins for all, starting
moments 0.1 of the valence electrons, 5 for V, Cr, Mn, Fe, Co and Ni; cold smearing; Anderson mixer. Half of the crystals, chosen
at random, are "fine", the others "fast":

| | fine | fast |
|---|---|---|
| distance of the k-points in 1/Angstrom, with the factor 2 pi | 0.15 | 0.30 |
| width of the smearing in Ha | 0.01 | 0.01375 |
| density_tol for each atom | 2e-10 | 1e-8 |
| forces in Ha/bohr, pressure in kbar | 5e-5, 0.5 | 2.5e-3, 2 |

"k" is the number of irreducible k-points times spins, "device" what stays on the device in GB (calculated). The number of atoms
alone does not say how much work a crystal is: a small metal with 200 k-points needs more than a large cell with 6.

| crystal | Materials Project | atoms | class | | grid | k | bands | plane waves | device |
|---|---|---|---|---|---|---|---|---|---|
| SZr | mp-aaaaacwb | 2 | metal | fine | 14x14x14 | 208 | 19 | 872 | 0.1 |
| CsCu3O2 | mp-aaabfmmx | 6 | insulator | fast | 5x5x4 | 34 | 37 | 11699 | 0.4 |
| CrRh2Se4 | mp-aaacjirk | 7 | magnetic | fine | 12x12x8 | 640 | 46 | 3867 | 3.1 |
| Au4Br4 | mp-aaabctpe | 8 | insulator | fast | 5x5x2 | 24 | 62 | 7968 | 0.3 |
| Br6Cr2Cs2 | mp-aaaabofj | 10 | magnetic | fast | 4x4x4 | 24 | 54 | 10067 | 0.3 |
| Al2O8P2 | mp-aaaaatgy | 12 | insulator | fast | 5x5x4 | 54 | 42 | 4859 | 0.3 |
| F8Mg2Sr2 | mp-aaackifi | 12 | insulator | fine | 11x11x8 | 360 | 50 | 5692 | 2.4 |
| Al8Mn4Sc | mp-aaaabtzl | 13 | metal | fine | 10x10x7 | 392 | 57 | 11916 | 6.9 |
| Cl12Cs4Sn4 | mp-aaaabonq | 20 | insulator | fast | 4x3x2 | 24 | 105 | 37180 | 2.1 |
| Cr2Mn2O12Y4 | mp-aaacprfa | 20 | magnetic | fine | 8x8x6 | 392 | 104 | 13939 | 12.8 |
| In8Lu10Ni4 | mp-aaabkucn | 22 | metal | fine | 6x3x12 | 112 | 255 | 19405 | 10.7 |
| K4N6O12Ru | mp-aaabfsnx | 23 | insulator | fast | 4x4x4 | 28 | 92 | 19794 | 1.2 |
| Ca2Ga8O14 | mp-aaaabana | 24 | insulator | fine | 6x6x8 | 178 | 124 | 22133 | 10.1 |
| H16Mg4Ni4Sr4 | mp-aaabkpqb | 28 | insulator | fine | 7x7x7 | 48 | 81 | 17119 | 1.6 |
| Ge7Ni16Sc6 | mp-aaabgmad | 29 | metal | fine | 7x7x7 | 40 | 271 | 13238 | 2.8 |
| Mn3Ni20P6 | mp-aaaabgak | 29 | magnetic | fine | 7x7x7 | 40 | 260 | 19699 | 3.9 |
| Hg6Rb4S16Sn4 | mp-aaabfynq | 30 | insulator | fast | 3x4x2 | 24 | 184 | 50150 | 4.7 |
| Ga24La4Ni2 | mp-aaabikkj | 30 | metal | fast | 4x4x2 | 24 | 235 | 39473 | 4.4 |
| H8K2O16P4Zn | mp-aaabrcnm | 31 | insulator | fine | 7x6x6 | 256 | 97 | 19277 | 11.5 |
| Mo4Ni6O22Se2 | mp-aaabfxnp | 34 | magnetic | fast | 4x4x3 | 52 | 184 | 16665 | 3.3 |
| Ba6Cl8Li4O14V4 | mp-aaabhbtk | 36 | insulator | fine | 8x8x3 | 114 | 158 | 28711 | 11.3 |
| Cd33La3 | mp-aaacqjnb | 36 | metal | fine | 5x5x5 | 20 | 256 | 43302 | 4.2 |
| O24Pb4V10 | mp-aaaabgzo | 38 | magnetic | fine | 6x9x4 | 140 | 198 | 20641 | 11.3 |
| In4K8Na12O16 | mp-aaabcszq | 40 | insulator | fine | 5x5x6 | 72 | 196 | 36796 | 10.5 |
| Ba6C12N12O12 | mp-aaacqatq | 42 | insulator | fast | 4x4x4 | 26 | 144 | 31561 | 2.6 |
| La8P18Rh16 | mp-aaacqilg | 42 | metal | fast | 2x2x4 | 18 | 270 | 20930 | 2.0 |
| Lu8O28Si8 | mp-aaaabbfd | 44 | insulator | fine | 7x7x4 | 60 | 240 | 20697 | 5.9 |
| Cl20Fe4H8O4Rb8 | mp-aaabpwcf | 44 | magnetic | fast | 2x3x3 | 16 | 184 | 96726 | 6.0 |
| C4F12H8Na4O16S4 | mp-aaabifje | 48 | insulator | fast | 4x4x2 | 36 | 158 | 34076 | 4.2 |
| Ge24Os12Sc12 | mp-aaacqlit | 48 | metal | fast | 3x3x3 | 16 | 396 | 22650 | 2.7 |
| Nb4O36Rb4S8 | mp-aaabgauz | 52 | insulator | fine | 3x8x5 | 60 | 211 | 34493 | 9.0 |
| Co8O32Pb4V8 | mp-aaacqmnz | 52 | magnetic | fast | 3x3x3 | 12 | 292 | 27855 | 1.9 |
| Ag2Cd6F40Hf6 | mp-aaabfoaw | 54 | metal | fast | 3x3x3 | 12 | 277 | 45331 | 3.0 |
| S28Zn28 | mp-aaabfohb | 56 | insulator | fine | 13x13x1 | 42 | 436 | 32636 | 10.9 |
| Cu8Mg4Mn12O32 | mp-aaabldia | 56 | magnetic | fast | 3x3x3 | 8 | 280 | 58102 | 2.5 |
| Al8O36Y16 | mp-aaabfxud | 60 | insulator | fast | 3x2x2 | 16 | 249 | 34205 | 2.7 |

S28Zn28 is a polytype with a cell of 87 Angstrom, Cl20Fe4H8O4Rb8 has a high cut-off and 4 million G-vectors.

## Sources and licences

* Structures: Materials Project (materialsproject.org), summary collection of 2026-09-28, only entries with the licence
  CC BY 4.0. They were changed as described above. A. Jain et al., APL Materials 1, 011002 (2013).
* Pseudopotentials: SSSP 1.3.0 PBEsol efficiency, G. Prandini et al., npj Computational Materials 4, 72 (2018), as packed by
  PseudoLibrary. The files have different authors and licences (GPL, CC BY, CC BY-SA and others), therefore they are not in
  this repository but downloaded from github.com: 60 MB, the check sum is compared.
* Converter: upf_to_json 1.2.0 from pypi.org, BSD-2-Clause.
