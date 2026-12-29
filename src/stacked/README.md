# Stacked engine

Solves many small crystals together. Bands, k-points and crystals are packed into the same device calls.

- `backend.hpp`: the batched kernels. `cpu` is the reference and also a fast engine for many-core CPUs; `cuda` runs
  on GPUs.
- `crystal_bands.hpp`: band problem of one crystal on the device, and the block Davidson solver and valence density
  that advance all crystals together.
- Everything else of an SCF step (potential, XC, PAW, augmentation, symmetry, mixing) runs on the host, one crystal
  per thread, with the normal SIRIUS classes on serial CPU contexts.
- `stream`: takes crystals from a queue, admits as many as fit into the device memory, relaxes them, lets finished
  ones leave and new ones enter. A failing crystal is reported and removed; the others never notice.

Rules: a crystal gives the same answer alone, in any batch and in any order; energies, forces and stresses agree with
`sirius.scf` to 1e-6 at tight convergence.
