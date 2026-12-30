# Variable cell shape stabilized quasi Newton method (VC-SQNM)
The implementation is taken from https://github.com/moritzgubler/vc-sqnm

Local change: the lattice variable in `periodic_optimizer.hpp` is the deformation of the initial cell instead of the
scaled lattice vectors. This keeps the symmetry of cells with non-orthogonal lattice vectors.




