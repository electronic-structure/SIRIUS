# Local Spack recipes

The recipes in `sirius_repo` take precedence over those of the builtin repository
([spack-packages](https://github.com/spack/spack-packages)). They are used by

- the uenv builds of the CSCS CI, through the symlinks `ci/sirius-uenv-recipe-*/repo/packages`,
- the gcc job of `.github/workflows/build.yml` and its image `ci/github-ci/Dockerfile`: only the recipe `sirius`, through
  `spack repo add`. All other packages come from spack-packages and are installed in the image.

Each of them pins its own spack-packages commit, in `ci/sirius-uenv-recipe-*/config.yaml` and
`ci/github-ci/Dockerfile`. A local recipe can be removed when *all* pinned commits have what it provides.
The commit of the uenv recipes (27 December 2026) is recent enough for all conditions in the table with a date;
the one in `ci/github-ci/Dockerfile` is older.

## Why we keep each package

Last compared with spack-packages `9bf2c8fb37` (2026-12-29).

| Package        | Difference from upstream                                            | Why                                                                              | Remove when                                                    |
|----------------|---------------------------------------------------------------------|----------------------------------------------------------------------------------|----------------------------------------------------------------|
| `sirius`       | see below                                                           | The recipe has to match the source tree, e.g. new CMake options and dependencies | never, but upstream the differences with each release          |
| `dftd4`        | identical                                                           | `sirius+dftd4` needs dftd4 4.3 for the smooth cutoff and work partition (#1180)  | all pins include spack-packages#6990 (2026-10-12)              |
| `simple_dftd3` | identical                                                           | `sirius+dftd3` needs s-dftd3 1.6, for the same reason (#1180)                    | all pins include spack-packages#6990 (2026-10-12)              |
| `mctc_lib`     | identical                                                           | dftd4 4.3 needs mctc-lib 0.6, and multicharge 0.6 needs mctc-lib 0.7             | all pins include spack-packages#6990 (2026-10-12)              |
| `multicharge`  | see below                                                           | The CMake config installed by 0.5.0 is broken (#1179)                            | the fixes are upstream, or 0.6.0 is shown to work without them |
| `toml_f`       | identical                                                           | Shared libraries for dftd4 (#1142)                                               | all pins include spack-packages#5349 (2026-06-29)              |
| `jonquil`      | identical                                                           | Shared libraries for dftd4 (#1142)                                               | all pins include spack-packages#5349 (2026-06-29)              |
| `elpa`         | see below                                                           | SIRIUS fails to link to ELPA built with GCC 16.2                                 | all pins include spack-packages#8698 (open), or GCC >= 16.3    |

### `sirius`

Local changes that are not upstream:

- `simple-dftd3@1.6:` and `dftd4@4.3:`: API for the smooth cutoff and work partition (#1180)
- `libxc@7.0.0:` for `@7.12.0:`: meta-GGA needs to disable the Fermi-hole clipping (#1176)
- `conflicts("^libxc@7.1:7.2.1")`: NaN or wrong results for spin-polarized functionals (#1233)
- `libvdwxc@0.5:` (#1081)
- `rocprofiler-sdk` for `+nvtx+rocm`: ROCTX traces (#940, #1142)
- `conflicts("+elpa ~scalapack")` (#1094)

Upstream changes that are missing here:

- `aocl-blas threads=openmp` for `+openmp` (spack-packages#7325, 2026-11-17). The commit pinned in
  `ci/github-ci/Dockerfile` doesn't have the package `aocl-blas`.

### `multicharge`

- `cmake-shared-private-deps.patch` (0.5.0): the installed CMake config calls
  `find_dependency(custom-lapack)`, which always fails, and then dftd4 isn't found either. The patch links
  LAPACK, BLAS and OpenMP privately in shared builds, so the config doesn't need to look for them.
- `BLAS_LIBRARIES` and `LAPACK_LIBRARIES` are set explicitly: otherwise CMake can pick up a library outside
  of Spack, e.g. MKL in `/opt`.

The broken config is fixed in multicharge 0.6.0 (grimme-lab/multicharge#70), which looks for the standard
`LAPACK` package instead. The gcc job of the GitHub CI uses 0.6.0 without these changes, with OpenBLAS. They haven't been
removed for the uenv builds yet. spack-packages#6126 (open) proposes the
same `BLAS_LIBRARIES` and `LAPACK_LIBRARIES` settings.

### `elpa`

Extends the builtin recipe with a patch of the sources: gfortran 16.2 doesn't export the C API of ELPA from the
shared library, and SIRIUS fails to link. This is a regression in GCC
([PR126872](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=126872)), fixed for 16.3.

## How to sync

1. Update the builtin repository with `spack repo update` and compare, from the root of the SIRIUS repository:

   ```bash
   builtin=$(spack location --repo builtin)/packages
   for p in spack_repo/sirius_repo/packages/*/; do
       diff -ru -x __pycache__ "$builtin/$(basename "$p")" "$p"
   done
   ```

2. Take over upstream's changes, and keep the local changes listed above.
3. Remove the recipes whose condition in the table is met. Check it for every pinned commit:

   ```bash
   git -C "$builtin" merge-base --is-ancestor <upstream commit> <pinned commit> && echo included
   ```

4. Open a PR at spack-packages for local changes that are useful to others.
5. Update this file, including the commit it was last compared with.
