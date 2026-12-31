# Local package recipes of the beverin (mi300) CI uenv

Every override of an upstream ROCm/AMD package has to be listed here, with the reason and the upstream PR.

Compared with [spack-packages](https://github.com/spack/spack-packages) at the commit pinned in `config.yaml`,
`a6b5387159a9bebc4a22bd2a9f4a4f177e8caa3f` (develop, 2026-12-31).

The ROCm overrides are taken from the prgenv-gnu 7.14.0 recipe with gcc 16
([alps-uenv#375](https://github.com/eth-cscs/alps-uenv/pull/375)).

All overrides are subclasses of the builtin package and contain only the difference.

## ROCm packages

### llvm_amdgpu

- Links zstd and sets `LLVM_ENABLE_ZSTD=FORCE_ON`.

Why: the kernels of `rocblas +tensile` are compressed with zstd. Without it, comgr can't load them and all GPU tests fail
with `SPLA: GPU BLAS error` ([rocm-libraries#6085](https://github.com/ROCm/rocm-libraries/issues/6085)).
Can be removed once [spack-packages#8713](https://github.com/spack/spack-packages/pull/8713) is merged and in the pinned commit.

### hip

- Header part of [rocm-systems#12596](https://github.com/ROCm/rocm-systems/pull/12596).

Why: `host_defines.h` defines `__noinline__` as an empty macro for host compilers, which breaks C++20 code that includes a
HIP header before `<chrono>` with gcc 16.

### hipblaslt

Missing includes with gcc 16:

- `<cstdint>` in rocroller, from [rocm-libraries#8292](https://github.com/ROCm/rocm-libraries/pull/8292).
- `<cstdint>` in the bundled yaml-cpp 0.8.0, from [yaml-cpp#1310](https://github.com/jbeder/yaml-cpp/pull/1310).
- `<climits>` in stinkytofu, not fixed upstream.

## SIRIUS packages

The other entries in `packages` are links to `spack_repo/sirius_repo/packages`. A new package there needs a link here too.
