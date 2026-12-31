# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.packages.llvm_amdgpu.package import LlvmAmdgpu as BuiltinLlvmAmdgpu

from spack.package import *


class LlvmAmdgpu(BuiltinLlvmAmdgpu):
    # https://github.com/spack/spack-packages/pull/8713
    depends_on("zstd", type="link")

    def cmake_args(self):
        # Without zstd, clang-offload-bundler --compress falls back to zlib, and
        # those bundles fail to decompress. comgr also needs it to read them.
        # https://github.com/ROCm/rocm-libraries/issues/6085
        return super().cmake_args() + [self.define("LLVM_ENABLE_ZSTD", "FORCE_ON")]
