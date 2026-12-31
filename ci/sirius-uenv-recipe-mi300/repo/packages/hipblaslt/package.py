# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.packages.hipblaslt.package import Hipblaslt as BuiltinHipblaslt

from spack.package import *


class Hipblaslt(BuiltinHipblaslt):
    # rocroller lacks an include of <cstdint>, needed from gcc 16
    # https://github.com/ROCm/rocm-libraries/pull/8292 (not merged)
    patch("gcc16-cstdint.patch", when="@7.14.0")
    # the same for <climits> in stinkytofu, not reported upstream yet
    patch("gcc16-climits.patch", when="@7.14.0")

    # the same for the bundled yaml-cpp 0.8.0, with the patch of the yaml-cpp package
    # https://github.com/jbeder/yaml-cpp/pull/1310
    patch(
        "https://github.com/jbeder/yaml-cpp/commit/7b469b4220f96fb3d036cf68cd7bd30bd39e61d2.patch?full_index=1",
        sha256="0bb42bea4f38ac5e9b51a46938cf7ed12c23e62c8690a166101caa00f09dd639",
        working_dir="deps/yaml_cpp",
        when="@7.14.0",
    )
