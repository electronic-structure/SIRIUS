# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.packages.hip.package import Hip as BuiltinHip

from spack.package import *


class Hip(BuiltinHip):
    # An empty __noinline__ in host code breaks <format> and <chrono> of gcc 16
    # https://github.com/ROCm/rocm-systems/pull/12596 (open), only the header
    patch("host-defines-noinline.patch", when="@7.14.0")
