# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.packages.elpa.package import Elpa as BuiltinElpa

from spack.package import *


class Elpa(BuiltinElpa):
    """ELPA with a workaround for GCC 16.2. Remove it once spack-packages has the workaround, or
    the GCC in use has the fix for PR126872."""

    def patch(self):
        # Older versions of the recipe have no patch()
        if hasattr(super(), "patch"):
            super().patch()

        # The C API consists of private bind(C) procedures of the module elpa_impl. GCC 16.2
        # gives those hidden visibility, and the shared library doesn't export them. Make them
        # public. This is a regression in GCC, fixed for 16.3:
        # https://gcc.gnu.org/bugzilla/show_bug.cgi?id=126872
        filter_file(
            r"^\s*private$", "", "src/elpa_impl.F90", stop_at="public :: elpa_impl_allocate"
        )
        filter_file(r"^(\s*use elpa_impl)$", r"\1, only : elpa_impl_allocate", "src/elpa.F90")
