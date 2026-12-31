# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems import cmake, meson
from spack_repo.builtin.build_systems.cmake import CMakePackage
from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class Multicharge(CMakePackage, MesonPackage):
    """Electronegativity equilibration model for atomic partial charges"""

    homepage = "https://github.com/grimme-lab/multicharge"
    url = "https://github.com/grimme-lab/multicharge/releases/download/v0.0.0/multicharge-0.0.0.tar.xz"
    git = "https://github.com/grimme-lab/multicharge.git"

    maintainers("RMeli", "awvwgk")

    license("Apache-2.0", checked_by="RMeli")

    build_system("cmake", "meson", default="meson")

    version("main", branch="main")
    version("0.6.0", sha256="4d883d42d5faf826b99e552ac9eab4c4fd8c3c5b12aced66c295b78006222ede")
    version("0.5.0", sha256="fc6dee93fd6957a516137205f5a6754b218904bc38bf60f5a509f2a1b14735be")
    version("0.4.0", sha256="16aea6d8ba2f81ced3de1153cb3d73083aa7ca43c3b2b6ee9799127bab5d60d1")
    version("0.3.1", sha256="180541714c26804a2d66edd892c8cd4cb40a21acbaf7edb24aaf04d580368b97")
    version("0.3.0", sha256="e8f6615d445264798b12d2854e25c93938373dc149bb79e6eddd23fc4309749d")

    variant("shared", default=True, description="Build shared libraries")
    variant("openmp", default=True, description="Enable OpenMP support")

    depends_on("c", type="build")
    depends_on("fortran", type="build")
    depends_on("blas")
    depends_on("lapack")
    depends_on("mctc-lib build_system=cmake", when="build_system=cmake")
    depends_on("mctc-lib build_system=meson", when="build_system=meson")
    depends_on("mctc-lib@0.7:", when="@0.6:")
    depends_on("mctc-lib@0.4:", when="@0.4:")
    depends_on("mctc-lib@0.3:0.4", when="@0.3")

    # Link LAPACK/BLAS and OpenMP privately in shared builds, so that the
    # installed CMake config does not need to find them again
    patch("cmake-shared-private-deps.patch", when="@0.5.0 build_system=cmake")

    def url_for_version(self, version):
        if self.spec.satisfies("@:0.3.0"):
            return f"https://github.com/grimme-lab/multicharge/releases/download/v{version}/multicharge-{version}.tar.xz"
        else:
            return f"https://github.com/grimme-lab/multicharge/releases/download/v{version}/multicharge-{version}-source.tar.xz"


class CMakeBuilder(cmake.CMakeBuilder):
    def cmake_args(self):
        args = [
            self.define_from_variant("WITH_OpenMP", "openmp"),
            self.define_from_variant("BUILD_SHARED_LIBS", "shared"),
            self.define("BLAS_LIBRARIES", self.spec["blas"].libs.joined(";")),
            self.define("LAPACK_LIBRARIES", self.spec["lapack"].libs.joined(";")),
        ]
        return args


class MesonBuilder(meson.MesonBuilder):
    def meson_args(self):
        lapack = self.spec["lapack"].libs.names[0]
        if lapack == "lapack":
            lapack = "netlib"
        elif lapack.startswith("mkl"):
            lapack = "mkl"
        elif lapack != "openblas":
            lapack = "auto"

        return [
            "-Ddefault_library={0}".format("shared" if "+shared" in self.spec else "static"),
            "-Dopenmp={0}".format(str("+openmp" in self.spec).lower()),
            "-Dlapack={0}".format(lapack),
        ]
