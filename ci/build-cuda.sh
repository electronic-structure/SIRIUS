#!/bin/bash

set -xeuo pipefail

export SPACK_SYSTEM_CONFIG_PATH=/user-environment/config

# make sure we keep the stage direcorty
spack config --scope=spack add config:build_stage:/dev/shm/spack-stage
# we might need to install dependencies too, e.g. nlcglib in case of API changes
spack config --scope=spack add config:install_tree:root:/dev/shm/spack-stage

# Build from a copy of the sources in the stage directory, which is part of the artifact. ctest runs in the source
# directory (verification/, python_module/): the checkout of this job may be wiped by another job of the same runner.
srcdir=/dev/shm/spack-stage/sirius-src
mkdir -p $srcdir
cp -a ./. $srcdir

spack env create -d ./spack-env
spack -e ./spack-env add cray-mpich@9.1.0+cuda

spack -e ./spack-env config add "packages:all:variants:[cuda_arch=${CUDA_ARCH},+cuda]"

spack -e ./spack-env add $SPEC
# pytest is needed to run the python module tests (ctest -L python)
if [[ "$SPEC" == *+python* ]]; then
  spack -e ./spack-env add py-pytest
fi

# build sirius from source
spack -e ./spack-env develop -p $srcdir sirius@develop

# display spack.yaml
cat ./spack-env/spack.yaml

spack -e ./spack-env concretize
spack -e ./spack-env install

# runtime environment for the python tests (PYTHONPATH etc.), sourced by the CI test jobs
if [[ "$SPEC" == *+python* ]]; then
  spack -e ./spack-env load --sh sirius py-pytest > /dev/shm/spack-stage/sirius-python-env.sh
fi

# the tar pipe below expects a relative path
# builddir=$(spack -e ./spack-env location -b sirius)
# create a symlink to spack build directory (keep in artifacts)
tar -cf builddir.tar /dev/shm/spack-stage
