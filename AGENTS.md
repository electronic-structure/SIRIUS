# Instructions for coding agents

## Build and test

Build in a Spack environment in `./spack-env` at the root of the checkout, with SIRIUS as a develop package.
Don't commit it.

If `./spack-env` exists, use it as it is and ask before changing its specs. There can be variants next to it,
e.g. `./spack-env-cuda` and `./spack-env-rocm`. If there is none, create it, with the variants the change needs:

```bash
spack env create -d ./spack-env
spack -e ./spack-env repo add $PWD/spack_repo/sirius_repo
spack -e ./spack-env add sirius@=develop +tests +apps +python +scalapack +vdwxc +dftd3 +dftd4
spack -e ./spack-env develop -p $PWD sirius@=develop
spack -e ./spack-env concretize
```

Build, and run the tests in the build directory:

```bash
spack -e ./spack-env install

env=$PWD/spack-env
cd $(spack -e $env location -b sirius)
spack -e $env build-env sirius -- ctest --output-on-failure -L cpu_serial
```

| Tests                    | Select with                                                         |
|--------------------------|---------------------------------------------------------------------|
| unit tests               | `ctest -LE 'integration_test\|python'`                              |
| verification tests, CPU  | `ctest -L cpu_serial`, `cpu_band_parallel`                          |
| verification tests, GPU  | `ctest -L gpu_serial`, `gpu_band_parallel`, `gpu_k_point_parallel`  |
| Python module            | `ctest -L python`                                                   |

Run at least the unit tests and the verification tests that cover the change; `verification/README.md` lists
what each of them covers. State in the PR what was run, on which hardware, and what was not.

## Reference data

Never regenerate reference outputs in `verification/` or loosen a tolerance to make a test pass. If a change
is expected to alter the results, explain why, and ask the user before updating the reference.

## Generated files

Don't edit these by hand. Edit the source and run the generator, and commit both:

| Generated                                           | Source                          | Instructions            |
|-----------------------------------------------------|---------------------------------|-------------------------|
| `src/context/config.hpp`, `src/context/config.cpp`  | `src/context/input_schema.json` | `src/context/README.md` |
| `src/api/sirius.f90`                                | `src/api/sirius_api.cpp`        | `src/api/README.md`     |

## Pull requests

- Open PRs against `develop`, with one topic per PR.
- GPU code usually has to work with both CUDA and ROCm. The GitHub workflows only build for CPU, so the CSCS
  pipelines below are the only GPU check in the CI.

## Local Spack recipes

`spack_repo/sirius_repo` is a Spack repository that overrides recipes of the builtin repository
([spack-packages](https://github.com/spack/spack-packages)). An overridden package hides upstream's
versions and fixes, so every recipe in it needs a reason to be there. The reasons are recorded in
[spack_repo/README.md](spack_repo/README.md).

Remind the user to sync the local recipes, and offer to do it, when a change

- touches `spack_repo/`,
- changes the spack-packages commit in `ci/sirius-uenv-recipe-*/config.yaml` or `ci/github-ci/Dockerfile`,
- adds or changes a dependency or a CMake option of SIRIUS, or
- prepares a release.

When the spack-packages commit in `ci/sirius-uenv-recipe-*/config.yaml` or `ci/github-ci/Dockerfile` is updated,
check for every local recipe if it can be dropped: compare it with upstream's recipe at the new commit, and check
its "Remove when" condition in `spack_repo/README.md`. The recipes are shared, so the condition has to hold for the
commits of all uenv recipes and of the Dockerfile. Tell the user which recipes can be dropped, and what blocks the
others.

To sync, follow the steps in `spack_repo/README.md`. Don't mix a sync into an unrelated PR.

When you add, modify or remove a local recipe, update `spack_repo/README.md` in the same commit: what
differs from upstream, why, and when the difference can be dropped. If you don't know why a difference
exists, look at `git log -- spack_repo` and the PR, then ask. Don't guess a reason.

## CSCS CI

The GitHub workflows start by themselves. The CSCS pipelines have to be started with a PR comment:

| Comment               | Configuration         | Systems                         |
|-----------------------|-----------------------|---------------------------------|
| `cscs-ci run default` | `ci/cscs.yml`         | Daint (GH200) and Eiger (Zen2)  |
| `cscs-ci run beverin` | `ci/cscs-beverin.yml` | Beverin (MI300)                 |

Once a PR is ready for review, i.e. opened as non-draft or moved out of draft, start both:

```bash
gh pr comment <PR> --body "cscs-ci run default"
gh pr comment <PR> --body "cscs-ci run beverin"
```

- Don't start them for draft PRs unless the user asks.
- Use one comment per command: only the first line of a comment is evaluated.
- After pushing to a PR in review, start both again for the new commit. Push related fixes together,
  since every run takes time on the clusters.
- The commenting GitHub user must be on the pipeline's list of trusted users. If no status appears, tell
  the user instead of repeating the comment.
- The results are the statuses `cscs/default` and `cscs/beverin` in `gh pr checks <PR>`.

## GitHub CI image

The jobs of `.github/workflows/build.yml` run in `electronicstructure/sirius:latest`, which has the dependencies of
SIRIUS preinstalled. It is built from `ci/github-ci/Dockerfile`, but not automatically: a change to the Dockerfile
has no effect on the CI until the image is rebuilt. PRs that change it don't test it either.

After a change to the Dockerfile is merged, remind the user to rebuild the image. A rebuild replaces `latest`, which
all PRs use, so start it only if the user asks:

1. Note the digest of the current image, to be able to go back to it:

   ```bash
   docker buildx imagetools inspect electronicstructure/sirius:latest
   ```

2. Build and push the image from `develop`. A failed build doesn't push anything.

   ```bash
   gh workflow run build-base-gcc.yml --ref develop
   ```

3. Test it with SIRIUS: rerun the `Build` workflow of one PR with `gh run rerun <run id>`.
4. If the image breaks the CI, tell the user, and offer to restore the previous one. This needs push access to
   Docker Hub:

   ```bash
   docker buildx imagetools create -t electronicstructure/sirius:latest electronicstructure/sirius@<old digest>
   ```

If SIRIUS needs source changes to work with a new version of a dependency, merge these before rebuilding the image.
