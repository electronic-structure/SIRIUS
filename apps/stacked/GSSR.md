# GPU profile of the stacked engine with GSSR

GSSR (<https://docs.cscs.ch/running/gssr/>) samples the GPU counters (DCGM) once per second and makes a PDF. Tried on a GH200
node with CUDA 13.4.1, inside a uenv, with version 4b64f94. Not tried: a CI job, daint.

## CI job

The job on four modules does all of this itself: `ci/build-gssr.sh` compiles `gssr-record` with a small patch (a metric without
data is left empty, rates above 2 GB/s are kept), `gh200_node.sh` runs it next to all runs, prints a table with the averages
of each run and keeps the results in `gh200_gssr/`. For the PDF take `gh200_gssr/stream`, this is `sirius.stream` on all four
GPUs, or `gh200_gssr` for the whole job; see "Report", without `busiest`. By hand it is below.

## Set-up

    git clone https://github.com/eth-cscs/GPU-Saturation-Scorer.git
    make -C GPU-Saturation-Scorer        # aarch64, needs only gcc and libdcgm of the host (/usr/lib64)

`gssr-analyze` needs `uv` and the internet for the first start (numpy, matplotlib, pandas). Put `UV_CACHE_DIR` and
`UV_PYTHON_INSTALL_DIR` on scratch or /dev/shm. It can run on another machine later: only the output folder is needed.

## Record

Put the workload into a script, `job.sh`:

    #!/bin/bash
    # gssr-record needs the variables of SLURM; an MPI program that starts alone, without srun, must not see them
    unset ${!SLURM_@} ${!PMI_@} ${!PALS_@}
    apps/stacked/gh200_stress.sh stress.log     # in branch stacked-engine-stress
    echo $? > exit_code

    export SLURM_CLUSTER_NAME=$CLUSTER_NAME     # otherwise the report says "(null)"
    srun -n1 -c72 --gpus=1 --cpu-bind=cores ./GPU-Saturation-Scorer/gssr-record -o gssr_out bash job.sh
    exit $(cat exit_code)

## Report

    python3 apps/stacked/gh200_gssr.py busiest gssr_out gssr_out_1gpu     # see 2. below; prints the averages as text too
    GSSR_UV_ACTIVE=1 uv run --with packaging --script GPU-Saturation-Scorer/gssr-analyze gssr_out_1gpu -o report.pdf

## Pitfalls

1. `gssr-record` returns 0 also if the workload fails (it only prints a warning). In a CI job the failure is lost: pass
   the exit code on through a file, as above.
2. It records all 4 GPUs of the node, also with `--gpus=1`. The averages of the report are then up to 4 times too small.
   `gh200_gssr.py busiest` keeps the busiest GPU. On a shared node the others may belong to somebody else.
3. `gssr-analyze` stops with "No module named 'packaging'" and leaves an incomplete PDF. `--with packaging` helps;
   `GSSR_UV_ACTIVE=1` is needed so that the script does not start itself again without it.
4. Quotes in the command line give invalid JSON in `proc_0.meta.txt` ("Error reading ..."): use a script, not `bash -c "..."`.
5. In a container (Container Engine) the EDF needs `com.hooks.dcgm.enabled = "true"`. Not needed in a uenv.
6. A signal to `gssr-record` writes the last second twice and `gssr-analyze` fails with "Index contains duplicate entries": let
   its command end by itself, or repair the results with `gh200_gssr.py clean`.
7. At least one minute of steady work. Compile before (`STACKED_TEST` for `gh200_stress.sh`), or it is recorded as idle time.
   One sample per second: single launches are not visible, use Nsight Systems for them.

## Choose the workload

`gh200_stress.sh` is a mixture of 4 different things; its average says little. One GPU, 72 cores, averages of the busy GPU:

| part | GPU util | SM active | SM occupancy | fp64 | DRAM | power |
|---|---|---|---|---|---|---|
| kernels, batched solver, CHECK=1 | 82% | 59% | 16% | 4.6% | 14.8% | 269 W |
| kernels, EIG=single | 98% | 37% | 8% | 0.4% | 0.4% | 142 W |
| stream, 4 runs of 288 crystals, with start and end of each | 48% | 33% | 8% | 4.7% | 8.9% | 228 W |
| stream, EIG=single | 91% | 20% | 4% | 1.4% | 2.2% | 156 W |
| one stream of 1024 crystals, complete | 49% | 36% | 8% | 5.3% | 9.2% | 232 W |
| the same, seconds 8 to 45 | 57% | 43% | 10% | 6.3% | 11.0% | 254 W |

- "GPU util" only says that some kernel was running: the slowest variant (EIG=single) has the highest value. Look at SM active,
  occupancy, DRAM and power.
- For the speed of the engine record one long stream (1024 crystals: 54 s), and cut the start and the end:
  `apps/stacked/gh200_gssr.py busiest gssr_out steady 8 45`.
- The stream of 1024 crystals said: device busy 68%; device thread idle 17.0 s, waiting for the device 25.9 s, starting work
  5.0 s, own work 5.3 s of 54 s. So the GPU has no work for a good part of the time.
