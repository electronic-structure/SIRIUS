#!/bin/bash
# Filter for the output of a job: the log is public, names of users, accounts, machines and folders are replaced.
# Usage: command 2>&1 | ci/clean-log.sh

args=()
# replace WORD NEW: only complete words, short and general ones are kept
replace() {
    [ ${#1} -ge 3 ] && [ "$1" != root ] || return 0
    local word
    word="$(printf '%s' "$1" | sed 's/[][\\.*^$#+?(){}|]/\\&/g')"
    args+=(-e "s#(^|[^A-Za-z0-9_])$word([^A-Za-z0-9_]|\$)#\1$2\2#g" -e "s#(^|[^A-Za-z0-9_])$word([^A-Za-z0-9_]|\$)#\1$2\2#g")
}
# folders first, they contain the names
for x in "$CI_PROJECT_DIR" "$PWD"; do replace "$x" "<repository>"; done
for x in "$SCRATCH" "$HOME"; do replace "$x" "<home>"; done
for x in "$(id -un 2> /dev/null)" "$USER" "$LOGNAME" "$SLURM_JOB_USER" "$GITLAB_USER_LOGIN" "$GITLAB_USER_NAME" "$GITLAB_USER_EMAIL"; do
    replace "$x" "<user>"
done
for x in "$SLURM_JOB_ACCOUNT" "$SLURM_ACCOUNT" "$SBATCH_ACCOUNT" "$(id -gn 2> /dev/null)"; do replace "$x" "<account>"; done
for x in "$(uname -n)" "$SLURMD_NODENAME" "$SLURM_SUBMIT_HOST"; do replace "$x" "<host>"; done
# names of compute nodes, and users in folders of file systems
exec sed -u -E "${args[@]}" -e 's#\bnid[0-9]{5,6}\b#<host>#g' -e 's#(/(users|home|scratch/cscs|capstor/scratch/cscs|iopsstor/scratch/cscs|ritom/scratch/cscs)/)[^/ ]+#\1<user>#g'
