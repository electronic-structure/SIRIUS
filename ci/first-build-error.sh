#!/bin/bash
# After a failed spack install: print the first error of the newest build log.
log="$(find /dev/shm/spack-stage "$PWD" -maxdepth 4 -name 'spack-build*out*.txt' -printf '%T@ %p\n' 2> /dev/null |
    sort -n | tail -1 | cut -d' ' -f2-)"
if [ -z "$log" ]; then
    echo "no build log of spack was found: it has failed before the compilation, see above"
    exit 0
fi
echo
echo "================ FIRST ERROR of $(basename "$(dirname "$log")") ================"
line="$(grep -n -m1 -E '(^|[^a-z_-])(fatal )?error( [A-Za-z]*[0-9]+)?:|CMake Error|undefined reference|multiple definition|Killed|FAILED:' "$log" | cut -d: -f1)"
if [ -n "$line" ]; then
    sed -n "$((line > 5 ? line - 5 : 1)),$((line + 40))p" "$log" | cut -c1-600
else
    echo "(no line with an error)"
fi
echo "================ last 30 lines ================"
tail -n 30 "$log" | cut -c1-600
