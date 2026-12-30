Pseudopotentials of the verification tests. Species files of the full-potential tests are kept in the test directories.

Files are named after the original UPF file (`original_upf_file` in the header), followed by `.json`. Exceptions are
`Fe.nc.upf.json` and `Si.nc.upf.json` (test21), whose original names `Fe.upf` and `Si.upf` are ambiguous.

## Merged files

Some tests had their own copy of the same pseudopotential, with small differences in the JSON file. Only one version was
kept:

| File | Tests | Difference | Kept version |
|-|-|-|-|
| `ni_lda_v1.4.uspp.F.UPF.json` | test05, test09 | `original_upf_file` missing in test05 | test09 |
| `ni_pbe_v1.4.uspp.F.UPF.json` | test07, test22, test24, test25, test26, test30 | `original_upf_file` missing in test07, radial functions differ by round-off (relative difference below 1e-14) | test22 |
