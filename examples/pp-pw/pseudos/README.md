Pseudopotentials of the examples in `examples/pp-pw` and `examples/python`.

Files are named after the original UPF file (`original_upf_file` in the header), followed by `.json`.

## Merged files

Some examples had their own copy of the same pseudopotential, with different metadata in the JSON file. The numerical data
(radial functions, D_ion, ...) is identical. Only one version was kept:

| File | Examples | Difference | Kept version |
|-|-|-|-|
| `O.pbe-n-kjpaw_psl.0.1.UPF.json` | `C12H4GaO8_300_atoms`, `SiO2-ANA`, `SrTi1-xCrxO3` | orbital labels, cutoff radii and PAW wave-function indices only in `C12H4GaO8_300_atoms`; `original_upf_file` and `spin_orbit` (false) only in the others | `C12H4GaO8_300_atoms` |
| `ge_lda_v1.4.uspp.F.UPF.json`, `si_lda_v1.uspp.F.UPF.json` | `GeSi511_uspp`, `GeSi63_uspp`, `Si7Ge` | occupations of the atomic wave-functions missing in `GeSi511_uspp` | `GeSi63_uspp` |

SIRIUS reads the labels and occupations if they are present; the other fields above, except `spin_orbit`, are not used.
