# This file is part of SIRIUS electronic structure library.
#
# Copyright (c), ETH Zurich.  All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""How much smaller crystals are with other functionals than with PBE, the functional of the models.

ln V(functional) - ln V(PBE) of a crystal is estimated as the average of these numbers over its atoms. They were fitted
to the all-electron volumes of the elemental crystals and oxides in github.com/aiidateam/acwf-verification-scripts
(MIT licence; Bosoni et al., Nat. Rev. Phys. 6, 45 (2024)). Left-out structure types are predicted within 1 % of the
volume on average. Elements that were not fitted (non-metals other than O, noble gases) use the median, "default".
"""

LOG_VOLUME_RATIO = {
    "PBEsol": {
        "default": -0.047,
        "Li": -0.016, "Be": -0.013, "B": -0.021, "C": -0.039, "O": -0.040, "Na": -0.035, "Mg": -0.026, "Al": -0.022,
        "Si": -0.026, "K": -0.062, "Ca": -0.054, "Sc": -0.060, "Ti": -0.052, "V": -0.046, "Cr": -0.042, "Mn": -0.042,
        "Fe": -0.043, "Co": -0.047, "Ni": -0.053, "Cu": -0.061, "Zn": -0.073, "Ga": -0.064, "Ge": -0.051,
        "As": -0.047, "Rb": -0.083, "Sr": -0.070, "Y": -0.063, "Zr": -0.047, "Nb": -0.038, "Mo": -0.034, "Tc": -0.034,
        "Ru": -0.037, "Rh": -0.044, "Pd": -0.057, "Ag": -0.076, "Cd": -0.090, "In": -0.072, "Sn": -0.053,
        "Sb": -0.047, "Te": -0.051, "Cs": -0.099, "Ba": -0.099, "La": -0.077, "Ce": -0.079, "Pr": -0.083,
        "Nd": -0.087, "Pm": -0.081, "Sm": -0.068, "Eu": -0.077, "Gd": -0.073, "Tb": -0.079, "Dy": -0.102,
        "Ho": -0.115, "Er": -0.110, "Tm": -0.101, "Yb": -0.097, "Lu": -0.070, "Hf": -0.052, "Ta": -0.038, "W": -0.032,
        "Re": -0.029, "Os": -0.031, "Ir": -0.036, "Pt": -0.044, "Au": -0.060, "Hg": -0.084, "Tl": -0.097,
        "Pb": -0.067, "Bi": -0.051, "Ac": -0.074, "Th": -0.062, "Pa": -0.054, "U": -0.048, "Np": -0.047, "Pu": -0.050,
        "Am": -0.053, "Cm": -0.059,
    },
    "LDA": {
        "default": -0.075,
        "Li": -0.091, "Be": -0.049, "B": -0.045, "C": -0.061, "O": -0.069, "Na": -0.122, "Mg": -0.068, "Al": -0.045,
        "Si": -0.039, "K": -0.144, "Ca": -0.125, "Sc": -0.100, "Ti": -0.084, "V": -0.083, "Cr": -0.074, "Mn": -0.072,
        "Fe": -0.075, "Co": -0.081, "Ni": -0.090, "Cu": -0.105, "Zn": -0.122, "Ga": -0.101, "Ge": -0.076,
        "As": -0.066, "Rb": -0.075, "Sr": -0.128, "Y": -0.101, "Zr": -0.079, "Nb": -0.061, "Mo": -0.053, "Tc": -0.051,
        "Ru": -0.056, "Rh": -0.067, "Pd": -0.089, "Ag": -0.121, "Cd": -0.138, "In": -0.114, "Sn": -0.080,
        "Sb": -0.067, "Te": -0.069, "Cs": -0.124, "Ba": -0.146, "La": -0.110, "Ce": -0.098, "Pr": -0.081,
        "Nd": -0.081, "Pm": -0.087, "Sm": -0.096, "Eu": -0.112, "Gd": -0.110, "Tb": -0.121, "Dy": -0.137,
        "Ho": -0.140, "Er": -0.117, "Tm": -0.119, "Yb": -0.121, "Lu": -0.129, "Hf": -0.084, "Ta": -0.065, "W": -0.052,
        "Re": -0.045, "Os": -0.046, "Ir": -0.052, "Pt": -0.065, "Au": -0.091, "Hg": -0.131, "Tl": -0.141,
        "Pb": -0.102, "Bi": -0.076, "Ac": -0.110, "Th": -0.087, "Pa": -0.072, "U": -0.063, "Np": -0.062, "Pu": -0.067,
        "Am": -0.074, "Cm": -0.084,
    },
}
