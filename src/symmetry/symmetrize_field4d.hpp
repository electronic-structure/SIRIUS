/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file symmetrize_field4d.hpp
 *
 *  \brief Symmetrize density and potential fields (scalar + vector).
 */

#ifndef __SYMMETRIZE_FIELD4D_HPP__
#define __SYMMETRIZE_FIELD4D_HPP__

#include "symmetrize_mt_function.hpp"
#include "symmetrize_pw_function.hpp"
#include "function3d/field4d.hpp"

namespace sirius {

inline void
symmetrize_field4d(Field4D& f__)
{
    auto& ctx = f__.ctx();

    /* quick exit: the only symmetry operation is identity */
    if (ctx.unit_cell().symmetry().size() == 1) {
        return;
    }

    /* symmetrize PW components */
    auto fpw = f__.pw_components();
    if (auto const* table = ctx.symmetry_pw_table()) {
        PROFILE("sirius::symmetrize_pw_function");
        for (int j = 0; j < ctx.num_mag_dims() + 1; j++) {
            table->apply(j, &fpw[j]->f_pw_local(0));
        }
    } else {
        symmetrize_pw_function(ctx.unit_cell().symmetry(), ctx.gvec_sym(), ctx.sym_phase_factors(), ctx.num_mag_dims(),
                               fpw);
    }

    if (ctx.full_potential()) {
        symmetrize_mt_function(ctx.unit_cell(), ctx.rotm_rlm(), ctx.mpi_grid_mt_sym(), ctx.num_mag_dims(),
                               f__.mt_components());
    }
}

} // namespace sirius

#endif
